/*
 * infer.m — Qwen3-30B-A3B-Thinking-2507 MLX-4bit inference (Metal)
 *
 * Minimal, clean port of the flash-moe engine for the 30B model.
 * Target: Mac Mini M4 16GB (developed against M3 Max worktree for now).
 *
 * Architecture (from qwen3_30b_src/config.json):
 *   hidden_size = 2048, layers = 48 (ALL full-attn), heads = 32, kv_heads = 4,
 *   head_dim = 128, num_experts = 128, topK = 8, moe_intermediate = 768,
 *   vocab = 151936, rope_theta = 1e7, full rotary, norm_topk_prob = true,
 *   no shared expert, no GatedDeltaNet, 4-bit experts except router gate (8-bit).
 *
 * This is a clean rewrite rather than a surgical edit of the 397B engine —
 * the 397B engine has ~7000 lines of deeply-interleaved optimization paths
 * (shared expert, GatedDeltaNet, hybrid attn, 2-bit, LZ4, malloc LRU, Metal
 * LRU, speculative routing, temporal prediction, deferred CMD3, shared-event
 * pipeline) that would take far longer than the time budget to surgically
 * disentangle. This file reimplements ONLY the 30B forward pass, reusing the
 * existing Metal shaders in shaders.metal.
 *
 * Build: via Makefile — clang -O2 -fobjc-arc -framework Metal -framework Foundation
 *                              -framework Accelerate -lpthread infer.m -o infer
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <math.h>
#include <getopt.h>
#include <pthread.h>
#include <errno.h>
#include <dispatch/dispatch.h>

// ============================================================================
// Model constants (Qwen3-30B-A3B-Thinking)
// ============================================================================

#define HIDDEN_DIM          2048
#define NUM_LAYERS          48
#define NUM_ATTN_HEADS      32
#define NUM_KV_HEADS        4
#define HEAD_DIM            128
#define VOCAB_SIZE          151936
#define RMS_NORM_EPS        1e-6f
#define NUM_EXPERTS         128
#define MOE_INTERMEDIATE    768
#define GROUP_SIZE          64
#define BITS_4BIT           4
#define BITS_8BIT           8

#define ROPE_THETA          10000000.0f
// Full rotary: rotate all HEAD_DIM dimensions
#define ROTARY_DIM          HEAD_DIM

// Per-expert size (bytes) in packed_experts/layer_XX.bin
// 3 matvecs × (W 786432 + S 49152 + B 49152) = 2654208
#define EXPERT_SIZE         2654208

// Per-expert component offsets (absolute within one expert block)
#define GATE_W_OFF       0
#define GATE_S_OFF       786432
#define GATE_B_OFF       835584
#define UP_W_OFF         884736
#define UP_S_OFF         1671168
#define UP_B_OFF         1720320
#define DOWN_W_OFF       1769472
#define DOWN_S_OFF       2555904
#define DOWN_B_OFF       2605056

// 2-bit expert layout (16 nibbles per uint32 vs 8 for 4-bit)
// W arrays halve in size; S/B unchanged (group_size=64 preserved).
// gate/up: weights [768, 128] u32 = 393216 B; scales/biases [768, 32] f16 = 49152 B each
// down:    weights [2048, 48] u32 = 393216 B; scales/biases [2048, 12] f16 = 49152 B each
// Per expert total: 3 * (393216 + 49152 + 49152) = 1,474,560 bytes
#define EXPERT_SIZE_2BIT 1474560
#define GATE_W_OFF_2     0
#define GATE_S_OFF_2     393216
#define GATE_B_OFF_2     442368
#define UP_W_OFF_2       491520
#define UP_S_OFF_2       884736
#define UP_B_OFF_2       933888
#define DOWN_W_OFF_2     983040
#define DOWN_S_OFF_2     1376256
#define DOWN_B_OFF_2     1425408

// 8-bit expert layout (added 2026-05-13 for swap-bench 30 GB MoE cell)
// 4 uint8 per uint32 vs 8 nibbles for 4-bit, 16 vals for 2-bit.
// W arrays double in size vs 4-bit; S/B unchanged (group_size=64 preserved).
// gate/up: weights [768, 512] u32 = 1572864 B; scales/biases [768, 32] f16 = 49152 B each
// down:    weights [2048, 192] u32 = 1572864 B; scales/biases [2048, 12] f16 = 49152 B each
// Per expert total: 3 * (1572864 + 49152 + 49152) = 5,013,504 bytes
#define EXPERT_SIZE_8BIT 5013504
#define GATE_W_OFF_8     0
#define GATE_S_OFF_8     1572864
#define GATE_B_OFF_8     1622016
#define UP_W_OFF_8       1671168
#define UP_S_OFF_8       3244032
#define UP_B_OFF_8       3293184
#define DOWN_W_OFF_8     3342336
#define DOWN_S_OFF_8     4915200
#define DOWN_B_OFF_8     4964352

#define MAX_SEQ_LEN      32768  // bench: extended to cover 32K context sweep
#define MAX_K            8

// Quantization-mode switch (set by --2bit / --8bit CLI flags; exactly one of {Q4=default, Q2, Q8} active).
static int g_use_2bit = 0;
static int g_use_8bit = 0;

// Routing-concentration instrumentation (long format: one row per selected
// expert, since K=8). Set via ROUTING_LOG env. g_route_phase = "pre"/"dec".
static FILE *g_route_log = NULL;
static const char *g_route_phase = "pre";

static inline size_t active_expert_size(void) {
    if (g_use_8bit) return (size_t)EXPERT_SIZE_8BIT;
    if (g_use_2bit) return (size_t)EXPERT_SIZE_2BIT;
    return (size_t)EXPERT_SIZE;
}

// Special tokens (Qwen3 tokenizer)
#define EOS_TOKEN        151645   // <|im_end|>
#define BOS_TOKEN        151643   // <|endoftext|>
#define IM_START_TOKEN   151644
#define THINK_START_TOKEN 151667
#define THINK_END_TOKEN  151668

// ============================================================================
// Tokenizer (use the existing single-header BPE)
// ============================================================================
#define TOKENIZER_IMPL
#include "tokenizer.h"

static bpe_tokenizer g_tok;
static int g_tok_loaded = 0;

static int load_tokenizer(void) {
    const char *paths[] = { "tokenizer.bin", "metal_infer/tokenizer.bin", NULL };
    for (int i = 0; paths[i]; i++) {
        if (access(paths[i], R_OK) == 0 && bpe_load(&g_tok, paths[i]) == 0) {
            g_tok_loaded = 1;
            return 0;
        }
    }
    fprintf(stderr, "ERROR: tokenizer.bin not found\n");
    return -1;
}

// Decode a single token id to its UTF-8 byte string (in-place buffer).
// The BPE tokenizer stores strings in GPT-2 byte-encoded form — we reverse
// the byte-to-unicode mapping to get raw UTF-8 bytes.
static void decode_one_token(uint32_t id, char *out, int out_max) {
    out[0] = '\0';
    // Added (special) tokens first — they appear outside the main vocab range too,
    // but we still check the main vocab first (it contains most of them too).
    for (uint32_t i = 0; i < g_tok.num_added; i++) {
        if (g_tok.added[i].id == id) {
            int n = g_tok.added[i].len < out_max - 1 ? g_tok.added[i].len : out_max - 1;
            memcpy(out, g_tok.added[i].str, n);
            out[n] = '\0';
            return;
        }
    }
    // Main vocab is sorted by id, so binary search
    int lo = 0, hi = (int)g_tok.vocab_size - 1, found = -1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (g_tok.vocab[mid].id == id) { found = mid; break; }
        if (g_tok.vocab[mid].id < id) lo = mid + 1; else hi = mid - 1;
    }
    if (found < 0) {
        snprintf(out, out_max, "<unk:%u>", id);
        return;
    }
    const char *s = g_tok.vocab[found].str;
    uint16_t slen = g_tok.vocab[found].len;
    // Decode GPT-2 byte-encoding: iterate code points and map back to bytes.
    // tok.char_byte[] maps unicode code points (< 512) to raw byte values.
    int o = 0;
    for (uint16_t i = 0; i < slen; ) {
        uint32_t cp;
        uint8_t c0 = (uint8_t)s[i];
        if (c0 < 0x80) { cp = c0; i += 1; }
        else if ((c0 & 0xE0) == 0xC0 && i + 1 < slen) {
            cp = ((c0 & 0x1F) << 6) | ((uint8_t)s[i+1] & 0x3F); i += 2;
        } else if ((c0 & 0xF0) == 0xE0 && i + 2 < slen) {
            cp = ((c0 & 0x0F) << 12) | (((uint8_t)s[i+1] & 0x3F) << 6) | ((uint8_t)s[i+2] & 0x3F); i += 3;
        } else if ((c0 & 0xF8) == 0xF0 && i + 3 < slen) {
            cp = ((c0 & 0x07) << 18) | (((uint8_t)s[i+1] & 0x3F) << 12) | (((uint8_t)s[i+2] & 0x3F) << 6) | ((uint8_t)s[i+3] & 0x3F); i += 4;
        } else { cp = c0; i += 1; }
        uint8_t b = (cp < 512) ? g_tok.char_byte[cp] : 0;
        if (b == 0 && cp != 0) {
            // Not a GPT-2-encoded byte — emit the original bytes verbatim
            if (o + 1 < out_max) out[o++] = (char)cp;
        } else {
            if (o + 1 < out_max) out[o++] = (char)b;
        }
    }
    out[o] = '\0';
}

// ============================================================================
// f16 helpers
// ============================================================================
// MLX 4-bit stores ALL scales/biases AND all layernorm weights as IEEE float16
// (not bf16). So we only need f16 -> f32 here.

// Convert half-precision (IEEE 754 binary16) to float32.
static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (h >> 15) & 1;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) { out = sign << 31; }
        else {
            // Subnormal — normalize
            while ((mant & 0x400) == 0) { mant <<= 1; exp = (uint32_t)((int)exp - 1); }
            exp = (uint32_t)((int)exp + 1);
            mant &= 0x3ff;
            out = (sign << 31) | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = (sign << 31) | 0x7f800000 | (mant << 13);
    } else {
        out = (sign << 31) | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f; memcpy(&f, &out, 4); return f;
}

// ============================================================================
// JSON manifest loader (model_weights.json)
// ============================================================================

typedef struct {
    const char *name;
    size_t offset, size;
    int ndim, shape[4];
    char dtype[8];
} TensorInfo;

typedef struct {
    TensorInfo *tensors;
    int num_tensors, capacity;
} Manifest;

static TensorInfo *manifest_find(Manifest *m, const char *name) {
    // Linear scan — called once per tensor during setup, fine for 900 tensors.
    for (int i = 0; i < m->num_tensors; i++) {
        if (strcmp(m->tensors[i].name, name) == 0) return &m->tensors[i];
    }
    return NULL;
}

static Manifest *load_manifest(const char *path) {
    @autoreleasepool {
        NSData *data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path]];
        if (!data) { fprintf(stderr, "ERROR: cannot read %s\n", path); return NULL; }
        NSError *err = nil;
        NSDictionary *root = [NSJSONSerialization JSONObjectWithData:data options:0 error:&err];
        if (!root) { fprintf(stderr, "ERROR: JSON parse: %s\n", [[err localizedDescription] UTF8String]); return NULL; }
        NSDictionary *tensors = root[@"tensors"];
        if (!tensors) { fprintf(stderr, "ERROR: no 'tensors' key\n"); return NULL; }
        Manifest *m = calloc(1, sizeof(Manifest));
        m->capacity = (int)[tensors count] + 16;
        m->tensors = calloc(m->capacity, sizeof(TensorInfo));
        for (NSString *key in tensors) {
            NSDictionary *info = tensors[key];
            TensorInfo *t = &m->tensors[m->num_tensors++];
            t->name = strdup([key UTF8String]);
            t->offset = [info[@"offset"] unsignedLongLongValue];
            t->size   = [info[@"size"] unsignedLongLongValue];
            NSArray *shape = info[@"shape"];
            t->ndim = (int)[shape count];
            for (int i = 0; i < t->ndim && i < 4; i++) t->shape[i] = [shape[i] intValue];
            strncpy(t->dtype, [info[@"dtype"] UTF8String], 7);
        }
        printf("[manifest] %d tensors from %s\n", m->num_tensors, path);
        return m;
    }
}

// ============================================================================
// Weight file (mmap)
// ============================================================================

typedef struct {
    void *data;
    size_t size;
    Manifest *manifest;
} WeightFile;

static WeightFile *open_weights(const char *bin, const char *json) {
    int fd = open(bin, O_RDONLY);
    if (fd < 0) { fprintf(stderr, "ERROR: open %s: %s\n", bin, strerror(errno)); return NULL; }
    struct stat st; fstat(fd, &st);
    void *data = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (data == MAP_FAILED) { fprintf(stderr, "ERROR: mmap: %s\n", strerror(errno)); return NULL; }
    Manifest *m = load_manifest(json);
    if (!m) { munmap(data, st.st_size); return NULL; }
    WeightFile *wf = calloc(1, sizeof(WeightFile));
    wf->data = data; wf->size = st.st_size; wf->manifest = m;
    printf("[weights] mmap %.2f GB from %s\n", st.st_size / 1e9, bin);
    return wf;
}

static void *wf_ptr(WeightFile *wf, const char *name) {
    TensorInfo *t = manifest_find(wf->manifest, name);
    if (!t) return NULL;
    return (char *)wf->data + t->offset;
}

static TensorInfo *wf_info(WeightFile *wf, const char *name) {
    return manifest_find(wf->manifest, name);
}

// ============================================================================
// CPU kernels (fallback + gate/sampling)
// ============================================================================

// 4-bit affine dequant matvec: W is uint32-packed (8 × 4bit per uint32).
// Scales/biases are F16 per-group (MLX stores them as F16, not bf16).
static void cpu_matvec_4bit(
    const uint32_t *W, const uint16_t *scales, const uint16_t *biases,
    const float *x, float *out,
    int out_dim, int in_dim, int group_size
) {
    int num_groups = in_dim / group_size;
    int packed_per_group = group_size / 8;
    int packed_cols = in_dim / 8;
    for (int row = 0; row < out_dim; row++) {
        float acc = 0.0f;
        const uint32_t *wr = W + (size_t)row * packed_cols;
        const uint16_t *sr = scales + (size_t)row * num_groups;
        const uint16_t *br = biases + (size_t)row * num_groups;
        for (int g = 0; g < num_groups; g++) {
            float s = f16_to_f32(sr[g]);
            float b = f16_to_f32(br[g]);
            int pb = g * packed_per_group;
            int xb = g * group_size;
            for (int p = 0; p < packed_per_group; p++) {
                uint32_t pk = wr[pb + p];
                int xx = xb + p * 8;
                for (int n = 0; n < 8; n++) {
                    uint32_t nib = (pk >> (n * 4)) & 0xF;
                    acc += ((float)nib * s + b) * x[xx + n];
                }
            }
        }
        out[row] = acc;
    }
}

// 8-bit affine dequant matvec: W is uint32-packed (4 × 8bit per uint32).
// Used for the router gate in 30B (NUM_EXPERTS=128 × HIDDEN_DIM=2048).
static void cpu_matvec_8bit(
    const uint32_t *W, const uint16_t *scales, const uint16_t *biases,
    const float *x, float *out,
    int out_dim, int in_dim, int group_size
) {
    int num_groups = in_dim / group_size;
    int packed_per_group = group_size / 4;  // 4 × 8-bit per uint32
    int packed_cols = in_dim / 4;
    for (int row = 0; row < out_dim; row++) {
        float acc = 0.0f;
        const uint32_t *wr = W + (size_t)row * packed_cols;
        const uint16_t *sr = scales + (size_t)row * num_groups;
        const uint16_t *br = biases + (size_t)row * num_groups;
        for (int g = 0; g < num_groups; g++) {
            float s = f16_to_f32(sr[g]);
            float b = f16_to_f32(br[g]);
            int pb = g * packed_per_group;
            int xb = g * group_size;
            for (int p = 0; p < packed_per_group; p++) {
                uint32_t pk = wr[pb + p];
                int xx = xb + p * 4;
                for (int n = 0; n < 4; n++) {
                    uint32_t byte_val = (pk >> (n * 8)) & 0xFF;
                    acc += ((float)byte_val * s + b) * x[xx + n];
                }
            }
        }
        out[row] = acc;
    }
}

// NOTE: MLX-4bit 30B stores ALL norm weights (input_layernorm, q_norm, k_norm,
// post_attention_layernorm, model.norm) as IEEE float16, not bf16. All scales/biases
// are also float16. So everything uses f16_to_f32.
static void cpu_rms_norm(const float *x, const uint16_t *w_f16, float *out, int dim, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < dim; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / dim + eps);
    for (int i = 0; i < dim; i++) out[i] = x[i] * inv * f16_to_f32(w_f16[i]);
}

__attribute__((unused))
static void cpu_softmax(float *x, int n) {
    float mx = x[0];
    for (int i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - mx); sum += x[i]; }
    float inv = 1.0f / sum;
    for (int i = 0; i < n; i++) x[i] *= inv;
}

static int cpu_argmax(const float *x, int n) {
    int best = 0; float bv = x[0];
    for (int i = 1; i < n; i++) if (x[i] > bv) { bv = x[i]; best = i; }
    return best;
}

// TopK with index tracking — simple O(N*K) selection.
static void cpu_topk(const float *scores, int n, int K, int *indices, float *values) {
    for (int k = 0; k < K; k++) { values[k] = -INFINITY; indices[k] = 0; }
    for (int i = 0; i < n; i++) {
        int min_k = 0;
        for (int k = 1; k < K; k++) if (values[k] < values[min_k]) min_k = k;
        if (scores[i] > values[min_k]) { values[min_k] = scores[i]; indices[min_k] = i; }
    }
}

// Rotary: pairs (x[i], x[i+half]); half = HEAD_DIM/2 = 64. Rotates all HEAD_DIM.
__attribute__((unused))
static void apply_rope(float *q, float *k, int pos) {
    int half = HEAD_DIM / 2;
    for (int h = 0; h < NUM_ATTN_HEADS; h++) {
        float *qh = q + h * HEAD_DIM;
        for (int i = 0; i < half; i++) {
            float freq = 1.0f / powf(ROPE_THETA, (float)(2 * i) / (float)HEAD_DIM);
            float a = (float)pos * freq;
            float c = cosf(a), s = sinf(a);
            float q0 = qh[i], q1 = qh[i + half];
            qh[i]        = q0 * c - q1 * s;
            qh[i + half] = q0 * s + q1 * c;
        }
    }
    for (int h = 0; h < NUM_KV_HEADS; h++) {
        float *kh = k + h * HEAD_DIM;
        for (int i = 0; i < half; i++) {
            float freq = 1.0f / powf(ROPE_THETA, (float)(2 * i) / (float)HEAD_DIM);
            float a = (float)pos * freq;
            float c = cosf(a), s = sinf(a);
            float k0 = kh[i], k1 = kh[i + half];
            kh[i]        = k0 * c - k1 * s;
            kh[i + half] = k0 * s + k1 * c;
        }
    }
}

// ============================================================================
// Metal context
// ============================================================================

typedef struct {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    // Pipelines we actually use
    id<MTLComputePipelineState> matvec_v3;      // in_dim <= 4096, 4-bit
    id<MTLComputePipelineState> matvec_fast;    // in_dim > 4096, 4-bit
    id<MTLComputePipelineState> matvec_2bit;    // 2-bit expert dequant
    id<MTLComputePipelineState> matvec_8bit;    // 8-bit expert dequant (added 2026-05-13)
    id<MTLComputePipelineState> swiglu;
    id<MTLComputePipelineState> rms_sum_sq;
    id<MTLComputePipelineState> rms_apply_f16;   // reads f16 weight
    id<MTLComputePipelineState> rms_apply_f32;   // reads f32 weight (unused but available)
    id<MTLComputePipelineState> rms_qk_head;     // per-head Q/K RMSNorm
    id<MTLComputePipelineState> rope_apply;
    id<MTLComputePipelineState> attn_scores;
    id<MTLComputePipelineState> attn_softmax;
    id<MTLComputePipelineState> attn_values;
    id<MTLComputePipelineState> moe_combine;     // no-shared combine + residual
    // Global buffers
    id<MTLBuffer> wf_buf;         // mmap'd model_weights.bin wrapped
    id<MTLBuffer> buf_input;      // [HIDDEN_DIM floats]
    id<MTLBuffer> buf_output;     // [max out dim floats] — sized for VOCAB
    id<MTLBuffer> buf_scratch1;   // [max intermediate]
    id<MTLBuffer> buf_scratch2;
    // Attention buffers (persistent across layers for a single token)
    id<MTLBuffer> buf_hidden;     // [HIDDEN_DIM] residual stream (GPU-resident between ops)
    id<MTLBuffer> buf_normed;     // [HIDDEN_DIM] post input-norm
    id<MTLBuffer> buf_h_mid;      // [HIDDEN_DIM] after attn residual
    id<MTLBuffer> buf_h_post;     // [HIDDEN_DIM] post post-attn-norm
    id<MTLBuffer> buf_sumsq;      // [1]
    id<MTLBuffer> buf_q_proj;     // [NUM_ATTN_HEADS * HEAD_DIM]
    id<MTLBuffer> buf_k_proj;     // [NUM_KV_HEADS * HEAD_DIM]
    id<MTLBuffer> buf_v_proj;     // [NUM_KV_HEADS * HEAD_DIM]
    id<MTLBuffer> buf_attn_out;   // [NUM_ATTN_HEADS * HEAD_DIM]
    id<MTLBuffer> buf_attn_proj;  // [HIDDEN_DIM]
    id<MTLBuffer> buf_moe_out;    // [HIDDEN_DIM]  (unused - zeros; reserved for shared-expert slot)
    id<MTLBuffer> buf_kcache[NUM_LAYERS];  // [MAX_SEQ_LEN * NUM_KV_HEADS * HEAD_DIM]
    id<MTLBuffer> buf_vcache[NUM_LAYERS];
    id<MTLBuffer> buf_scores;     // [NUM_ATTN_HEADS * MAX_SEQ_LEN]
    id<MTLBuffer> buf_cos_tab;    // [MAX_SEQ_LEN * HEAD_DIM/2]
    id<MTLBuffer> buf_sin_tab;    // [MAX_SEQ_LEN * HEAD_DIM/2]
    id<MTLBuffer> buf_weights;    // [MAX_K] routing weights (zero-padded)
    id<MTLBuffer> buf_zero;       // [HIDDEN_DIM] zeros (for unused expert slots in moe_combine)
    // Expert scratch buffers (one set per slot, K=8)
    id<MTLBuffer> exp_data[MAX_K];        // [EXPERT_SIZE bytes]
    id<MTLBuffer> exp_input;              // [HIDDEN_DIM floats]
    id<MTLBuffer> exp_gate[MAX_K];        // [MOE_INTERMEDIATE floats]
    id<MTLBuffer> exp_up[MAX_K];          // [MOE_INTERMEDIATE floats]
    id<MTLBuffer> exp_act[MAX_K];         // [MOE_INTERMEDIATE floats]
    id<MTLBuffer> exp_out[MAX_K];         // [HIDDEN_DIM floats]
} MetalCtx;

static MetalCtx *g_m = NULL;

static id<MTLComputePipelineState> make_pipe(MetalCtx *ctx, NSString *name) {
    id<MTLFunction> fn = [ctx->library newFunctionWithName:name];
    if (!fn) { fprintf(stderr, "ERROR: shader '%s' not found\n", [name UTF8String]); return nil; }
    NSError *e = nil;
    id<MTLComputePipelineState> ps = [ctx->device newComputePipelineStateWithFunction:fn error:&e];
    if (!ps) fprintf(stderr, "ERROR: pipeline '%s': %s\n", [name UTF8String], [[e localizedDescription] UTF8String]);
    return ps;
}

static MetalCtx *metal_setup(void) {
    MetalCtx *ctx = calloc(1, sizeof(MetalCtx));
    ctx->device = MTLCreateSystemDefaultDevice();
    if (!ctx->device) { fprintf(stderr, "ERROR: no Metal device\n"); free(ctx); return NULL; }
    printf("[metal] %s\n", [[ctx->device name] UTF8String]);
    ctx->queue = [ctx->device newCommandQueue];

    NSError *err = nil;
    NSArray *paths = @[ @"shaders.metal", @"metal_infer/shaders.metal" ];
    NSString *src = nil;
    for (NSString *p in paths) { src = [NSString stringWithContentsOfFile:p encoding:NSUTF8StringEncoding error:&err]; if (src) break; }
    if (!src) { fprintf(stderr, "ERROR: cannot find shaders.metal\n"); free(ctx); return NULL; }

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeFast;
    opts.languageVersion = MTLLanguageVersion3_1;
    ctx->library = [ctx->device newLibraryWithSource:src options:opts error:&err];
    if (!ctx->library) { fprintf(stderr, "ERROR: shader compile: %s\n", [[err localizedDescription] UTF8String]); free(ctx); return NULL; }

    ctx->matvec_v3    = make_pipe(ctx, @"dequant_matvec_4bit_v3");
    ctx->matvec_fast  = make_pipe(ctx, @"dequant_matvec_4bit_fast");
    ctx->matvec_2bit  = make_pipe(ctx, @"dequant_matvec_2bit");
    ctx->matvec_8bit  = make_pipe(ctx, @"dequant_matvec_8bit");
    ctx->swiglu       = make_pipe(ctx, @"swiglu_fused");
    ctx->rms_sum_sq   = make_pipe(ctx, @"rms_norm_sum_sq");
    ctx->rms_apply_f16= make_pipe(ctx, @"rms_norm_apply_bf16");
    ctx->rms_apply_f32= make_pipe(ctx, @"rms_norm_apply");
    ctx->rms_qk_head  = make_pipe(ctx, @"rms_norm_qk_head");
    ctx->rope_apply   = make_pipe(ctx, @"rope_apply");
    ctx->attn_scores  = make_pipe(ctx, @"attn_scores_batched");
    ctx->attn_softmax = make_pipe(ctx, @"attn_softmax_batched");
    ctx->attn_values  = make_pipe(ctx, @"attn_values_batched");
    ctx->moe_combine  = make_pipe(ctx, @"moe_combine_noshared");
    if (!ctx->matvec_v3 || !ctx->matvec_fast || !ctx->matvec_2bit || !ctx->matvec_8bit || !ctx->swiglu ||
        !ctx->rms_sum_sq || !ctx->rms_apply_f16 || !ctx->rms_apply_f32 ||
        !ctx->rms_qk_head || !ctx->rope_apply ||
        !ctx->attn_scores || !ctx->attn_softmax || !ctx->attn_values ||
        !ctx->moe_combine) { free(ctx); return NULL; }

    // Reusable buffers. buf_output sized for lm_head (VOCAB_SIZE floats).
    ctx->buf_input    = [ctx->device newBufferWithLength:HIDDEN_DIM * sizeof(float)      options:MTLResourceStorageModeShared];
    ctx->buf_output   = [ctx->device newBufferWithLength:VOCAB_SIZE * sizeof(float)      options:MTLResourceStorageModeShared];
    ctx->buf_scratch1 = [ctx->device newBufferWithLength:MOE_INTERMEDIATE * 4 * sizeof(float) options:MTLResourceStorageModeShared];
    ctx->buf_scratch2 = [ctx->device newBufferWithLength:MOE_INTERMEDIATE * 4 * sizeof(float) options:MTLResourceStorageModeShared];

    // Attention-related buffers
    ctx->buf_hidden   = [ctx->device newBufferWithLength:HIDDEN_DIM * sizeof(float) options:MTLResourceStorageModeShared];
    ctx->buf_normed   = [ctx->device newBufferWithLength:HIDDEN_DIM * sizeof(float) options:MTLResourceStorageModeShared];
    ctx->buf_h_mid    = [ctx->device newBufferWithLength:HIDDEN_DIM * sizeof(float) options:MTLResourceStorageModeShared];
    ctx->buf_h_post   = [ctx->device newBufferWithLength:HIDDEN_DIM * sizeof(float) options:MTLResourceStorageModeShared];
    ctx->buf_sumsq    = [ctx->device newBufferWithLength:16 options:MTLResourceStorageModeShared];
    ctx->buf_q_proj   = [ctx->device newBufferWithLength:NUM_ATTN_HEADS * HEAD_DIM * sizeof(float) options:MTLResourceStorageModeShared];
    ctx->buf_k_proj   = [ctx->device newBufferWithLength:NUM_KV_HEADS   * HEAD_DIM * sizeof(float) options:MTLResourceStorageModeShared];
    ctx->buf_v_proj   = [ctx->device newBufferWithLength:NUM_KV_HEADS   * HEAD_DIM * sizeof(float) options:MTLResourceStorageModeShared];
    ctx->buf_attn_out = [ctx->device newBufferWithLength:NUM_ATTN_HEADS * HEAD_DIM * sizeof(float) options:MTLResourceStorageModeShared];
    ctx->buf_attn_proj= [ctx->device newBufferWithLength:HIDDEN_DIM * sizeof(float) options:MTLResourceStorageModeShared];
    ctx->buf_moe_out  = [ctx->device newBufferWithLength:HIDDEN_DIM * sizeof(float) options:MTLResourceStorageModeShared];
    size_t kv_bytes = (size_t)MAX_SEQ_LEN * NUM_KV_HEADS * HEAD_DIM * sizeof(float);
    for (int i = 0; i < NUM_LAYERS; i++) {
        ctx->buf_kcache[i] = [ctx->device newBufferWithLength:kv_bytes options:MTLResourceStorageModeShared];
        ctx->buf_vcache[i] = [ctx->device newBufferWithLength:kv_bytes options:MTLResourceStorageModeShared];
    }
    ctx->buf_scores   = [ctx->device newBufferWithLength:(size_t)NUM_ATTN_HEADS * MAX_SEQ_LEN * sizeof(float) options:MTLResourceStorageModeShared];
    ctx->buf_cos_tab  = [ctx->device newBufferWithLength:(size_t)MAX_SEQ_LEN * (HEAD_DIM/2) * sizeof(float) options:MTLResourceStorageModeShared];
    ctx->buf_sin_tab  = [ctx->device newBufferWithLength:(size_t)MAX_SEQ_LEN * (HEAD_DIM/2) * sizeof(float) options:MTLResourceStorageModeShared];
    ctx->buf_weights  = [ctx->device newBufferWithLength:MAX_K * sizeof(float) options:MTLResourceStorageModeShared];
    ctx->buf_zero     = [ctx->device newBufferWithLength:HIDDEN_DIM * sizeof(float) options:MTLResourceStorageModeShared];
    memset([ctx->buf_zero contents], 0, HIDDEN_DIM * sizeof(float));

    ctx->exp_input = [ctx->device newBufferWithLength:HIDDEN_DIM * sizeof(float) options:MTLResourceStorageModeShared];
    // Buffer size: max of {Q4=EXPERT_SIZE, Q2=EXPERT_SIZE_2BIT, Q8=EXPERT_SIZE_8BIT}.
    // Q8 is always largest at 5.0 MB so allocate that.
    size_t exp_buf_size = EXPERT_SIZE_8BIT;
    for (int k = 0; k < MAX_K; k++) {
        ctx->exp_data[k] = [ctx->device newBufferWithLength:exp_buf_size options:MTLResourceStorageModeShared];
        ctx->exp_gate[k] = [ctx->device newBufferWithLength:MOE_INTERMEDIATE * sizeof(float) options:MTLResourceStorageModeShared];
        ctx->exp_up[k]   = [ctx->device newBufferWithLength:MOE_INTERMEDIATE * sizeof(float) options:MTLResourceStorageModeShared];
        ctx->exp_act[k]  = [ctx->device newBufferWithLength:MOE_INTERMEDIATE * sizeof(float) options:MTLResourceStorageModeShared];
        ctx->exp_out[k]  = [ctx->device newBufferWithLength:HIDDEN_DIM * sizeof(float) options:MTLResourceStorageModeShared];
    }
    printf("[metal] buffers ready\n");
    return ctx;
}

// Precompute cos/sin tables for RoPE up to MAX_SEQ_LEN (called once after metal_setup).
static void precompute_rope_tables(MetalCtx *ctx) {
    int half = HEAD_DIM / 2;
    float *cos_tab = (float *)[ctx->buf_cos_tab contents];
    float *sin_tab = (float *)[ctx->buf_sin_tab contents];
    // freq[i] = 1 / theta^(2i/HEAD_DIM) for i in [0, half)
    float inv_freqs[HEAD_DIM/2];
    for (int i = 0; i < half; i++) {
        inv_freqs[i] = 1.0f / powf(ROPE_THETA, (float)(2 * i) / (float)HEAD_DIM);
    }
    for (int pos = 0; pos < MAX_SEQ_LEN; pos++) {
        for (int i = 0; i < half; i++) {
            float a = (float)pos * inv_freqs[i];
            cos_tab[pos * half + i] = cosf(a);
            sin_tab[pos * half + i] = sinf(a);
        }
    }
    printf("[metal] rope tables ready (%d positions)\n", MAX_SEQ_LEN);
}

static void metal_wrap_weights(MetalCtx *ctx, void *data, size_t size) {
    // Round up to 16KB page boundary
    size_t aligned = (size + 16383) & ~16383ULL;
    ctx->wf_buf = [ctx->device newBufferWithBytesNoCopy:data length:aligned
                                                options:MTLResourceStorageModeShared
                                            deallocator:nil];
    if (!ctx->wf_buf) fprintf(stderr, "WARNING: cannot wrap weights as Metal buffer (%.2f GB)\n", aligned / 1e9);
    else printf("[metal] weights wrapped (%.2f GB)\n", aligned / 1e9);
}

// Dispatch a single GPU 4-bit dequant matvec into cmdbuf (reads weights from wf_buf).
// `in_buf` provides x vector; `out_buf` receives y.
static void enc_matvec_gpu(
    MetalCtx *ctx, id<MTLCommandBuffer> cmd,
    const void *W, const void *S, const void *B,
    id<MTLBuffer> in_buf, id<MTLBuffer> out_buf,
    uint32_t out_dim, uint32_t in_dim, uint32_t group_size
) {
    NSUInteger w_off = (NSUInteger)((const char *)W - (const char *)[ctx->wf_buf contents]);
    NSUInteger s_off = (NSUInteger)((const char *)S - (const char *)[ctx->wf_buf contents]);
    NSUInteger b_off = (NSUInteger)((const char *)B - (const char *)[ctx->wf_buf contents]);
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    int use_v3 = (in_dim <= 4096);
    [enc setComputePipelineState: use_v3 ? ctx->matvec_v3 : ctx->matvec_fast];
    [enc setBuffer:ctx->wf_buf offset:w_off atIndex:0];
    [enc setBuffer:ctx->wf_buf offset:s_off atIndex:1];
    [enc setBuffer:ctx->wf_buf offset:b_off atIndex:2];
    [enc setBuffer:in_buf      offset:0     atIndex:3];
    [enc setBuffer:out_buf     offset:0     atIndex:4];
    [enc setBytes:&out_dim     length:4     atIndex:5];
    [enc setBytes:&in_dim      length:4     atIndex:6];
    [enc setBytes:&group_size  length:4     atIndex:7];
    if (use_v3) {
        uint32_t ntg = (out_dim + 7) / 8;
        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake(out_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    [enc endEncoding];
}

// Dispatch a matvec from weights in an expert data buffer (not wf_buf).
// Selects 4-bit (matvec_v3) or 2-bit (matvec_2bit) kernel based on g_use_2bit.
// Both kernels share the same launch geometry: ROWS_PER_TG=8, 256 threads/tg.
// For 30B: out_dim is always 768 (gate/up) or 2048 (down), in_dim is 2048 or 768,
// so we always take the v3-style path (in_dim <= 4096).
static void enc_matvec_expert(
    MetalCtx *ctx, id<MTLCommandBuffer> cmd,
    id<MTLBuffer> data, uint32_t w_off, uint32_t s_off, uint32_t b_off,
    id<MTLBuffer> in_buf, id<MTLBuffer> out_buf,
    uint32_t out_dim, uint32_t in_dim, uint32_t group_size
) {
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    int use_v3 = (in_dim <= 4096);
    id<MTLComputePipelineState> pipe;
    if (g_use_8bit) {
        // 8-bit kernel uses ROWS_PER_TG=8, 256 threads/tg, requires in_dim <= 4096.
        pipe = ctx->matvec_8bit;
    } else if (g_use_2bit) {
        // 2-bit kernel uses ROWS_PER_TG=8, 256 threads/tg, requires in_dim <= 4096.
        pipe = ctx->matvec_2bit;
    } else {
        pipe = use_v3 ? ctx->matvec_v3 : ctx->matvec_fast;
    }
    [enc setComputePipelineState: pipe];
    [enc setBuffer:data    offset:w_off atIndex:0];
    [enc setBuffer:data    offset:s_off atIndex:1];
    [enc setBuffer:data    offset:b_off atIndex:2];
    [enc setBuffer:in_buf  offset:0     atIndex:3];
    [enc setBuffer:out_buf offset:0     atIndex:4];
    [enc setBytes:&out_dim length:4 atIndex:5];
    [enc setBytes:&in_dim  length:4 atIndex:6];
    [enc setBytes:&group_size length:4 atIndex:7];
    if (g_use_2bit || g_use_8bit || use_v3) {
        uint32_t ntg = (out_dim + 7) / 8;
        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake(out_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    [enc endEncoding];
}

static void run_matvec(
    const void *W, const void *S, const void *B,
    const float *x, float *out,
    int out_dim, int in_dim, int group_size
) {
    if (g_m && g_m->wf_buf) {
        memcpy([g_m->buf_input contents], x, in_dim * sizeof(float));
        id<MTLCommandBuffer> cmd = [g_m->queue commandBuffer];
        enc_matvec_gpu(g_m, cmd, W, S, B, g_m->buf_input, g_m->buf_output,
                       out_dim, in_dim, group_size);
        [cmd commit];
        [cmd waitUntilCompleted];
        memcpy(out, [g_m->buf_output contents], out_dim * sizeof(float));
    } else {
        cpu_matvec_4bit(W, S, B, x, out, out_dim, in_dim, group_size);
    }
}

// ----- Command-buffer-level GPU helpers (encode into existing cmdbuf) -----

// Encode GPU RMSNorm: normed = x / sqrt(mean(x^2) + eps) * w_f16.
// Two-pass: sum_sq reduction (1 threadgroup), then apply (N threads).
static void enc_rms_norm(MetalCtx *ctx, id<MTLCommandBuffer> cmd,
                         id<MTLBuffer> in_buf, id<MTLBuffer> out_buf,
                         const void *w_f16_ptr, uint32_t dim, float eps) {
    NSUInteger w_off = (NSUInteger)((const char *)w_f16_ptr - (const char *)[ctx->wf_buf contents]);
    // Pass 1: sum_sq
    {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx->rms_sum_sq];
        [enc setBuffer:in_buf       offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_sumsq offset:0 atIndex:1];
        [enc setBytes:&dim length:4 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
    }
    // Pass 2: apply
    {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx->rms_apply_f16];
        [enc setBuffer:in_buf        offset:0     atIndex:0];
        [enc setBuffer:ctx->wf_buf   offset:w_off atIndex:1];
        [enc setBuffer:ctx->buf_sumsq offset:0    atIndex:2];
        [enc setBuffer:out_buf       offset:0     atIndex:3];
        [enc setBytes:&dim  length:4 atIndex:4];
        [enc setBytes:&eps  length:4 atIndex:5];
        uint32_t nt = (dim + 255) / 256;
        [enc dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
    }
}

// Encode per-head Q/K RMSNorm (in-place on buffer). num_heads x head_dim total.
static void enc_rms_norm_qk_head(MetalCtx *ctx, id<MTLCommandBuffer> cmd,
                                 id<MTLBuffer> x_buf, const void *w_f16_ptr,
                                 uint32_t num_heads, uint32_t head_dim, float eps) {
    NSUInteger w_off = (NSUInteger)((const char *)w_f16_ptr - (const char *)[ctx->wf_buf contents]);
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:ctx->rms_qk_head];
    [enc setBuffer:x_buf       offset:0     atIndex:0];
    [enc setBuffer:ctx->wf_buf offset:w_off atIndex:1];
    [enc setBytes:&head_dim length:4 atIndex:2];
    [enc setBytes:&eps      length:4 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(num_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];
    [enc endEncoding];
}

// Encode RoPE (full rotary) on Q and K in place.
static void enc_rope(MetalCtx *ctx, id<MTLCommandBuffer> cmd, uint32_t pos) {
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:ctx->rope_apply];
    [enc setBuffer:ctx->buf_q_proj  offset:0 atIndex:0];
    [enc setBuffer:ctx->buf_k_proj  offset:0 atIndex:1];
    [enc setBuffer:ctx->buf_cos_tab offset:0 atIndex:2];
    [enc setBuffer:ctx->buf_sin_tab offset:0 atIndex:3];
    [enc setBytes:&pos length:4 atIndex:4];
    uint32_t hd = HEAD_DIM;
    uint32_t nq = NUM_ATTN_HEADS;
    uint32_t nk = NUM_KV_HEADS;
    [enc setBytes:&hd length:4 atIndex:5];
    [enc setBytes:&nq length:4 atIndex:6];
    [enc setBytes:&nk length:4 atIndex:7];
    uint32_t total = (nq + nk) * (HEAD_DIM / 2);
    uint32_t tg_size = 64;
    uint32_t ntg = (total + tg_size - 1) / tg_size;
    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
    [enc endEncoding];
}

// Encode full GPU attention: Q@K^T -> softmax -> scores@V
// Assumes Q is in buf_q_proj, K/V appended at kv_len-1 in kcache/vcache layer `L`.
static void enc_attention(MetalCtx *ctx, id<MTLCommandBuffer> cmd, int layer_idx, int kv_len) {
    uint32_t head_dim = HEAD_DIM;
    uint32_t kv_dim   = NUM_KV_HEADS * HEAD_DIM;
    uint32_t seq_len  = (uint32_t)kv_len;
    uint32_t seq_stride = MAX_SEQ_LEN;
    float    scale    = 1.0f / sqrtf((float)HEAD_DIM);
    uint32_t heads_per_kv = NUM_ATTN_HEADS / NUM_KV_HEADS;
    uint32_t num_seq_tgs = seq_len;

    // Q@K^T
    {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx->attn_scores];
        [enc setBuffer:ctx->buf_q_proj  offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_kcache[layer_idx] offset:0 atIndex:1];
        [enc setBuffer:ctx->buf_scores  offset:0 atIndex:2];
        [enc setBytes:&head_dim     length:4 atIndex:3];
        [enc setBytes:&kv_dim       length:4 atIndex:4];
        [enc setBytes:&seq_len      length:4 atIndex:5];
        [enc setBytes:&seq_stride   length:4 atIndex:6];
        [enc setBytes:&scale        length:4 atIndex:7];
        [enc setBytes:&heads_per_kv length:4 atIndex:8];
        [enc setBytes:&num_seq_tgs  length:4 atIndex:9];
        uint32_t total_tgs = NUM_ATTN_HEADS * num_seq_tgs;
        [enc dispatchThreadgroups:MTLSizeMake(total_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
    }
    // softmax
    {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx->attn_softmax];
        [enc setBuffer:ctx->buf_scores offset:0 atIndex:0];
        [enc setBytes:&seq_len    length:4 atIndex:1];
        [enc setBytes:&seq_stride length:4 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(NUM_ATTN_HEADS, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
    }
    // scores @ V
    {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx->attn_values];
        [enc setBuffer:ctx->buf_scores  offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_vcache[layer_idx] offset:0 atIndex:1];
        [enc setBuffer:ctx->buf_attn_out offset:0 atIndex:2];
        [enc setBytes:&head_dim     length:4 atIndex:3];
        [enc setBytes:&kv_dim       length:4 atIndex:4];
        [enc setBytes:&seq_len      length:4 atIndex:5];
        [enc setBytes:&seq_stride   length:4 atIndex:6];
        [enc setBytes:&heads_per_kv length:4 atIndex:7];
        uint32_t total = NUM_ATTN_HEADS * HEAD_DIM;
        uint32_t tg_size = 64;
        uint32_t ntg = (total + tg_size - 1) / tg_size;
        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
        [enc endEncoding];
    }
}

// Encode MoE combine + residual: hidden_out = h_mid + sum_k weights[k] * expert_out[k]
static void enc_moe_combine(MetalCtx *ctx, id<MTLCommandBuffer> cmd) {
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:ctx->moe_combine];
    [enc setBuffer:ctx->buf_h_mid   offset:0 atIndex:0];
    [enc setBuffer:ctx->buf_hidden  offset:0 atIndex:1];
    [enc setBuffer:ctx->exp_out[0]  offset:0 atIndex:2];
    [enc setBuffer:ctx->exp_out[1]  offset:0 atIndex:3];
    [enc setBuffer:ctx->exp_out[2]  offset:0 atIndex:4];
    [enc setBuffer:ctx->exp_out[3]  offset:0 atIndex:5];
    [enc setBuffer:ctx->exp_out[4]  offset:0 atIndex:6];
    [enc setBuffer:ctx->exp_out[5]  offset:0 atIndex:7];
    [enc setBuffer:ctx->exp_out[6]  offset:0 atIndex:8];
    [enc setBuffer:ctx->exp_out[7]  offset:0 atIndex:9];
    [enc setBuffer:ctx->buf_weights offset:0 atIndex:10];
    uint32_t dim = HIDDEN_DIM;
    [enc setBytes:&dim length:4 atIndex:11];
    uint32_t nt = (dim + 255) / 256;
    [enc dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
}

// Residual add: buf_h_mid = buf_hidden + buf_attn_proj (both HIDDEN_DIM floats)
static void enc_residual_add(MetalCtx *ctx, id<MTLCommandBuffer> cmd,
                             id<MTLBuffer> a, id<MTLBuffer> b, id<MTLBuffer> out, uint32_t dim) {
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    // Use residual_add kernel (named in shaders)
    id<MTLFunction> fn = [ctx->library newFunctionWithName:@"residual_add"];
    NSError *err = nil;
    static id<MTLComputePipelineState> ps = nil;
    if (!ps) ps = [ctx->device newComputePipelineStateWithFunction:fn error:&err];
    [enc setComputePipelineState:ps];
    [enc setBuffer:a   offset:0 atIndex:0];
    [enc setBuffer:b   offset:0 atIndex:1];
    [enc setBuffer:out offset:0 atIndex:2];
    [enc setBytes:&dim length:4 atIndex:3];
    uint32_t nt = (dim + 255) / 256;
    [enc dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
}

// ============================================================================
// Layer weight pointer cache
// ============================================================================

typedef struct {
    // LayerNorm weights (bf16 — stored as F16 per extract script, but original is bf16-semantic)
    uint16_t *input_norm_w;
    uint16_t *post_attn_norm_w;
    // Self-attention projections (4-bit)
    uint32_t *q_w, *k_w, *v_w, *o_w;
    uint16_t *q_s, *k_s, *v_s, *o_s;
    uint16_t *q_b, *k_b, *v_b, *o_b;
    // Q/K per-head RMS norm
    uint16_t *q_norm_w, *k_norm_w;
    // Router gate (8-bit!)
    uint32_t *gate_w;
    uint16_t *gate_s, *gate_b;
} LayerCache;

static LayerCache g_lc[NUM_LAYERS];
static int g_lc_built = 0;

static void build_layer_cache(WeightFile *wf) {
    if (g_lc_built) return;
    char n[256];
    for (int i = 0; i < NUM_LAYERS; i++) {
        LayerCache *lc = &g_lc[i];
        snprintf(n, sizeof(n), "model.layers.%d.input_layernorm.weight", i);      lc->input_norm_w = wf_ptr(wf, n);
        snprintf(n, sizeof(n), "model.layers.%d.post_attention_layernorm.weight", i); lc->post_attn_norm_w = wf_ptr(wf, n);

        snprintf(n, sizeof(n), "model.layers.%d.self_attn.q_proj.weight", i); lc->q_w = wf_ptr(wf, n);
        snprintf(n, sizeof(n), "model.layers.%d.self_attn.q_proj.scales", i); lc->q_s = wf_ptr(wf, n);
        snprintf(n, sizeof(n), "model.layers.%d.self_attn.q_proj.biases", i); lc->q_b = wf_ptr(wf, n);
        snprintf(n, sizeof(n), "model.layers.%d.self_attn.k_proj.weight", i); lc->k_w = wf_ptr(wf, n);
        snprintf(n, sizeof(n), "model.layers.%d.self_attn.k_proj.scales", i); lc->k_s = wf_ptr(wf, n);
        snprintf(n, sizeof(n), "model.layers.%d.self_attn.k_proj.biases", i); lc->k_b = wf_ptr(wf, n);
        snprintf(n, sizeof(n), "model.layers.%d.self_attn.v_proj.weight", i); lc->v_w = wf_ptr(wf, n);
        snprintf(n, sizeof(n), "model.layers.%d.self_attn.v_proj.scales", i); lc->v_s = wf_ptr(wf, n);
        snprintf(n, sizeof(n), "model.layers.%d.self_attn.v_proj.biases", i); lc->v_b = wf_ptr(wf, n);
        snprintf(n, sizeof(n), "model.layers.%d.self_attn.o_proj.weight", i); lc->o_w = wf_ptr(wf, n);
        snprintf(n, sizeof(n), "model.layers.%d.self_attn.o_proj.scales", i); lc->o_s = wf_ptr(wf, n);
        snprintf(n, sizeof(n), "model.layers.%d.self_attn.o_proj.biases", i); lc->o_b = wf_ptr(wf, n);

        snprintf(n, sizeof(n), "model.layers.%d.self_attn.q_norm.weight", i); lc->q_norm_w = wf_ptr(wf, n);
        snprintf(n, sizeof(n), "model.layers.%d.self_attn.k_norm.weight", i); lc->k_norm_w = wf_ptr(wf, n);

        snprintf(n, sizeof(n), "model.layers.%d.mlp.gate.weight", i); lc->gate_w = wf_ptr(wf, n);
        snprintf(n, sizeof(n), "model.layers.%d.mlp.gate.scales", i); lc->gate_s = wf_ptr(wf, n);
        snprintf(n, sizeof(n), "model.layers.%d.mlp.gate.biases", i); lc->gate_b = wf_ptr(wf, n);
    }
    g_lc_built = 1;
    printf("[cache] layer pointers ready\n");
}

// ============================================================================
// Embedding + LM head
// ============================================================================

static void embed_lookup(WeightFile *wf, int token_id, float *out) {
    // MLX embed tokens are 4-bit quantized (we extract them as-is).
    // Row layout: weight [vocab, hidden/8] uint32, scales/biases [vocab, hidden/64].
    TensorInfo *wt = wf_info(wf, "model.embed_tokens.weight");
    TensorInfo *st = wf_info(wf, "model.embed_tokens.scales");
    TensorInfo *bt = wf_info(wf, "model.embed_tokens.biases");
    if (!wt || !st || !bt) {
        fprintf(stderr, "ERROR: embed_tokens missing\n");
        memset(out, 0, HIDDEN_DIM * sizeof(float));
        return;
    }
    const uint32_t *W = (const uint32_t *)wf_ptr(wf, "model.embed_tokens.weight");
    const uint16_t *S = (const uint16_t *)wf_ptr(wf, "model.embed_tokens.scales");
    const uint16_t *B = (const uint16_t *)wf_ptr(wf, "model.embed_tokens.biases");
    // Row `token_id` of a [vocab_size, hidden_dim] 4-bit matrix.
    int packed_cols = HIDDEN_DIM / 8;
    int num_groups  = HIDDEN_DIM / GROUP_SIZE;
    const uint32_t *wr = W + (size_t)token_id * packed_cols;
    const uint16_t *sr = S + (size_t)token_id * num_groups;
    const uint16_t *br = B + (size_t)token_id * num_groups;
    int packed_per_group = GROUP_SIZE / 8;
    for (int g = 0; g < num_groups; g++) {
        float s = f16_to_f32(sr[g]);
        float b = f16_to_f32(br[g]);
        int pb = g * packed_per_group;
        int xb = g * GROUP_SIZE;
        for (int p = 0; p < packed_per_group; p++) {
            uint32_t pk = wr[pb + p];
            int xx = xb + p * 8;
            for (int n = 0; n < 8; n++) {
                uint32_t nib = (pk >> (n * 4)) & 0xF;
                out[xx + n] = (float)nib * s + b;
            }
        }
    }
}

static void lm_head_forward(WeightFile *wf, const float *hidden, float *logits) {
    const uint32_t *W = (const uint32_t *)wf_ptr(wf, "lm_head.weight");
    const uint16_t *S = (const uint16_t *)wf_ptr(wf, "lm_head.scales");
    const uint16_t *B = (const uint16_t *)wf_ptr(wf, "lm_head.biases");
    if (!W || !S || !B) {
        fprintf(stderr, "ERROR: lm_head missing\n");
        memset(logits, 0, VOCAB_SIZE * sizeof(float));
        return;
    }
    run_matvec(W, S, B, hidden, logits, VOCAB_SIZE, HIDDEN_DIM, GROUP_SIZE);
}

// ============================================================================
// KV cache (per full-attention layer — all 48 layers in 30B)
// ============================================================================

typedef struct {
    float *k;  // [MAX_SEQ_LEN * NUM_KV_HEADS * HEAD_DIM]
    float *v;
    int len;
} KVCache;

static KVCache *kv_new(void) {
    KVCache *c = calloc(1, sizeof(KVCache));
    size_t n = (size_t)MAX_SEQ_LEN * NUM_KV_HEADS * HEAD_DIM;
    c->k = calloc(n, sizeof(float));
    c->v = calloc(n, sizeof(float));
    c->len = 0;
    return c;
}

static void kv_free(KVCache *c) { if (c) { free(c->k); free(c->v); free(c); } }

// ============================================================================
// Per-layer forward (simple, correct, not optimized)
// ============================================================================

// Scratch buffers (shared across layers, one token at a time).
static float *s_normed, *s_residual, *s_h_mid;
static float *s_q_proj, *s_k_proj, *s_v_proj;   // projection outputs
static float *s_q, *s_k;                         // head-reshaped
static float *s_attn_out;                        // [NUM_ATTN_HEADS * HEAD_DIM]
static float *s_gate_scores;                     // [NUM_EXPERTS]
static float *s_h_post;                          // [HIDDEN_DIM] post-norm input to MoE
static float *s_moe_out;                         // [HIDDEN_DIM] accumulator

static void scratch_init(void) {
    if (s_normed) return;
    s_normed   = calloc(HIDDEN_DIM, sizeof(float));
    s_residual = calloc(HIDDEN_DIM, sizeof(float));
    s_h_mid    = calloc(HIDDEN_DIM, sizeof(float));
    s_q_proj   = calloc((size_t)NUM_ATTN_HEADS * HEAD_DIM, sizeof(float));
    s_k_proj   = calloc((size_t)NUM_KV_HEADS   * HEAD_DIM, sizeof(float));
    s_v_proj   = calloc((size_t)NUM_KV_HEADS   * HEAD_DIM, sizeof(float));
    s_q        = calloc((size_t)NUM_ATTN_HEADS * HEAD_DIM, sizeof(float));
    s_k        = calloc((size_t)NUM_KV_HEADS   * HEAD_DIM, sizeof(float));
    s_attn_out = calloc((size_t)NUM_ATTN_HEADS * HEAD_DIM, sizeof(float));
    s_gate_scores = calloc(NUM_EXPERTS, sizeof(float));
    s_h_post   = calloc(HIDDEN_DIM, sizeof(float));
    s_moe_out  = calloc(HIDDEN_DIM, sizeof(float));
}

// Run one expert through GPU (data is in g_m->exp_data[slot]). Output -> g_m->exp_out[slot].
// Picks 4-bit / 2-bit / 8-bit offsets+kernel based on g_use_2bit / g_use_8bit.
static void encode_expert_slot(id<MTLCommandBuffer> cmd, int slot) {
    uint32_t gs = GROUP_SIZE;
    uint32_t gw, gs_off, gb_off, uw, us, ub, dw, ds, db;
    if (g_use_8bit) {
        gw = GATE_W_OFF_8; gs_off = GATE_S_OFF_8; gb_off = GATE_B_OFF_8;
        uw = UP_W_OFF_8;   us = UP_S_OFF_8;       ub = UP_B_OFF_8;
        dw = DOWN_W_OFF_8; ds = DOWN_S_OFF_8;     db = DOWN_B_OFF_8;
    } else if (g_use_2bit) {
        gw = GATE_W_OFF_2; gs_off = GATE_S_OFF_2; gb_off = GATE_B_OFF_2;
        uw = UP_W_OFF_2;   us = UP_S_OFF_2;       ub = UP_B_OFF_2;
        dw = DOWN_W_OFF_2; ds = DOWN_S_OFF_2;     db = DOWN_B_OFF_2;
    } else {
        gw = GATE_W_OFF;   gs_off = GATE_S_OFF;   gb_off = GATE_B_OFF;
        uw = UP_W_OFF;     us = UP_S_OFF;         ub = UP_B_OFF;
        dw = DOWN_W_OFF;   ds = DOWN_S_OFF;       db = DOWN_B_OFF;
    }

    // gate_proj: [MOE_INTERMEDIATE × HIDDEN_DIM] — data offsets relative to expert start
    enc_matvec_expert(g_m, cmd, g_m->exp_data[slot],
                      gw, gs_off, gb_off,
                      g_m->exp_input, g_m->exp_gate[slot],
                      MOE_INTERMEDIATE, HIDDEN_DIM, gs);
    // up_proj
    enc_matvec_expert(g_m, cmd, g_m->exp_data[slot],
                      uw, us, ub,
                      g_m->exp_input, g_m->exp_up[slot],
                      MOE_INTERMEDIATE, HIDDEN_DIM, gs);
    // SwiGLU
    {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:g_m->swiglu];
        [enc setBuffer:g_m->exp_gate[slot] offset:0 atIndex:0];
        [enc setBuffer:g_m->exp_up[slot]   offset:0 atIndex:1];
        [enc setBuffer:g_m->exp_act[slot]  offset:0 atIndex:2];
        uint32_t dim = MOE_INTERMEDIATE;
        [enc setBytes:&dim length:4 atIndex:3];
        uint32_t ntg = (dim + 255) / 256;
        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
    }
    // down_proj: [HIDDEN_DIM × MOE_INTERMEDIATE] (in_dim=768 ≤ 4096 so v3 path)
    enc_matvec_expert(g_m, cmd, g_m->exp_data[slot],
                      dw, ds, db,
                      g_m->exp_act[slot], g_m->exp_out[slot],
                      HIDDEN_DIM, MOE_INTERMEDIATE, gs);
}

// Shared dispatch queue for parallel expert pread (high priority).
static dispatch_queue_t g_pread_queue;

static void layer_forward(
    int layer_idx,
    float *hidden,        // [HIDDEN_DIM] in/out
    KVCache *kv,
    int pos,
    int K,
    int expert_fd         // fd for packed_experts/layer_XX.bin
) {
    LayerCache *lc = &g_lc[layer_idx];
    scratch_init();

    // ============ Stage 1: hidden -> GPU; input_norm + QKV projections + qk_norm + rope ============
    // Upload hidden into GPU residual buffer; also drives Q/K/V projections.
    memcpy([g_m->buf_hidden contents], hidden, HIDDEN_DIM * sizeof(float));

    int q_dim  = NUM_ATTN_HEADS * HEAD_DIM;
    int kv_dim = NUM_KV_HEADS   * HEAD_DIM;

    id<MTLCommandBuffer> cmd1 = [g_m->queue commandBuffer];
    // input RMSNorm: hidden -> normed
    enc_rms_norm(g_m, cmd1, g_m->buf_hidden, g_m->buf_normed, lc->input_norm_w, HIDDEN_DIM, RMS_NORM_EPS);
    // Q/K/V projections (all read from normed)
    enc_matvec_gpu(g_m, cmd1, lc->q_w, lc->q_s, lc->q_b,
                   g_m->buf_normed, g_m->buf_q_proj, q_dim, HIDDEN_DIM, GROUP_SIZE);
    enc_matvec_gpu(g_m, cmd1, lc->k_w, lc->k_s, lc->k_b,
                   g_m->buf_normed, g_m->buf_k_proj, kv_dim, HIDDEN_DIM, GROUP_SIZE);
    enc_matvec_gpu(g_m, cmd1, lc->v_w, lc->v_s, lc->v_b,
                   g_m->buf_normed, g_m->buf_v_proj, kv_dim, HIDDEN_DIM, GROUP_SIZE);
    // Q/K per-head RMSNorm
    if (lc->q_norm_w) enc_rms_norm_qk_head(g_m, cmd1, g_m->buf_q_proj, lc->q_norm_w, NUM_ATTN_HEADS, HEAD_DIM, RMS_NORM_EPS);
    if (lc->k_norm_w) enc_rms_norm_qk_head(g_m, cmd1, g_m->buf_k_proj, lc->k_norm_w, NUM_KV_HEADS,   HEAD_DIM, RMS_NORM_EPS);
    // RoPE on Q and K (full rotary)
    enc_rope(g_m, cmd1, (uint32_t)pos);

    // ---- Append K/V to GPU cache (post-RoPE, post-qk_norm) via GPU blit ----
    if (kv->len >= MAX_SEQ_LEN) { fprintf(stderr, "ERROR: KV cache full\n"); return; }
    {
        size_t kv_bytes = (size_t)kv_dim * sizeof(float);
        size_t k_off    = (size_t)kv->len * kv_bytes;
        id<MTLBlitCommandEncoder> blit = [cmd1 blitCommandEncoder];
        [blit copyFromBuffer:g_m->buf_k_proj sourceOffset:0
                    toBuffer:g_m->buf_kcache[layer_idx] destinationOffset:k_off size:kv_bytes];
        [blit copyFromBuffer:g_m->buf_v_proj sourceOffset:0
                    toBuffer:g_m->buf_vcache[layer_idx] destinationOffset:k_off size:kv_bytes];
        [blit endEncoding];
        kv->len++;
    }
    int kv_len = kv->len;
    [cmd1 commit];
    // No wait — cmd2 (which uses kcache/vcache) is in-order on the same queue.

    // ============ Stage 2: GPU attention + o_proj + residual + post_attn_norm ============
    id<MTLCommandBuffer> cmd2 = [g_m->queue commandBuffer];
    enc_attention(g_m, cmd2, layer_idx, kv_len);
    enc_matvec_gpu(g_m, cmd2, lc->o_w, lc->o_s, lc->o_b,
                   g_m->buf_attn_out, g_m->buf_attn_proj, HIDDEN_DIM, q_dim, GROUP_SIZE);
    // h_mid = hidden + attn_proj
    enc_residual_add(g_m, cmd2, g_m->buf_hidden, g_m->buf_attn_proj, g_m->buf_h_mid, HIDDEN_DIM);
    // h_post = rmsnorm(h_mid, post_attn_norm_w)
    enc_rms_norm(g_m, cmd2, g_m->buf_h_mid, g_m->buf_h_post, lc->post_attn_norm_w, HIDDEN_DIM, RMS_NORM_EPS);
    [cmd2 commit];
    [cmd2 waitUntilCompleted];

    // ============ Stage 3: CPU router + parallel pread (overlapped) ============
    // Router: 8-bit gate matvec [NUM_EXPERTS, HIDDEN_DIM] on CPU (small — 128 × 2048).
    const float *h_post = (const float *)[g_m->buf_h_post contents];
    cpu_matvec_8bit(lc->gate_w, lc->gate_s, lc->gate_b,
                    h_post, s_gate_scores,
                    NUM_EXPERTS, HIDDEN_DIM, GROUP_SIZE);

    int expert_indices[MAX_K];
    float expert_weights[MAX_K];
    cpu_topk(s_gate_scores, NUM_EXPERTS, K, expert_indices, expert_weights);
    float mx = expert_weights[0];
    for (int k = 1; k < K; k++) if (expert_weights[k] > mx) mx = expert_weights[k];
    float sum = 0.0f;
    for (int k = 0; k < K; k++) { expert_weights[k] = expf(expert_weights[k] - mx); sum += expert_weights[k]; }
    float inv = 1.0f / sum;
    for (int k = 0; k < K; k++) expert_weights[k] *= inv;

    if (g_route_log) {
        for (int k = 0; k < K; k++)
            fprintf(g_route_log, "%s,%d,%d,%d,%.4f\n",
                    g_route_phase, layer_idx, pos, expert_indices[k], expert_weights[k]);
    }

    // Copy h_post into shared exp_input for GPU experts
    memcpy([g_m->exp_input contents], h_post, HIDDEN_DIM * sizeof(float));

    // ---- Parallel pread experts via dispatch_group ----
    int valid_arr[MAX_K] = {0};
    int *valid = valid_arr;  // pointer-capture-friendly
    int actual_K = K;
    if (expert_fd >= 0) {
        size_t exp_sz = active_expert_size();
        dispatch_group_t grp = dispatch_group_create();
        for (int k = 0; k < actual_K; k++) {
            off_t off = (off_t)expert_indices[k] * (off_t)exp_sz;
            void *dst = [g_m->exp_data[k] contents];
            int slot = k;
            int exp_idx = expert_indices[k];
            int lyr = layer_idx;
            int *valid_p = valid;
            dispatch_group_async(grp, g_pread_queue, ^{
                ssize_t got = pread(expert_fd, dst, exp_sz, off);
                valid_p[slot] = (got == (ssize_t)exp_sz);
                if (!valid_p[slot]) {
                    fprintf(stderr, "WARN: layer %d expert %d pread %zd/%zu\n",
                            lyr, exp_idx, got, exp_sz);
                }
            });
        }
        dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
    }

    // ---- Write routing weights buffer (zero for invalid slots) ----
    float *wb = (float *)[g_m->buf_weights contents];
    for (int k = 0; k < MAX_K; k++) {
        wb[k] = (k < actual_K && valid[k]) ? expert_weights[k] : 0.0f;
    }

    // ============ Stage 4: GPU experts + MoE combine + residual (deferred) ============
    id<MTLCommandBuffer> cmd3 = [g_m->queue commandBuffer];
    for (int k = 0; k < actual_K; k++) {
        if (valid[k]) encode_expert_slot(cmd3, k);
    }
    // For invalid slots, zero out the expert_out so the combine produces 0 contribution.
    // We do this by setting their weight=0 above, so skip clearing exp_out.
    // MoE combine: hidden = h_mid + sum_k w[k] * exp_out[k]
    enc_moe_combine(g_m, cmd3);
    [cmd3 commit];
    [cmd3 waitUntilCompleted];

    // Read final hidden back (consumed by embed + layer_forward next iter or final norm)
    memcpy(hidden, [g_m->buf_hidden contents], HIDDEN_DIM * sizeof(float));

    (void)s_normed; (void)s_residual; (void)s_h_mid;
    (void)s_q_proj; (void)s_k_proj;   (void)s_v_proj;
    (void)s_q;      (void)s_k;        (void)s_attn_out;
    (void)s_h_post; (void)s_moe_out;
    (void)kv_dim;
}

// ============================================================================
// Main driver
// ============================================================================

static void usage(const char *p) {
    fprintf(stderr,
        "Usage: %s [options]\n"
        "  --prompt TEXT       prompt text (default: \"Hello\")\n"
        "  --tokens N          tokens to generate (default: 5)\n"
        "  --k N               experts per token (default: 8, max: 8)\n"
        "  --weights PATH      model_weights.bin path\n"
        "  --manifest PATH     model_weights.json path\n"
        "  --experts PATH      packed_experts/ directory path\n"
        "  --2bit              use 2-bit quantized experts (packed_experts_30b_2bit/)\n"
        "  --8bit              use 8-bit quantized experts (packed_experts_30b_8bit/)\n"
        "  --help\n", p);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const char *weights_path = NULL;
        const char *manifest_path = NULL;
        const char *experts_path = NULL;   // resolved below based on g_use_2bit
        const char *prompt = "Hello";
        int max_tokens = 5;
        int K = 8;

        static struct option long_options[] = {
            {"prompt",   required_argument, 0, 'P'},
            {"tokens",   required_argument, 0, 't'},
            {"k",        required_argument, 0, 'k'},
            {"weights",  required_argument, 0, 'w'},
            {"manifest", required_argument, 0, 'j'},
            {"experts",  required_argument, 0, 'e'},
            {"2bit",     no_argument,       0, '2'},
            {"8bit",     no_argument,       0, '8'},
            {"help",     no_argument,       0, 'h'},
            {0, 0, 0, 0}
        };
        int c;
        while ((c = getopt_long(argc, argv, "P:t:k:w:j:e:h28", long_options, NULL)) != -1) {
            switch (c) {
                case 'P': prompt = optarg; break;
                case 't': max_tokens = atoi(optarg); break;
                case 'k': K = atoi(optarg); if (K > MAX_K) K = MAX_K; if (K < 1) K = 1; break;
                case 'w': weights_path = optarg; break;
                case 'j': manifest_path = optarg; break;
                case 'e': experts_path = optarg; break;
                case '2': g_use_2bit = 1; break;
                case '8': g_use_8bit = 1; break;
                case 'h': usage(argv[0]); return 0;
                default:  usage(argv[0]); return 1;
            }
        }
        if (g_use_2bit && g_use_8bit) {
            fprintf(stderr, "ERROR: --2bit and --8bit are mutually exclusive\n");
            return 1;
        }

        char default_w[1024], default_m[1024];
        if (!weights_path) {
            if (access("metal_infer/model_weights.bin", R_OK) == 0)
                snprintf(default_w, sizeof(default_w), "metal_infer/model_weights.bin");
            else
                snprintf(default_w, sizeof(default_w), "model_weights.bin");
            weights_path = default_w;
        }
        if (!manifest_path) {
            if (access("metal_infer/model_weights.json", R_OK) == 0)
                snprintf(default_m, sizeof(default_m), "metal_infer/model_weights.json");
            else
                snprintf(default_m, sizeof(default_m), "model_weights.json");
            manifest_path = default_m;
        }
        // Default experts_path depends on --2bit / --8bit flag; user --experts overrides.
        if (!experts_path) {
            if (g_use_8bit) {
                if (access("packed_experts_30b_8bit", R_OK) == 0)
                    experts_path = "packed_experts_30b_8bit";
                else if (access("metal_infer/packed_experts_30b_8bit", R_OK) == 0)
                    experts_path = "metal_infer/packed_experts_30b_8bit";
                else
                    experts_path = "packed_experts_30b_8bit";  // will fail with clear error
            } else if (g_use_2bit) {
                if (access("packed_experts_30b_2bit", R_OK) == 0)
                    experts_path = "packed_experts_30b_2bit";
                else if (access("metal_infer/packed_experts_30b_2bit", R_OK) == 0)
                    experts_path = "metal_infer/packed_experts_30b_2bit";
                else if (access("/Users/open/workspace/flash-moe/metal_infer/packed_experts_30b_2bit", R_OK) == 0)
                    experts_path = "/Users/open/workspace/flash-moe/metal_infer/packed_experts_30b_2bit";
                else
                    experts_path = "packed_experts_30b_2bit";  // will fail with clear error
            } else {
                experts_path = "packed_experts";
                if (access(experts_path, R_OK) != 0 &&
                    access("metal_infer/packed_experts", R_OK) == 0)
                    experts_path = "metal_infer/packed_experts";
            }
        }

        printf("=== Qwen3-30B-A3B-Thinking Metal Inference ===\n");
        printf("Mode:     %s experts (%zu B/expert)\n",
               g_use_8bit ? "8-bit" : (g_use_2bit ? "2-bit" : "4-bit"), active_expert_size());
        printf("Weights:  %s\n", weights_path);
        printf("Manifest: %s\n", manifest_path);
        printf("Experts:  %s\n", experts_path);
        printf("K:        %d\n", K);
        printf("Tokens:   %d\n", max_tokens);

        // Metal setup
        g_m = metal_setup();
        if (!g_m) { fprintf(stderr, "ERROR: Metal setup failed\n"); return 1; }
        precompute_rope_tables(g_m);

        // Parallel I/O queue for expert preads
        g_pread_queue = dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_HIGH, 0);

        // Routing instrumentation (optional)
        {
            const char *rl = getenv("ROUTING_LOG");
            if (rl && rl[0]) {
                g_route_log = fopen(rl, "w");
                if (g_route_log) fprintf(g_route_log, "phase,layer,pos,expert,weight\n");
                else fprintf(stderr, "WARN: cannot open ROUTING_LOG=%s\n", rl);
            }
        }

        // Load tokenizer
        if (load_tokenizer() != 0) return 1;

        // Load weights
        WeightFile *wf = open_weights(weights_path, manifest_path);
        if (!wf) return 1;
        metal_wrap_weights(g_m, wf->data, wf->size);
        build_layer_cache(wf);

        // Open all 48 packed expert layer files
        int layer_fds[NUM_LAYERS];
        for (int i = 0; i < NUM_LAYERS; i++) {
            char p[1024];
            snprintf(p, sizeof(p), "%s/layer_%02d.bin", experts_path, i);
            layer_fds[i] = open(p, O_RDONLY);
            if (layer_fds[i] < 0) {
                fprintf(stderr, "ERROR: cannot open %s: %s\n", p, strerror(errno));
                return 1;
            }
            fcntl(layer_fds[i], F_RDAHEAD, 0);
        }
        printf("[experts] %d layer files opened\n", NUM_LAYERS);

        // Final norm weight pointer
        uint16_t *final_norm_w = (uint16_t *)wf_ptr(wf, "model.norm.weight");
        if (!final_norm_w) { fprintf(stderr, "ERROR: model.norm.weight not found\n"); return 1; }

        // Per-layer KV caches
        KVCache *kv[NUM_LAYERS];
        for (int i = 0; i < NUM_LAYERS; i++) kv[i] = kv_new();

        // Tokenize prompt
        uint32_t ids[MAX_SEQ_LEN];
        int n_ids = bpe_encode(&g_tok, prompt, ids, MAX_SEQ_LEN);
        if (n_ids <= 0) { fprintf(stderr, "ERROR: tokenize failed\n"); return 1; }
        printf("[prompt] %d tokens:", n_ids);
        for (int i = 0; i < n_ids && i < 20; i++) printf(" %u", ids[i]);
        printf("\n");

        // Working buffers
        float *hidden = calloc(HIDDEN_DIM, sizeof(float));
        float *logits = calloc(VOCAB_SIZE, sizeof(float));
        float *normed = calloc(HIDDEN_DIM, sizeof(float));

        int pos = 0;
        double t_start = 0;
        {
            struct timeval tv; gettimeofday(&tv, NULL);
            t_start = tv.tv_sec * 1000.0 + tv.tv_usec / 1000.0;
        }

        // Prefill (all prompt tokens)
        g_route_phase = "pre";
        printf("[prefill] running %d tokens...\n", n_ids);
        for (int i = 0; i < n_ids; i++) {
            embed_lookup(wf, (int)ids[i], hidden);
            for (int L = 0; L < NUM_LAYERS; L++) {
                layer_forward(L, hidden, kv[L], pos, K, layer_fds[L]);
            }
            pos++;
            fprintf(stderr, "  [prefill] %d/%d\n", i + 1, n_ids);
        }

        // Final norm + lm head on last prefill token (already in hidden)
        cpu_rms_norm(hidden, final_norm_w, normed, HIDDEN_DIM, RMS_NORM_EPS);
        memcpy(hidden, normed, HIDDEN_DIM * sizeof(float));
        lm_head_forward(wf, hidden, logits);
        int next_token = cpu_argmax(logits, VOCAB_SIZE);

        {
            struct timeval tv; gettimeofday(&tv, NULL);
            double tnow = tv.tv_sec * 1000.0 + tv.tv_usec / 1000.0;
            printf("[ttft] %.0f ms\n", tnow - t_start);
        }

        // Print first generated token
        char buf[512];
        decode_one_token((uint32_t)next_token, buf, sizeof(buf));
        printf("\n--- Output ---\n");
        printf("%s", buf);
        fflush(stdout);

        // Dump top-5 logits for debugging
        {
            int top5[5] = {0,0,0,0,0};
            float topv[5] = {-INFINITY,-INFINITY,-INFINITY,-INFINITY,-INFINITY};
            for (int i = 0; i < VOCAB_SIZE; i++) {
                int mk = 0;
                for (int k = 1; k < 5; k++) if (topv[k] < topv[mk]) mk = k;
                if (logits[i] > topv[mk]) { topv[mk] = logits[i]; top5[mk] = i; }
            }
            fprintf(stderr, "\n[debug] top5 logits: ");
            for (int i = 0; i < 5; i++) {
                char b2[128]; decode_one_token((uint32_t)top5[i], b2, sizeof(b2));
                fprintf(stderr, "(%d=%s %.3f) ", top5[i], b2, topv[i]);
            }
            float rms = 0.0f; for (int i = 0; i < HIDDEN_DIM; i++) rms += hidden[i]*hidden[i];
            rms = sqrtf(rms / HIDDEN_DIM);
            fprintf(stderr, "hidden_rms=%.4f\n", rms);
        }

        // Autoregressive generation
        g_route_phase = "dec";
        for (int gen = 1; gen < max_tokens; gen++) {
            if (next_token == EOS_TOKEN) {
                fprintf(stderr, "\n[eos] at gen %d\n", gen);
                break;
            }
            embed_lookup(wf, next_token, hidden);
            for (int L = 0; L < NUM_LAYERS; L++) {
                layer_forward(L, hidden, kv[L], pos, K, layer_fds[L]);
            }
            pos++;
            cpu_rms_norm(hidden, final_norm_w, normed, HIDDEN_DIM, RMS_NORM_EPS);
            memcpy(hidden, normed, HIDDEN_DIM * sizeof(float));
            lm_head_forward(wf, hidden, logits);
            next_token = cpu_argmax(logits, VOCAB_SIZE);
            decode_one_token((uint32_t)next_token, buf, sizeof(buf));
            printf("%s", buf);
            fflush(stdout);
        }

        printf("\n\n--- Statistics ---\n");
        {
            struct timeval tv; gettimeofday(&tv, NULL);
            double tnow = tv.tv_sec * 1000.0 + tv.tv_usec / 1000.0;
            double total = tnow - t_start;
            printf("Total time: %.2f s\n", total / 1000.0);
            printf("Tokens:     %d (prompt %d + gen %d)\n",
                   n_ids + max_tokens, n_ids, max_tokens);
        }

        // Cleanup
        for (int i = 0; i < NUM_LAYERS; i++) { kv_free(kv[i]); close(layer_fds[i]); }
        free(hidden); free(logits); free(normed);
        return 0;
    }
}
