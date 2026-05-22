# PLAN — Mixtral flash-moe 전용 최적화 (v2)

작성: 2026-05-21 · 타깃: Mac mini M4 16GB · 최우선: **TTFT**

## 1. 출발점 (baseline 진단)

swap-bench 측정: Mixtral 8×7B Q4 flash-moe = TTFT **76 s**, decode **0.435 tok/s**
(같은 엔진의 Qwen3-30B-A3B: Q8 3.41 / Q2 9.82 tok/s — Mixtral이 ~8× 느림).

근본 원인 = **토큰당 SSD에서 읽는 expert 바이트**:
```
F_stream = NUM_LAYERS × top-K × (expert 1개 크기)
Mixtral Q4 = 32 × 2 × 94.5 MB = 6.34 GB/token
```
- expert 1개가 94.5 MB로 큼(FFN hidden 4096 × intermediate 14336; Qwen 2048×768 대비 원소 37×).
- 25.4 GB > 16 GB RAM → page cache thrash → 측정 page-in 6.06 GB/token(≈full footprint).
- SSD ~3 GB/s에 묶임 → decode ∝ 1/F_stream.

baseline 구현 한계(`infer.m` 헤더 13-18): upstream의 LRU/speculative prefetch/deferred-CMD3 모두 제거된 minimal 재구현. **prefill이 토큰 단위**(infer.m main의 prefill 루프) → 매 prompt 토큰이 전 expert를 다시 스트리밍.

## 2. 구조적 천장 (먼저 인지)

- decode floor = 6.34 GB ÷ ~3 GB/s ≈ **0.47 tok/s** (측정 0.435와 일치). 25.4GB>16GB라 RAM 상주 불가.
- **decode를 크게 올리려면 토큰당 바이트를 줄여야** 함(양자화/top-1/hot-expert 캐시). 순수 파이프라이닝은 ~10%.
- **TTFT는 다르다**: prefill은 미래가 아니라 *주어진* prompt 전체를 처리 → expert 재사용을 묶을 수 있음 → 큰 여지.

## 3. v2.0 — Batched prefill (이번 구현, TTFT 타깃, lossless)

### 알고리즘
baseline: `for token: for layer: pread top-2 experts` → N×32×2 reads.
v2: 루프 중첩을 뒤집어 **층별로** 처리.
```
for L in layers:
  (1) for t in tokens (causal 순):  attention+router → h_mid[t], h_post[t], route[t]   # KV를 동일 순서로 채움
  (2) for e in unique_experts_used(L):     # ≤ NUM_EXPERTS(8)
        pread expert e  ONCE  (94.5 MB)
        for (t,k) routing to e:  acc[t] += w · FFN_e(h_post[t])   # GPU GEMV, CPU 누적
  (3) for t: hidden[t] = h_mid[t] + acc[t]
```
→ expert read = 층당 2×N → **≤8** = prompt 길이 무관 **전체 1회 스윕(~24 GB)**.

### Lossless 근거
토큰은 causal KV로만 상호작용 → KV를 같은 순서로 채우면 동일. 각 토큰의 FFN/expert 수식 불변, **SSD 읽는 순서만** 바뀜. weighted-sum+residual은 CPU에서 누적(HIDDEN_DIM=4096 floats/token, 무시 가능)해 취약한 8-slot GPU combine 경로를 우회.
검증: 출력 byte-identical(md5 일치), first-token logits/hidden_rms 동일 → `EXPERIMENT_LOG.md` §5.

### 결과
TTFT 77.3s → **12.5s (6.2×)**, decode 불변(2.2 s/tok), 출력 동일.

### 한계 / 주의
- 누적이 CPU(잠금 없는 직렬) — prompt가 매우 길면 GPU batched-GEMM로 옮기는 게 유리(현재는 prefill 길이 작아 무의미).
- (e,t)마다 commit+wait 1회 — prefill엔 I/O가 지배라 영향 미미.
- decode는 의도적으로 그대로(미래 라우팅 미지).

## 4. 다음 레버 (미구현 로드맵)

| Tier | 레버 | 타깃 | 기대 | 측정 결과 / 리스크 |
|---|---|---|---|---|
| 1 | hot-expert RAM LRU/pin | decode | ~~1.3-1.8×~~ → **비효과적** | **측정됨**: 라우팅 거의 균일(entropy 0.97-0.99). 실현가능 ~3GB 캐시 히트 17-20% → ~1.2× 그침 |
| 2 | adaptive top-1 (라우터 확신 시) | decode | ~1.1-1.3× | **측정됨**: dominant weight 평균 0.70. 품질안전(≥0.8) 1.15×, 공격적(≥0.7) 1.32× |
| 2 | 저비트(k-quant Q3/혼합) | decode | ~1.3-2× | 품질(순정 Q2는 H5에서 깨짐) — decode 유일한 큰 레버 |
| 3 | speculative prefetch / CMD3 오버랩 | decode | ~10% | I/O 지배라 효과 작음 |
| 3 | `madvise`/`F_RDADVISE` 힌트 | both | 미미 | — |

**라우팅 편중도 측정 완료 (2026-05-21, `results/routing_concentration.md`)**: Mixtral은 load-balancing 학습으로 라우팅이 거의 균일 → **hot-expert 캐시(Tier-1)는 폐기**. decode를 실질적으로 올리는 유일한 큰 레버는 **저비트 양자화**(Tier-2, 품질 트레이드오프)이며, 그마저도 균일 라우팅 × 거대 expert 구조상 decode floor를 크게 못 옮긴다. 큰 승부처는 이미 잡은 **TTFT(batched prefill 6.2×)**.
