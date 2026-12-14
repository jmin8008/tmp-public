# flashmoe-mixtral-v2

Mixtral 8×7B flash-moe 포팅의 **전용 최적화 실험 (v2)**.
기존 포팅(`swap-bench/flash-moe-mixtral-port/`, `flash-moe` 워크트리)은 **건드리지 않고**, 소스를 복사해 독립적으로 진행한다.

- **타깃**: Mac mini M4 16GB (가중치 25.4GB > RAM → SSD-streaming 상주)
- **최우선 목표**: **TTFT (응답 지연)** 단축
- **방법 (v2.0)**: **Batched prefill** — prefill에서 층별로 unique expert를 1회만 SSD에서 읽도록 루프를 재구성

## 핵심 결과 (2026-05-21, P1 프롬프트 32 tok, cold/purge)

| | TTFT | Total(16 tok) | decode | 출력 |
|---|---|---|---|---|
| Baseline (per-token prefill) | **77.3 s** | 113.8 s | 2.28 s/tok | — |
| **v2 (batched prefill)** | **12.5 s** | 47.8 s | 2.21 s/tok | byte-identical |

→ **TTFT 6.2× 단축**, 출력 **수치적으로 동일(lossless)** (md5 일치, first-token hidden_rms=4.0856 동일), decode 변화 없음.

## 왜 빨라지나 (한 줄)

flash-moe baseline은 prompt를 토큰별로 처리해 매 토큰마다 32층×2expert×94.5MB를 다시 읽는다(32토큰 → ~203GB, 76s). v2는 층별로 묶어 unique expert(≤8)만 1회 읽어 prefill I/O를 ~24GB(전체 1회 스윕)로 줄인다. 자세한 설계·천장 분석은 `PLAN.md`, 진행 기록은 `EXPERIMENT_LOG.md`.

## 디렉토리

```
flashmoe-mixtral-v2/
├── README.md            이 파일
├── PLAN.md              설계 + 구조적 천장 + 최적화 로드맵(Tier 1-3)
├── EXPERIMENT_LOG.md    날짜별 실험 기록 (모든 명령/수치)
├── src/
│   ├── infer.m            v2 — batched prefill (prefill_batched 추가)
│   ├── infer_baseline.m   동결된 baseline 레퍼런스 (per-token, 비교/diff용)
│   ├── shaders.metal, Makefile, tokenizer_spm.h, tokenizer.bin, model_weights.json
├── scripts/             extract/repack/export (가중치 재생성)
├── results/             measurement.json + raw 출력
└── run/                 (gitignore) 빌드 바이너리 + 재생성 가중치 25.4GB
```

## 빌드 & 실행

```bash
cd src
make infer                                   # v2 바이너리
clang -O2 -fobjc-arc -DACCELERATE_NEW_LAPACK \
  -framework Metal -framework Foundation -framework Accelerate \
  -lpthread -lcompression infer_baseline.m -o infer_baseline   # baseline

# 가중치 재생성 (HF 캐시의 MLX 4-bit 원본 24GB 필요)
python ../scripts/extract_weights_mixtral.py --output ../run        # model_weights.bin (903MB)
python ../scripts/repack_experts_mixtral.py --output ../run/packed_experts  # 25.4GB

# 실행 (run/ 에 shaders.metal, tokenizer.bin 필요)
cd ../run
./infer --prompt "$(head -1 ../../swap-bench/prompts/P1.txt)" --tokens 16 \
  --weights model_weights.bin --manifest model_weights.json --experts packed_experts
```
