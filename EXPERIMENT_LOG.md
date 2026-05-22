# EXPERIMENT LOG — flashmoe-mixtral-v2

모든 단계/명령/수치를 시간순으로 기록. (실험 재현용)

---

## 2026-05-21 · v2.0 Batched prefill

### 0. 배경
- swap-bench Day 9 측정: Mixtral 8×7B Q4 flash-moe TTFT 76s / decode 0.435 tok/s.
- 사용자 요청: Mixtral flash-moe 전용 최적화. 타깃 = 16GB Mac mini 유지, 최우선 = TTFT.
- 제약: 기존 코드(`swap-bench/flash-moe-mixtral-port/`, `flash-moe` 워크트리) 미수정 → 새 폴더 v2, 모두 기록.

### 1. 환경 확인
- 디스크: ~92 GB 여유 (이후 가중치 25.4GB 생성 후 68GB).
- 빌드 트리 `flash-moe/.claude/worktrees/agent-mixtral-port/metal_infer/`: infer.m/shaders.metal/Makefile/tokenizer.bin/model_weights.json **있음**, `model_weights.bin`+`packed_experts/`(25.4GB) **삭제됨**. MLX 4-bit 원본 24GB는 HF 캐시에 잔존.
- Python: swap-bench `.venv` 에 mlx 2.4.4 / numpy / safetensors 확인.

### 2. 스캐폴드 + 소스 복사 (원본 무수정)
- `/Users/open/workspace/flashmoe-mixtral-v2/{src,scripts,results,run}` 생성.
- worktree에서 복사: infer.m → `src/infer.m` + `src/infer_baseline.m`(동결), shaders.metal, Makefile, tokenizer_spm.h, tokenizer.bin, model_weights.json, extract/repack/export .py.
- md5(worktree infer.m) == md5(src/infer.m) = `e7b543b9...` → 충실 복사 확인.

### 3. 구현 — batched prefill (`src/infer.m`)
- 추가: `prefill_batched()` (layer_forward 뒤). 층별로 attention+router(토큰 causal 순) → unique expert만 1회 pread → (e,t) GEMV → CPU 누적 → residual.
- 교체: `main()`의 토큰별 prefill 루프 → `prefill_batched(...)` 1회 호출, `pos=n_ids`.
- decode 루프/`layer_forward`/`enc_moe_combine`은 그대로(취약한 8-slot combine 우회).
- lossless 설계: KV가 동일 순서로 채워지고 토큰별 FFN 수식 불변 → SSD 읽기 순서만 변경.

### 4. 빌드
```
cd src && make infer            # → infer (89752 B), 경고 2개(미사용 함수, baseline에도 존재)
clang ... infer_baseline.m -o infer_baseline   # → infer_baseline (89536 B)
```
둘 다 컴파일 통과. `prefill_batched` 관련 경고 0.

### 5. 가중치 재생성 (run/)
```
.venv/bin/python scripts/extract_weights_mixtral.py --output run
  → run/model_weights.bin 903 MB + model_weights.json
.venv/bin/python scripts/repack_experts_mixtral.py --output run/packed_experts
  → 32 layer 파일, 25.37 GB, wall 19.8s
```
run/ 에 infer, infer_baseline, shaders.metal, tokenizer.bin 배치.

### 6. 측정 (P1 프롬프트, 32 prompt tok, 16 gen tok, `sudo purge`로 cold)
프롬프트: `양자역학을 초등학생에게 설명해줘. 200자 이내로.` (양쪽 동일 32 tok)

| 바이너리 | TTFT | Total | decode/tok |
|---|---|---|---|
| infer_baseline (per-token) | **77.27 s** | 113.76 s | ~2.28 s |
| infer (v2 batched) | **12.45 s** (warm 12.32) | 47.80 s | ~2.21 s |

- **TTFT 6.2× 단축.** decode 거의 동일(예상 — 변경 없음). warm≈cold(25GB>16GB라 캐시 thrash; baseline cold 77.3s ≈ 기록된 warm 76s).

### 7. Lossless 검증 ✅
- 생성 텍스트 **byte-identical**: md5(base.gen)=md5(v2.gen)=`dd9e92752721a4af8f012d40d0c23804`.
- first-token top5 logits 동일, **hidden_rms=4.0856 동일** (원본 inference.jsonl 기록과도 일치 → 재현성 확인).
- 두 binary 같은 prompt 토큰화(32 tok) 동일.

### 8. 결론
- v2.0 batched prefill: **TTFT 77→12.5s (6.2×), 출력 손실 0, decode 불변.** 목표(TTFT) 달성.
- 산출물: `results/measurement.json`, raw 출력 `results/{base,v2}.{out,err}`.
- 후속(미구현): decode용 hot-expert LRU 캐시 — 선행으로 라우팅 편중도 측정 필요. (`PLAN.md` §4)

---

## 2026-05-21 · 라우팅 편중도 측정 (hot-expert 캐시 선행조사)

### 목적
decode용 Tier-1 hot-expert RAM 캐시가 유효한지 판단 = Mixtral 라우팅이 얼마나 편중됐나 측정.

### 방법
- 계측 빌드 `src/infer_routing.m` (v2 복사본 + `ROUTING_LOG` env-gated 로깅; prefill_batched와 layer_forward 두 라우터 지점에서 선택 expert+weight dump). 빌드 OK(미사용 함수 경고만).
- 입력: 1068-token 혼합(한/영) 프롬프트(`run/bigprompt.txt`, P1-P5+영문 패러그래프) prefill + 49 decode 토큰 → **35,744 선택** (`run/routing.csv`).
- 분석: `scripts/analyze_routing.py` (정적 pin / LRU / entropy·Gini / 연속 겹침 / confidence).
- v2 batched prefill로 1068-tok prefill TTFT 155s (per-token였다면 ~6770GB read로 사실상 불가) — 긴 프롬프트일수록 batched 필수임을 부수 확인.

### 핵심 결과
- **라우팅 거의 균일**: 정규화 entropy prefill 0.986 / decode 0.966, Gini 0.12/0.19. "뜨거운 expert" 없음 (Mixtral load-balancing 학습 특성).
- **정적 top-N pin 히트율**: top-1(3GB) 17-20%, top-2(6GB) 32-36%, top-3(9GB) 46-51%. ~50% 히트엔 9GB 필요(16GB에선 한계선).
- **시간적 지역성 약함**: LRU가 정적 pin 대비 추가 이득 거의 없음; 연속 토큰 top-2 둘 다 동일 11.7%.
- **라우터 confidence(adaptive top-1)**: dominant weight 평균 0.70 → 품질안전 임계(0.8~0.9)에서 decode 1.1-1.15×, 공격적(0.7) 1.32×.

### 결론
hot-expert 캐시(Tier-1)는 **Mixtral에 비효과적**(균일 라우팅). 16GB 실현가능 ~3GB 캐시 → ~1.2× 그침. decode 큰 레버는 저비트 양자화(품질 리스크)뿐 → **Mixtral decode floor는 크게 못 옮김**. 큰 승부처는 이미 잡은 TTFT였음. 상세: `results/routing_concentration.md`.

---

## 2026-05-21 · 교차 검증: Qwen3-30B-A3B 라우팅 (균일이 일반 특성인가?)

### 목적
Mixtral의 "거의 균일한 라우팅"이 MoE 일반 특성인지 Qwen3-30B-A3B(128 exp, top-8)로 교차 확인.

### 셋업
- Qwen flash-moe 빌드(`agent-aa5eb33d10c995d5d`): model_weights.bin(833M, 라우터 gate 포함)·tokenizer·MLX원본 잔존, packed_experts 삭제됨 → `repack_experts_30b.py --src HF스냅샷`으로 Q4 재생성(48층 15.19GB, 38s) → `run_qwen/`.
- 계측 `src/infer_routing_qwen.m`(Qwen infer.m 복사 + ROUTING_LOG **long format** `phase,layer,pos,expert,weight`, K=8이라 토큰당 8행; g_route_phase로 pre/dec 구분). tokenizer.h 필요(복사). 빌드 OK.
- 동일 bigprompt(Qwen BPE 953 tok) + 30 decode → **377,089 선택**(`run_qwen/routing_qwen.csv`). prefill TTFT 223s(per-token 엔진이라 느림).
- 분석기 일반화 `scripts/analyze_routing_long.py`(num_experts/num_layers/expert_mb 인자).

### 결과 — Mixtral과 정반대 (강한 편중)
| | Mixtral | Qwen3-30B-A3B |
|---|---|---|
| entropy(pre/dec) | 0.986/0.966 | **0.858/0.745** |
| Gini(pre/dec) | 0.12/0.19 | **0.61/0.77** |
| top-1 skew | 1.34× | **8.3×(dec 11.8×)** |
| 연속 겹침 vs random | 36%/25%=1.4× | **41-46%/6.2%=6.6-7.4×** |

### 결론
- **균일 라우팅은 MoE 보편 특성 아님 — Mixtral(coarse 8-exp) 특유.** Qwen fine-grained 128-exp는 강한 편중+시간 지역성.
- **hot-expert 캐시: Qwen엔 유망**(작은 expert 2.53MB × 편중 → top-16=1.94GB로 47-63% hit, top-32=3.9GB로 70-86%). 16GB에 충분. Mixtral에선 폐기였던 Tier-1이 Qwen엔 1순위 후보.
- swap-bench H3 보강: 30B-A3B의 측정 page-in 0.59GB/tok(budget 1.93의 ~30%)는 라우팅 편중에 의한 cache 재사용으로 설명됨; Mixtral은 균일이라 재사용 없음(page-in≈full).
- 상세: `results/routing_qwen_vs_mixtral.md`.

---
<!-- 다음 실험은 아래에 이어서 기록 -->
