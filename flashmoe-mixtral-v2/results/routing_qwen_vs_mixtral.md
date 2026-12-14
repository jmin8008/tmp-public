# 라우팅 편중도: Qwen3-30B-A3B vs Mixtral 8×7B (교차 비교)

측정일 2026-05-21 · Mac mini M4 16GB · 실제 flash-moe 4-bit 라우터 로깅
질문: "거의 균일한 라우팅"이 MoE 일반 특성인가, Mixtral 특유인가?

## 답: Mixtral 특유다. Qwen3-30B-A3B는 정반대로 강하게 편중돼 있다.

| 지표 | Mixtral 8×7B (8 exp, top-2, 94.5MB) | Qwen3-30B-A3B (128 exp, top-8, 2.53MB) |
|---|---|---|
| 정규화 entropy (prefill / decode) | **0.986 / 0.966** (거의 균일) | **0.858 / 0.745** (편중) |
| Gini (prefill / decode) | **0.12 / 0.19** | **0.61 / 0.77** |
| top-1 expert skew (hit ÷ uniform) | 1.34× | **8.3× (decode 11.8×)** |
| 연속 토큰 expert 겹침 \|∩\|/K (vs random) | ~36% (random 25%, 1.4×) | **41–46% (random 6.2%, 6.6–7.4×)** |

→ Mixtral은 학습 시 load-balancing으로 expert 사용이 평탄(균일). Qwen3-30B-A3B 같은 **fine-grained MoE(128 expert)는 "제너럴리스트" expert가 자주 뽑히는 강한 편중 + 강한 시간적 지역성**을 보인다.

## hot-expert RAM 캐시 타당성 — 결론이 모델마다 정반대

| | Mixtral | Qwen3-30B-A3B |
|---|---|---|
| expert 1개 크기 | 94.5 MB | **2.53 MB** (37× 작음) |
| top-N pin으로 ~50% 히트 | top-3 → **9.1 GB** (16GB에선 비현실) | **top-16 → 1.94 GB** (LRU-16=54%) |
| ~70% 히트 | top-5 → 15 GB (불가) | top-32 → **3.9 GB** |
| 평가 | ❌ 비효과적 (균일 × 거대 expert) | ✅ **싸고 효과적** (편중 × 작은 expert) |

Qwen 정적 pin 측정 (per-layer top-N, 48층):
```
N(experts/layer) | RAM    | hit%(prefill/decode)
 8               | 0.97GB | 29.6 / 43.3
16               | 1.94GB | 46.6 / 62.8
32               | 3.89GB | 69.7 / 85.8
```
LRU(per-layer): cap-16 → 54–56%, cap-32 → 71–77% (RAM 동일).

## 함의

1. **균일 라우팅은 MoE 보편 특성이 아니다** — coarse MoE(Mixtral 8-expert)의 특성. Fine-grained MoE(Qwen 128-expert)는 강하게 편중.
2. **앞서 Mixtral에서 폐기한 Tier-1 hot-expert 캐시는 Qwen3-30B-A3B엔 유망**하다. 작은 expert(2.53MB) × 편중 라우팅 → **~2 GB 캐시로 ~50%, ~4 GB로 ~70% SSD read 감축** 가능. 16GB 머신에서도 충분히 들어감.
   - 단 Qwen3-30B-A3B Q4(18GB)는 이미 ~1-3 tok/s로 Mixtral(0.435)보다 빠르고 오버서브스크립션도 작아, 캐시 이득의 절대 효과는 별도 측정 필요.
3. **swap-bench H3 재해석**: flash-moe가 Qwen3-30B-A3B에서 특히 빠른 이유엔 "작은 expert" 외에 **라우팅 편중에 의한 page-cache 재사용**도 기여한다(측정된 30B-A3B Q8 page-in 0.59 GB/tok ≪ budget 1.93 GB/tok = ~70% cache hit과 일치). Mixtral은 균일 라우팅이라 그 재사용을 못 얻는다(page-in ≈ full footprint).

## 방법
- 입력: 동일 혼합(한/영) 텍스트. Mixtral SPM 1068 tok / Qwen BPE 953 tok (+ decode 30~49).
- Mixtral 35,744 선택, Qwen 377,089 선택 로깅. 분석: `analyze_routing.py`(wide) / `analyze_routing_long.py`(long).
- 산출물: `routing.csv.gz`(Mixtral), `routing_qwen.csv.gz`(Qwen), 본 리포트.
