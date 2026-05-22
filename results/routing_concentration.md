# Mixtral 8×7B 라우팅 편중도 측정 (hot-expert 캐시 선행조사)

측정일 2026-05-21 · 머신 Mac mini M4 16GB · 엔진 flash-moe v2 (`infer_routing`, 실제 4-bit 라우터 로깅)

## 방법
- 1068-token 혼합(한/영) 프롬프트 prefill + 49 self-decode 토큰 → **35,744 expert 선택** 로깅 (`routing.csv`: phase,layer,pos,e0,e1,w0,w1).
- flash-moe의 실제 `cpu_matvec_4bit` 라우터 gate(top-2 of 8)가 내린 선택 = SSD에서 실제로 읽히는 expert와 동일.
- 분석: `scripts/analyze_routing.py`.

## 결과 1 — 라우팅은 거의 균일 (편중 약함)

| 지표 | prefill | decode |
|---|---|---|
| 정규화 entropy (1=균일, 0=한 expert) | **0.986** | 0.966 |
| Gini (0=균일, 1=편중) | 0.120 | 0.192 |

→ Mixtral은 학습 시 **load-balancing loss**로 expert 사용을 평탄화하도록 훈련됨. 측정도 그대로 — 층별로 "뜨거운 expert"가 거의 없음. 가장 편중된 층조차 entropy 0.92~0.95.

## 결과 2 — 정적 hot-expert 고정(top-N pin) 캐시 히트율 vs RAM

| top-N pin | RAM | 캐시 히트율(prefill) | (decode) |
|---|---|---|---|
| 1 | 3.0 GB | 16.7% | 20.1% |
| 2 | 6.0 GB | 31.8% | 36.4% |
| 3 | 9.1 GB | 45.7% | 50.6% |
| 4 | 12.1 GB | 58.6% | 63.8% |

균일 분포 기준선(N/8: 12.5/25/37.5%)보다 약간 높을 뿐. **~50% 히트를 보려면 top-3(9 GB) 필요** — 16GB 머신은 non-expert 가중치 5GB + 활성/OS 후 여유 ~10GB라 9GB 캐시는 한계선이고 메모리 압박 위험.

## 결과 3 — 시간적 지역성도 약함

- per-layer LRU: cap-1(3GB) 5~6%, cap-2(6GB) ~30%, cap-3(9GB) ~42% — 정적 pin과 비슷(추가 이득 거의 없음).
- 연속 토큰 top-2 집합 겹침: **둘 다 동일 11.7%**, **≥1개 동일 60.5%** (랜덤 기준 3.6% / 46.4% 대비 상회하나 작음).

## 결과 4 — 라우터 confidence (adaptive top-1 가능성, Tier-2)

dominant expert weight = max(w0,w1) ∈ [0.5,1]: **mean 0.703, median 0.695**.

| 임계 | 해당 토큰 비율 | top-1만 읽을 때 손실 | 절감/상한 |
|---|---|---|---|
| ≥0.9 | 7.3% | ≤10% | read 3.6%↓ → decode 1.04× |
| ≥0.8 | 25.6% | ≤20% | read 12.8%↓ → 1.15× |
| ≥0.7 | 48.9% | ≤30% | read 24.4%↓ → 1.32× |

→ 품질-안전 임계(0.8~0.9)에선 ~1.1-1.15×, 공격적(0.7)이라야 ~1.3×.

## 결론 (decode 최적화 방향 재조정)

- **hot-expert RAM 캐시(Tier-1)는 Mixtral에 비효과적.** 라우팅이 거의 균일(entropy 0.97~0.99)이라 캐시할 "뜨거운 집합"이 없다. 16GB에서 실현 가능한 ~3 GB 캐시는 히트 ~17-20% → decode ~1.2× 그침. 이는 Mixtral의 load-balancing 학습 특성에서 기인하는 구조적 한계 (Qwen3-30B-A3B처럼 128-expert 모델도 마찬가지 경향일 가능성 높음).
- **adaptive top-1(Tier-2)**: 라우터가 중간 정도 확신(평균 0.70) → 품질 안전 구간에서 ~1.1-1.3×. 보조 수단.
- **decode를 실질적으로 올리는 유일한 큰 레버 = 토큰당 바이트 감축(저비트 양자화)** 인데 품질 리스크(H5: 순정 Q2는 출력 깨짐) → k-quant Q3/혼합 정밀도 필요.
- 즉 **Mixtral decode floor는 16GB 스트리밍에서 크게 못 옮긴다** (균일 라우팅 × 거대 expert). 큰 승부처는 이미 잡은 **TTFT(batched prefill, 6.2×)** 였다.

산출물: `routing.csv`, `routing_bylayer_{pre,dec}.csv`, 이 리포트.
