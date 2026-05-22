#!/usr/bin/env python3
"""
Analyze Mixtral routing concentration from a ROUTING_LOG csv
(columns: phase,layer,pos,e0,e1,w0,w1).

Outputs:
  - per-layer expert frequency + concentration (entropy, Gini, top-N coverage)
  - static hot-expert pin: cache-hit rate vs RAM cost (pin top-N per layer)
  - temporal locality: LRU per-layer cache hit rate vs capacity; consecutive
    top-2 set repeat rate
Usage: python analyze_routing.py routing.csv [--phase all|pre|dec]
"""
import sys, csv, math, argparse
from collections import defaultdict, OrderedDict

NUM_LAYERS = 32
NUM_EXPERTS = 8
EXPERT_MB = 94.5  # Q4 per-expert

def load(path, phase):
    rows = defaultdict(list)  # layer -> list of (pos, [e0,e1])
    with open(path) as f:
        r = csv.DictReader(f)
        for d in r:
            if phase != "all" and d["phase"] != phase:
                continue
            L = int(d["layer"])
            rows[L].append((d["phase"], int(d["pos"]), [int(d["e0"]), int(d["e1"])]))
    # sort each layer by (phase order pre<dec, pos) to form a token sequence
    order = {"pre": 0, "dec": 1}
    for L in rows:
        rows[L].sort(key=lambda x: (order.get(x[0], 9), x[1]))
    return rows

def gini(counts):
    xs = sorted(counts)
    n = len(xs); s = sum(xs)
    if s == 0: return 0.0
    cum = 0.0
    for i, x in enumerate(xs, 1):
        cum += i * x
    return (2 * cum) / (n * s) - (n + 1) / n

def entropy_norm(counts):
    s = sum(counts)
    if s == 0: return 0.0
    h = -sum((c/s) * math.log2(c/s) for c in counts if c > 0)
    return h / math.log2(NUM_EXPERTS)

def lru_hitrate(seq, cap):
    """seq: list of [e0,e1] per token. LRU of `cap` experts. Returns hit fraction over all selections."""
    cache = OrderedDict()
    hits = tot = 0
    for experts in seq:
        for e in experts:
            tot += 1
            if e in cache:
                hits += 1
                cache.move_to_end(e)
            else:
                cache[e] = True
                if len(cache) > cap:
                    cache.popitem(last=False)
    return hits / tot if tot else 0.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--phase", default="all", choices=["all", "pre", "dec"])
    a = ap.parse_args()

    rows = load(a.csv, a.phase)
    layers = sorted(rows.keys())
    n_tok = {L: len(rows[L]) for L in layers}
    print(f"# Routing concentration  (phase={a.phase})")
    print(f"layers={len(layers)}  tokens/layer≈{n_tok[layers[0]] if layers else 0}  "
          f"selections/layer={2*(n_tok[layers[0]] if layers else 0)}\n")

    # per-layer expert counts
    layer_freq = {}   # L -> list of 8 freqs (normalized)
    ent = {}; gin = {}
    for L in layers:
        cnt = [0]*NUM_EXPERTS
        for _, _, experts in rows[L]:
            for e in experts:
                cnt[e] += 1
        tot = sum(cnt)
        layer_freq[L] = [c/tot for c in cnt]
        ent[L] = entropy_norm(cnt)
        gin[L] = gini(cnt)

    # ---- static pin: hit rate if top-N experts per layer pinned ----
    print("## Static hot-expert pin (top-N per layer in RAM)")
    print("N | RAM(GB) | avg cache-hit of expert reads | min-layer | max-layer")
    static_hit = {}
    for N in range(1, NUM_EXPERTS+1):
        per_layer = []
        for L in layers:
            fr = sorted(layer_freq[L], reverse=True)
            per_layer.append(sum(fr[:N]))
        avg = sum(per_layer)/len(per_layer)
        static_hit[N] = avg
        ram = N * NUM_LAYERS * EXPERT_MB / 1000.0
        print(f"{N} | {ram:5.2f}  | {avg*100:5.1f}% | {min(per_layer)*100:5.1f}% | {max(per_layer)*100:5.1f}%")

    # ---- temporal locality: LRU per-layer ----
    print("\n## Temporal locality (per-layer LRU cache)")
    print("cap | RAM(GB) | avg LRU hit rate")
    for cap in range(1, NUM_EXPERTS+1):
        hr = sum(lru_hitrate([e for _,_,e in rows[L]], cap) for L in layers)/len(layers)
        ram = cap * NUM_LAYERS * EXPERT_MB / 1000.0
        print(f"{cap}  | {ram:5.2f}  | {hr*100:5.1f}%")

    # consecutive top-2 set repeat
    same2 = same1 = pairs = 0
    for L in layers:
        seq = [set(e) for _,_,e in rows[L]]
        for i in range(1, len(seq)):
            pairs += 1
            inter = len(seq[i] & seq[i-1])
            if inter == 2: same2 += 1
            if inter >= 1: same1 += 1
    if pairs:
        print(f"\nConsecutive-token top-2 overlap: both same={same2/pairs*100:.1f}%  "
              f"≥1 same={same1/pairs*100:.1f}%  (pairs={pairs})")

    # ---- concentration summary ----
    avg_ent = sum(ent.values())/len(ent)
    avg_gin = sum(gin.values())/len(gin)
    print(f"\n## Concentration: avg normalized entropy={avg_ent:.3f} (1=uniform, 0=one expert)  "
          f"avg Gini={avg_gin:.3f} (0=uniform, 1=skewed)")
    # most/least skewed layers
    by_ent = sorted(layers, key=lambda L: ent[L])
    print(f"most skewed layers (low entropy): " +
          ", ".join(f"L{L}({ent[L]:.2f})" for L in by_ent[:5]))
    print(f"most uniform layers (high entropy): " +
          ", ".join(f"L{L}({ent[L]:.2f})" for L in by_ent[-5:]))

    # dump per-layer freq csv
    out = a.csv.rsplit(".",1)[0] + f"_bylayer_{a.phase}.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer","tokens","entropy_norm","gini"]+[f"e{e}_freq" for e in range(NUM_EXPERTS)])
        for L in layers:
            w.writerow([L, n_tok[L], f"{ent[L]:.4f}", f"{gin[L]:.4f}"]+[f"{x:.4f}" for x in layer_freq[L]])
    print(f"\n[wrote] {out}")

if __name__ == "__main__":
    main()
