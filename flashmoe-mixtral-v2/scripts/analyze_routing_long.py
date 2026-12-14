#!/usr/bin/env python3
"""
Analyze routing concentration from a LONG-format ROUTING_LOG
(columns: phase,layer,pos,expert,weight ; one row per selected expert).
Generalized for any (num_experts, top-K). Used for Qwen3-30B-A3B (128 experts,
top-8) but works for Mixtral too.

Usage: analyze_routing_long.py routing.csv --num-experts 128 --num-layers 48 \
                                            --expert-mb 2.53 [--phase all|pre|dec]
"""
import sys, csv, math, argparse
from collections import defaultdict, OrderedDict

def load(path, phase):
    # group by (layer,pos) -> set/list of experts (a token's top-K at that layer)
    tok = defaultdict(lambda: defaultdict(list))  # layer -> pos_key -> [(expert,weight)]
    order = {"pre": 0, "dec": 1}
    seen_phase = set()
    for d in csv.DictReader(open(path)):
        if phase != "all" and d["phase"] != phase:
            continue
        seen_phase.add(d["phase"])
        L = int(d["layer"])
        key = (order.get(d["phase"], 9), int(d["pos"]))
        tok[L][key].append((int(d["expert"]), float(d["weight"])))
    # build ordered per-layer token sequences
    seq = {}
    for L in tok:
        keys = sorted(tok[L].keys())
        seq[L] = [tok[L][k] for k in keys]
    return seq

def gini(counts):
    xs = sorted(counts); n = len(xs); s = sum(xs)
    if s == 0: return 0.0
    cum = sum(i*x for i, x in enumerate(xs, 1))
    return (2*cum)/(n*s) - (n+1)/n

def entropy_norm(counts, ne):
    s = sum(counts)
    if s == 0: return 0.0
    h = -sum((c/s)*math.log2(c/s) for c in counts if c > 0)
    return h/math.log2(ne)

def lru_hit(seq_layer, cap):
    cache = OrderedDict(); hits = tot = 0
    for token in seq_layer:
        for e, _ in token:
            tot += 1
            if e in cache: hits += 1; cache.move_to_end(e)
            else:
                cache[e] = 1
                if len(cache) > cap: cache.popitem(last=False)
    return hits/tot if tot else 0.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--num-experts", type=int, required=True)
    ap.add_argument("--num-layers", type=int, required=True)
    ap.add_argument("--expert-mb", type=float, required=True)
    ap.add_argument("--phase", default="all", choices=["all","pre","dec"])
    a = ap.parse_args()
    NE, NL, MB = a.num_experts, a.num_layers, a.expert_mb

    seq = load(a.csv, a.phase)
    layers = sorted(seq.keys())
    ntok = len(seq[layers[0]]) if layers else 0
    K = max(len(t) for t in seq[layers[0]]) if layers else 0
    print(f"# Routing concentration (long)  phase={a.phase}  experts={NE} layers={len(layers)} topK={K}")
    print(f"tokens/layer≈{ntok}  selections/layer≈{ntok*K}\n")

    freq = {}; ent = {}; gin = {}
    for L in layers:
        cnt = [0]*NE
        for token in seq[L]:
            for e,_ in token: cnt[e]+=1
        tot = sum(cnt)
        freq[L] = sorted([c/tot for c in cnt], reverse=True)
        ent[L] = entropy_norm(cnt, NE)
        gin[L] = gini(cnt)

    avg_ent = sum(ent.values())/len(ent); avg_gin = sum(gin.values())/len(gin)
    print(f"## Concentration: avg normalized entropy={avg_ent:.3f} (1=uniform)  avg Gini={avg_gin:.3f}\n")

    print("## Static hot-expert pin (top-N per layer)")
    print(" N | RAM(GB) | hit% | N/E(uniform)% | skew(hit/uniform)")
    Ns = sorted(set([1,2,4,8,16,32,64,NE//2,NE] + [int(NE*r) for r in (0.1,0.25,0.5)]))
    Ns = [n for n in Ns if 1 <= n <= NE]
    for N in Ns:
        hit = sum(sum(freq[L][:N]) for L in layers)/len(layers)
        ram = N*NL*MB/1000.0
        unif = N/NE
        print(f"{N:3d}| {ram:6.2f} | {hit*100:5.1f}| {unif*100:7.1f}      | {hit/unif:.2f}")

    print("\n## Temporal locality (per-layer LRU)")
    print(" cap | RAM(GB) | LRU hit%")
    for cap in sorted(set([1,2,4,8,16,32,NE])):
        if cap > NE: continue
        hr = sum(lru_hit(seq[L], cap) for L in layers)/len(layers)
        print(f"{cap:4d} | {cap*NL*MB/1000.0:6.2f} | {hr*100:5.1f}")

    # consecutive token expert-set overlap (Jaccard-ish: |∩|/K)
    ov = 0.0; pairs = 0
    for L in layers:
        S = [set(e for e,_ in t) for t in seq[L]]
        for i in range(1,len(S)):
            pairs += 1
            ov += len(S[i] & S[i-1]) / max(1,len(S[i]))
    if pairs:
        print(f"\nConsecutive-token expert overlap (|∩|/K): {ov/pairs*100:.1f}%  (random≈{K/NE*100:.1f}%)")

    # router confidence: dominant weight per token
    conf = []
    for L in layers:
        for t in seq[L]:
            if t: conf.append(max(w for _,w in t))
    conf.sort()
    import statistics as st
    print(f"\n## Router confidence (dominant expert weight)")
    print(f"  mean={st.mean(conf):.3f} median={st.median(conf):.3f}")
    for thr in (0.3,0.4,0.5,0.6):
        print(f"  >= {thr}: {sum(c>=thr for c in conf)/len(conf)*100:5.1f}%")

if __name__ == "__main__":
    main()
