#!/usr/bin/env python3
"""Pool no-CoT and CoT 4-way meaning over all corrected layer-6 seeds found in results/runs/fixcal.
Per seed: hits, one-sided binomial p against 25. Pooled: mean over seeds with a trial bootstrap CI
(trials resampled, all seeds kept together, so seed and trial variation are both reflected)."""
import glob, json, math, random

def binom_p(k, n=100, p=0.25):
    return sum(math.comb(n, i) * p**i * (1 - p)**(n - i) for i in range(k, n + 1))

runs = sorted(glob.glob("results/runs/fixcal/L6_s*/evalext.json"))
for arm in ("nocot", "e2e_cot", "swapperm_nocot"):
    cols = []
    for f in runs:
        c = [int(t["qa4_correct"]) for t in json.load(open(f))["trials"][arm]]
        cols.append(c)
        print(f"{arm:14s} {f.split('/')[-2]}: {sum(c)}  p={binom_p(sum(c)):.2g}")
    m = [sum(x) / len(x) for x in zip(*cols)]
    random.seed(0)
    b = sorted(sum(random.choice(m) for _ in m) / len(m) for _ in range(10000))
    print(f"{arm:14s} pooled over {len(cols)} seeds: {100*sum(m)/len(m):.1f} [{100*b[250]:.0f}, {100*b[9750]:.0f}]\n")
