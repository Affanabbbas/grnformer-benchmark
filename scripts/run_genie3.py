#!/usr/bin/env python3
"""GENIE3 baseline: all genes as candidate regulators, scored on the benchmark's exact pairs."""
import os, sys, time, argparse, numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
H = os.path.expanduser
R = H("~/Downloads/GRNformer_eval_resources_v1.0.2"); S = f"{R}/standardized_benchmark_splits"
OUT = H("~/grn_benchmark/results/genie3"); os.makedirs(OUT, exist_ok=True)

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--trees", type=int, default=500)
ap.add_argument("--nneg", type=int, default=5000)
a = ap.parse_args()
N = a.dataset
fout = f"{OUT}/{N}_s{a.seed}.csv"
if os.path.exists(fout): print(f"skip {N} s{a.seed}"); sys.exit(0)

# the exact pairs the shared scorer will ask about
te = pd.read_csv(f"{S}/master_test_splits/master_test_{N}.csv")
pool = pd.read_csv(f"{R}/Clean_negative_pool/clean_evaluation_pool_all_pairs_{N}.csv")
samp = pool.sample(n=min(a.nneg, len(pool)), random_state=0).assign(Label=0)
pairs = pd.concat([te[["TF","Target","Label"]], samp[["TF","Target","Label"]]]).drop_duplicates(["TF","Target"])

expr = pd.read_csv(H(f"~/grn_benchmark/data/{N}/ExpressionData.csv"), index_col=0)
genes = list(expr.index); gi = {g: i for i, g in enumerate(genes)}
X = expr.values.astype(np.float32).T                      # cells x genes
pairs = pairs[pairs.TF.isin(gi) & pairs.Target.isin(gi)]
need = sorted(set(pairs.Target))                          # only fit models for targets we score

t0 = time.time(); imp = {}
for k, tgt in enumerate(need):
    j = gi[tgt]
    y = X[:, j]; sd = y.std()
    if sd == 0: imp[tgt] = np.zeros(len(genes)); continue
    cols = [i for i in range(len(genes)) if i != j]
    m = ExtraTreesRegressor(n_estimators=a.trees, max_features="sqrt",
                            random_state=a.seed, n_jobs=-1).fit(X[:, cols], y / sd)
    v = np.zeros(len(genes)); v[cols] = m.feature_importances_; imp[tgt] = v
    if k % 50 == 0: print(f"  {k}/{len(need)} targets, {time.time()-t0:.0f}s", flush=True)

pairs = pairs.assign(score=[imp[t][gi[s]] for s, t in zip(pairs.TF, pairs.Target)])
pairs.to_csv(fout, index=False)
print(f"{N} s{a.seed}: {len(need)} targets, {len(pairs)} pairs, {time.time()-t0:.0f}s -> {fout}")
