import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.expanduser("~/grn_benchmark")); from eval_common import evaluate
N, pred_file = sys.argv[1], sys.argv[2]
A = os.path.expanduser("~/grn_benchmark/AutoGERN_zenodo/JChander-AutoGERN-1332656")
meta = pd.read_csv(f"{A}/data/link_prediction/{N}/test_meta.csv")
pr = np.load(pred_file); lab = np.load(pred_file.replace("predictions", "labels"))
prob = np.exp(pr[:, 1]) / np.exp(pr).sum(1) if pr.ndim == 2 else pr
assert len(prob) == len(meta), f"length mismatch {len(prob)} vs {len(meta)}"
assert (lab == meta.Label.values).all(), "ORDER MISMATCH: labels don't line up with test_meta"
nneg = int(open(f"{A}/data/link_prediction/{N}/pool_info.txt").read().split()[1])
r = evaluate(dict(zip(zip(meta.TF, meta.Target), prob)), N, nneg=nneg)
print(N, {k: round(float(v), 4) for k, v in r.items()})
