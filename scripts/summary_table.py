import sys, os, ast, numpy as np, pandas as pd
sys.path.insert(0, os.path.expanduser("~/grn_benchmark")); from eval_common import evaluate
H = os.path.expanduser; A = H("~/grn_benchmark/AutoGERN_zenodo/JChander-AutoGERN-1332656")
ag = {}
for line in open(H("~/grn_benchmark/results/autogern/scores.txt")):
    if "{" not in line: continue
    n, d = line.split(" ", 1); ag.setdefault(n, []).append(ast.literal_eval(d.strip()))
M = ["S_AUROC", "S_AUPRC", "F_AUPRC_est", "P@10_est"]
rows = []
for n, runs in sorted(ag.items()):
    nneg = int(open(f"{A}/data/link_prediction/{n}/pool_info.txt").read().split()[1])
    p = pd.read_csv(H(f"~/grn_benchmark/results/grnformer/{n}.csv")); c = list(p.columns)
    g = evaluate(dict(zip(zip(p[c[0]], p[c[1]]), p[c[2]])), n, nneg=nneg)
    r = {"dataset": n, "seeds": len(runs), "nneg": nneg, "GF_cov": round(g["coverage"], 2)}
    for m in M:
        v = [x[m] for x in runs]
        r[f"GF_{m}"] = round(g[m], 4); r[f"AG_{m}"] = f"{np.mean(v):.4f}±{np.std(v):.4f}"
    rows.append(r)
df = pd.DataFrame(rows); pd.set_option("display.width", 250); print(df.to_string(index=False))
df.to_csv(H("~/grn_benchmark/results/summary_grnformer_vs_autogern.csv"), index=False)
