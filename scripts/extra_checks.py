import sys, os, ast, glob, numpy as np, pandas as pd
from scipy.stats import wilcoxon
H = os.path.expanduser; sys.path.insert(0, H("~/grn_benchmark")); from eval_common import evaluate
df = pd.read_csv(H("~/grn_benchmark/results/final_table.csv"))
ag = {}
for line in open(H("~/grn_benchmark/results/autogern/scores.txt")):
    if "{" in line: n, d = line.split(" ", 1); ag.setdefault(n, []).append(n)
A = H("~/grn_benchmark/AutoGERN_zenodo/JChander-AutoGERN-1332656")
print("== a) Scores on test positives that were NOT training pairs (sampled AUROC) ==")
rows = []
for N in df.dataset:
    u = pd.read_csv(sorted(glob.glob(H(f"~/grn_benchmark/results/ugrn/{N}_s*.csv")))[0])
    leak = set(zip(u[(u.Label == 1) & u.in_source_pos].TF, u[(u.Label == 1) & u.in_source_pos].Target))
    p = pd.read_csv(H(f"~/grn_benchmark/results/grnformer/{N}.csv")); c = list(p.columns)
    gs = dict(zip(zip(p[c[0]], p[c[1]]), p[c[2]]))
    r = {"dataset": N, "n_overlap": len(leak),
         "GF_all": evaluate(gs, N)["S_AUROC"], "GF_noOv": evaluate(gs, N, exclude=leak)["S_AUROC"]}
    preds = sorted(glob.glob(H(f"~/grn_benchmark/results/autogern/{N}_s*_predictions.npy")))
    if len(preds) == 3:
        meta = pd.read_csv(f"{A}/data/link_prediction/{N}/test_meta.csv"); a_all, a_no = [], []
        for f in preds:
            pr = np.load(f); prob = np.exp(pr[:, 1]) / np.exp(pr).sum(1)
            sc = dict(zip(zip(meta.TF, meta.Target), prob))
            a_all.append(evaluate(sc, N)["S_AUROC"]); a_no.append(evaluate(sc, N, exclude=leak)["S_AUROC"])
        r["AG_all"], r["AG_noOv"] = np.mean(a_all), np.mean(a_no)
    g3=sorted(glob.glob(H(f"~/grn_benchmark/results/genie3/{N}_s*.csv")))
    if g3:
        a3,n3=[],[]
        for f in g3:
            d=pd.read_csv(f); sc=dict(zip(zip(d.TF,d.Target),d.score))
            a3.append(evaluate(sc,N)["S_AUROC"]); n3.append(evaluate(sc,N,exclude=leak)["S_AUROC"])
        r["G3_all"], r["G3_noOv"] = np.mean(a3), np.mean(n3)
    r["UG_all"], r["UG_noOv"] = df.set_index("dataset").loc[N, ["UG_S_AUROC", "UGnoOv_S_AUROC"]]
    rows.append(r)
o = pd.DataFrame(rows); print(o.round(3).to_string(index=False))
for k in ["GF", "AG", "G3", "UG"]:
    x = o.dropna(subset=[f"{k}_all"]); print(f"{k}: mean drop when overlap removed = {(x[k+'_all'] - x[k+'_noOv']).mean():.3f}")
o.to_csv(H("~/grn_benchmark/results/overlap_check.csv"), index=False)

print("\n== b) Paired Wilcoxon tests across test sets (sampled AUROC and full AUPRC) ==")
c13 = df.dropna(subset=["AG_S_AUROC"])
for m in ["S_AUROC", "F_AUPRC_est"]:
    print(f"{m}: GRNFormer vs UGRN (19 sets) p = {wilcoxon(df['GF_'+m], df['UG_'+m]).pvalue:.4g} | "
          f"GRNFormer vs UGRN no-overlap p = {wilcoxon(df['GF_'+m], df['UGnoOv_'+m]).pvalue:.4g} | "
          f"AutoGERN vs GRNFormer (13 sets) p = {wilcoxon(c13['AG_'+m], c13['GF_'+m]).pvalue:.4g}")
