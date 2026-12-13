import sys, os, ast, json, glob, numpy as np, pandas as pd
H = os.path.expanduser; sys.path.insert(0, H("~/grn_benchmark")); from eval_common import evaluate
SETS = """mESC_nonspecific_chipseq_500 mESC_nonspecific_chipseq_1000 mESC_specific_chipseq_500 mESC_specific_chipseq_1000
mESC_string_500 mESC_string_1000 mESC_string_tf1000 mHSC-L_nonspecific_chipseq_500 mHSC-L_nonspecific_chipseq_1000
mHSC-L_nonspecific_chipseq_tf500 mHSC-L_nonspecific_chipseq_tf1000 mHSC-L_specific_chipseq_500 mHSC-L_specific_chipseq_1000
mHSC-L_specific_chipseq_tf500 mHSC-L_specific_chipseq_tf1000 mHSC-L_string_500 mHSC-L_string_1000 mHSC-L_string_tf500 mHSC-L_string_tf1000""".split()
M = ["S_AUROC", "F_AUPRC_est", "P@10_est"]
ag = {}
for line in open(H("~/grn_benchmark/results/autogern/scores.txt")):
    if "{" in line: n, d = line.split(" ", 1); ag.setdefault(n, []).append(ast.literal_eval(d.strip()))
rows = []
for N in SETS:
    r = {"dataset": N}
    p = pd.read_csv(H(f"~/grn_benchmark/results/grnformer/{N}.csv")); c = list(p.columns)
    g = evaluate(dict(zip(zip(p[c[0]], p[c[1]]), p[c[2]])), N)
    r["n_pos"] = g["n_pos"]; r["GF_cov"] = round(json.load(open(H(f"~/grn_benchmark/results/grnformer/{N}_metrics.json")))["positive_coverage"], 2)
    for m in M: r[f"GF_{m}"] = g[m]
    if N in ag and len(ag[N]) == 3 and abs(ag[N][0]["n_pos"] - g["n_pos"]) < 1:
        for m in M: r[f"AG_{m}"] = np.mean([x[m] for x in ag[N]])
    ug, ugx, cov = [], [], []
    for f in sorted(glob.glob(H(f"~/grn_benchmark/results/ugrn/{N}_s*.csv"))):
        d = pd.read_csv(f); sc = dict(zip(zip(d.TF, d.Target), d.score)); med = float(d.score.median())
        leak = set(zip(d[(d.Label == 1) & d.in_source_pos].TF, d[(d.Label == 1) & d.in_source_pos].Target))
        a = evaluate(sc, N, missing=med); b = evaluate(sc, N, missing=med, exclude=leak)
        ug.append(a); ugx.append(b); cov.append(a["coverage"]); r["UG_overlap_pos"] = len(leak)
    if ug:
        r["UG_cov"] = round(np.mean(cov), 2)
        for m in M: r[f"UG_{m}"] = np.mean([x[m] for x in ug]); r[f"UGnoOv_{m}"] = np.mean([x[m] for x in ugx])
    g3=[]
    for f in sorted(glob.glob(H(f"~/grn_benchmark/results/genie3/{N}_s*.csv"))):
        d=pd.read_csv(f); g3.append(evaluate(dict(zip(zip(d.TF,d.Target),d.score)), N))
    if g3:
        for m in M: r[f"G3_{m}"]=np.mean([x[m] for x in g3])
    rows.append(r)
df = pd.DataFrame(rows); df.to_csv(H("~/grn_benchmark/results/final_table.csv"), index=False)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
print(df.round(3).to_string(index=False))
common = df.dropna(subset=["AG_S_AUROC", "UG_S_AUROC"])
print(f"\n=== Averages over the {len(common)} test sets all three methods completed ===")
for m in M:
    print(f"{m:12s}  GRNFormer {common['GF_'+m].mean():.4f} | AutoGERN {common['AG_'+m].mean():.4f} | UGRN {common['UG_'+m].mean():.4f} | UGRN no-ov {common['UGnoOv_'+m].mean():.4f} | GENIE3 {common['G3_'+m].mean():.4f}")
print(f"\n=== Averages over all {len(df)} sets (no target-cell-type labels) ===")
for m in M: print(f"{m:12s}  GRNFormer {df['GF_'+m].mean():.4f} | UGRN {df['UG_'+m].mean():.4f} | UGRN no-ov {df['UGnoOv_'+m].mean():.4f} | GENIE3 {df['G3_'+m].mean():.4f}")
