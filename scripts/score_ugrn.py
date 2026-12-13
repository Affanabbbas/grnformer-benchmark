import sys, os, glob, pandas as pd
sys.path.insert(0, os.path.expanduser("~/grn_benchmark")); from eval_common import evaluate
for f in sorted(glob.glob(os.path.expanduser("~/grn_benchmark/results/ugrn/*_s*.csv"))):
    N = os.path.basename(f).rsplit("_s", 1)[0]; d = pd.read_csv(f)
    sc = dict(zip(zip(d.TF, d.Target), d.score))
    leak = set(zip(d[(d.Label == 1) & d.in_source_pos].TF, d[(d.Label == 1) & d.in_source_pos].Target))
    med = float(d.score.median()); r = evaluate(sc, N, missing=med); r2 = evaluate(sc, N, exclude=leak, missing=med); r0 = evaluate(sc, N)
    print(os.path.basename(f), "| missing=0 S_AUROC:", round(float(r0["S_AUROC"]),4), "| missing=median:", {k: round(float(r[k]), 4) for k in ["coverage", "S_AUROC", "F_AUPRC_est", "P@10_est"]},
          "| without overlap:", {k: round(float(r2[k]), 4) for k in ["n_pos", "S_AUROC", "F_AUPRC_est"]})
