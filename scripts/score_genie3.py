import sys, os, glob, numpy as np, pandas as pd
sys.path.insert(0, os.path.expanduser("~/grn_benchmark")); from eval_common import evaluate
for f in sorted(glob.glob(os.path.expanduser("~/grn_benchmark/results/genie3/*_s*.csv"))):
    N = os.path.basename(f).rsplit("_s", 1)[0]; d = pd.read_csv(f)
    r = evaluate(dict(zip(zip(d.TF, d.Target), d.score)), N)
    print(os.path.basename(f), {k: round(float(r[k]), 4) for k in ["coverage","S_AUROC","S_AUPRC","F_AUPRC_est","P@10_est"]})
