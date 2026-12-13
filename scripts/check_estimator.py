import sys, json, os, pandas as pd
sys.path.insert(0, os.path.expanduser("~/grn_benchmark")); from eval_common import evaluate
N = "mESC_nonspecific_chipseq_500"; O = os.path.expanduser("~/grn_benchmark/results/grnformer")
p = pd.read_csv(f"{O}/{N}.csv"); c = list(p.columns)
scores = dict(zip(zip(p[c[0]], p[c[1]]), p[c[2]]))
est = evaluate(scores, N); exact = json.load(open(f"{O}/{N}_metrics_allpos.json"))
print("estimate:", {k: round(v, 4) for k, v in est.items()})
print("exact   : S_AUROC", round(exact["sampled_auroc_mean"], 4), "S_AUPRC", round(exact["sampled_aupr_mean"], 4),
      "F_AUROC", round(exact["full_auroc"], 4), "F_AUPRC", round(exact["full_aupr"], 4))
