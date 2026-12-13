import os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
H = os.path.expanduser
R = H("~/Downloads/GRNformer_eval_resources_v1.0.2"); S = f"{R}/standardized_benchmark_splits"
def evaluate(scores, N, nneg=5000, boot=100, ks=(10, 50, 100), exclude=None, missing=0.0):
    """scores: dict {(TF, Target): score}. Missing pairs get 0."""
    te = pd.read_csv(f"{S}/master_test_splits/master_test_{N}.csv")
    pool = pd.read_csv(f"{R}/Clean_negative_pool/clean_evaluation_pool_all_pairs_{N}.csv")
    samp = pool.sample(n=min(nneg, len(pool)), random_state=0)
    pos = list(zip(te[te.Label == 1].TF, te[te.Label == 1].Target))
    if exclude: pos = [q for q in pos if q not in exclude]
    neg = list(zip(samp.TF, samp.Target))
    sp = np.array([scores.get(p, missing) for p in pos]); sn = np.array([scores.get(p, missing) for p in neg])
    cov = np.mean([p in scores for p in pos])
    rng = np.random.default_rng(0); ar, ap = [], []
    for _ in range(boot):
        n = rng.choice(sn, size=len(sp), replace=False)
        y = np.r_[np.ones(len(sp)), np.zeros(len(n))]; s = np.r_[sp, n]
        ar.append(roc_auc_score(y, s)); ap.append(average_precision_score(y, s))
    W = len(pool) / len(samp)
    y = np.r_[np.ones(len(sp)), np.zeros(len(sn))]; s = np.r_[sp, sn]; w = np.r_[np.ones(len(sp)), np.full(len(sn), W)]
    out = {"n_pos": len(sp), "coverage": cov, "S_AUROC": np.mean(ar), "S_AUROC_sd": np.std(ar),
           "S_AUPRC": np.mean(ap), "S_AUPRC_sd": np.std(ap),
           "F_AUROC_est": roc_auc_score(y, s, sample_weight=w), "F_AUPRC_est": average_precision_score(y, s, sample_weight=w)}
    o = np.argsort(-s); cw = np.cumsum(w[o]); yo = y[o]
    for k in ks: out[f"P@{k}_est"] = yo[cw <= k].sum() / k
    return out
