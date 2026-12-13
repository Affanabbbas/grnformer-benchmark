import sys, os, pandas as pd
N = sys.argv[1]; NNEG = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
H = os.path.expanduser
R = H("~/Downloads/GRNformer_eval_resources_v1.0.2"); S = f"{R}/standardized_benchmark_splits"
A = H("~/grn_benchmark/AutoGERN_zenodo/JChander-AutoGERN-1332656")
out = f"{A}/data/link_prediction/{N}"; os.makedirs(out, exist_ok=True); os.makedirs(f"{A}/log/{N}", exist_ok=True)
expr = pd.read_csv(H(f"~/grn_benchmark/data/{N}/ExpressionData.csv"), index_col=0)
expr.to_csv(f"{out}/ExpressionData.csv")
idx = {g: i for i, g in enumerate(expr.index)}
keep = lambda d: d[d.TF.isin(idx) & d.Target.isin(idx)].reset_index(drop=True)
conv = lambda d: pd.DataFrame({"TF": d.TF.map(idx), "Target": d.Target.map(idx), "Label": d.Label.astype(int)})
tr = keep(pd.read_csv(f"{S}/master_train_splits/master_train_{N}.csv"))
va = keep(pd.read_csv(f"{S}/master_val_splits/master_val_{N}.csv"))
te = keep(pd.read_csv(f"{S}/master_test_splits/master_test_{N}.csv"))
pool = keep(pd.read_csv(f"{R}/Clean_negative_pool/clean_evaluation_pool_all_pairs_{N}.csv"))
samp = pool.sample(n=min(NNEG, len(pool)), random_state=0).assign(Label=0, source="pool_sample")
test = pd.concat([samp, te.assign(source="master_test")]).drop_duplicates(["TF", "Target"]).reset_index(drop=True)
conv(tr).to_csv(f"{out}/Train_set.csv"); conv(va).to_csv(f"{out}/Validation_set.csv"); conv(test).to_csv(f"{out}/Test_set.csv")
test[["TF", "Target", "Label", "source"]].to_csv(f"{out}/test_meta.csv", index=False)
trp = tr[tr.Label == 1]
pd.DataFrame({"Gene1": trp.TF, "Gene2": trp.Target, "Score": 1}).to_csv(f"{out}/network.csv", index=False)
open(f"{out}/pool_info.txt", "w").write(f"{len(pool)} {len(samp)}\n")
net = set(zip(trp.TF, trp.Target))
leak = lambda d: len(set(zip(d[d.Label == 1].TF, d[d.Label == 1].Target)) & net)
print(f"{N}: genes={len(idx)} train={len(tr)} val={len(va)} test={len(test)} (test pos={int((te.Label==1).sum())}, pool sample={len(samp)} of {len(pool)})")
print(f"  network edges={len(net)} | val positives in network={leak(va)} | test positives in network={leak(te)}  <- both must be 0")
