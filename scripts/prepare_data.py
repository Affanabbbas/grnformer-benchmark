import sys, os, pandas as pd
D = sys.argv[1]                      # e.g. mESC_nonspecific_chipseq_tf500
CELL = D.split("_")[0]               # mESC or mHSC-L
R = os.path.expanduser("~/Downloads/GRNformer_eval_resources_v1.0.2")
B = os.path.expanduser("~/Downloads")
out = os.path.expanduser(f"~/grn_benchmark/data/{D}"); os.makedirs(out, exist_ok=True)
S = f"{R}/standardized_benchmark_splits"
tr = pd.read_csv(f"{S}/master_train_splits/master_train_{D}.csv")
va = pd.read_csv(f"{S}/master_val_splits/master_val_{D}.csv")
te = pd.read_csv(f"{S}/master_test_splits/master_test_{D}.csv")
pool = pd.read_csv(f"{R}/Clean_negative_pool/clean_evaluation_pool_all_pairs_{D}.csv")
genes = set()
for df in (tr, va, te, pool): genes |= set(df.TF) | set(df.Target)
expr = pd.read_csv(f"{B}/BEELINE-data/inputs/scRNA-Seq/{CELL}/ExpressionData.csv", index_col=0)
m = {g.upper(): g for g in genes}
expr.index = [m.get(str(g).upper()) for g in expr.index]
expr = expr[expr.index.notnull()]
expr = expr[~expr.index.duplicated()]
expr.to_csv(f"{out}/ExpressionData.csv")
tfs = pd.read_csv(f"{B}/mouse-tfs.csv")
tf_names = [m.get(str(g).upper()) for g in tfs.iloc[:, 0]]
pd.DataFrame({"TF": sorted({t for t in tf_names if t in set(expr.index)})}).to_csv(f"{out}/TFs.csv", index=False)
te[te.Label == 1][["TF", "Target"]].rename(columns={"TF": "Gene1", "Target": "Gene2"}).to_csv(f"{out}/test_positives.csv", index=False)
print(D)
print("  genes in splits:", len(genes), "| matched in expression:", len(expr), "| cells:", expr.shape[1])
print("  train/val/test rows:", len(tr), len(va), len(te), "| test positives:", int((te.Label == 1).sum()))
