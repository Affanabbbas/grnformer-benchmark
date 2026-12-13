#!/usr/bin/env python3
# Runs UGRN (unchanged feature + classifier code) on the paper's exact test pairs.
import os, sys, argparse, numpy as np, pandas as pd
H = os.path.expanduser
sys.path.insert(0, H("~/grn_benchmark/UGRN")); os.chdir(H("~/grn_benchmark/UGRN"))
import transfer_ours as T

R = H("~/Downloads/GRNformer_eval_resources_v1.0.2"); S = f"{R}/standardized_benchmark_splits"
FEAT = H("~/grn_benchmark/UGRN/save_features_bench"); OUT = H("~/grn_benchmark/results/ugrn")
os.makedirs(FEAT, exist_ok=True); os.makedirs(OUT, exist_ok=True)

ap = argparse.ArgumentParser()
ap.add_argument("--sources", nargs="+", default=[f"{n}:{d}" for n in ["STRING", "NonSpecific", "Specific"]
                                                 for d in ["hESC", "hHEP", "mDC", "mHSC-E", "mHSC-GM"]])
ap.add_argument("--targets", nargs="+", required=True)
ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
ap.add_argument("--nneg", type=int, default=5000)
ap.add_argument("--integ_batch_size", type=int, default=8)  # only affects speed/memory, not results
a = ap.parse_args()

args = argparse.Namespace(genelink_root="data/Benchmark Dataset", num_tfs=500, seed=42, train_ratio=0.8,
    val_ratio=0.1, pos_neg_ratio=1.0, feature_type="combined", num_clusters=1, epochs=50,
    integ_batch_size=a.integ_batch_size, grad_bases=[round(0.1 * i, 1) for i in range(41)],
    pert_bases=[2.0] * 10, input_factors=[0.0, 3.3, 6.7, 10.0, 13.3, 16.7, 20.0, 23.3, 26.7, 30.0])
MODES, W, EMB = ["perturbation", "grad"], [0.5, 0.5], 512
dev = T.torch.device("cuda" if T.torch.cuda.is_available() else "cpu")
model, vocab = T.load_my_model("checkpoints/model.pt", dev)

def source_feats(net, ds, m):
    fp = f"{FEAT}/source_{net}_{ds}_{m}.parquet"
    if os.path.exists(fp): return pd.read_parquet(fp)
    df = T.extract_dataset_features(net, ds, args, dev, model, vocab, mode=m)
    ld = T.get_genelink_label_dir(args.genelink_root, net, ds, args.num_tfs)
    id2g = {**T._load_id_name_map(os.path.join(ld, "TF.csv")), **T._load_id_name_map(os.path.join(ld, "Target.csv"))}
    df["TF_name"] = df.TF.map(lambda i: id2g[int(i)].upper()); df["Target_name"] = df.Target.map(lambda i: id2g[int(i)].upper())
    df.to_parquet(fp, index=False); print(f"  [source] {net}-{ds} {m}: {len(df)} pairs", flush=True); return df

def target_feats(N, m):
    fp = f"{FEAT}/target_{N}_{m}_n{a.nneg}.parquet"
    if os.path.exists(fp): return pd.read_parquet(fp)
    te = pd.read_csv(f"{S}/master_test_splits/master_test_{N}.csv")
    pool = pd.read_csv(f"{R}/Clean_negative_pool/clean_evaluation_pool_all_pairs_{N}.csv")
    samp = pool.sample(n=min(a.nneg, len(pool)), random_state=0).assign(Label=0)
    pr = pd.concat([te[["TF", "Target", "Label"]], samp[["TF", "Target", "Label"]]]).drop_duplicates(["TF", "Target"])
    genes = sorted(set(pr.TF) | set(pr.Target)); gi = {g: i for i, g in enumerate(genes)}; id2g = {i: g for g, i in gi.items()}
    all_p = np.stack([pr.TF.map(gi).values, pr.Target.map(gi).values], 1).astype(np.int64)
    all_l = pr.Label.values.astype(np.float32)
    expr = pd.read_csv(H(f"~/grn_benchmark/data/{N}/ExpressionData.csv"), index_col=0)
    orig = (T.get_genelink_label_dir, T.load_genelink_splits, T._load_id_name_map, T.load_expression_matrix)
    T.get_genelink_label_dir = lambda *x, **k: H(f"~/grn_benchmark/data/{N}")
    T.load_genelink_splits = lambda *x, **k: [(all_p, all_l), (None, None), (None, None)]
    T._load_id_name_map = lambda path: id2g
    T.load_expression_matrix = lambda ld: (list(expr.index), expr.values.astype(np.float32))
    try: df = T.extract_dataset_features("TARGET", N, args, dev, model, vocab, mode=m)
    finally: T.get_genelink_label_dir, T.load_genelink_splits, T._load_id_name_map, T.load_expression_matrix = orig
    df["TF_name"] = df.TF.map(id2g); df["Target_name"] = df.Target.map(id2g)
    print(f"  [target] {N} {m}: scored {len(df)} of {len(pr)} pairs (rest not in vocab)", flush=True)
    df.to_parquet(fp, index=False); return df

print("== Phase 1: features ==", flush=True)
src = {m: [source_feats(*s.split(":"), m) for s in a.sources] for m in MODES}
src_pos = set()
for d in src[MODES[0]]: src_pos |= set(zip(d[d.Label == 1].TF_name, d[d.Label == 1].Target_name))
tgt = {N: {m: target_feats(N, m) for m in MODES} for N in a.targets}

print("== Phase 2: train on sources, predict targets ==", flush=True)
for seed in a.seeds:
    T.seed_everything(seed); probs = {N: 0.0 for N in a.targets}
    for m, w in zip(MODES, W):
        tr = pd.concat(src[m], axis=0); tot = len([c for c in tr.columns if c.startswith("feat_")])
        m_emb = T.train_subset(T.get_classifier(EMB).to(dev), tr, dev, 0, EMB, args.epochs)
        m_pert = T.train_subset(T.get_classifier(tot - EMB).to(dev), tr, dev, EMB, tot, args.epochs)
        for N in a.targets:
            l = T.predict_subset(m_emb, tgt[N][m], dev, 0, EMB) + T.predict_subset(m_pert, tgt[N][m], dev, EMB, tot)
            probs[N] = probs[N] + w / (1 + np.exp(-l))
    for N in a.targets:
        d = tgt[N][MODES[0]]
        out = pd.DataFrame({"TF": d.TF_name, "Target": d.Target_name, "Label": d.Label, "score": probs[N]})
        out["in_source_pos"] = [(t, g) in src_pos for t, g in zip(out.TF, out.Target)]
        out.to_csv(f"{OUT}/{N}_s{seed}.csv", index=False)
        tp = out[out.Label == 1]
        print(f"  saved {N} s{seed} | test positives also training positives: {tp.in_source_pos.sum()}/{len(tp)}", flush=True)
print("DONE", flush=True)
