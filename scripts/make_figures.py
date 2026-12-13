import os, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.expanduser; R = H("~/grn_benchmark/results"); F = f"{R}/figures"; os.makedirs(F, exist_ok=True)
df = pd.read_csv(f"{R}/final_table.csv"); ov = pd.read_csv(f"{R}/overlap_check.csv")
C = {"GRNFormer":"#257de0","AutoGERN":"#f47230","UGRN":"#00b894","GENIE3":"#f2a600"}
MK = {"GRNFormer":"o","AutoGERN":"s","UGRN":"^","GENIE3":"D"}
TXT, SUB, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size":9,"axes.edgecolor":SUB,"axes.labelcolor":TXT,"xtick.color":SUB,
                     "ytick.color":SUB,"axes.spines.top":False,"axes.spines.right":False})
rng = np.random.default_rng(0)
def style(ax): ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
def dots(ax,i,v): ax.scatter(i+rng.uniform(-0.17,0.17,len(v)), v, s=11, color=TXT, alpha=0.55, zorder=3, lw=0)

# Fig 1 — four methods, 13 splits all completed, bars = median
c = df.dropna(subset=["AG_S_AUROC","UG_S_AUROC","G3_S_AUROC"])
bars = [("GRNFormer","GF",C["GRNFormer"],None),("AutoGERN","AG",C["AutoGERN"],None),
        ("GENIE3","G3",C["GENIE3"],None),("UGRN","UG",C["UGRN"],None),
        ("UGRN\n(no overlap)","UGnoOv",C["UGRN"],"////")]
panels=[("S_AUROC","Sampled AUROC (1:1)"),("F_AUPRC_est","Full AUPRC (all negatives)"),("P@10_est","Precision of top 10")]
fig, axs = plt.subplots(1,3, figsize=(11,3.8))
for ax,(m,t) in zip(axs,panels):
    top = max(c[f"{k}_{m}"].max() for _,k,_,_ in bars)
    for i,(lab,k,col,hatch) in enumerate(bars):
        v = c[f"{k}_{m}"]
        ax.bar(i, v.median(), width=0.62, color=col if not hatch else "white", edgecolor=col, hatch=hatch, lw=1.2)
        dots(ax,i,v)
        ax.text(i, top*1.06 if m!="S_AUROC" else 1.035, f"{v.median():.3f}", ha="center", fontsize=8, color=TXT)
    ax.set_xticks(range(len(bars))); ax.set_xticklabels([b[0] for b in bars], fontsize=7.5)
    ax.set_title(t, fontsize=10, color=TXT, pad=12); style(ax)
    ax.set_ylim(0.4,1.08) if m=="S_AUROC" else ax.set_ylim(0, top*1.18)
fig.suptitle(f"Median performance over the {len(c)} splits all methods completed (dots: individual splits)", fontsize=10, color=TXT)
fig.text(0.5,-0.04,"AutoGERN trains on labelled edges of the test cell type; GRNFormer, UGRN and GENIE3 do not. GENIE3 uses no edges at all.\n"
         "Medians shown because one split (mHSC-L STRING 500, 12 positives) distorts the mean; median top-10 precision is 0 for every method but AutoGERN.\n'No overlap' removes test positives seen in UGRN training.",
         ha="center", fontsize=7.5, color=SUB)
fig.tight_layout(); fig.savefig(f"{F}/fig1_main_comparison.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# Fig 2 — sampled vs full, four methods, shape + colour
fig, ax = plt.subplots(figsize=(5.6,4.0))
for lab,k in [("GRNFormer","GF"),("AutoGERN","AG"),("GENIE3","G3"),("UGRN","UG")]:
    d = df.dropna(subset=[f"{k}_S_AUROC"])
    ax.scatter(d[f"{k}_S_AUROC"], d[f"{k}_F_AUPRC_est"].clip(lower=1e-4), s=42, color=C[lab],
               marker=MK[lab], edgecolor="white", lw=1.2, label=lab, zorder=3)
ax.set_yscale("log"); ax.set_xlabel("Sampled AUROC (1 negative per positive)")
ax.set_ylabel("Full AUPRC (all ~250k negatives, log scale)")
ax.set_title("Each split: balanced-test score vs realistic score", fontsize=10, color=TXT)
ax.legend(frameon=False, fontsize=8, loc="upper left"); style(ax); ax.xaxis.grid(True, color=GRID, lw=0.8)
fig.text(0.5,-0.04,"Sampled AUROC spans 0.5-0.99 while full AUPRC stays below 0.05 for almost every split and method.\n"
         "The two metrics rank methods differently: GRNFormer leads GENIE3 on AUROC 19/19 but not significantly on full AUPRC.",
         ha="center", fontsize=7.5, color=SUB)
fig.tight_layout(); fig.savefig(f"{F}/fig2_sampled_vs_full.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# Fig 3 — overlap effect, ordered by size of drop
o = ov[ov.dataset!="mHSC-L_string_500"].dropna(subset=["AG_all","G3_all"])
order = [("GENIE3","G3"),("AutoGERN","AG"),("GRNFormer","GF"),("UGRN","UG")]
fig, ax = plt.subplots(figsize=(5.2,3.8)); means={}
for i,(lab,k) in enumerate(order):
    d = o[f"{k}_all"]-o[f"{k}_noOv"]; means[lab]=d.mean()
    ax.bar(i, d.mean(), width=0.55, color=C[lab], alpha=0.85); dots(ax,i,d)
top = max((o[f"{k}_all"]-o[f"{k}_noOv"]).max() for _,k in order)
for i,(lab,_) in enumerate(order): ax.text(i, top*1.08, f"{means[lab]:.3f}", ha="center", fontsize=8, color=TXT)
ax.set_ylim(min(0,(o["AG_all"]-o["AG_noOv"]).min())-0.01, top*1.24)
ax.axhline(0,color=SUB,lw=0.8); ax.set_xticks(range(4)); ax.set_xticklabels([l for l,_ in order], fontsize=8.5)
ax.set_ylabel("Drop in sampled AUROC"); ax.set_title("Effect of removing test pairs seen in UGRN's training data", fontsize=10, color=TXT, pad=10); style(ax)
fig.text(0.5,-0.05,f"Same {len(o)} splits for all methods (dots). GENIE3 uses no edges at all and cannot memorise pairs, so its drop\n"
         "measures how much easier these conserved edges intrinsically are. GRNFormer matches it; UGRN is ~4x higher.",
         ha="center", fontsize=7.5, color=SUB)
fig.tight_layout(); fig.savefig(f"{F}/fig3_overlap_effect.png", dpi=300, bbox_inches="tight"); plt.close(fig)
print("fig1 splits:", len(c), "| fig3 splits:", len(o), "| fig3 means:", {k: round(v,3) for k,v in means.items()})
