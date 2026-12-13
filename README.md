# Benchmarking GRNFormer against recent GRN inference methods

How well does GRNFormer actually do against the current field, once every method is
measured the same way?

This repository benchmarks **GRNFormer** (Bioinformatics 2026, 42(4):btag144) against
**AutoGERN** (Bioinformatics 2026, 42(4):btag143), **UGRN** (ICML 2026) and **GENIE3**
(PLoS ONE 2010) on the 19 unique BEELINE test splits released with the GRNFormer
manuscript archive. Every method is reduced to a single output — a score for each
(TF, target) pair — and graded by one shared function. None is evaluated by its own
built-in metrics, and none is allowed a protocol advantage the others don't get.

## What it found

GRNFormer is the strongest method that needs no labelled edges from the target cell
type, and its advantage survives every control applied here.

| Mean over 19 splits | Sampled AUROC | Full AUPRC (median) |
| --- | --- | --- |
| GRNFormer | **0.884** | **0.0117** |
| UGRN | 0.767 | 0.0060 |
| UGRN, memorised pairs removed | 0.655 | 0.0002 |
| GENIE3 | 0.639 | 0.0017 |

AutoGERN, which trains on the target cell type's own labelled edges, reaches 0.971
median sampled AUROC on the 13 splits it could run — a useful upper reference rather
than a like-for-like competitor.

![Main comparison](results/figures/fig1_main_comparison.png)

**GRNFormer reproduces exactly.** Sampled AUROC 0.963 against the published 0.965 on
mESC non-specific ChIP-seq TF+500, from the released checkpoint and evaluation
resources. Neither 2026 comparison method ran without code fixes.

**It beats both label-free methods on every split.** Higher than GENIE3 on 19 of 19
(paired Wilcoxon p = 3.8e-6) and higher than UGRN on 19 of 19 (p = 2.7e-4).

**Stripped of memorised pairs, UGRN is indistinguishable from a 2010 random forest.**
Because the reference networks are not cell-type-specific, many test positives also
appear in UGRN's source data — up to 563 of 1,434 on one split. Removing them costs
UGRN 0.140 AUROC and leaves it at 0.655, against GENIE3's 0.639 (p = 0.62).

![Memorisation effect](results/figures/fig3_overlap_effect.png)

**GRNFormer shows no sign of the same effect.** Its drop under that test is 0.038 —
matching GENIE3's 0.037, and GENIE3 sees no edges at all, so it cannot recognise a pair
from training. Whatever GRNFormer gains on conserved edges is what any method gains from
those edges simply being easier.

**Balanced evaluation flatters everyone.** Sampled AUROC spans 0.51 to 0.99, while
full-matrix AUPRC stays under 0.05 on almost every split and median top-10 precision is
zero for every method but AutoGERN. The two views also disagree: GRNFormer leads GENIE3
on AUROC 19 times out of 19, yet the same comparison on full AUPRC is a statistical tie
(p = 0.10). Report one metric and you can tell either story.

![Sampled vs realistic](results/figures/fig2_sampled_vs_full.png)

## How the comparison is set up

What each method gets at test time decides how its score should be read:

| Method | Input | Target-cell-type labels? |
| --- | --- | --- |
| GENIE3 | Expression matrix only | None at all — no edges whatsoever |
| GRNFormer | Expression + TF list | No; trained on 5 other cell types |
| UGRN | Gene identities via a frozen foundation model | No |
| AutoGERN | Expression + prior regulatory graph | Yes |

GENIE3 earns its place twice over: as a performance floor, and as the control for the
memorisation analysis. Having never seen a regulatory edge, it cannot have memorised one.

Five things are held constant or corrected so the numbers mean the same thing for each
method. Every method sees the same test positives and the same fixed 5,000-negative
sample from the clean pool. AutoGERN's prior graph is rebuilt from training-split
positives only, verified to contain zero validation and zero test positives. AutoGERN's
released code selects its reported epoch by test AUROC, which is patched to validation
AUROC. Positives a method cannot score count as misses rather than being dropped, since
dropping them rewards a method for declining hard cases. And because one split has only
12 positives and swings any mean it touches, medians and an n>=50 subset are reported
alongside.

Full-matrix metrics are estimated from 5,000 weighted negatives rather than all ~250,000,
which is infeasible for the pairwise methods. The estimator was validated against
GRNFormer, where the exact value is computable: 0.0039 estimated against 0.0039 exact.

## Reproducing

External data:

| Resource | Source |
| --- | --- |
| Splits and clean negative pools | GRNFormer v1.0.2, doi.org/10.5281/zenodo.18868395 |
| BEELINE expression and networks | zenodo.org/records/3701939 |
| GRNFormer code and checkpoint | github.com/BioinfoMachineLearning/GRNformer |
| AutoGERN | github.com/JChander/AutoGERN (doi.org/10.5281/zenodo.18659807) |
| UGRN | github.com/simpleshinobu/UGRN |

Scripts expect the GRNFormer archive and BEELINE data under `~/Downloads/` and a working
directory at `~/grn_benchmark/`; adjust the `H(...)` paths at the top of each script
otherwise.

```bash
for e in grnformer autogern ugrn genie3; do conda env create -f env/$e.yml; done

python scripts/prepare_data.py <SPLIT_NAME>     # case-insensitive gene matching, column renames

bash scripts/run_grnformer_all.sh
bash scripts/run_autogern_sets.sh 5000 <SPLIT> ...
python scripts/ugrn_driver.py --targets <SPLIT> ...
bash scripts/run_genie3_all.sh

python scripts/final_table.py     # main comparison -> results/final_table.csv
python scripts/extra_checks.py    # memorisation analysis + Wilcoxon tests
python scripts/make_figures.py    # figures 1-3
python scripts/check_estimator.py # validates the full-AUPRC estimator
```

`results/predictions/` holds the scored pairs for every method, split and seed, so every
table and figure regenerates without re-running a single model.

## Getting the other methods to run

GRNFormer ran from its archived release unchanged. The others did not, and the fixes are
applied by scripts in `patches/` rather than by editing vendored source.

AutoGERN's released code — on both GitHub and Zenodo v1.0 — imports two modules that are
absent from the distribution (`models_intra`, `searchspace_diffpool`); these are shimmed
to the `models` and `searchspace` modules that are present. It also has a circular import
in `models.py`, resolved by replacing an unused wildcard import with the single function
it needed, and a `torch.eye` call that builds on CPU and is indexed with a CUDA tensor,
fixed with `device=batch.device`.

UGRN depends on `torchtext`, which is unmaintained and would downgrade PyTorch; its
`GeneVocab` class is replaced with a pure-Python equivalent. The original also calls a
`_build_vocab_from_iterator` that is not defined anywhere in the package.

GENIE3 has no maintained Python package that installs cleanly against current PyTorch and
dask, so it is reimplemented following Huynh-Thu et al. (2010): scikit-learn ExtraTrees,
500 estimators, sqrt max_features, targets scaled to unit variance, all genes as
candidate regulators. The last choice matters — only 9-17% of clean-pool pairs have a
transcription factor as their source gene, so a TF-restricted run would have scored
nearly every positive and almost no negative.

Of all these, only the AutoGERN epoch-selection and dataloader-shuffling changes affect
reported numbers. No model architecture or hyperparameter was altered.

## Limitations

- AutoGERN exhausted a 6 GB GPU on the 6 dense cell-type-specific splits, so its averages
  cover only the 13 sparser ones.
- AttentionGRN (Briefings in Bioinformatics 2025) was dropped under a one-day-per-method
  budget, leaving two recent deep-learning methods rather than three.
- The splits are not fully independent — the 500 and 1000 variants share genes and
  reference networks — so the Wilcoxon p-values are directional rather than exact.
- Only mESC and mHSC-L are testable from the released splits, so cross-species
  generalisation is untested here.
- Everything ran on one laptop: RTX 3060 6 GB, 22 GB RAM, 8 cores.
