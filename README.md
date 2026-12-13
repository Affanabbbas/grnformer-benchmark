# Benchmarking GRNFormer against recent GRN inference methods

A controlled comparison of **GRNFormer** (Bioinformatics 2026, 42(4):btag144) against
**AutoGERN** (Bioinformatics 2026, 42(4):btag143), **UGRN** (ICML 2026) and **GENIE3**
(PLoS ONE 2010) on the 19 unique BEELINE test splits released with the GRNFormer
manuscript archive.

Every method is reduced to one output — a score per (TF, target) pair — and scored by a
single shared function (`scripts/eval_common.py`). No method is evaluated by its own
built-in metrics.

## Supervision settings (read results in this light)

| Method | What it gets at test time |
| --- | --- |
| GENIE3 | Expression matrix only. No regulatory edges at all. |
| GRNFormer | Expression + TF list. Trained on 5 other cell types, never sees the target. |
| UGRN | Gene identities via a frozen foundation model. Never sees the target cell type. |
| AutoGERN | The target cell type's own labelled training edges. An upper reference, not a like-for-like competitor. |

GENIE3 doubles as the control for the memorisation analysis: because it never sees an
edge, it cannot recognise a TF–target pair from training.

## What the comparison controls for

| Control | How |
| --- | --- |
| Identical test pairs | Released test positives plus a fixed 5,000-negative sample from the clean negative pool, same seed for every method |
| Identical metrics | Sampled AUROC/AUPRC (1:1, 100 bootstraps), full-matrix AUPRC, precision@k, coverage |
| No input leakage | AutoGERN's prior graph rebuilt from training-split positives only; verified 0 validation and 0 test positives present |
| No test-set model selection | AutoGERN patched to select its epoch by validation AUROC rather than test AUROC |
| Unscored pairs counted | Positives a method cannot score count as misses, not dropped |
| Memorisation measured | Test positives that also appear as source-cell-type positives reported separately, with GENIE3 as the no-memorisation control |
| Outlier-robust aggregates | Medians and an n>=50-positives subset reported alongside means; one 12-positive split distorts means |

## Layout

    scripts/     data preparation, per-method runners and scorers, tables, figures
    patches/     patch scripts applied to third-party code (originals not edited in place)
    results/     per-pair predictions, summary tables, figures
    env/         conda environments, one per method

## External data

| Resource | Source |
| --- | --- |
| Splits and clean negative pools | GRNFormer v1.0.2, doi.org/10.5281/zenodo.18868395 |
| BEELINE expression and networks | zenodo.org/records/3701939 |
| GRNFormer code and checkpoint | github.com/BioinfoMachineLearning/GRNformer |
| AutoGERN | github.com/JChander/AutoGERN (doi.org/10.5281/zenodo.18659807) |
| UGRN | github.com/simpleshinobu/UGRN |

Scripts expect the GRNFormer archive and BEELINE data under `~/Downloads/` and a working
directory at `~/grn_benchmark/`; adjust the `H(...)` paths at the top of each script otherwise.

## Reproducing

Environments:

    for e in grnformer autogern ugrn genie3; do conda env create -f env/$e.yml; done

Prepare per-split inputs (matches gene symbols case-insensitively, since split files are
uppercase and BEELINE matrices mixed case, and renames `TF,Target` to the `Gene1,Gene2`
headers GRNFormer expects):

    python scripts/prepare_data.py <SPLIT_NAME>

Run the methods:

    bash scripts/run_grnformer_all.sh
    bash scripts/run_autogern_sets.sh 5000 <SPLIT> ...
    python scripts/ugrn_driver.py --targets <SPLIT> ...
    bash scripts/run_genie3_all.sh

Tables and figures:

    python scripts/final_table.py     # main comparison -> results/final_table.csv
    python scripts/extra_checks.py    # memorisation analysis + Wilcoxon tests
    python scripts/make_figures.py    # figures 1-3
    python scripts/check_estimator.py # validates the sampled full-AUPRC estimator

`results/predictions/` holds the scored pairs for every method, split and seed, so all
tables and figures regenerate without re-running any model.

## Notes on third-party code

Modifications are applied by the scripts in `patches/`, never by editing vendored source.

| Method | Issue | Resolution |
| --- | --- | --- |
| GRNFormer | none | ran as released |
| AutoGERN | `models_intra`, `searchspace_diffpool` imported but absent from GitHub and Zenodo v1.0 | import shims to the present `models` / `searchspace` modules |
| AutoGERN | circular import in `models.py` | replaced an unused wildcard import with the one function needed |
| AutoGERN | `torch.eye` on CPU indexed by a CUDA tensor | added `device=batch.device` |
| AutoGERN | epoch selected by test AUROC; dataloader shuffling misaligns saved predictions | select by validation AUROC; `shuffle=False` for val/test |
| UGRN | `torchtext` dependency (unmaintained, downgrades PyTorch); `_build_vocab_from_iterator` undefined | pure-Python replacement for `GeneVocab` |
| GENIE3 | no maintained Python package installing cleanly against current PyTorch/dask | reimplemented per Huynh-Thu et al. 2010: scikit-learn ExtraTrees, 500 estimators, sqrt max_features, targets scaled to unit variance, all genes as candidate regulators |

Only the AutoGERN epoch-selection and shuffling changes affect reported numbers. No model
architecture or hyperparameter was changed.

## Known limitations

- AutoGERN exhausted a 6 GB GPU on the 6 dense cell-type-specific splits; its averages
  cover the 13 sparser splits only.
- Full-matrix metrics estimated from 5,000 weighted negatives, validated against
  GRNFormer's exactly computable values (0.0039 estimated vs 0.0039 exact).
- Splits are not fully independent (500/1000 variants share genes), so Wilcoxon p-values
  are directional rather than exact.
- One split (mHSC-L STRING 500) has 12 positives and distorts means; medians and an
  n>=50 subset are reported alongside.
- All runs on one laptop: RTX 3060 6 GB, 22 GB RAM, 8 cores.
