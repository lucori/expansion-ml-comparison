# expansion-ml-comparison

Five machine learning methods, nine ADME and physicochemical endpoints, 25
replicate models each, all scored on the same held-out test set.

The question is whether a graph neural network earns its keep against a
fingerprint baseline. The short answer is that a plain graph network does not.
What makes it win is pre-training or multi-task transfer, and which of the two
helps depends on how much data the endpoint has.

![Tukey HSD on R squared](results/figures/tukey_r2.png)

Each bar is one method's mean over 25 folds, with a confidence interval widened
to cover every pairwise comparison at once. Blue is the best mean, and the dashed
lines mark its interval. Grey overlaps the blue interval, so the difference does
not survive the correction. Red clears it and is worse. Overlapping bars mean
what they look like they mean, which is the point of correcting first.

The bar colours and the `best` / `tied` / `worse` chips in the tables come from
two different rules. The plot asks whether a method's interval overlaps the
reference method's. The chips read the pairwise `reject` flag. The two agree
exactly when every method contributes the same number of folds, and they can
drift apart when it does not. `make_tukey_plot` refuses to draw an unbalanced
panel for that reason.

## What was compared

| Method | Description | Tasks |
| --- | --- | --- |
| `lgbm` | LightGBM on Morgan count fingerprints, radius 2, 2048 bits | one model per endpoint |
| `chemprop_st` | ChemProp D-MPNN trained from scratch | one model per endpoint |
| `chemprop` | the same D-MPNN, trained from scratch | one model per assay family |
| `chemeleon` | the same D-MPNN, message passing initialised from CheMeleon | one model per assay family |
| `megacl` | MEGA-CL, fine-tuned from the authors' pre-trained checkpoint | one model per endpoint |

The three assay families are physicochemical and tissue binding (LogD, LogS,
MPPB, MBPB, MGMB), microsomal stability (HLM, MLM), and Caco-2 permeability
(Papp A to B, efflux ratio).

## Headline result

Tukey HSD over 25 folds, counted across every endpoint and metric combination.
Twenty-seven combinations in total, from nine endpoints and three metrics.

| Method | Best | Tied with best | Worse |
| --- | ---: | ---: | ---: |
| ChemProp + CheMeleon | 23 | 1 | 3 |
| ChemProp single-task | 3 | 1 | 23 |
| ChemProp multi-task | 1 | 3 | 23 |
| LightGBM + Morgan | 0 | 3 | 24 |
| MEGA-CL | 0 | 0 | 27 |

CheMeleon takes 23 of 27. The exception is worth more than the tally. On LogD,
the endpoint with the most measurements, single-task ChemProp beats it on all
three metrics. Given enough data, the model learns a better representation than
the one it would have been handed.

MEGA-CL is best on nothing and tied with the best on nothing. Pre-training on
100 million molecules is not by itself worth anything here. The benefit belongs
to a particular pre-trained model, not to pre-training as an idea.

## Evaluation protocol

The `ds` column of the data file fixes a train and test split. The 25 replicates
come from five repeats of a five-fold `GroupKFold` over the training molecules,
grouped by `cluster`. Each fold fits on four fifths of the training set,
early-stops on the held-out fifth, and is scored on the same untouched test set.

Every method sees identical molecules in every fold. A difference in the metrics
is a difference in the method.

Statistics follow the approach in [Even More Thoughts on ML Method
Comparisons](https://practicalcheminformatics.blogspot.com/2025/03/even-more-thoughts-on-ml-method.html).
Fold-level distributions, Tukey HSD corrected for multiple comparisons, and
paired tests using the folds as the pairing. There are no bold maxima.

## Data

`expansion_log_scaled.csv` holds 7,608 molecules, 5,326 train and 2,282 test.

The measurements come from the [OpenADMET-ExpansionRx Blind
Challenge](https://huggingface.co/datasets/openadmet/openadmet-expansionrx-challenge-data),
contributed by Expansion Therapeutics and released by OpenADMET under CC BY 4.0.
The molecules come from real drug discovery campaigns on RNA-mediated diseases.

Two changes were made to the released data.

1. Every endpoint was put on a `log10(x + 1)` scale. `LogD` is already a log
   quantity and was passed through unchanged. `LogS` and `LOG_Caco_AB` carry a
   further `-6`, which moves them from µM and 10⁻⁶ cm/s into molar and cm/s.
   That shift is a constant and cancels in MAE, R² and Spearman ρ.

   The `+1` is there because six of the nine endpoints report zeros, which
   plain `log10` cannot take. There are 179 of them in `LOG_HLM`, 156 in
   `LOG_MLM`, and fewer than a dozen apiece in the other four.

   Read MAE with the `+1` in mind. The transform is nearly linear below x = 1
   and only properly logarithmic above about x = 10, and a lot of this data sits
   in the flat part, from 3% of MLM values below 1 up to 22% of MBPB. A
   five-fold difference in free fraction is worth 0.67 units between 10% and 50%
   unbound, but only 0.14 units between 0.1% and 0.5%. All five methods share
   the target, so the comparison is unaffected, but an MAE of 0.175 is not a
   clean 1.5-fold error.
2. A `cluster` column was added, giving 651 chemical clusters.

The clusters group the cross-validation folds so that no molecule family
straddles the fit and validation boundary. They come from BitBIRCH-Lean at its
default settings. The threshold is estimated from the data rather than chosen by
hand. `00_cluster.py --check` recomputes the labels from the SMILES and confirms
they match the stored column, adjusted Rand index 1.0.

| Column | Meaning | Units before the log transform |
| --- | --- | --- |
| `LogD` | distribution coefficient | already log scale |
| `LogS` | kinetic aqueous solubility (KSOL) | µM |
| `LOG_HLM` | human liver microsomal CLint | mL/min/kg |
| `LOG_MLM` | mouse liver microsomal CLint | mL/min/kg |
| `LOG_Caco_AB` | Caco-2 permeability, apical to basolateral | 10⁻⁶ cm/s |
| `LOG_Caco_Efflux` | Caco-2 efflux ratio | unitless |
| `LOG_MPPB` | mouse plasma protein binding | percent unbound |
| `LOG_MBPB` | mouse brain protein binding | percent unbound |
| `LOG_MGMB` | mouse gastrocnemius muscle binding | percent unbound |

Endpoint columns are sparse. Each one is populated only for the molecules that
have a measurement for that assay, from 431 rows for `LOG_MGMB` up to 7,309 for
`LogD`.

## Reproducing the analysis

### From the stored predictions, about a minute

Every prediction from all 825 models is in `results/predictions_all.parquet`,
1,342,250 rows. The figures, tables, and report rebuild from it without
retraining anything.

```bash
pip install -r requirements.txt
python 04_collect_metrics.py     # predictions -> results/fold_metrics.csv
python 05_report.py              # Tukey plots, paired plots, boxplots, tables
python 06_build_page.py          # results/report.html
python 07_spearman_table_image.py --all
```

### From scratch

```bash
python 00_cluster.py --check          # confirm the cluster column
python 01_make_folds.py               # multi-task fold files
python 01b_make_single_task_folds.py  # single-task fold files
python 02_run_lightgbm.py             # 225 fits, minutes
python 03_run_chemprop.py             # 150 runs, about 20 hours
python 08_run_megacl.py               # 225 runs, see below
```

Each script skips any fold whose prediction file already exists, so all of them
can be stopped and restarted. Use `--endpoint`, `--repeat`, and `--fold` to run
a subset.

Timings are from an M-series Mac for LightGBM and ChemProp, and from an RTX 5070
Ti for MEGA-CL.

### Reproducing the MEGA-CL arm

`08_run_megacl.py` does not vendor MEGA-CL. Clone
[KeduJin/MEGA-CL](https://github.com/KeduJin/MEGA-CL), which now ships
`checkpoints/model_best.pth`, and point `MEGACL_HOME` at it.

```bash
export MEGACL_HOME=~/software/MEGA-CL
python 08_run_megacl.py --gpu 0
```

The script keeps the authors' trainer, optimizer, 100-epoch schedule, and
best-validation checkpoint selection. Only the split is overridden, so MEGA-CL
reads the same folds as everything else. It asserts on every run that 121 of the
129 checkpoint tensors load. `strict=False` would otherwise turn the arm into the
same architecture trained from scratch, without saying so.

This arm needs CUDA and took 21 hours 32 minutes on an RTX 5070 Ti. Running
several fine-tuning processes at once made it slower, not faster. The model is
small enough to be launch-latency bound, and without CUDA MPS the processes
time-slice the GPU. One process at a time is the right call.

## Files

| Path | What it is |
| --- | --- |
| `config.py` | paths, columns, endpoint groups, method definitions, CV settings |
| `00_cluster.py` | recomputes the `cluster` column from the SMILES |
| `01_make_folds.py`, `01b_make_single_task_folds.py` | fold assignment and per-fold input files |
| `02_run_lightgbm.py` | the LightGBM arm |
| `03_run_chemprop.py` | the three ChemProp arms, including CheMeleon |
| `08_run_megacl.py` | the MEGA-CL arm |
| `04_collect_metrics.py` | predictions to per-fold R², Spearman ρ, and MAE |
| `05_report.py` | Tukey plots, paired plots, boxplots, summary tables |
| `06_build_page.py` | the standalone HTML report |
| `07_spearman_table_image.py` | metric tables as images |
| `model_comparison.py` | Tukey helpers |
| `PROMPTS.md` | the prompts this analysis was built from |
| `results/fold_metrics.csv` | 1,125 rows, one per endpoint, method, repeat, and fold |
| `results/predictions_all.parquet` | every retained prediction |
| `results/tables/` | summary and head-to-head tables |

Every script here was written by Claude Code from the 17 prompts in
[PROMPTS.md](PROMPTS.md). That file lists them in order, with what each one
changed.

`data/`, `folds/`, and `predictions/` are not tracked. They add up to roughly
350 MB and every one of them is rebuilt by the scripts above.

## References

1. Graff, D. E.; Morgan, N. K.; Burns, J. W.; et al. Chemprop v2: An Efficient,
   Modular Machine Learning Package for Chemical Property Prediction.
   *J. Chem. Inf. Model.* 2026, 66 (1), 28-33.
   [doi:10.1021/acs.jcim.5c02332](https://doi.org/10.1021/acs.jcim.5c02332)
2. Burns, J. W.; Zalte, A. S.; Abreu, C. R. A.; et al. Deep Learning Foundation
   Models for Low-Data Regimes from Classical Molecular Descriptors.
   *J. Chem. Inf. Model.* 2026, articles ASAP.
   [doi:10.1021/acs.jcim.6c01546](https://doi.org/10.1021/acs.jcim.6c01546).
   Introduces CheMeleon. Preprint at
   [arXiv:2506.15792](https://arxiv.org/abs/2506.15792).
3. Jin, T.; Jin, K.; Li, Y.; et al. MEGA-CL: A Molecular Foundation Model for
   Generalizable ADMET Prediction through Graph External Attention and
   Contrastive Learning. Preprint, 2026.
   [arXiv:2607.24314](https://arxiv.org/abs/2607.24314)
4. Ash, J. R.; Wognum, C.; Rodríguez-Pérez, R.; et al. Practically Significant
   Method Comparison Protocols for Machine Learning in Small Molecule Drug
   Discovery. *J. Chem. Inf. Model.* 2025, 65 (18), 9398-9411.
   [doi:10.1021/acs.jcim.5c01609](https://doi.org/10.1021/acs.jcim.5c01609)
5. BitBIRCH-Lean, the clustering used for the `cluster` column.
   [github.com/mqcomplab/bblean](https://github.com/mqcomplab/bblean)

## Citing the data

Please credit Expansion Therapeutics for releasing the measurements and
OpenADMET for running the challenge.

> OpenADMET-ExpansionRx Blind Challenge data set.
> `openadmet/openadmet-expansionrx-challenge-data`, CC BY 4.0.
> [doi:10.57967/hf/9687](https://doi.org/10.57967/hf/9687)

## License

Code is MIT. The bundled data file is CC BY 4.0 and stays that way. See
[LICENSE](LICENSE).
