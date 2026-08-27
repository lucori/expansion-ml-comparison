"""Shared configuration for the 5x5 cross-validated method comparison.

Six modelling approaches are compared on the nine endpoints in
`expansion_log_scaled.csv`:

  lgbm         LightGBM regression on Morgan count fingerprints, one model per endpoint
  chemprop_st  the same D-MPNN from scratch, one model per endpoint
  chemprop     multitask D-MPNN, message passing initialised from scratch
  chemeleon    the same multitask D-MPNN, message passing initialised from the
               CheMeleon foundation model (Burns et al., J. Chem. Inf. Model. 2026,
               doi:10.1021/acs.jcim.6c01546)
  megacl       MEGA-CL fine-tuned from the authors' checkpoint (arXiv 2607.24314)
  monroe       Monroe's frozen encoder plus TabPFN in context, nothing trained
               downstream (arXiv 2608.18982)
  moljepa      Mol-JEPA's frozen multimodal encoder plus TabICL, likewise nothing
               trained downstream (arXiv 2608.22642)

The chemprop side of the pipeline follows the setup in
~/software/applicability/UNIQUE/scripts/config.py: the same endpoint groups, the
same hyperparameters, the same accelerator choice, and the same cluster-aware
handling of the validation split.

Evaluation protocol
-------------------
The `ds` column of the raw file fixes a train/test split. The 25 replicate models
per method come from 5 repeats of 5-fold `GroupKFold` over the `ds == 'train'`
molecules, grouped by `cluster`: four fifths are the training set, the held-out
fifth is the validation set used for early stopping, and every model is scored on
the *same* held-out `ds == 'test'` molecules. Every method sees identical
molecules in every fold, so a difference in the metrics is a difference in the
method.
"""

from pathlib import Path

# --- paths ---------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent

RAW_CSV = PROJECT_DIR / "expansion_log_scaled.csv"

DATA_DIR = PROJECT_DIR / "data"
FOLD_DIR = PROJECT_DIR / "folds"
PRED_DIR = PROJECT_DIR / "predictions"
RESULTS_DIR = PROJECT_DIR / "results"
LOG_DIR = PROJECT_DIR / "logs"
SCRATCH_DIR = PROJECT_DIR / "scratch"  # chemprop model dirs, deleted after use

FIGURE_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"
# Control runs that are not methods in the comparison. Kept out of PRED_DIR so
# 04_collect_metrics.py does not sweep them into the figures.
SENSITIVITY_DIR = RESULTS_DIR / "sensitivity"

# The cleaned data set: the raw file minus unparseable SMILES and rows with no
# measured endpoint, with the fold assignments joined on. Written by step 1.
MASTER_CSV = DATA_DIR / "master.csv"
FOLD_CSV = FOLD_DIR / "fold_assignments.csv"
FINGERPRINT_NPY = DATA_DIR / "morgan_counts.npy"
# One 720-d Monroe embedding per molecule, in master.csv row order. Computed once
# by 09_run_monroe.py --embed and reused by all 225 of its folds.
MONROE_NPZ = DATA_DIR / "monroe_embeddings.npz"
# One 512-d Mol-JEPA CLS token per molecule, same convention.
MOLJEPA_NPZ = DATA_DIR / "moljepa_embeddings.npz"

PREDICTIONS_PARQUET = RESULTS_DIR / "predictions_all.parquet"
FOLD_METRICS_CSV = RESULTS_DIR / "fold_metrics.csv"

# --- data columns --------------------------------------------------------
SMILES_COL = "SMILES"
ID_COL = "Name"
SET_COL = "ds"           # 'train' / 'test' in the raw file
CLUSTER_COL = "cluster"  # groups the CV folds and the validation split
SPLIT_COL = "split"      # 'train' / 'val' / 'test' -- consumed by chemprop

# --- endpoints -----------------------------------------------------------
# Every endpoint, in data set order. Used for reporting and for the LightGBM
# models, which are single-task.
TARGET_COLS = [
    "LogD",
    "LogS",
    "LOG_HLM",
    "LOG_MLM",
    "LOG_Caco_AB",
    "LOG_Caco_Efflux",
    "LOG_MPPB",
    "LOG_MBPB",
    "LOG_MGMB",
]

# The chemprop models are multitask over *related* endpoints, three assay
# families, as in the UNIQUE pipeline. Grouping this way keeps multitask transfer
# where it is plausible (human and mouse microsomal stability; Caco-2 permeability
# and efflux) without forcing unrelated endpoints through shared weights.
TARGET_GROUPS = {
    "physchem_binding": ["LogD", "LogS", "LOG_MPPB", "LOG_MBPB", "LOG_MGMB"],
    "metabolism": ["LOG_HLM", "LOG_MLM"],
    "permeability": ["LOG_Caco_AB", "LOG_Caco_Efflux"],
}

GROUPS = list(TARGET_GROUPS)
GROUP_OF = {target: group for group, targets in TARGET_GROUPS.items() for target in targets}

assert sorted(GROUP_OF) == sorted(TARGET_COLS), "TARGET_GROUPS must cover TARGET_COLS exactly"

# --- methods -------------------------------------------------------------
# The two chemprop variants differ *only* in how the message-passing block is
# initialised, so a difference between them is a difference in the representation.
#
# `accelerator` is a wall-clock choice, not a modelling one: CheMeleon's message
# passing is d_h=2048 / depth=6 against the default 300/3, roughly 15x the work per
# epoch, which is worth moving to the GPU.
VARIANTS = {
    "chemprop": {
        "label": "ChemProp multi-task",
        "from_foundation": None,
        "accelerator": "cpu",
        "single_task": False,
    },
    "chemeleon": {
        "label": "ChemProp + CheMeleon",
        "from_foundation": "CHEMELEON",
        "accelerator": "mps",
        "single_task": False,
    },
    # The control that separates architecture from multitask transfer: the same
    # from-scratch D-MPNN, one model per endpoint instead of one per assay family.
    # Against `chemprop` it isolates what multitask training buys; against `lgbm` it
    # is a like-for-like single-task comparison of a GNN with a fingerprint model.
    "chemprop_st": {
        "label": "ChemProp single-task",
        "from_foundation": None,
        "accelerator": "cpu",
        "single_task": True,
    },
}

VARIANT_NAMES = list(VARIANTS)

LGBM_METHOD = "lgbm"

# MEGA-CL is not a chemprop variant, so it has no entry in VARIANTS. It is a
# single-task graph contrastive-learning foundation model (arXiv 2607.24314),
# fine-tuned one endpoint at a time from the authors' pre-trained checkpoint by
# 08_run_megacl.py, and it reads the same st_<endpoint>_r{r}_f{f}.csv folds as
# the single-task chemprop arm.
MEGACL_METHOD = "megacl"

# Monroe (arXiv 2608.18982) is a graph-transformer foundation model whose downstream
# head is not trained at all: the pre-trained encoder is frozen, every molecule
# becomes one 720-d embedding, and TabPFN predicts each endpoint in context from
# the labelled training embeddings. That makes it single-task like `lgbm`, and it
# reads the same rows -- 09_run_monroe.py mirrors the LightGBM fit/test masks
# exactly rather than the st_ fold files, which amounts to the same molecules.
MONROE_METHOD = "monroe"

# Mol-JEPA (arXiv 2608.22642) is the same shape of arm as Monroe: a frozen
# multimodal encoder, one 512-d CLS token per molecule, and a tabular in-context
# model on top. The head is TabICL, which is what the authors recommend on their
# model card. 10_run_moljepa.py also runs a TabPFN head as a control, so the
# gap against Monroe can be split into representation and head.
MOLJEPA_METHOD = "moljepa"

METHOD_LABELS = {
    LGBM_METHOD: "LightGBM + Morgan",
    "chemprop_st": VARIANTS["chemprop_st"]["label"],
    "chemprop": VARIANTS["chemprop"]["label"],
    "chemeleon": VARIANTS["chemeleon"]["label"],
    MEGACL_METHOD: "MEGA-CL",
    MONROE_METHOD: "Monroe + TabPFN",
    MOLJEPA_METHOD: "Mol-JEPA + TabICL",
}
METHODS = list(METHOD_LABELS)


def is_single_task(variant: str) -> bool:
    return VARIANTS[check_variant(variant)]["single_task"]


def units(variant: str) -> list[str]:
    """What one model covers: an endpoint for single-task, an assay family otherwise."""
    return TARGET_COLS if is_single_task(variant) else GROUPS


def unit_targets(variant: str, unit: str) -> list[str]:
    return [unit] if is_single_task(variant) else TARGET_GROUPS[unit]

# --- cross validation ----------------------------------------------------
N_REPEATS = 5
N_SPLITS = 5
RANDOM_SEED = 0xF00D

REPEATS = list(range(N_REPEATS))
FOLDS = list(range(N_SPLITS))


def fold_seed(repeat: int, fold: int) -> int:
    """A distinct, reproducible seed for each of the 25 fold models."""
    return RANDOM_SEED + 100 * repeat + fold


# --- model hyperparameters ----------------------------------------------
# chemprop: UNIQUE's settings, with the 10-member ensemble replaced by the 25 CV
# replicates -- each fold trains a single network.
EPOCHS = 50
BATCH_SIZE = 64
ENSEMBLE_SIZE = 1
REMOVE_LIGHTNING_CHECKPOINTS = True

# LightGBM: Morgan count fingerprints, library defaults otherwise.
FP_RADIUS = 2
FP_SIZE = 2048

# --- tidy prediction schema ---------------------------------------------
# Every method writes the same columns, one row per (molecule, endpoint, fold).
PRED_COLUMNS = [
    "method",
    "endpoint",
    "repeat",
    "fold",
    ID_COL,
    SMILES_COL,
    "y_true",
    "y_pred",
]

METRICS = ["r2", "spearman", "mae"]
# True where a larger value is a better model.
METRIC_HIGHER_IS_BETTER = {"r2": True, "spearman": True, "mae": False}
METRIC_LABELS = {"r2": "$R^2$", "spearman": "Spearman $\\rho$", "mae": "MAE"}


# --- helpers -------------------------------------------------------------
def check_variant(variant: str) -> str:
    if variant not in VARIANTS:
        raise SystemExit(f"unknown variant {variant!r} -- choose from {', '.join(VARIANTS)}")
    return variant


def accelerator(variant: str, override: str = None) -> str:
    """Which device to train on -- a wall-clock choice, not a modelling one.

    The UNIQUE pipeline verified that the accelerator does not affect the result
    (a control run of the permeability group agreed to four decimals between cpu
    and mps), so a fold trained on a CUDA machine is comparable with one trained
    here. A CUDA device is preferred wherever one is available, since CheMeleon's
    d_h=2048 / depth=6 message passing is roughly 15x the work per epoch of the
    default backbone.
    """
    if override:
        return override

    name = VARIANTS[check_variant(variant)]["accelerator"]
    import torch

    if torch.cuda.is_available():
        return "gpu"
    if name == "mps" and not torch.backends.mps.is_available():
        print(f"[{variant}] mps unavailable, falling back to cpu")
        return "cpu"
    return name


def fold_input(group: str, repeat: int, fold: int) -> Path:
    """The chemprop training file for one group and one fold.

    Holds the molecules with at least one of that group's endpoints measured and a
    `split` column of 'train' / 'val' / 'test'. Shared by both chemprop variants --
    the comparison rests on the models seeing identical molecules and splits.
    """
    return FOLD_DIR / f"{group}_r{repeat}_f{fold}.csv"


def st_fold_input(endpoint: str, repeat: int, fold: int) -> Path:
    """The chemprop training file for one endpoint and one fold, single-task.

    Holds only the molecules with that endpoint measured -- the same rows the
    LightGBM model of that fold is fit on -- carrying the fold's `split` column.
    """
    return FOLD_DIR / f"st_{endpoint}_r{repeat}_f{fold}.csv"


def variant_fold_input(variant: str, unit: str, repeat: int, fold: int) -> Path:
    if is_single_task(variant):
        return st_fold_input(unit, repeat, fold)
    return fold_input(unit, repeat, fold)


def pred_csv(method: str, name: str, repeat: int, fold: int) -> Path:
    """Tidy predictions for one method and fold.

    `name` is the endpoint for LightGBM and the endpoint group for chemprop, since
    a multitask model predicts its whole group in one pass. These files are the
    resume points: a run skips any combination whose file already exists.
    """
    return PRED_DIR / method / f"{name}_r{repeat}_f{fold}.csv"


def ensure_dirs() -> None:
    for path in (DATA_DIR, FOLD_DIR, PRED_DIR, RESULTS_DIR, LOG_DIR, FIGURE_DIR, TABLE_DIR,
                 SENSITIVITY_DIR):
        path.mkdir(parents=True, exist_ok=True)
