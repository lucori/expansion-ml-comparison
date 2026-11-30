#!/usr/bin/env python
"""Step 15: the GRASP arm of the comparison.

GRASP (github.com/caithmac/GRASP) is a 93.5 M-parameter, 12-layer graph
transformer, hidden width 768. It is pre-trained in two stages: graph
replaced-token detection over ZINC20 in the ELECTRA style, then assay
supervision on 511,898 ChEMBL 36 molecules carrying labels from 642 sparsely
observed binding and functional assays. Atoms are radius-0 Morgan tokens and
attention is biased by shortest-path graph distance. The released checkpoint is
the Stage 2 encoder; it is not a property predictor by itself.

Unlike Monroe and Mol-JEPA this is not a frozen-encoder arm. The authors'
downstream protocol, and the one behind the only OpenADMET number they publish,
is endpoint-specific *full* fine-tuning, so that is what this script runs. The
model is single-target, which makes this arm the direct counterpart of `lgbm`,
`chemprop_st` and `megacl`: one model per endpoint per fold, 9 x 25 = 225 runs
on ExpansionRx and 6 x 25 = 150 on Biogen, reading the same
`folds/<ds>/st_<endpoint>_r{r}_f{f}.csv` files the single-task chemprop arm
reads. Training rows, validation rows and the fixed test set are therefore
identical to every other method's.

Everything about the model and the optimisation is the authors' own, by way of
their `grasp.train.fit`: 60 epochs, patience 12, batch 64, AdamW at 1e-5 with
weight decay 1e-4, linear warmup over 10% of steps then constant, grad-norm clip
1.0, smooth-L1 loss, target standardisation fitted on the training labels only,
their layer mixture over layers 4/8/10/12 with an atom-attention pooler, and
their practice of restoring the best-validation epoch. Three things are
overridden, all of them about the experiment rather than the model:

  * the split. `fit` wants two CSVs, so each fold's `split` column is written out
    as `train.csv` and `valid.csv` -- the same four fifths and held-out fifth
    every other method gets.
  * the seed, which becomes `cfg.fold_seed(repeat, fold)` so the 25 replicates
    differ from one another the way they do for every other arm.
  * the final evaluation. `fit` writes no predictions, so this script loads the
    fine-tuned predictor and predicts the test rows in file order; predictions
    join back to the fold file by position and nothing depends on SMILES being
    unique.

One compatibility shim, off by default in effect but on by default in practice:
GRASP's `MolDataset.__getitem__` re-parses the SMILES and rebuilds a dense
shortest-path matrix on every access, with `num_workers=0`, so a 4,000-molecule
endpoint re-featurizes a quarter of a million times per fold. `--no-cache`
disables the memo and is there so the two can be compared; they must agree
exactly, because the cache changes only how often the work is done.

    GRASP_HOME=~/software/GRASP python 15_run_grasp.py                     # all 225
    python 15_run_grasp.py --endpoint LOG_MGMB --repeat 0 --fold 0         # smoke test
    python 15_run_grasp.py --preflight                                     # checkpoint only
    python 15_run_grasp.py --check-cache                                   # assert the shim
    python 15_run_grasp.py --status                                        # progress, no GPU
    python 15_run_grasp.py --sync-every 5                                  # push as it goes
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import config as cfg

METHOD = cfg.GRASP_METHOD

GRASP_HOME = Path(
    os.environ.get("GRASP_HOME", Path.home() / "software" / "GRASP")
).expanduser().resolve()

# The weights come from HuggingFace, like Mol-JEPA's; only the code comes from
# the checkout. Override with GRASP_MODEL to point at a local directory holding
# model.safetensors, config.json and vocab.json.
GRASP_MODEL = os.environ.get("GRASP_MODEL", "caithmac/GRASP")

# The authors publish the SHA-256 of the original state dict their safetensors
# file was converted from, and `fit` records it in predictor_config.json. It is
# asserted on every run for the same reason 08_run_megacl.py counts the tensors
# its checkpoint fills: a substituted or re-initialised checkpoint would
# otherwise turn this arm into "the same architecture trained from scratch",
# without saying so.
EXPECTED_CHECKPOINT_SHA256 = (
    "7940ca66fc8f6785d6ae2e63b3965f69425e872cd28f4a975493fb1972742ee1"
)
EXPECTED_HIDDEN_SIZE = 768
EXPECTED_NUM_LAYERS = 12
EXPECTED_PARAMETERS = 93_500_000  # to within 1%

# The authors' defaults, restated here so a smoke test can shorten them from the
# command line without the arm's own settings drifting.
DEFAULT_EPOCHS = 60
DEFAULT_PATIENCE = 12
DEFAULT_BATCH_SIZE = 64


def run_log(tag: str) -> Path:
    """One log per worker. `fit` prints a line per epoch; it goes here."""
    return cfg.LOG_DIR / (f"grasp_run_{tag}.log" if tag else "grasp_run.log")


def training_record(endpoint: str, repeat: int, fold: int) -> Path:
    """What the fine-tuning run itself reported, for one fold.

    Holds `fit`'s best epoch and validation MAE, which is how the report can say
    whether folds early-stopped or ran the full schedule. It lives under
    `results/` rather than `predictions/` because 04_collect_metrics.py sweeps
    `predictions/<ds>/*/*.csv` into the comparison.

    Written *before* the prediction file, so a process killed between the two
    leaves the fold looking unfinished and it simply runs again.
    """
    return cfg.RESULTS_DIR / "grasp_training" / f"{endpoint}_r{repeat}_f{fold}.json"


def grasp_modules():
    """Import GRASP from its checkout.

    `pip install -e .` exposes the `grasp` package but `mole`, which holds the
    dataset code `grasp.train` imports, is a sibling top-level directory in the
    same repository. Putting the checkout on the path covers both whether or not
    the install took.
    """
    if not GRASP_HOME.exists():
        raise SystemExit(
            f"no GRASP checkout at {GRASP_HOME}\n"
            "clone https://github.com/caithmac/GRASP and set GRASP_HOME to it"
        )
    if str(GRASP_HOME) not in sys.path:
        sys.path.insert(0, str(GRASP_HOME))

    try:
        from grasp.encoder import GRASPEncoder
        from grasp.predictor import GRASPPredictor
        from grasp.train import fit
    except ImportError as exc:  # pragma: no cover - environment problem
        raise SystemExit(
            f"cannot import GRASP from {GRASP_HOME}: {exc}\n"
            "run `python -m pip install -e .` in the checkout"
        ) from exc
    return fit, GRASPPredictor, GRASPEncoder


def install_featurization_cache():
    """Memoise `MolDataset.__getitem__`, per dataset instance.

    Pure speed. Their `__getitem__` rebuilds the graph from the SMILES string on
    every access and the loaders use `num_workers=0`, so each molecule is
    re-featurized once per epoch for up to 60 epochs. The memo returns the same
    objects the uncached path would build, so `--no-cache` must reproduce the
    cached predictions exactly: the `Data` objects are built from immutable
    inputs and PyG batching copies their tensors rather than writing into them.

    It costs roughly 25 kB per molecule, so about 125 MB on the largest endpoint,
    freed with the fold's datasets.
    """
    from mole.training.data.datasets import MolDataset

    if getattr(MolDataset, "_memo_installed", False):
        return
    original = MolDataset.__getitem__

    def cached(self, idx):
        memo = self.__dict__.setdefault("_memo", {})
        key = int(idx)
        if key not in memo:
            memo[key] = original(self, idx)
        return memo[key]

    MolDataset.__getitem__ = cached
    MolDataset._memo_installed = True


def preflight(modules, device: str | None) -> None:
    """Fail loudly if the checkpoint is not the one this arm claims to run.

    Runs once, before any fold, because the whole point is to find a substituted
    checkpoint before 375 fine-tunes queue behind it rather than after the first.
    """
    _, _, GRASPEncoder = modules
    encoder = GRASPEncoder.from_pretrained(GRASP_MODEL, device=device)

    # `GRASPEncoder` is a plain wrapper, not an nn.Module: the weights are on
    # `.model`, and the architecture is nested under `config["architecture"]`.
    config = encoder.config
    recorded = config.get("source_checkpoint_sha256")
    if recorded != EXPECTED_CHECKPOINT_SHA256:
        raise SystemExit(
            f"{GRASP_MODEL} reports source checkpoint {recorded}, expected\n"
            f"{EXPECTED_CHECKPOINT_SHA256}\n"
            "-- this is not the published GRASP encoder, and fine-tuning it would "
            "silently make this arm something other than what the report names"
        )

    architecture = config.get("architecture", {})
    for key, expected in (
        ("hidden_size", EXPECTED_HIDDEN_SIZE),
        ("num_hidden_layers", EXPECTED_NUM_LAYERS),
    ):
        actual = architecture.get(key)
        if actual != expected:
            raise SystemExit(f"{GRASP_MODEL} has {key} {actual}, expected {expected}")

    total = sum(p.numel() for p in encoder.model.parameters())
    if abs(total - EXPECTED_PARAMETERS) > 0.01 * EXPECTED_PARAMETERS:
        raise SystemExit(
            f"{GRASP_MODEL} holds {total:,} parameters, expected about "
            f"{EXPECTED_PARAMETERS:,} -- this is not the published encoder"
        )

    # One embedding, to prove the forward pass runs on this device before the
    # queue commits. Cheap, and it is the check that catches a broken install.
    vectors = encoder.encode(["CCO", "c1ccccc1"])
    if tuple(vectors.shape) != (2, EXPECTED_HIDDEN_SIZE):
        raise SystemExit(f"encode() returned {vectors.shape}, expected (2, {EXPECTED_HIDDEN_SIZE})")

    print(
        f"GRASP encoder loaded from {GRASP_MODEL}: {total:,} parameters, "
        f"{EXPECTED_NUM_LAYERS} layers, {EXPECTED_HIDDEN_SIZE}-d, "
        f"checkpoint {recorded[:12]}..., on {encoder.device}"
    )


def check_checkpoint_sha(output_dir: Path) -> None:
    """Re-assert it per fold, from what `fit` actually wrote.

    The preflight checks the encoder it is handed; this checks the predictor that
    came out, which is what the predictions are made with. They can only differ
    if something swapped the checkpoint mid-run, which is exactly the case worth
    catching.
    """
    config_path = output_dir / "predictor_config.json"
    if not config_path.exists():
        raise SystemExit(f"fit wrote no predictor_config.json under {output_dir}")
    recorded = json.loads(config_path.read_text()).get("source_checkpoint_sha256")
    if recorded != EXPECTED_CHECKPOINT_SHA256:
        raise SystemExit(
            f"fine-tuned from checkpoint {recorded}, expected "
            f"{EXPECTED_CHECKPOINT_SHA256} -- this is not the published GRASP encoder"
        )


def endpoint_order(endpoints: list[str]) -> list[str]:
    """Smallest endpoint first, by number of training molecules.

    The other runners go in `cfg.TARGET_COLS` order. This one runs on borrowed
    GPU time that can be cut off mid-queue, and finishing the cheap endpoints
    first leaves whole endpoints complete rather than all of them partial.
    """
    if not cfg.MASTER_CSV.exists():
        return endpoints
    master = pd.read_csv(cfg.MASTER_CSV)
    train = master[master[cfg.SET_COL] == "train"]
    return sorted(endpoints, key=lambda e: int(train[e].notna().sum()))


def run_one(endpoint: str, repeat: int, fold: int, modules, opts) -> bool:
    """Fine-tune and predict one fold. True if it ran, False if it was skipped."""
    out_path = cfg.pred_csv(METHOD, endpoint, repeat, fold)
    if out_path.exists() and not opts.force:
        return False

    fit, GRASPPredictor, _ = modules
    fold_path = cfg.st_fold_input(endpoint, repeat, fold)
    if not fold_path.exists():
        raise SystemExit(f"{fold_path} not found -- run 01b_make_single_task_folds.py first")
    fold_df = pd.read_csv(fold_path)

    split = fold_df[cfg.SPLIT_COL]
    frames = {name: fold_df[split == name] for name in ("train", "val", "test")}
    for name, frame in frames.items():
        if frame.empty:
            raise SystemExit(f"fold has no {name} molecules")

    work_dir = cfg.SCRATCH_DIR / METHOD / f"{endpoint}_r{repeat}_f{fold}"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    columns = [cfg.SMILES_COL, endpoint]
    train_csv = work_dir / "train.csv"
    valid_csv = work_dir / "valid.csv"
    frames["train"][columns].to_csv(train_csv, index=False)
    frames["val"][columns].to_csv(valid_csv, index=False)

    start = time.time()
    stdout = sys.stdout
    try:
        if not opts.no_cache:
            install_featurization_cache()
        with open(run_log(opts.tag), "a") as log:
            log.write(f"\n{'=' * 78}\n[{METHOD}] {endpoint} repeat {repeat} fold {fold}\n")
            log.flush()
            sys.stdout = log
            result = fit(
                model_source=GRASP_MODEL,
                train_csv=train_csv,
                valid_csv=valid_csv,
                output_dir=work_dir / "model",
                task="regression",
                method="full",
                smiles_column=cfg.SMILES_COL,
                target_column=endpoint,
                epochs=opts.epochs,
                patience=opts.patience,
                batch_size=opts.batch_size,
                seed=cfg.fold_seed(repeat, fold),
                device=opts.device,
            )
            sys.stdout = stdout

        model_dir = Path(result["output_dir"])
        check_checkpoint_sha(model_dir)

        predictor = GRASPPredictor.from_pretrained(model_dir, device=opts.device)
        test_df = frames["test"]
        y_pred = np.asarray(
            predictor.predict(test_df[cfg.SMILES_COL].tolist(), batch_size=opts.batch_size),
            dtype=float,
        ).ravel()
    finally:
        sys.stdout = stdout
        # Each fold's predictor.safetensors is about 374 MB. 375 of them would be
        # 140 GB, so the working directory does not outlive the fold.
        shutil.rmtree(work_dir, ignore_errors=True)

    if len(y_pred) != len(test_df):
        raise SystemExit(
            f"GRASP returned {len(y_pred)} predictions for {len(test_df)} test "
            f"molecules -- they would not line up"
        )

    record_path = training_record(endpoint, repeat, fold)
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(
        json.dumps(
            {
                "endpoint": endpoint,
                "repeat": repeat,
                "fold": fold,
                "n_fit": len(frames["train"]),
                "n_val": len(frames["val"]),
                "n_test": len(test_df),
                "epochs": opts.epochs,
                "patience": opts.patience,
                "best_epoch": result.get("best_epoch"),
                "validation_score": result.get("validation_score"),
                "validation_metric": result.get("validation_metric"),
                "seconds": round(time.time() - start, 1),
            },
            indent=2,
        )
        + "\n"
    )

    out = pd.DataFrame(
        {
            "method": METHOD,
            "endpoint": endpoint,
            "repeat": repeat,
            "fold": fold,
            cfg.ID_COL: test_df[cfg.ID_COL].to_numpy(),
            cfg.SMILES_COL: test_df[cfg.SMILES_COL].to_numpy(),
            "y_true": test_df[endpoint].to_numpy(),
            "y_pred": y_pred,
        }
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out[cfg.PRED_COLUMNS].to_csv(out_path, index=False)

    print(
        f"  [{METHOD}] {endpoint:<17} r{repeat} f{fold}  "
        f"best epoch {result.get('best_epoch')}  {time.time() - start:6.1f}s",
        flush=True,
    )
    return True


def report_status() -> None:
    """What the fine-tuning runs reported, per endpoint.

    Reads the per-fold JSON records rather than the predictions, because they
    carry what the predictions cannot: how many epochs each fold actually used,
    and what it scored on the held-out fifth. Answers "how far along is this, and
    are the folds early-stopping or running the full schedule" in one place
    rather than in a notebook cell.
    """
    records = sorted((cfg.RESULTS_DIR / "grasp_training").glob("*.json"))
    expected = len(cfg.TARGET_COLS) * cfg.N_REPEATS * cfg.N_SPLITS
    if not records:
        print(f"no folds finished yet on {cfg.DATASET} (of {expected})")
        return

    rows = []
    for path in records:
        try:
            rows.append(json.loads(path.read_text()))
        except json.JSONDecodeError:
            print(f"  (skipping {path.name}: not valid JSON, probably a truncated write)")
    if not rows:
        print(f"no readable fold records on {cfg.DATASET} (of {expected})")
        return

    # These records now travel through git between sessions, so a partial or
    # older-format one should cost a column of the report rather than the report.
    frame = pd.DataFrame(rows)
    for column in ("endpoint", "fold", "best_epoch", "validation_score", "seconds", "epochs"):
        if column not in frame:
            frame[column] = np.nan

    hours = frame["seconds"].sum() / 3600
    print(f"{cfg.DATASET}: {len(frame)} of {expected} folds, {hours:.1f} GPU-hours spent")

    summary = (
        frame.groupby("endpoint")
        .agg(
            folds=("fold", "size"),
            best_epoch=("best_epoch", "mean"),
            val_mae=("validation_score", "mean"),
            seconds=("seconds", "mean"),
        )
        .round(2)
        .reindex([e for e in cfg.TARGET_COLS if e in set(frame["endpoint"].dropna())])
    )
    print(summary.to_string())

    limits = frame["epochs"].dropna()
    if not limits.empty and frame["best_epoch"].notna().any():
        limit = int(limits.iloc[0])
        stopped = float((frame["best_epoch"].dropna() < limit).mean())
        print(f"\n{stopped:.0%} of folds early-stopped before the {limit}-epoch limit")

    if len(frame) < expected:
        remaining = expected - len(frame)
        rate = frame["seconds"].mean()
        if pd.notna(rate) and rate > 0:
            print(
                f"{remaining} folds left; at the mean {rate:.0f}s per fold that is "
                f"about {remaining * rate / 3600:.1f} hours, though the endpoints run "
                f"smallest first so the remainder is the expensive half"
            )
        else:
            print(f"{remaining} folds left")


def check_cache(endpoint: str, repeat: int, fold: int, modules, opts) -> None:
    """Fit one fold twice, with the featurization memo and without it.

    The memo only changes how often the graph is rebuilt, so the two runs must
    agree to the last bit. This is the counterpart of `00_cluster.py --check`:
    the shim is asserted rather than assumed, and it is asserted by the script
    that installs it.
    """
    out_path = cfg.pred_csv(METHOD, endpoint, repeat, fold)
    results = {}
    for use_cache in (True, False):
        opts.no_cache = not use_cache
        opts.force = True
        run_one(endpoint, repeat, fold, modules, opts)
        results["cached" if use_cache else "uncached"] = pd.read_csv(out_path)["y_pred"].to_numpy()

    delta = float(np.abs(results["cached"] - results["uncached"]).max())
    print(f"\nmax |cached - uncached| over {len(results['cached'])} test molecules: {delta:.3e}")
    if delta > 1e-5:
        raise SystemExit(
            "the featurization memo changed the predictions. It must only change "
            "how often the work is done, so this is a bug in the shim, not a "
            "tolerance to widen"
        )
    print("confirmed: the memo is a speed change only")


def checkpoint(folds: int) -> None:
    """Hand the finished folds to whatever is making them durable.

    Deliberately a subprocess call to a separate script rather than anything
    this file knows how to do. The runner's job is to fit models; where the
    output is kept is somebody else's problem, and on Colab it is a GitHub
    branch (see grasp_sync.py). A failure here is reported and ignored: losing
    a checkpoint is worth a warning, not the loss of the queue behind it.
    """
    script = cfg.PROJECT_DIR / "grasp_sync.py"
    if not script.exists():
        print(f"  [sync] {script} not found; skipping", flush=True)
        return
    print(f"  [sync] {folds} folds finished, pushing", flush=True)
    done = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, cwd=cfg.PROJECT_DIR
    )
    for line in (done.stdout or done.stderr).strip().splitlines():
        print(f"  [sync] {line}", flush=True)
    if done.returncode != 0:
        print(
            "  [sync] push failed. The queue continues, but these folds are only "
            "on local disk until the next successful push.",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--endpoint", nargs="+", default=cfg.TARGET_COLS, choices=cfg.TARGET_COLS)
    parser.add_argument("--repeat", nargs="+", type=int, default=cfg.REPEATS, choices=cfg.REPEATS)
    parser.add_argument("--fold", nargs="+", type=int, default=cfg.FOLDS, choices=cfg.FOLDS)
    parser.add_argument("--force", action="store_true", help="refit folds that already have predictions")
    parser.add_argument("--device", default=None, help="'cuda', 'cuda:N', 'mps' or 'cpu' (default: GRASP's own choice)")
    parser.add_argument("--tag", default="", help="suffix for this worker's log file")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="fine-tuning epochs (default: the authors' %(default)s)")
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE, help="early-stopping patience (default: the authors' %(default)s)")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="batch size (default: the authors' %(default)s)")
    parser.add_argument("--no-cache", action="store_true", help="do not memoise featurization; slower, same predictions")
    parser.add_argument("--preflight", action="store_true", help="check the checkpoint and exit")
    parser.add_argument("--status", action="store_true", help="how far along the sweep is, and exit")
    parser.add_argument(
        "--sync-every",
        type=int,
        default=0,
        help="after every N folds, run grasp_sync.py to push them (default: off)",
    )
    parser.add_argument(
        "--check-cache",
        action="store_true",
        help="fit one fold with and without the memo and assert they agree, then exit",
    )
    opts = parser.parse_args()

    cfg.ensure_dirs()

    # --status reads files only, so it needs neither the checkout nor a GPU.
    if opts.status:
        report_status()
        return

    modules = grasp_modules()
    preflight(modules, opts.device)
    if opts.preflight:
        return

    if opts.check_cache:
        endpoint = endpoint_order(list(opts.endpoint))[0]
        check_cache(endpoint, opts.repeat[0], opts.fold[0], modules, opts)
        return

    jobs = [
        (e, r, f)
        for e in endpoint_order(list(opts.endpoint))
        for r in opts.repeat
        for f in opts.fold
    ]
    print(
        f"{len(jobs)} GRASP fold models, up to {opts.epochs} epochs each "
        f"(patience {opts.patience}), log -> {run_log(opts.tag)}"
    )

    start = time.time()
    ran = 0
    since_sync = 0
    for endpoint, repeat, fold in jobs:
        did_run = run_one(endpoint, repeat, fold, modules, opts)
        ran += did_run
        since_sync += did_run
        if opts.sync_every and since_sync >= opts.sync_every:
            checkpoint(opts.sync_every)
            since_sync = 0
    if opts.sync_every and since_sync:
        checkpoint(since_sync)

    elapsed = timedelta(seconds=round(time.time() - start))
    print(f"\n{ran} fold models trained, {len(jobs) - ran} already present, {elapsed} elapsed")


if __name__ == "__main__":
    main()
