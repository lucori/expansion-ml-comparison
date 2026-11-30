#!/usr/bin/env python
"""Point this checkout's GRASP outputs at Google Drive, and check the arm is sound.

The GRASP arm runs on Colab, where the filesystem does not survive a dropped
runtime but Drive does. Two output trees therefore live on Drive and are
symlinked back into the checkout, which needs no change to any runner:

    predictions/                        every fold's predictions
    results/<dataset>/grasp_training/   what each fine-tuning run reported

Everything else stays on the ephemeral disk on purpose. The repository itself is
a clone, the fold files are rebuilt in seconds, the GRASP checkpoint is 374 MB,
and each fold's fine-tuned predictor is another 374 MB. None of that belongs on
Drive, and the per-fold scratch is deleted as each fold finishes.

This lives in the repository rather than in a notebook cell so that it is
diffable, re-runnable and reviewable, and so there is one copy of it. The
notebook mounts Drive, because that needs an interactive prompt, and then calls
this.

    python colab_setup.py --drive /content/drive/MyDrive/grasp-adme
"""

import argparse
import shutil
from pathlib import Path

import config as cfg

# The two trees that have to outlive the runtime, as (checkout path, Drive path)
# templates. `{ds}` is filled in per data set.
LINKED = (
    ("predictions", "predictions"),
    ("results/{ds}/grasp_training", "results/{ds}/grasp_training"),
)


def link(local: Path, target: Path) -> str:
    """Point `local` at `target`, idempotently. Refuses to clobber real data."""
    target.mkdir(parents=True, exist_ok=True)
    local.parent.mkdir(parents=True, exist_ok=True)

    if local.is_symlink():
        if local.resolve() == target.resolve():
            return "already linked"
        local.unlink()
        local.symlink_to(target)
        return "relinked"
    if local.exists():
        # `cfg.ensure_dirs()` creates these as real directories, and a tree of
        # empty ones is what a fresh checkout has, so it is replaceable. A single
        # file in there may be a finished fold, and is not.
        if local.is_dir() and not any(child.is_file() for child in local.rglob("*")):
            shutil.rmtree(local)
            local.symlink_to(target)
            return "linked, replacing an empty directory tree"
        raise SystemExit(
            f"{local} exists, is not a symlink, and is not empty.\n"
            "Move it aside first -- replacing it could discard finished folds."
        )
    local.symlink_to(target)
    return "linked"


def check_arm() -> None:
    """The arm must be present, registered, and not yet on the report.

    `grasp` belongs in ALL_METHODS, which is what 04_collect_metrics.py checks
    predictions against, and *not* yet in the active comparison: adding it there
    before all 375 folds exist makes 05_report.py drop every endpoint for want of
    GRASP folds. That last step happens once the sweep is done.
    """
    runner = cfg.PROJECT_DIR / "15_run_grasp.py"
    if not runner.exists():
        raise SystemExit(f"{runner} is missing -- this clone does not carry the GRASP arm")
    if cfg.GRASP_METHOD not in cfg.ALL_METHODS:
        raise SystemExit("grasp is not registered in config.METHOD_LABELS")
    if cfg.GRASP_METHOD in cfg.METHODS:
        raise SystemExit(
            f"grasp is already in the {cfg.COMPARISON} comparison. Until all "
            f"{len(cfg.TARGET_COLS) * cfg.N_REPEATS * cfg.N_SPLITS} folds exist, "
            "05_report.py will drop every endpoint rather than compare an "
            "incomplete arm."
        )
    print("arm present; grasp registered and correctly absent from the "
          f"{cfg.COMPARISON} comparison")


def progress(drive: Path) -> None:
    for name, data_set in cfg.DATASETS.items():
        expected = len(data_set.targets) * cfg.N_REPEATS * cfg.N_SPLITS
        done = len(list((drive / "predictions" / name / cfg.GRASP_METHOD).glob("*.csv")))
        print(f"  {name:<10} {done:>3} of {expected} folds already on Drive")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--drive",
        default="/content/drive/MyDrive/grasp-adme",
        help="the Drive folder to keep the outputs in (default: %(default)s)",
    )
    parser.add_argument(
        "--no-drive",
        action="store_true",
        help="skip the symlinks and keep the outputs on local disk; see the warning it prints",
    )
    parser.add_argument(
        "--hf-home",
        default="/content/hf-cache",
        help="where to cache the 374 MB checkpoint; keep it off Drive (default: %(default)s)",
    )
    opts = parser.parse_args()

    check_arm()

    if opts.no_drive:
        expected = sum(
            len(d.targets) * cfg.N_REPEATS * cfg.N_SPLITS for d in cfg.DATASETS.values()
        )
        print(
            "\n--no-drive: the outputs stay on local disk.\n"
            f"  On Colab that disk does not survive a dropped runtime, so all\n"
            f"  {expected} folds have to finish in one session, or be downloaded\n"
            "  before it ends. Download them with the notebook's last cell, and\n"
            "  do it while the queue is still running rather than after.\n"
            "  Mounting Drive instead makes a disconnect cost one fold."
        )
        for name in cfg.DATASETS:
            (cfg.PROJECT_DIR / "predictions" / name / cfg.GRASP_METHOD).mkdir(
                parents=True, exist_ok=True
            )
            (cfg.PROJECT_DIR / "results" / name / "grasp_training").mkdir(
                parents=True, exist_ok=True
            )
        return

    drive = Path(opts.drive).expanduser()
    if not drive.parent.exists():
        raise SystemExit(
            f"{drive.parent} does not exist -- mount Drive before running this, "
            "or pass --no-drive to keep the outputs on local disk"
        )

    for template, drive_template in LINKED:
        for name in cfg.DATASETS:
            local = cfg.PROJECT_DIR / template.format(ds=name)
            target = drive / drive_template.format(ds=name)
            state = link(local, target)
            print(f"  {local.relative_to(cfg.PROJECT_DIR)} -> {target}  ({state})")
            if "{ds}" not in template:
                break  # predictions/ is a single tree, not one per data set

    for name in cfg.DATASETS:
        (drive / "predictions" / name / cfg.GRASP_METHOD).mkdir(parents=True, exist_ok=True)

    print(f"\nHF_HOME should be {opts.hf_home} so the checkpoint is not cached on Drive.")
    print("Set it in the notebook: os.environ['HF_HOME'] = " f"{opts.hf_home!r}")
    print("\nprogress:")
    progress(drive)


if __name__ == "__main__":
    main()
