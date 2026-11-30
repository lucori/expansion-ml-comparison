#!/usr/bin/env python
"""Keep the GRASP arm's outputs on GitHub, so a dropped Colab runtime costs one fold.

The arm runs on Colab, where the filesystem does not survive a disconnect. Google
Drive is the usual answer, but its mount wants a wide set of account permissions
for what is a file copy. A fine-grained personal access token scoped to this one
repository is narrower, revocable in one click, and has a useful side effect: the
predictions land in version control, where the rest of the analysis expects to
read them, instead of in a zip somebody has to remember to download.

Predictions live on a branch of their own, `grasp-predictions`, never on the code
branch. `predictions/` is in .gitignore for good reason -- 375 fold files per
data set are build output, not source -- so they are force-added onto a branch
that exists only to carry them. The code branch stays reviewable.

That branch is also how the run resumes across sessions. `--setup` checks out
whatever has already been pushed, so a fresh runtime starts with every finished
fold already in place and `15_run_grasp.py` skips them, exactly as it would have
with Drive.

    python grasp_sync.py --setup --token-env GITHUB_TOKEN   # once per session
    python grasp_sync.py                                    # commit and push

The token is read from the environment, written into the remote URL on the
ephemeral disk, and never printed. On Colab, put it in a notebook secret.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import config as cfg

BRANCH = "grasp-predictions"

# The outputs worth keeping. Globs, relative to the project root.
TRACKED = ("predictions/*/grasp", "results/*/grasp_training")


def git(*args: str, check: bool = True, quiet: bool = False) -> str:
    """Run git in the project directory and hand back its stdout."""
    done = subprocess.run(
        ["git", "-C", str(cfg.PROJECT_DIR), *args],
        capture_output=True,
        text=True,
    )
    if check and done.returncode != 0:
        # Never echo the command: it can carry the token in a remote URL.
        raise SystemExit(f"git {args[0]} failed:\n{done.stderr.strip()}")
    if not quiet and done.stdout.strip():
        print(done.stdout.strip())
    return done.stdout.strip()


def remote_url(token: str | None) -> str:
    """The push URL, with the token in it if we have one."""
    plain = git("remote", "get-url", "origin", quiet=True)
    if plain.startswith("git@github.com:"):
        plain = "https://github.com/" + plain.split(":", 1)[1]
    if not token:
        return plain
    host = plain.split("github.com/", 1)[1]
    return f"https://x-access-token:{token}@github.com/{host}"


def check_arm() -> None:
    """The arm must be present, registered, and not yet on the report.

    `grasp` belongs in ALL_METHODS, which is what 04_collect_metrics.py checks
    predictions against, and *not* yet in the active comparison: adding it there
    before all the folds exist makes 05_report.py drop every endpoint for want of
    GRASP folds. That last step happens once the sweep is done.
    """
    runner = cfg.PROJECT_DIR / "15_run_grasp.py"
    if not runner.exists():
        raise SystemExit(f"{runner} is missing -- this clone does not carry the GRASP arm")
    if cfg.GRASP_METHOD not in cfg.ALL_METHODS:
        raise SystemExit("grasp is not registered in config.METHOD_LABELS")
    if cfg.GRASP_METHOD in cfg.METHODS:
        raise SystemExit(
            f"grasp is already in the {cfg.COMPARISON} comparison. Until every "
            "fold exists, 05_report.py will drop every endpoint rather than "
            "compare an incomplete arm."
        )
    print("arm present; grasp registered and correctly absent from the "
          f"{cfg.COMPARISON} comparison")


def setup(token: str | None) -> None:
    """Put the working tree on the predictions branch, with anything already pushed.

    If the branch exists on the remote, it is checked out tracking it, which
    restores every fold a previous session finished. The code branch is then
    merged in, so a run always uses the newest runner even when resuming onto an
    older predictions branch. The two touch disjoint files, so it does not
    conflict.
    """
    check_arm()

    if token:
        git("remote", "set-url", "origin", remote_url(token), quiet=True)
    git("config", "user.email", "grasp-run@localhost", quiet=True)
    git("config", "user.name", "GRASP Colab run", quiet=True)

    code_branch = git("rev-parse", "--abbrev-ref", "HEAD", quiet=True)
    print(f"code branch: {code_branch}")

    git("fetch", "--quiet", "origin", quiet=True, check=False)
    existing = git(
        "ls-remote", "--heads", "origin", BRANCH, quiet=True, check=False
    )

    if existing:
        print(f"{BRANCH} exists on the remote; resuming from it")
        git("checkout", "-B", BRANCH, f"origin/{BRANCH}", quiet=True)
        merged = subprocess.run(
            ["git", "-C", str(cfg.PROJECT_DIR), "merge", "--no-edit", code_branch],
            capture_output=True, text=True,
        )
        if merged.returncode != 0:
            raise SystemExit(
                f"could not merge {code_branch} into {BRANCH}:\n{merged.stderr.strip()}\n"
                "These branches should only ever touch different files. Resolve by "
                f"hand, or delete the remote {BRANCH} and start the sweep again."
            )
    else:
        print(f"{BRANCH} does not exist yet; creating it from {code_branch}")
        git("checkout", "-B", BRANCH, quiet=True)

    for name in cfg.DATASETS:
        (cfg.PROJECT_DIR / "predictions" / name / cfg.GRASP_METHOD).mkdir(
            parents=True, exist_ok=True
        )
        (cfg.PROJECT_DIR / "results" / name / "grasp_training").mkdir(
            parents=True, exist_ok=True
        )

    print("\nfolds already present:")
    report()


def present() -> dict[str, int]:
    counts = {}
    for name, data_set in cfg.DATASETS.items():
        found = len(list((cfg.PROJECT_DIR / "predictions" / name / "grasp").glob("*.csv")))
        counts[name] = found
    return counts


def report() -> None:
    for name, data_set in cfg.DATASETS.items():
        expected = len(data_set.targets) * cfg.N_REPEATS * cfg.N_SPLITS
        print(f"  {name:<10} {present()[name]:>3} of {expected}")


def sync(token: str | None, message: str | None) -> None:
    """Force-add the outputs, commit if anything changed, and push."""
    if git("rev-parse", "--abbrev-ref", "HEAD", quiet=True) != BRANCH:
        raise SystemExit(f"not on {BRANCH} -- run with --setup first")
    if token:
        git("remote", "set-url", "origin", remote_url(token), quiet=True)

    for pattern in TRACKED:
        for path in sorted(cfg.PROJECT_DIR.glob(pattern)):
            git("add", "--force", str(path.relative_to(cfg.PROJECT_DIR)), quiet=True)

    if not git("diff", "--cached", "--name-only", quiet=True):
        print("nothing new to push")
        return

    counts = present()
    summary = ", ".join(f"{name} {n}" for name, n in counts.items())
    git("commit", "--quiet", "-m", message or f"GRASP folds: {summary}", quiet=True)
    git("push", "--quiet", "--set-upstream", "origin", BRANCH, quiet=True)
    print(f"pushed: {summary}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--setup", action="store_true", help="prepare the branch, restoring any pushed folds")
    parser.add_argument("--token-env", default="GITHUB_TOKEN", help="env var holding the PAT (default: %(default)s)")
    parser.add_argument("--message", default=None, help="commit message to use instead of the fold counts")
    parser.add_argument("--status", action="store_true", help="how many folds are present locally, and exit")
    opts = parser.parse_args()

    token = os.environ.get(opts.token_env) or None
    if not token and not opts.status:
        print(
            f"no token in ${opts.token_env}: using the remote as configured.\n"
            "If pushes fail, set the token -- on Colab, add it as a notebook "
            "secret and expose it to this runtime.",
            file=sys.stderr,
        )

    if opts.status:
        report()
    elif opts.setup:
        setup(token)
    else:
        sync(token, opts.message)


if __name__ == "__main__":
    main()
