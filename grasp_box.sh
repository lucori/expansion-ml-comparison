#!/usr/bin/env bash
# Provision a rented GPU box for the GRASP arm, and refuse a box that cannot run it.
#
# Colab was the first home for this arm and turned out to be a poor one: it will
# not say which card you are getting, it hands out T4s when A100s run dry, and
# it hands out nothing at all when the pool is empty. The card is what decides
# this arm -- one optimiser step is 1,285 GFLOP, so the same 375 folds are about
# 2 h on an A100 and 70-80 h on a T4, which has no bf16 and drops GRASP into
# fp32. Renting a known card for an hour or two costs a dollar or two and
# removes the whole question.
#
# Works on any Ubuntu box with NVIDIA drivers and a recent torch -- the
# pytorch/pytorch images on vast.ai and RunPod are what this was written for.
#
#   export GITHUB_TOKEN=...        # optional; pushes folds as they finish
#   bash grasp_box.sh              # provision, verify, and time one fold
#
# It is idempotent: re-running after a reconnect re-checks and re-reports
# without redoing the installs.
set -euo pipefail

WORK="${WORK:-$HOME/grasp-arm}"
REPO_URL="${REPO_URL:-https://github.com/lucori/expansion-ml-comparison.git}"
BRANCH="${BRANCH:-grasp-arm}"
REPO="$WORK/expansion-ml-comparison"
export GRASP_HOME="${GRASP_HOME:-$WORK/GRASP}"
export HF_HOME="${HF_HOME:-$WORK/hf-cache}"

say() { printf '\n== %s\n' "$1"; }

say "the card"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader ||
    { echo "no nvidia-smi: this box has no GPU. Stop and pick another."; exit 1; }

say "does it have bf16?"
# The one gate worth failing on. GRASP's fit() enables bf16 autocast only when
# torch.cuda.is_bf16_supported(); without it the arm runs in fp32 and the job
# goes from hours to days. Better to find out before the installs than after.
python - <<'PY'
import sys
import torch
if not torch.cuda.is_available():
    sys.exit("torch cannot see a GPU on this box -- wrong image or wrong instance")
name = torch.cuda.get_device_name(0)
if not torch.cuda.is_bf16_supported():
    sys.exit(
        f"{name} has no bf16, so GRASP would fine-tune in fp32 and all 375 folds\n"
        "would take 70-80 h instead of 2-9 h. Destroy this instance and rent an\n"
        "A100, L4, RTX 4090 or RTX 3090 instead. (Ampere or newer; not T4 or P100.)"
    )
print(f"{name}: bf16 yes, torch {torch.__version__}, cuda {torch.version.cuda}")
PY

say "the code"
mkdir -p "$WORK"
[ -d "$REPO" ] || git clone -q --branch "$BRANCH" "$REPO_URL" "$REPO"
git -C "$REPO" fetch -q origin "$BRANCH" && git -C "$REPO" checkout -q "$BRANCH" &&
    git -C "$REPO" pull -q && git -C "$REPO" log --oneline -1
[ -d "$GRASP_HOME" ] || git clone -q https://github.com/caithmac/GRASP.git "$GRASP_HOME"
git -C "$GRASP_HOME" log --oneline -1

say "dependencies"
# Exactly the set GRASP's import chain needs, worked out by installing into an
# empty environment until `from grasp.train import fit` succeeded. Most of the
# surprises are indirect: sentencepiece, six and regex come from the vendored
# DeBERTa tokenizer that grasp/__init__.py reaches through, psutil from
# torch_geometric's loader, pytorch-lightning from mole.training.models.base.
pip install -q --upgrade pip
pip install -q torch-geometric rdkit pandas scipy scikit-learn pyarrow \
    safetensors huggingface-hub sentencepiece six regex psutil pytorch-lightning
pip install -q -e "$GRASP_HOME" 2>/dev/null || echo "  (editable install declined; GRASP_HOME on sys.path covers it)"

say "fold files"
# Deterministic and quick, so they are rebuilt rather than carried. 00b_prepare_biogen.py
# is deliberately not run: biogen_adme_3521.csv ships with its cluster and ds
# columns, and rebuilding them risks a split the other seven arms were not scored on.
for ds in expansion biogen; do
    ( cd "$REPO" && ADME_DATASET=$ds python 01_make_folds.py >/dev/null &&
      ADME_DATASET=$ds python 01b_make_single_task_folds.py >/dev/null )
    echo "  $ds: $(ls "$REPO/folds/$ds" | wc -l) fold files"
done

say "preflight: is this the published checkpoint?"
( cd "$REPO" && python 15_run_grasp.py --preflight )

say "one fold, to price the rest"
# LOG_RPPB fits on 87 molecules. It took 59.5 s on the fp32 card this arm was
# first run on; on a bf16 card it should be a couple of seconds. That ratio is
# the whole job.
start=$(date +%s)
( cd "$REPO" && ADME_DATASET=biogen python 15_run_grasp.py \
    --endpoint LOG_RPPB --repeat 0 --fold 0 --force )
echo "  LOG_RPPB fold wall clock: $(( $(date +%s) - start ))s  (59.5 s on a T4-class card)"

say "ready"
if [ -n "${GITHUB_TOKEN:-}" ]; then
    ( cd "$REPO" && python grasp_sync.py --setup )
    sync_args="--sync-every 5"
    echo "  folds will be pushed to the grasp-predictions branch as they finish"
else
    sync_args=""
    echo "  no GITHUB_TOKEN: folds stay on this box. Set one, or copy"
    echo "  $REPO/predictions and $REPO/results/*/grasp_training off before you destroy it."
fi

cat <<EOF

Run the queue (biogen first: 150 of the 375 folds, and the cheaper half):

  cd $REPO
  export GRASP_HOME=$GRASP_HOME HF_HOME=$HF_HOME
  ADME_DATASET=biogen    python 15_run_grasp.py --tag box $sync_args
  ADME_DATASET=expansion python 15_run_grasp.py --tag box $sync_args

Progress at any time, no GPU needed:

  ADME_DATASET=biogen python 15_run_grasp.py --status
EOF
