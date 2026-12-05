#!/usr/bin/env bash

#SBATCH --job-name=hidra
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=hidra-%j.out
#SBATCH --error=hidra-%j.err

set -e

# ===== Environment configuration =====

ENV_NAME="${ENV_NAME:-libero}"
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"

DATASET_DIR="${DATASET_DIR:-$PROJECT_DIR/datasets}"
PRETRAIN_MODEL="${PRETRAIN_MODEL:-$PROJECT_DIR/pretrained.pth}"
BENCHMARK_NAME="${BENCHMARK_NAME:-libero_object}"
EXP_DIR="${EXP_DIR:-$PROJECT_DIR/experiments/hidra}"

BDDL_DIR="${BDDL_DIR:-$PROJECT_DIR/libero/libero/bddl_files}"
INIT_STATES_DIR="${INIT_STATES_DIR:-$PROJECT_DIR/libero/libero/init_files}"

PORT=$((29500 + RANDOM % 100))

# ===== Activate Conda environment =====

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

export TOKENIZERS_PARALLELISM=false

export LD_LIBRARY_PATH="$(echo "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -v '/stubs' | paste -sd: -)"

export LIBERO_CONFIG_PATH="$PROJECT_DIR"
export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"

cd "$PROJECT_DIR"

# ===== Check required files =====

if [[ ! -d "$DATASET_DIR" ]]; then
    echo "Dataset directory does not exist: $DATASET_DIR" >&2
    exit 1
fi

if [[ ! -f "$PRETRAIN_MODEL" ]]; then
    echo "Pretrained checkpoint does not exist: $PRETRAIN_MODEL" >&2
    exit 1
fi

if [[ ! -d "$BDDL_DIR" ]]; then
    echo "BDDL directory does not exist: $BDDL_DIR" >&2
    exit 1
fi

if [[ ! -d "$INIT_STATES_DIR" ]]; then
    echo "Initial states directory does not exist: $INIT_STATES_DIR" >&2
    exit 1
fi

mkdir -p "$EXP_DIR"

# ===== Job information =====

echo "=== Slurm job info ==="
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-}"
echo "SLURM_JOB_NODELIST=${SLURM_JOB_NODELIST:-}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
echo "DATASET_DIR=$DATASET_DIR"
echo "PRETRAIN_MODEL=$PRETRAIN_MODEL"
echo "BENCHMARK_NAME=$BENCHMARK_NAME"
echo "EXP_DIR=$EXP_DIR"

nvidia-smi -L || true

# ===== CUDA check =====

python - <<'PY'
import os
import torch

print("torch =", torch.__version__)
print("torch.version.cuda =", torch.version.cuda)
print("CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("cuda.is_available =", torch.cuda.is_available())
print("cuda.device_count =", torch.cuda.device_count())

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available")

print("cuda.device_name =", torch.cuda.get_device_name(0))
PY

# ===== Lifelong imitation learning =====

srun --ntasks=1 \
    --cpus-per-task="${SLURM_CPUS_PER_TASK:-16}" \
    --gres=gpu:1 \
    --gpu-bind=single:1 \
    torchrun \
    --nproc_per_node=1 \
    --rdzv_backend=c10d \
    --rdzv_endpoint="localhost:$PORT" \
    libero/lifelong/main.py \
        seed=100 \
        benchmark_name="$BENCHMARK_NAME" \
        policy=bc_foundation_hidra_policy \
        lifelong=hidra \
        folder="$DATASET_DIR" \
        bddl_folder="$BDDL_DIR" \
        init_states_folder="$INIT_STATES_DIR" \
        pretrain_model_path="$PRETRAIN_MODEL" \
        exp="$EXP_DIR"