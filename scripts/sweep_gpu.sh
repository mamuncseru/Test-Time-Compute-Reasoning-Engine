#!/bin/bash
#SBATCH --job-name=ttc-sweep
#SBATCH --partition=gpu
#SBATCH --nodelist=nedc_012
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=runs/sweep_%j.log
set -euo pipefail
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=name --format=csv,noheader
python3 -m ttc sweep --backend hf --model "${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}" \
  --split "${SPLIT:-test}" --n-problems "${NPROB:-250}" --n "${POOL_N:-64}" \
  --max-tokens 512 --max-batch 256 --replicates 16 --tag "${TAG:-hf_test_n64}"
