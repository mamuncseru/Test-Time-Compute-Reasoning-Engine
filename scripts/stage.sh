#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodelist=nedc_012
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=runs/%x_%j.log
set -euo pipefail
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "stage=$STAGE on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
eval "$CMD"
