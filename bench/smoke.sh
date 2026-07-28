#!/bin/bash
#SBATCH --job-name=ttc-smoke
#SBATCH --partition=gpu
#SBATCH --nodelist=nedc_012
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=bench/smoke_%j.log
set -euo pipefail
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python3 bench/smoke_hf.py
