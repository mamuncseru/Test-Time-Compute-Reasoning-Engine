#!/bin/bash
#SBATCH --job-name=ttc-probe
#SBATCH --partition=gpu
#SBATCH --nodelist=nedc_012
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=bench/probe_%j.log
set -euo pipefail
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for m in Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct; do
  echo "================ $m"
  python3 bench/probe.py --model "$m" --n-problems 100
done
