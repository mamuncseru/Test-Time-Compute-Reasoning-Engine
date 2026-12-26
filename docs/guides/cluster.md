# Running on a GPU Cluster

The Slurm scripts in `scripts/` and `bench/` were written for a specific site
(`gpu` partition, node `nedc_012` with 4× NVIDIA A40 48 GB GPUs and no egress
on compute nodes). Adjust `#SBATCH --partition`, `--nodelist`, and `--gres` for
your own cluster before submitting.

---

## Site-specific environment flags

Every Slurm wrapper sets three environment variables:

```bash
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=src
```

- `HF_HUB_OFFLINE=1` + `resolve_model_path()` in `src/ttc/backends/hf.py`
  loads weights directly from the local HuggingFace snapshot directory. This
  works on compute nodes with no internet access and avoids a `transformers`
  4.57 bug where tokenizer loading calls the Hub even when offline. Pre-fetch
  models on the login node first (see the
  [reproduction guide](reproduce.md#2-pre-fetch-the-models)).
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` reduces allocator
  fragmentation during long batched sweeps and PRM scoring passes.

---

## GPU memory budget

Measured on A40 48 GB GPUs in `bfloat16`:

- `Qwen2.5-0.5B-Instruct` sampling at `max_batch=256`: **~4.3 GiB**
  (~2,914 tok/s).
- `Qwen2.5-0.5B-Instruct` `score_logprobs` at `score_batch=32`,
  `score_chunk=64`: peaks at **~7.3 GiB** (chunked `logit - logsumexp` avoids
  materialising a full-vocabulary float32 tensor over the 152k vocabulary).
- `Qwen2.5-1.5B-Instruct` greedy at `max_batch=64`: **~8.2 GiB**
  (~1,476 tok/s).
- `Qwen2.5-Math-PRM-7B` scoring at `max_batch=16` with `use_cache=False`:
  fits comfortably on one 48 GB GPU (~25 min for 16,000 solutions).
- `ttc beam` loads both `Qwen2.5-0.5B-Instruct` and `Qwen2.5-Math-PRM-7B` on
  the same GPU and processes `batch_problems=32` problems at `width=4`
  (128 concurrent prefixes) so memory stays bounded through depth 8.

If you are running on a 24 GB GPU, lower `--max-batch` on `sweep` and `prm`,
and `--batch-problems` on `beam`.

---

## Slurm wrappers included

| Script | Purpose |
| --- | --- |
| `bench/probe.sh` | Runs `bench/probe.py` (Phase 0 throughput and greedy accuracy probe) |
| `bench/smoke.sh` | GPU smoke tests (`bench/smoke_hf.py` and `bench/smoke_prm.py`) |
| `bench/diag.sh` | Verifies chunked `score_logprobs` against an unpadded batch-1 reference (`bench/diag_logprob.py`) |
| `scripts/sweep_gpu.sh` | Submits a single `ttc sweep` job with env overrides (`MODEL`, `SPLIT`, `NPROB`, `POOL_N`, `TAG`) |
| `scripts/stage.sh` | Generic 1-GPU Slurm template executing `$CMD` with logs under `runs/%x_%j.log` |
| `scripts/run_benchmark.sh` | Submits the parallel GPU stages (`baseline`, `prm`, `beam`, `trainpool`), and `finish` runs `assemble` + `report` |

Example submission flow on a 4-GPU node:

```bash
# 1. Build the test sample pool first (needed before test PRM scoring)
sbatch scripts/sweep_gpu.sh

# 2. Submit baselines, test PRM, beam search, and train pool in parallel
./scripts/run_benchmark.sh

# 3. Once trainpool finishes, score the train pool with PRM, then tune + adaptive
sbatch -J trainprm --export=ALL,STAGE=trainprm,CMD="python3 -m ttc prm --pool runs/pools/pool_d0d65256444ffb45.jsonl --out runs/prm_meta_train.json" scripts/stage.sh

# 4. Run CPU stages (tune, adaptive) and finish assembly + report
PYTHONPATH=src python3 -m ttc tune --train-pool runs/pools/pool_d0d65256444ffb45.jsonl --out runs/tuning.json
PYTHONPATH=src python3 -m ttc adaptive --train-pool runs/pools/pool_d0d65256444ffb45.jsonl --test-pool runs/pools/pool_a5d5a7b006205aa7.jsonl --out runs/adaptive.json
./scripts/run_benchmark.sh finish
```

Note that `scripts/run_benchmark.sh finish` does not automatically pass
`--tuning runs/tuning.json`; pass it explicitly to `python3 -m ttc assemble`
when you want the train-tuned vote temperatures included (as in the
[reproduction guide](reproduce.md#5-tune-run-adaptive-replay-assemble-and-report)).
