# Wulver jobs

Batch job scripts and logs for running the project on NJIT's Wulver cluster. Wulver runs the larger data sizes of the sweep (10%, 25% and 100% of training runs × 2 models × 3 seeds = 18 jobs). The smaller sizes (1% and 5%, 12 runs) run on a Kaggle GPU.

## Scripts

| File | Type | Purpose |
|---|---|---|
| `install_env.sh` | CPU job | Copies the course `ds677` conda environment to `envs/tep` and adds MOMENT |
| `prepare_data.sh` | CPU job | Converts the TEP CSVs to Parquet and downloads MOMENT (one time) |
| `test_job.sh` | GPU job | Short timing run to check GPU memory and speed before the sweep |
| `sweep.sh` | GPU job array | Data-scale sweep: 18 jobs, one per model, data size and seed |
| `logs/` | | Job output (`.out`) and error (`.err`) files |

## Order

Run from the repository folder inside the course directory, after building the course `ds677` environment:

```bash
sbatch experiments/wulver/install_env.sh
sbatch experiments/wulver/prepare_data.sh
sbatch experiments/wulver/test_job.sh
sbatch experiments/wulver/sweep.sh
```

Wait for each job to finish before submitting the next one.

Results are saved to `experiments/results/`, one JSON file per run.

## Run times

Training time per job on a 10 GB A100 slice with bf16, 10 epochs:

| Data size | Training windows | Minutes per job (typical) | Minutes per job (slowest) |
|---|---|---|---|
| 10% | 13,230 | 62 | 80 |
| 25% | 32,928 | 146 | 192 |
| 100% | 132,300 | 562 | 728 |

All 18 jobs ran at the same time. A few jobs were about 30% slower than the rest, most likely because they shared a GPU with other users' jobs. The whole array finished in about 12 hours.