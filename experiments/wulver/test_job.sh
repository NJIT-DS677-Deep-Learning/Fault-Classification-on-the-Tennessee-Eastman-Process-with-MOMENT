#!/bin/bash -l
# Short timing job: checks the GPU, memory use and speed before the full sweep.
# Submit from the repo folder:  sbatch experiments/wulver/test_job.sh
#SBATCH --job-name=tep_test
#SBATCH --output=experiments/wulver/logs/%x.%j.out
#SBATCH --error=experiments/wulver/logs/%x.%j.err
#SBATCH --partition=course_gpu
#SBATCH --account=2026-fall-ds-677-ikoutis-ay389
#SBATCH --qos=course
#SBATCH --time=00:45:00
#SBATCH --ntasks=2
#SBATCH --gres=gpu:a100_10g:1

COURSE_DIR=/course/2026/fall/ds/677/ikoutis/ay389
cd $SLURM_SUBMIT_DIR
export HF_HOME=$COURSE_DIR/hf_cache
module load CUDA
module load Miniforge3
source $(conda info --base)/etc/profile.d/conda.sh
conda activate $COURSE_DIR/envs/tep

nvidia-smi
python experiments/train.py --model pretrained --data_pct 1 --epochs 1 --lr 1e-4 \
    --train_stride 32 --val_runs 2 --test_runs 2 --no_window_norm --bf16 \
    --log_every 10 --out_dir experiments/smoke_tests
nvidia-smi --query-gpu=memory.used,memory.total --format=csv