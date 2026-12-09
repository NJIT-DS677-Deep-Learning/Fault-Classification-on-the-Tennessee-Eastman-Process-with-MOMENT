#!/bin/bash -l
#!/bin/bash -l
# Data-scale sweep: 10%, 25% and 100% of training runs x 2 models x 3 seeds = 18 jobs (1% and 5% run on Kaggle).
# Submitted in two groups so shorter jobs get a shorter time limit:
#   sbatch --array=0-5,9-14 --time=04:00:00 experiments/wulver/sweep.sh   # 10% and 25%
#   sbatch --array=6-8,15-17 experiments/wulver/sweep.sh                  # 100%
#SBATCH --job-name=tep_sweep
#SBATCH --array=0-17
#SBATCH --output=experiments/wulver/logs/%x_%A_%a.out
#SBATCH --error=experiments/wulver/logs/%x_%A_%a.err
#SBATCH --partition=course_gpu
#SBATCH --account=2026-fall-ds-677-ikoutis-ay389
#SBATCH --qos=course
#SBATCH --time=16:00:00
#SBATCH --ntasks=2
#SBATCH --gres=gpu:a100_10g:1

# Best learning rates from tuning at 1% data (by validation macro F1)
LR_PRETRAINED=1e-4
LR_SCRATCH=3e-5

MODELS=(pretrained scratch)
SIZES=(10 25 100)
SEEDS=(1 2 3)

i=$SLURM_ARRAY_TASK_ID
MODEL=${MODELS[$(( i / 9 ))]}
SIZE=${SIZES[$(( (i / 3) % 3 ))]}
SEED=${SEEDS[$(( i % 3 ))]}
if [ "$MODEL" = "pretrained" ]; then LR=$LR_PRETRAINED; else LR=$LR_SCRATCH; fi
echo "Job $i: model=$MODEL data_pct=$SIZE seed=$SEED lr=$LR"

COURSE_DIR=/course/2026/fall/ds/677/ikoutis/ay389
cd $SLURM_SUBMIT_DIR
export HF_HOME=$COURSE_DIR/hf_cache
module load CUDA
module load Miniforge3
source $(conda info --base)/etc/profile.d/conda.sh
conda activate $COURSE_DIR/envs/tep

python experiments/train.py --model "$MODEL" --data_pct "$SIZE" --seed "$SEED" --lr "$LR" \
    --epochs 10 --train_stride 32 --eval_stride 32 --no_window_norm --bf16 \
    --log_every 200 --out_dir experiments/results