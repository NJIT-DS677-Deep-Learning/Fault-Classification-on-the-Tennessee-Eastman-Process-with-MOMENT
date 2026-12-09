#!/bin/bash -l
# One-time data and model preparation as a CPU job: converts the CSVs to Parquet and downloads MOMENT.
# Submit from the repo folder:  sbatch experiments/wulver/prepare_data.sh
#SBATCH --job-name=tep_prepare
#SBATCH --output=experiments/wulver/logs/%x.%j.out
#SBATCH --partition=course
#SBATCH --account=2026-fall-ds-677-ikoutis-ay389
#SBATCH --qos=course
#SBATCH --time=01:00:00
#SBATCH --ntasks=4
#SBATCH --mem=32G

COURSE_DIR=/course/2026/fall/ds/677/ikoutis/ay389
cd $SLURM_SUBMIT_DIR
export HF_HOME=$COURSE_DIR/hf_cache   # keep the model download out of the small home folder
module load Miniforge3
source $(conda info --base)/etc/profile.d/conda.sh
conda activate $COURSE_DIR/envs/tep
export PYTHONPATH=$SLURM_SUBMIT_DIR

python -c "
from pathlib import Path
from src.data import FILES, read_runs
for split in FILES.values():
    for name in split:
        read_runs(Path('data') / name, [1])
print('Data ready')
"

python -c "
from src.model import build_model
build_model(pretrained=True)
print('MOMENT ready')
"