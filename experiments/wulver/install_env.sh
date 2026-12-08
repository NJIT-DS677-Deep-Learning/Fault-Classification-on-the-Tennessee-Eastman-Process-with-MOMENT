#!/bin/bash -l
# Builds the project environment as a CPU job: a copy of the course ds677 environment plus MOMENT.
# Run AFTER building ds677 (course guide, Appendix B). Submit from the repo folder:
#   sbatch experiments/wulver/install_env.sh
#SBATCH --job-name=tep_install
#SBATCH --output=experiments/wulver/logs/%x.%j.out
#SBATCH --partition=course
#SBATCH --account=2026-fall-ds-677-ikoutis-ay389
#SBATCH --qos=course
#SBATCH --time=01:00:00
#SBATCH --ntasks=4
#SBATCH --mem=16G

COURSE_DIR=/course/2026/fall/ds/677/ikoutis/ay389
module load Miniforge3
source $(conda info --base)/etc/profile.d/conda.sh

# Copy ds677 so the course environment stays untouched
conda create -y --clone $COURSE_DIR/envs/ds677 -p $COURSE_DIR/envs/tep
conda activate $COURSE_DIR/envs/tep

# MOMENT, with library versions it works with (its own pins are too old)
pip install --no-deps momentfm
pip install "transformers==4.45.2" "huggingface_hub<1.0"

python -c "import torch, transformers, momentfm, pyarrow; print('Environment ready:', torch.__version__, transformers.__version__)"