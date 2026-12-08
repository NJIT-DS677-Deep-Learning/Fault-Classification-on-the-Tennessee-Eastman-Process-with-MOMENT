# Fault Classification on the Tennessee Eastman Process with MOMENT

> **Claim:** "I claim that pretrained MOMENT achieves a higher macro F1 score in classifying Tennessee Eastman Process faults than the same model trained from scratch when training data is limited, and I will test it against the from-scratch model on the extended TEP dataset (Rieth et al., 2017) using 1%, 5%, 10%, 25% and 100% of the training runs."

**Author:** Avinash Yalamanchi
**Course:** DS 677 Deep Learning, NJIT
**Track:** Industry Application (individual project)
**Report:** [`report/Milestone3_Report.md`](report/Milestone3_Report.md)

## Overview

Chemical plants have hundreds of sensors, and when something goes wrong, the warning signs are spread across many of them. Deep learning can help catch these faults, but real plants rarely have much labeled fault data because faults are rare and costly.

This project tests whether a pretrained time-series foundation model, MOMENT, can make up for that. Pretrained MOMENT is compared against the same model trained from random weights, at several training set sizes, on the Tennessee Eastman Process (TEP), a simulated chemical plant that is a standard benchmark for fault detection. PCA monitoring, a method widely used in industry, is included as a reference.

## Project summary

| Component | Details |
|---|---|
| Model | MOMENT (`AutonLab/MOMENT-1-base`), fully fine-tuned for 21-class fault classification (20 faults plus normal) |
| Baseline | The same MOMENT model trained from scratch, with its own learning rate tuning |
| Dataset | Extended TEP dataset (Rieth et al., 2017): 52 sensors, 20 fault types plus normal operation, 500 simulation runs each |
| Main metric | Macro F1 across all 21 classes |
| Other metrics | Per-class recall, detection ROC-AUC, confusion matrices |
| Replication anchor | PCA (T² and Q) detection rates compared to published TEP results (Sun et al., 2019) |
| Perturbation study | Data-scale sweep: 1%, 5%, 10%, 25% and 100% of training runs, with 3 random seeds each |
| Compute | 1% and 5% on a Kaggle T4 GPU; 10%, 25% and 100% as batch jobs on NJIT's Wulver cluster |

MOMENT's pretraining corpus (the Time Series Pile) was checked and does not contain TEP. See `experiments/pretraining_data_check.txt` and Section A of the report.

## Results

**[—————PLACEHOLDER FOR RESULTS—————]**

**Replication anchor:** PCA run with the published settings matches Sun et al. (2019) within 2.77 percentage points on average across faults 1 to 20. Full table: [`experiments/results/pca_comparison.md`](experiments/results/pca_comparison.md).

Full results and analysis are in the [report](report/Milestone3_Report.md).

## Links

- Model: [MOMENT on Hugging Face](https://huggingface.co/AutonLab/MOMENT-1-base)
- Paper: [MOMENT: A Family of Open Time-series Foundation Models](https://huggingface.co/papers/2402.03885)
- Pretraining corpus: [Time Series Pile](https://huggingface.co/datasets/AutonLab/Timeseries-PILE)
- Dataset: [Tennessee Eastman Process CSV (Kaggle)](https://www.kaggle.com/datasets/afrniomelo/tep-csv)

## Data

The dataset is not stored in this repository because of its size (about 5 GB). Download it from Kaggle and place the four CSV files in the `data/` folder:

- `TEP_FaultFree_Training.csv`
- `TEP_FaultFree_Testing.csv`
- `TEP_Faulty_Training.csv`
- `TEP_Faulty_Testing.csv`

See `data/README.md` for details on runs, samples and when each fault starts.

## How to run

These steps work on macOS and Linux with **Python 3.11** (`momentfm` does not install on newer versions). Run every command from the repository folder.

**1. Get the code**

```bash
git clone https://github.com/NJIT-DS677-Deep-Learning/Fault-Classification-on-the-Tennessee-Eastman-Process-with-MOMENT.git
cd Fault-Classification-on-the-Tennessee-Eastman-Process-with-MOMENT
```

**2. Set up Python**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**3. Add the data**

Download the dataset from Kaggle and copy the four CSV files into `data/`. The first run converts them to Parquet for faster loading.

**4. Check the pretraining data**

```bash
python experiments/check_pretraining_data.py
```

**5. Run the PCA baseline and replication**

```bash
python experiments/run_pca.py
python experiments/run_pca.py --n_components 12 --false_alarm_rate 0.025 --out experiments/results/pca_replication.json
python experiments/compare_pca.py
```

**6. Train MOMENT**

```bash
python experiments/train.py --model pretrained --data_pct 5 --seed 1 --lr 1e-4 \
    --epochs 10 --train_stride 32 --eval_stride 32 --no_window_norm
python experiments/train.py --model scratch --data_pct 5 --seed 1 --lr 3e-5 \
    --epochs 10 --train_stride 32 --eval_stride 32 --no_window_norm
```

These are the settings used in the sweep. MOMENT training is slow without a GPU, so use Kaggle or Wulver for full runs.

**7. Analyze the results**

**[—————PLACEHOLDER FOR ANALYSIS SCRIPT (experiments/analyze.py) AND HOW TO RUN IT—————]**

## Training settings

| Setting | Value | Why |
|---|---|---|
| Window | 64 samples (3.2 hours), labeled by its last sample | The model never sees data from after the moment it classifies |
| Padding | None | Feeding 64-step windows directly is about 7× faster than padding to 512 and keeps padding out of the prediction |
| Per-window normalization | Off (`--no_window_norm`) | MOMENT's default normalization hid step-change faults (faults 1 and 4 went from 0 to about 1.0 recall with it off) |
| Strides | 32 for training and evaluation | Neighboring windows overlap heavily at smaller strides |
| Learning rate | 1e-4 (pretrained), 3e-5 (from scratch) | Best validation macro F1 out of 3e-5, 1e-4 and 3e-4 (`experiments/lr_tuning/`) |
| Epochs | 10, keeping the best validation epoch | |
| Test set | 50 test runs per class, identical for every run | |

## Running on Kaggle

The 1% and 5% sweep runs use a free Kaggle GPU. The dataset is already hosted on Kaggle.

1. Open the [dataset page](https://www.kaggle.com/datasets/afrniomelo/tep-csv) and click **New Notebook**.
2. In the notebook settings, set **Accelerator** to **GPU T4 x2** and turn **Internet** on.
3. Run:

```python
!git clone https://github.com/NJIT-DS677-Deep-Learning/Fault-Classification-on-the-Tennessee-Eastman-Process-with-MOMENT.git
%cd Fault-Classification-on-the-Tennessee-Eastman-Process-with-MOMENT

!pip install -q --no-deps momentfm
!pip install -q "transformers==4.45.2" "huggingface_hub<1.0" pyarrow

!mkdir -p data && cp /kaggle/input/datasets/afrniomelo/tep-csv/*.csv data/
```

Kaggle uses a newer Python than `momentfm` supports, so it is installed without its pinned versions. For long runs, use **Save Version → Save & Run All** so the notebook keeps running after the browser closes, and download result files from the version's **Output** tab.

## Running on Wulver

The 10%, 25% and 100% sweep runs are batch jobs on NJIT's Wulver cluster, using the DS 677 course account and one 10 GB A100 slice per job. See [`experiments/wulver/README.md`](experiments/wulver/README.md) for the scripts and the order to run them.

## Repository layout

```
README.md                           claim statement, links, how to run
requirements.txt                    Python packages
data/                               local copy of the dataset (not committed)
src/
├── data.py                         loading, labeling, splitting and windowing
├── model.py                        MOMENT, pretrained or from scratch
└── pca_baseline.py                 PCA monitoring with T² and Q statistics
experiments/
├── train.py                        trains and tests one MOMENT run
├── run_pca.py                      runs the PCA baseline
├── compare_pca.py                  compares PCA with published results
├── check_pretraining_data.py       checks MOMENT's pretraining corpus for TEP
├── pretraining_data_check.txt      result of the pretraining check
├── lr_tuning/                      learning rate tuning results
├── normalization_check/            per-window normalization comparison
├── results/                        PCA and sweep results (one JSON file per run)
└── wulver/                         Wulver job scripts and logs
report/                             report source and final PDF
demo/                               self-contained demo notebook
```

## References

- Downs, J. J., and Vogel, E. F. (1993). A plant-wide industrial process control problem. *Computers & Chemical Engineering*, 17(3), 245–255.
- Goswami, M., Szafer, K., Choudhry, A., Cai, Y., Li, S., and Dubrawski, A. (2024). MOMENT: A Family of Open Time-series Foundation Models. *ICML*.
- Rieth, C. A., Amsel, B. D., Tran, R., and Cook, M. B. (2017). Additional Tennessee Eastman Process Simulation Data for Anomaly Detection Evaluation. Harvard Dataverse.
- Sun, W., Paiva, A. R. C., Xu, P., Sundaram, A., and Braatz, R. D. (2019). Fault Detection and Identification Using Bayesian Recurrent Neural Networks. arXiv:1911.04386.