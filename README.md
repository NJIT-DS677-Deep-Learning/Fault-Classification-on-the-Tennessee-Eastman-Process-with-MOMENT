# Fault-Classification-on-the-Tennessee-Eastman-Process-with-MOMENT

**Claim:** "I claim that pretrained MOMENT achieves a higher macro F1 score in classifying Tennessee Eastman Process faults than the same model trained from scratch when training data is limited, and I will test it against the from-scratch model on the extended TEP dataset (Rieth et al., 2017) using 1%, 5%, 10%, 25% and 100% of the training runs."

## Overview

Chemical plants have hundreds of sensors, and when something goes wrong, the warning signs are spread across many of them. Deep learning can help catch these faults, but real plants rarely have much labeled fault data because faults are rare and costly.

This project tests whether a pretrained time-series foundation model, MOMENT, can make up for that. Pretrained MOMENT is compared against the same model trained from random weights, at several training set sizes, on the Tennessee Eastman Process (TEP), a simulated chemical plant that is a standard benchmark for fault detection. PCA monitoring, a method widely used in industry, is included as a reference.

## Project summary

| Component | Details |
|---|---|
| Model | MOMENT (`AutonLab/MOMENT-1-base`), fine-tuned for 21-class fault classification (20 faults plus normal) |
| Baseline | The same MOMENT model trained from scratch, with the same tuning budget |
| Dataset | Extended TEP dataset (Rieth et al., 2017): 52 sensors, 20 fault types plus normal operation, 500 simulation runs each |
| Main metric | Macro F1 across all 21 classes |
| Other metrics | Per-fault recall and ROC-AUC |
| Replication anchor | PCA (T² and Q) detection rates compared to published TEP results |
| Perturbation study | Data-scale sweep: 1%, 5%, 10%, 25% and 100% of training runs, with 3 random seeds each |
| Compute | Sweep runs as batch jobs on NJIT's Wulver cluster |
## Pretraining data check

To keep the comparison fair, MOMENT's pretraining corpus (the Time Series Pile) was checked for TEP. The corpus is made up of the Informer/Autoformer forecasting datasets, the Monash forecasting
archive, the UCR classification archive and the TSB-UAD anomaly benchmark. None of them include the Tennessee Eastman Process. `experiments/check_pretraining_data.py` repeats this check and
saves the result.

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

These steps work on macOS and Linux with Python 3.10 or newer. Run every command from the repository folder.

**1. Get the code**

```bash
git clone https://github.com/NJIT-DS677-Deep-Learning/Fault-Classification-on-the-Tennessee-Eastman-Process-with-MOMENT.git
cd Fault-Classification-on-the-Tennessee-Eastman-Process-with-MOMENT
```

**2. Set up Python**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**3. Add the data**

Download the dataset from Kaggle and copy the four CSV files into `data/`.

**4. Check that the data loads**

```bash
python -c "
from src.data import *
train_pool, val_runs = split_runs()
df = load_split('data', 'train', train_pool[:2])
print(df.groupby('faultNumber')['label'].value_counts().head(6))
mean, std = fit_scaler(df)
X, y = make_windows(df, mean, std)
print(X.shape)
"
```

Each fault should show 40 samples labeled 0 (before the fault starts) and 960 labeled with the fault number. The window shape should be `(number of windows, 52, 64)`.

**5. Run the PCA baseline**

```bash
python experiments/run_pca.py
```

This fits PCA on 50 fault-free training runs, tests it on 20 runs of every fault, and prints the false alarm rate, detection ROC-AUC and detection rate for each fault. Results are saved to `experiments/results/pca_results.json`. Reading the large test file takes a few minutes.

Optional settings:

```bash
python experiments/run_pca.py --train_runs 100 --test_runs 50 --false_alarm_rate 0.01
```

**6. Run the pretraining data check**

```bash
python experiments/check_pretraining_data.py
```
**IN PROGRESS**

## Repository layout

```
README.md                         claim statement, links, how to run
requirements.txt                  Python packages
data/                             local copy of the dataset (not committed)
src/
├── data.py                       loading, labeling, splitting and windowing
└── pca_baseline.py               PCA monitoring with T² and Q statistics
experiments/
├── run_pca.py                    runs the PCA baseline
├── check_pretraining_data.py     checks MOMENT's pretraining corpus for TEP
└── wulver/                       Wulver job scripts and logs
report/                           report drafts and final PDF source
demo/                             self-contained demo notebook
```

## References

- Rieth, C. A., Amsel, B. D., Tran, R., and Cook, M. B. (2017). Additional Tennessee Eastman Process Simulation Data for Anomaly Detection Evaluation. Harvard Dataverse.
- Goswami, M., et al. (2024). MOMENT: A Family of Open Time-series Foundation Models. ICML.
