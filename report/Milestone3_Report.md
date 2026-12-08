# Fault Classification on the Tennessee Eastman Process with a Pretrained Time-Series Foundation Model

**Author:** Avinash Yalamanchi
**Course:** DS 677 Deep Learning, NJIT
**Track:** Industry Application (individual project)
**Repository:** https://github.com/NJIT-DS677-Deep-Learning/Fault-Classification-on-the-Tennessee-Eastman-Process-with-MOMENT

> **Claim:** "I claim that pretrained MOMENT achieves a higher macro F1 score in classifying Tennessee Eastman Process faults than the same model trained from scratch when training data is limited, and I will test it against the from-scratch model on the extended TEP dataset (Rieth et al., 2017) using 1%, 5%, 10%, 25% and 100% of the training runs."

---

## A. Model and Claim

### Motivation

Chemical plants record hundreds of sensors around the clock. When equipment fails or an input changes, the warning signs are spread across many of these sensors at once and are easy to miss. Deep learning models can learn these patterns, but they usually need many labeled examples of each fault. Real plants rarely have that, because faults are rare and costly, and labeling them takes expert time. This project asks whether a model that has already been pretrained on a large and varied collection of time series can learn plant faults from much less labeled data.

### Dataset

The Tennessee Eastman Process (TEP) is a simulated chemical plant released by Eastman Chemical (Downs and Vogel, 1993). It is the standard benchmark for process monitoring. This project uses the extended version of the dataset (Rieth et al., 2017), obtained as CSV files from Kaggle.

| Property | Value |
|---|---|
| Sensors | 52 (41 measurements, 11 manipulated variables), sampled every 3 minutes |
| Classes | 21: normal operation plus 20 fault types |
| Simulation runs | 500 per class in the training files and 500 per class in the testing files |
| Training runs | 500 samples each; the fault starts after sample 20 |
| Testing runs | 960 samples each; the fault starts after sample 160 |

Samples before a fault starts are labeled as normal. Runs with the same run number share a random seed across the fault-free and faulty files, so every split in this project is made by whole run number, the same way in every file.

### Model

MOMENT (Goswami et al., 2024) is an open time-series foundation model on Hugging Face (`AutonLab/MOMENT-1-base`). It is a transformer encoder that splits each series into patches of 8 time steps and was pretrained by reconstructing masked patches across a large collection of public time series, the Time Series Pile. Each sensor is processed as its own series, and a classification head combines all 52 sensors to predict one of the 21 classes. Both the pretrained model and the baseline are fully fine-tuned: every layer is trained, not only the final layer.

### Pretraining data check

If TEP were part of MOMENT's pretraining data, the pretrained model would have an unfair head start. The Time Series Pile was checked by listing every file in the published corpus (`experiments/check_pretraining_data.py`). It contains 2,441 files from four collections: the Informer/Autoformer forecasting datasets, the Monash forecasting archive, the UCR classification archive and the TSB-UAD anomaly benchmark. No file name matches the Tennessee Eastman Process. The closest dataset is GHL in TSB-UAD, an industrial heating loop from a different process. Any advantage of the pretrained model therefore comes from general time-series pretraining, not from having seen TEP.

### Claim and measurement

The claim compares pretrained MOMENT with the identical architecture trained from random weights, at five training set sizes. Training subsets are built from whole runs, are balanced across classes, and are nested, so each smaller subset is contained in the next larger one.

| Measure | Role |
|---|---|
| Macro F1 across all 21 classes | Main metric; the claim is judged on it |
| Per-class recall | Shows which faults each model catches or misses |
| Detection ROC-AUC (normal vs any fault) | Threshold-free comparison that also applies to PCA |

### Setup decisions

Three setup checks were run on a Kaggle T4 GPU before the main experiment. Each decision is applied identically to both models.

**1. No padding to 512 steps.** MOMENT's default input length is 512 steps, so the first version of the code padded each 64-step window to 512. MOMENT's position encoding accepts shorter inputs, and its classification head averages over all patches, including padding. Feeding the 64-step window directly cut one training epoch on the smallest test from 15.3 minutes to 2.1 minutes and stopped the padding from diluting predictions.

**2. Per-window normalization turned off.** MOMENT normalizes each window by its own mean and spread before the model sees it. This removes a sensor's average level within the window, which hides faults that shift a sensor to a new steady level. A one-epoch test on the smallest data size showed the effect clearly:

| Setting | Macro F1 | Recall, fault 1 | Recall, fault 4 | Recall, fault 5 | Recall, fault 7 |
|---|---|---|---|---|---|
| Normalization on (MOMENT default) | 0.381 | 0.00 | 0.00 | 0.12 | 0.02 |
| Normalization off | 0.686 | 0.96 | 1.00 | 0.30 | 0.38 |

All main runs use normalization off. The data is already standardized across the whole training set using normal operating data, so the model still receives well-scaled inputs.

**3. Window settings.** Windows are 64 samples long (3.2 hours of plant time) and labeled by their last sample, so the model never sees data from after the moment it is classifying. Training windows start every 32 samples and evaluation windows every 32 samples. Neighboring windows at smaller strides overlap heavily, so this keeps the full data coverage while making the sweep feasible within the course compute budget.

---

## B. Baseline

### From-scratch MOMENT

The baseline is the same MOMENT architecture built from its configuration file without loading the pretrained weights. The Project Guide lists the non-pretrained version of the same model as a sensible baseline. Because only the starting weights differ, any gap between the two models measures the effect of pretraining.

### Fair tuning

A pretrained model usually prefers a smaller learning rate than a model trained from scratch, so each model was tuned separately with the same budget. Three learning rates were tried for each model at 1% of the training runs for 3 epochs, and the best was chosen by **validation** macro F1. Test scores were not used for this choice.

| Learning rate | Pretrained (val macro F1) | From scratch (val macro F1) |
|---|---|---|
| 3e-5 | 0.808 | **0.772** |
| 1e-4 | **0.816** | 0.771 |
| 3e-4 | 0.783 | 0.697 |

The selected learning rates are **1e-4 for the pretrained model** and **3e-5 for the from-scratch model**. For the from-scratch model, 3e-5 and 1e-4 are effectively tied, and the higher validation score decided the choice as planned.

### Training settings

| Setting | Value |
|---|---|
| Optimizer | AdamW |
| Batch size | 16 |
| Epochs | 10, keeping the epoch with the best validation macro F1 |
| Validation | 10 held-out training runs per class |
| Test | 50 test runs per class, identical for every run |
| Seeds | 3 per setting |

### Normal operation and faults 3, 9 and 15

In every tuning run, recall for normal operation was 0.00. Faults 3, 9 and 15 are known to be nearly indistinguishable from normal operation in TEP. In this dataset, runs with the same number share a random seed, so these fault runs are almost identical copies of the matching normal run. The model sees near-identical windows labeled 0, 3, 9 and 15 and cannot separate them. This affects both models equally. Results are reported with all 21 classes, as claimed, and also without these four classes, and the saved confusion matrices show where normal windows are assigned.

---

## C. Replication Anchor

### PCA monitoring

PCA monitoring with Hotelling's T² and Q statistics is the standard data-driven method used in industry. PCA is fit on normal operating data only, and a sample raises an alarm when either statistic exceeds a limit set on held-out normal data. The main PCA baseline keeps enough components for 90% of the variance (32 components) and sets each statistic's limit at 1% false alarms, giving a combined false alarm rate of 1.7% and a detection ROC-AUC of 0.886 on the test runs.

### Comparison with published results

To check that the data pipeline and evaluation are correct, PCA was rerun with the settings of a published TEP study: Sun, Paiva, Xu, Sundaram and Braatz (2019), Table 1, r-PCA with 12 components, T² and Q combined, and limits set for a 5% false alarm rate. Each statistic's limit was set at 2.5%, giving a combined false alarm rate of 3.86%.

| Fault | This project (%) | Published r-PCA (%) | Difference |
|---|---|---|---|
| False alarm rate | 3.86 | 5.00 | -1.14 |
| 1 | 99.72 | 99.75 | -0.03 |
| 2 | 98.78 | 98.75 | +0.03 |
| 3 | 5.76 | 7.00 | -1.24 |
| 4 | 99.71 | 98.88 | +0.83 |
| 5 | 32.21 | 32.62 | -0.41 |
| 6 | 100.00 | 100.00 | +0.00 |
| 7 | 100.00 | 100.00 | +0.00 |
| 8 | 97.68 | 98.00 | -0.32 |
| 9 | 6.01 | 7.88 | -1.87 |
| 10 | 47.03 | 54.13 | -7.10 |
| 11 | 76.47 | 74.25 | +2.22 |
| 12 | 98.91 | 99.00 | -0.09 |
| 13 | 96.19 | 95.50 | +0.69 |
| 14 | 99.97 | 100.00 | -0.03 |
| 15 | 6.68 | 10.62 | -3.94 |
| 16 | 27.04 | 46.50 | -19.46 |
| 17 | 90.03 | 93.13 | -3.10 |
| 18 | 93.51 | 90.38 | +3.13 |
| 19 | 31.19 | 25.12 | +6.07 |
| 20 | 53.31 | 58.25 | -4.94 |

The mean absolute difference across faults 1 to 20 is **2.77 percentage points**. Twelve of the twenty faults agree within 2 points, and the overall pattern matches the published one: faults 1, 2, 4, 6, 7, 8, 12, 13 and 14 are detected almost every time, faults 3, 9 and 15 are detected at roughly the false alarm rate, and the remaining faults fall in between. The classic fault 4 result is also reproduced: Q detects it almost every time while T² mostly misses it.

### Why the results are not identical

1. **False alarm rate.** This run's combined false alarm rate is 3.86% compared with 5.00% in the published study. Stricter limits catch slightly fewer borderline faults, which explains most of the small negative differences.
2. **Dataset version.** The published study used the original, smaller TEP data (480 normal training samples). This project uses the extended dataset of Rieth et al. (2017), with different simulation runs and a fault start after sample 20 in the training runs.
3. **Fault 16.** The largest gap is fault 16, an unknown disturbance in TEP whose effect varies widely between runs. With 20 test runs per fault, its detection rate is sensitive to which runs are sampled and to the alarm limit.

The close agreement across most faults indicates that the data loading, labeling and evaluation in this project are working as intended, so the MOMENT results in Sections D and E are computed on a verified pipeline.

---

## D. Perturbation Study

*To be completed when the sweep finishes.*

Data-scale sweep: both models trained on 1%, 5%, 10%, 25% and 100% of the training runs, with 3 seeds each. The 1% and 5% runs were run on a Kaggle T4 GPU and the 10%, 25% and 100% runs as batch jobs on NJIT's Wulver cluster. Planned content: macro F1 against training data size for both models, detection ROC-AUC with PCA as a reference line, and variation across seeds.

---

## E. Analysis and Outlook

*To be completed when the sweep finishes.*

Planned content: whether the claim held and at which data sizes, per-fault recall and confusion matrices, results with and without classes 0, 3, 9 and 15, the effect of per-window normalization, limitations, and next steps, including testing the approach on real plant data.

---

## References

- Downs, J. J., and Vogel, E. F. (1993). A plant-wide industrial process control problem. *Computers & Chemical Engineering*, 17(3), 245–255.
- Goswami, M., Szafer, K., Choudhry, A., Cai, Y., Li, S., and Dubrawski, A. (2024). MOMENT: A Family of Open Time-series Foundation Models. *International Conference on Machine Learning (ICML)*.
- Rieth, C. A., Amsel, B. D., Tran, R., and Cook, M. B. (2017). Additional Tennessee Eastman Process Simulation Data for Anomaly Detection Evaluation. Harvard Dataverse.
- Sun, W., Paiva, A. R. C., Xu, P., Sundaram, A., and Braatz, R. D. (2019). Fault Detection and Identification Using Bayesian Recurrent Neural Networks. arXiv:1911.04386.