# Fault Classification on the Tennessee Eastman Process with a Pretrained Time-Series Foundation Model

**Author:** Avinash Yalamanchi
**Course:** DS 677 Deep Learning, NJIT
**Track:** Industry Application (individual project)
**Repository:** https://github.com/NJIT-DS677-Deep-Learning/Fault-Classification-on-the-Tennessee-Eastman-Process-with-MOMENT
**Presentation** https://drive.google.com/file/d/1OcGzEd1wuQ6FA_MNCls68PpOaTA3hsrt/view?usp=sharing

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
| Precision | 32-bit on Kaggle T4 (1% and 5%), bf16 on Wulver (10%, 25%, 100%) |

### Normal operation and faults 3, 9 and 15

In every tuning run, recall for normal operation was 0.00. Faults 3, 9 and 15 are known to be nearly indistinguishable from normal operation in TEP. In this dataset, runs with the same number share a random seed, so these fault runs are almost identical copies of the matching normal run. In the short tuning runs, the model saw near-identical windows labeled 0, 3, 9 and 15 and could not separate them. In the full 10-epoch sweep, normal recall rose to between 0.16 and 0.48 and fault 3 became separable with more data, but most misclassified normal windows were still labeled as fault 9 or 15 (Section E). This affects both models equally. Results are reported with all 21 classes, as claimed, and also without these four classes, and the saved confusion matrices show where normal windows are assigned.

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

### Setup

The perturbation is the amount of labeled training data. After holding out validation runs, 450 training runs per class remain. Both models were trained on 1%, 5%, 10%, 25% and 100% of them, which is 4, 22, 45, 112 and 450 runs per class. Each setting was run with 3 seeds, for 30 runs in total. The seed changes the starting weights and the order of the training batches. The training runs used at each data size are the same for all three seeds, so the seed spread shows training randomness, not which runs were picked.

| Data size | Runs per class | Training windows | Where it ran | Precision | Minutes per run (mean) |
|---|---|---|---|---|---|
| 1% | 4 | 1,176 | Kaggle, T4 GPU | 32-bit | 39 |
| 5% | 22 | 6,468 | Kaggle, T4 GPU | 32-bit | 106 |
| 10% | 45 | 13,230 | Wulver, A100 10 GB slice | bf16 | 65 |
| 25% | 112 | 32,928 | Wulver, A100 10 GB slice | bf16 | 161 |
| 100% | 450 | 132,300 | Wulver, A100 10 GB slice | bf16 | 617 |

The T4 does not support bf16, so the Kaggle runs used full 32-bit precision. At every data size both models ran on the same hardware with the same precision, so each head-to-head comparison is fair. The 18 Wulver runs were submitted as one Slurm job array (`experiments/wulver/sweep.sh`). The whole sweep took about 99 GPU hours.

All runs were scored on the same 50 test runs per class (30,450 windows).

### Macro F1

| Training data | Pretrained MOMENT | From-scratch MOMENT | Difference | Larger than seed spread? |
|---|---|---|---|---|
| 1% | 0.830 ± 0.015 | 0.806 ± 0.014 | **+0.024** | yes |
| 5% | 0.857 ± 0.006 | 0.848 ± 0.005 | +0.009 | yes |
| 10% | 0.872 ± 0.007 | 0.864 ± 0.010 | +0.008 | no |
| 25% | 0.884 ± 0.003 | 0.878 ± 0.004 | +0.006 | yes |
| 100% | 0.890 ± 0.008 | 0.890 ± 0.007 | 0.000 | no |

Values are the mean ± standard deviation over 3 seeds, across all 21 classes.

![Macro F1 vs training data size](../experiments/analysis/macro_f1_vs_data.png)

### Detection ROC-AUC

Detection ROC-AUC asks a simpler question: how well does the model separate normal operation from any fault, whatever the fault type? It is the one measure where PCA can be compared directly.

| Training data | Pretrained MOMENT | From-scratch MOMENT | Difference | Larger than seed spread? |
|---|---|---|---|---|
| 1% | 0.939 ± 0.004 | 0.929 ± 0.006 | +0.010 | yes |
| 5% | 0.950 ± 0.003 | 0.941 ± 0.002 | +0.010 | yes |
| 10% | 0.947 ± 0.007 | 0.945 ± 0.006 | +0.002 | no |
| 25% | 0.949 ± 0.004 | 0.950 ± 0.003 | 0.000 | no |
| 100% | 0.954 ± 0.004 | 0.952 ± 0.003 | +0.002 | no |

PCA, which needs no labeled faults, scores 0.886.

![Detection ROC-AUC vs training data size](../experiments/analysis/detection_auc_vs_data.png)

### Seed variation

A difference is counted as larger than the seed spread when it is bigger than the combined standard deviation of the two models (the square root of the sum of their variances). By that rule the macro F1 gap is clear at 1%, 5% and 25%, borderline at 10%, and absent at 100%.

The seeds can also be compared in pairs, since both models were trained with seeds 1, 2 and 3. The pretrained model scored higher in 3 of 3 pairs at 1%, 5% and 25%, 2 of 3 at 10%, and 1 of 3 at 100%. Across the four limited-data sizes (1% to 25%) it won 11 of 12 pairs. If pretraining made no difference, a result this one-sided would happen by chance about 0.3% of the time (sign test). With only 3 seeds per setting, this is a rough check, not a precise one.

The 1% runs vary the most (standard deviation of about 0.015 for both models), as expected with only 4 runs per class.

---

## E. Analysis and Outlook

### Did the claim hold?

**Yes.** Pretrained MOMENT has a higher macro F1 than the same model trained from scratch at every limited data size, and the gap is largest when data is scarcest:

- **1%:** +0.024 (0.830 vs 0.806), the clearest result, with the pretrained model ahead in every seed
- **5% to 25%:** a smaller gain of +0.006 to +0.009, consistent across seeds but close to the seed spread
- **100%:** no difference (0.890 vs 0.890)

This is the pattern the claim predicted: pretraining matters when labeled data is limited and stops mattering once there is enough data to learn from scratch.

The size of the gain should be kept in perspective. The from-scratch model trained on 5% of the data (0.848) already beats the pretrained model trained on 1% (0.830). Pretraining helps, but collecting more labeled runs helps more.

### Pretraining speeds up learning

The training history shows where the gain comes from. At 1%, after the first epoch, the pretrained model's validation macro F1 was 0.75 to 0.78, while the from-scratch model was at 0.60 to 0.64. The from-scratch model catches up over the following epochs but does not fully close the gap in 10 epochs. At 100% both models start at about 0.88 after one epoch, because each epoch already contains plenty of examples.

### Which faults benefit

Mean recall per class at 1%, where the two models differ:

| Fault | Pretrained | From scratch |
|---|---|---|
| 10 | 0.83 | 0.69 |
| 15 | 0.40 | 0.10 |
| 16 | 0.90 | 0.84 |
| 19 | 0.98 | 0.94 |

The same classes across every data size (pretrained / from scratch):

| Class | 1% | 5% | 10% | 25% | 100% |
|---|---|---|---|---|---|
| 0 (normal) | 0.29 / 0.29 | 0.16 / 0.16 | 0.33 / 0.33 | 0.48 / 0.42 | 0.42 / 0.46 |
| 3 | 0.50 / 0.53 | 0.79 / 0.69 | 0.80 / 0.75 | 0.90 / 0.91 | 0.95 / 0.95 |
| 9 | 0.35 / 0.41 | 0.47 / 0.46 | 0.44 / 0.41 | 0.25 / 0.25 | 0.37 / 0.37 |
| 10 | 0.83 / 0.69 | 0.92 / 0.87 | 0.91 / 0.88 | 0.92 / 0.92 | 0.94 / 0.94 |
| 15 | 0.40 / 0.10 | 0.52 / 0.41 | 0.43 / 0.36 | 0.47 / 0.50 | 0.49 / 0.42 |
| 16 | 0.90 / 0.84 | 0.93 / 0.95 | 0.97 / 0.95 | 0.98 / 0.97 | 0.97 / 0.97 |
| 19 | 0.98 / 0.94 | 0.98 / 0.99 | 0.99 / 0.99 | 0.99 / 0.99 | 1.00 / 1.00 |

The pretrained model's lead on faults 10 and 15 is largest at 1%, shrinks through 5% and 10%, and is gone by 25%. This matches the macro F1 curve. The full table for all 21 classes is in `experiments/analysis/recall_per_class.csv`.

Faults with a strong, steady signature (1, 2, 4, 5, 6, 7, 11 and 14) reach a recall of 0.95 or higher for both models at every data size, so pretraining has nothing to add there. The gain is in the harder faults with weaker or more variable signals, such as faults 10, 16 and 19. These are the same faults PCA detects only 21% to 49% of the time (Section C). At 100% both models catch them with recall of 0.94 or higher. That is a stricter test than PCA's detection rate, because the model must also name the right fault.

Without classes 0, 3, 9 and 15, both models are close to perfect and the gap mostly disappears:

| Training data | Pretrained MOMENT | From-scratch MOMENT | Difference |
|---|---|---|---|
| 1% | 0.952 ± 0.002 | 0.940 ± 0.003 | +0.013 |
| 5% | 0.973 ± 0.002 | 0.973 ± 0.002 | +0.001 |
| 10% | 0.977 ± 0.001 | 0.974 ± 0.002 | +0.003 |
| 25% | 0.982 ± 0.002 | 0.978 ± 0.005 | +0.004 |
| 100% | 0.982 ± 0.005 | 0.981 ± 0.007 | +0.001 |

Only the 1% gap is larger than the seed spread here, so beyond 1% most of the remaining gain on the full macro F1 comes from the hard classes, mainly fault 15.

### Where both models fail

Most mistakes are mix-ups among normal operation and faults 3, 9 and 15. These account for 76% to 88% of all misclassified windows in every setting. The confusion matrices (`experiments/analysis/confusion_*.png`) show the pattern:

- **Normal operation** has a recall of only 0.16 to 0.48. Almost all normal windows that are misclassified are labeled as fault 9 or 15 (with some as fault 3 at small data sizes). Fewer than 5% go to any other fault.
- **Fault 3** is an exception. Its recall rises from about 0.50 at 1% to about 0.95 at 100% for both models, far above PCA's detection rate of 3% to 6%. With enough data, both models learn a pattern that PCA cannot see.
- **Faults 9 and 15** have a mean recall between 0.10 and 0.52 at every size. They look so much like normal operation that the model mostly guesses among normal, 9 and 15.

This is a limit of the data and the window length, not of pretraining. Both models fail in the same way.

![Confusion matrix, pretrained, 1%](../experiments/analysis/confusion_pretrained_1pct.png)

![Confusion matrix, pretrained, 100%](../experiments/analysis/confusion_pretrained_100pct.png)

### MOMENT compared with PCA

Every MOMENT run, even at 1%, has a higher detection ROC-AUC (0.92 to 0.96) than PCA (0.886). The comparison is not equal, though. PCA is trained only on normal data and needs no labeled faults, while MOMENT needs labeled examples of each fault. MOMENT also names the fault type, which PCA cannot do. The two fit different situations: PCA works on day one, and MOMENT becomes useful once even a few labeled examples of each fault have been collected.

### Effect of per-window normalization

The most important setup finding was MOMENT's per-window normalization (Section A). With it on, the model could not see faults that shift a sensor to a new steady level: faults 1 and 4 had a recall of 0.00. Turning it off raised macro F1 from 0.381 to 0.686 after one epoch on the smallest data size, and faults 1 and 4 to 0.96 and 1.00. In process data, the level of a sensor often is the signal, so this default needs to be checked before applying a time-series foundation model to plant data.

MOMENT was pretrained with this normalization on, so turning it off gives the pretrained weights inputs that are scaled differently from what they were trained on. The pretrained model still helped at small data sizes, which suggests that what it learned in pretraining carries over even without its usual normalization.

### Limitations

1. **Three seeds and one subset per size.** Each data size uses one fixed set of training runs. A different set, especially at 1% with only 4 runs per class, could give a different gap. Three seeds is also a small sample for the 10% and 25% comparisons, where the gap is close to the seed spread.
2. **Two compute platforms.** The 1% and 5% runs used 32-bit precision on a T4 and the others used bf16 on an A100 slice. Comparisons within a data size are fair, but the curve across sizes mixes the two.
3. **Fixed training budget.** All runs used 10 epochs, and the learning rates were tuned only at 1%. At 1%, the best epoch was the 9th or 10th for both models, so both may still have been improving. With more epochs, the from-scratch model might close part of the gap.
4. **Simulated data.** TEP is a clean simulation with no missing values, sensor drift, maintenance shutdowns or changes in operating mode. Real plant data has all of these.
5. **Normal, 9 and 15.** Three of the 21 classes, which carry a seventh of the macro F1 score, cannot be reliably separated by either model. The claim was tested on all 21 classes as planned, and the results without them are reported above.

### Next steps

1. **More seeds and more subsets at 1% and 5%.** This is where the claim is strongest, and it deserves the most careful measurement, including different sets of training runs.
2. **Longer training and early stopping at small data sizes**, to check whether the gap is about final accuracy or only about how fast each model learns.
3. **A frozen encoder.** Training only the classification head on top of the pretrained encoder is much cheaper and may hold up even better with very little data.
4. **Detect first, then classify.** Use PCA or detection ROC-AUC to decide whether anything is wrong, then use MOMENT only on windows flagged as abnormal. This would reduce false alarms from normal windows being called faults 9 or 15.
5. **Other foundation models.** Compare MOMENT with other pretrained time-series models, such as TimesFM, under the same sweep.
6. **Real plant data.** The 1% result is the one that matters most in practice. A real plant may have only a handful of labeled incidents for each type of fault. The next step is to test this approach on historian data from a single process unit, with PCA as the starting point and MOMENT trained on the few labeled events available.

---

## References

- Downs, J. J., and Vogel, E. F. (1993). A plant-wide industrial process control problem. *Computers & Chemical Engineering*, 17(3), 245–255.
- Goswami, M., Szafer, K., Choudhry, A., Cai, Y., Li, S., and Dubrawski, A. (2024). MOMENT: A Family of Open Time-series Foundation Models. *International Conference on Machine Learning (ICML)*.
- Rieth, C. A., Amsel, B. D., Tran, R., and Cook, M. B. (2017). Additional Tennessee Eastman Process Simulation Data for Anomaly Detection Evaluation. Harvard Dataverse.
- Sun, W., Paiva, A. R. C., Xu, P., Sundaram, A., and Braatz, R. D. (2019). Fault Detection and Identification Using Bayesian Recurrent Neural Networks. arXiv:1911.04386.