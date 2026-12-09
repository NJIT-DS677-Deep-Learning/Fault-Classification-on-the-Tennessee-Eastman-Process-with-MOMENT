# Sweep results

Values are the mean ± standard deviation over seeds. A difference counts as larger than the seed spread when it exceeds the combined standard deviation of the two models.

### Macro F1, all 21 classes (the claim)

| Training data | Pretrained MOMENT | From-scratch MOMENT | Difference | Larger than seed spread? |
|---|---|---|---|---|
| 1% | 0.830 ± 0.015 (n=3) | 0.806 ± 0.014 (n=3) | +0.024 | yes |
| 5% | 0.857 ± 0.006 (n=3) | 0.848 ± 0.005 (n=3) | +0.009 | yes |
| 10% | 0.872 ± 0.007 (n=3) | 0.864 ± 0.010 (n=3) | +0.008 | no |
| 25% | 0.884 ± 0.003 (n=3) | 0.878 ± 0.004 (n=3) | +0.006 | yes |
| 100% | 0.890 ± 0.008 (n=3) | 0.890 ± 0.007 (n=3) | -0.000 | no |

### Macro F1 without classes 0, 3, 9 and 15

| Training data | Pretrained MOMENT | From-scratch MOMENT | Difference | Larger than seed spread? |
|---|---|---|---|---|
| 1% | 0.952 ± 0.002 (n=3) | 0.940 ± 0.003 (n=3) | +0.013 | yes |
| 5% | 0.973 ± 0.002 (n=3) | 0.973 ± 0.002 (n=3) | +0.001 | no |
| 10% | 0.977 ± 0.001 (n=3) | 0.974 ± 0.002 (n=3) | +0.003 | yes |
| 25% | 0.982 ± 0.002 (n=3) | 0.978 ± 0.005 (n=3) | +0.004 | no |
| 100% | 0.982 ± 0.005 (n=3) | 0.981 ± 0.007 (n=3) | +0.001 | no |

### Detection ROC-AUC (normal vs any fault)

| Training data | Pretrained MOMENT | From-scratch MOMENT | Difference | Larger than seed spread? |
|---|---|---|---|---|
| 1% | 0.939 ± 0.004 (n=3) | 0.929 ± 0.006 (n=3) | +0.010 | yes |
| 5% | 0.950 ± 0.003 (n=3) | 0.941 ± 0.002 (n=3) | +0.010 | yes |
| 10% | 0.947 ± 0.007 (n=3) | 0.945 ± 0.006 (n=3) | +0.002 | no |
| 25% | 0.949 ± 0.004 (n=3) | 0.950 ± 0.003 (n=3) | -0.000 | no |
| 100% | 0.954 ± 0.004 (n=3) | 0.952 ± 0.003 (n=3) | +0.002 | no |

PCA reference (no labeled faults needed): detection ROC-AUC 0.886.

### Recall per class at 1% training data

| Class | Pretrained | From scratch |
|---|---|---|
| 0 (normal) | 0.29 | 0.29 |
| 1 | 0.97 | 0.97 |
| 2 | 0.99 | 0.99 |
| 3 | 0.50 | 0.53 |
| 4 | 1.00 | 1.00 |
| 5 | 0.99 | 1.00 |
| 6 | 0.99 | 0.99 |
| 7 | 1.00 | 1.00 |
| 8 | 0.86 | 0.88 |
| 9 | 0.35 | 0.41 |
| 10 | 0.83 | 0.69 |
| 11 | 1.00 | 1.00 |
| 12 | 0.86 | 0.87 |
| 13 | 0.87 | 0.89 |
| 14 | 1.00 | 1.00 |
| 15 | 0.40 | 0.10 |
| 16 | 0.90 | 0.84 |
| 17 | 0.97 | 0.98 |
| 18 | 0.93 | 0.91 |
| 19 | 0.98 | 0.94 |
| 20 | 0.96 | 0.96 |

### Recall per class at 100% training data

| Class | Pretrained | From scratch |
|---|---|---|
| 0 (normal) | 0.42 | 0.46 |
| 1 | 0.96 | 0.96 |
| 2 | 1.00 | 1.00 |
| 3 | 0.95 | 0.95 |
| 4 | 1.00 | 1.00 |
| 5 | 1.00 | 1.00 |
| 6 | 1.00 | 1.00 |
| 7 | 1.00 | 1.00 |
| 8 | 0.98 | 0.98 |
| 9 | 0.37 | 0.37 |
| 10 | 0.94 | 0.94 |
| 11 | 1.00 | 1.00 |
| 12 | 0.97 | 0.98 |
| 13 | 0.96 | 0.96 |
| 14 | 1.00 | 1.00 |
| 15 | 0.49 | 0.42 |
| 16 | 0.97 | 0.97 |
| 17 | 0.98 | 0.98 |
| 18 | 0.96 | 0.95 |
| 19 | 1.00 | 1.00 |
| 20 | 0.97 | 0.97 |
