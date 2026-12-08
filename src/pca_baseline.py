"""PCA process monitoring with T² and Q statistics.

PCA learns what normal operation looks like. A sample raises an alarm when
T² (unusual within normal patterns) or Q (breaks normal patterns) is too high.
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score


def fit_pca(x_normal, n_components=0.90):
    """Fit PCA on scaled normal data.

    n_components below 1 keeps enough components for that share of variance;
    a whole number (for example 12) keeps exactly that many components.
    """
    return PCA(n_components=n_components, svd_solver="full").fit(x_normal)


def t2_q(pca, x):
    """T² and Q statistic for every sample."""
    scores = pca.transform(x)
    t2 = np.sum(scores ** 2 / pca.explained_variance_, axis=1)
    q = np.sum((x - pca.inverse_transform(scores)) ** 2, axis=1)
    return t2, q


def thresholds(pca, x_normal_val, false_alarm_rate=0.01):
    """Alarm limits: the (1 - false_alarm_rate) percentile of each statistic on normal data."""
    t2, q = t2_q(pca, x_normal_val)
    pct = 100 * (1 - false_alarm_rate)
    return np.percentile(t2, pct), np.percentile(q, pct)


def evaluate(pca, t2_lim, q_lim, x, label):
    """Detection rate per fault, false alarm rate, and detection ROC-AUC.

    label: 0 for normal samples, otherwise the fault number.
    """
    t2, q = t2_q(pca, x)
    alarm = (t2 > t2_lim) | (q > q_lim)
    score = np.maximum(t2 / t2_lim, q / q_lim)  # one combined score for ROC-AUC

    results = {
        "n_components": int(pca.n_components_),
        "false_alarm_rate": float(alarm[label == 0].mean()),
        "detection_auc": float(roc_auc_score(label != 0, score)),
        "detection_rate": {},
    }
    for f in range(1, 21):
        if (label == f).any():
            results["detection_rate"][f] = {
                "T2": float((t2[label == f] > t2_lim).mean()),
                "Q": float((q[label == f] > q_lim).mean()),
                "either": float(alarm[label == f].mean()),
            }
    return results