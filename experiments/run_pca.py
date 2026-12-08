"""Run the PCA baseline on TEP and save the results.

Example:
    python experiments/run_pca.py --train_runs 50 --test_runs 20
    python experiments/run_pca.py --n_components 12 --false_alarm_rate 0.025 --out experiments/results/pca_replication.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import FILES, SENSORS, load_split, read_runs, split_runs
from src.pca_baseline import evaluate, fit_pca, thresholds

parser = argparse.ArgumentParser()
parser.add_argument("--data_dir", default="data")
parser.add_argument("--train_runs", type=int, default=50, help="fault-free runs used to fit PCA")
parser.add_argument("--test_runs", type=int, default=20, help="test runs per fault")
parser.add_argument("--n_components", type=float, default=0.90,
                    help="below 1: share of variance to keep; 1 or more: exact number of components")
parser.add_argument("--false_alarm_rate", type=float, default=0.01, help="per statistic; 0.01 = 99%% limits")
parser.add_argument("--out", default="experiments/results/pca_results.json")
args = parser.parse_args()
n_components = int(args.n_components) if args.n_components >= 1 else args.n_components

# 1. Normal training data (fit PCA) and normal validation data (set alarm limits)
train_pool, val_runs = split_runs()
normal_file = Path(args.data_dir) / FILES["train"][0]
train = read_runs(normal_file, train_pool[:args.train_runs])
val = read_runs(normal_file, val_runs)

mean = train[SENSORS].mean().to_numpy()
std = train[SENSORS].std().replace(0, 1).to_numpy()

pca = fit_pca((train[SENSORS].to_numpy() - mean) / std, n_components)
t2_lim, q_lim = thresholds(pca, (val[SENSORS].to_numpy() - mean) / std, args.false_alarm_rate)

# 2. Test data: all 20 faults plus normal
test_runs = np.random.default_rng(0).choice(np.arange(1, 501), args.test_runs, replace=False)
test = load_split(args.data_dir, "test", test_runs)
results = evaluate(pca, t2_lim, q_lim, (test[SENSORS].to_numpy() - mean) / std, test["label"].to_numpy())
results["settings"] = vars(args)

# 3. Save and print
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(results, indent=2))

print(f"PCA components kept: {results['n_components']}")
print(f"False alarm rate: {results['false_alarm_rate']:.3f}")
print(f"Detection ROC-AUC: {results['detection_auc']:.3f}")
print("\nFault   T2      Q       Either")
for f, r in results["detection_rate"].items():
    print(f"{f:>5}   {r['T2']:.3f}   {r['Q']:.3f}   {r['either']:.3f}")
print(f"\nSaved to {out}")