"""Compare this project's PCA detection rates with published PCA results on TEP (replication anchor).

Published values: Sun, Paiva, Xu, Sundaram and Braatz, "Fault Detection and Identification
Using Bayesian Recurrent Neural Networks" (arXiv:1911.04386), Table 1, r-PCA column:
12 principal components, T² and Q combined, alarm limits set for a 5% false alarm rate,
original TEP data (480 normal training samples, fault introduced after sample 160).

Example:
    python experiments/compare_pca.py --results experiments/results/pca_replication.json
"""

import argparse
import json
from pathlib import Path

# Fault detection rate (%) for faults 1-20, r-PCA, Table 1 of arXiv:1911.04386. False alarm rate: 5.00%.
PUBLISHED = {
    1: 99.75, 2: 98.75, 3: 7.00, 4: 98.88, 5: 32.62, 6: 100.00, 7: 100.00, 8: 98.00, 9: 7.88, 10: 54.13,
    11: 74.25, 12: 99.00, 13: 95.50, 14: 100.00, 15: 10.62, 16: 46.50, 17: 93.13, 18: 90.38, 19: 25.12, 20: 58.25,
}
PUBLISHED_FAR = 5.00

parser = argparse.ArgumentParser()
parser.add_argument("--results", default="experiments/results/pca_replication.json")
parser.add_argument("--out", default="experiments/results/pca_comparison.md")
args = parser.parse_args()

ours = json.load(open(args.results))
rows = []
for f, pub in PUBLISHED.items():
    mine = 100 * ours["detection_rate"][str(f)]["either"]
    rows.append((f, mine, pub, mine - pub))

lines = [
    "| Fault | This project (%) | Published r-PCA (%) | Difference |",
    "|---|---|---|---|",
    f"| False alarm rate | {100 * ours['false_alarm_rate']:.2f} | {PUBLISHED_FAR:.2f} | {100 * ours['false_alarm_rate'] - PUBLISHED_FAR:+.2f} |",
    *[f"| {f} | {mine:.2f} | {pub:.2f} | {diff:+.2f} |" for f, mine, pub, diff in rows],
]
mean_abs = sum(abs(d) for *_, d in rows) / len(rows)
summary = (f"\nComponents: {ours['n_components']} (published: 12). "
           f"Mean absolute difference across faults 1-20: {mean_abs:.2f} percentage points.")

table = "\n".join(lines) + "\n" + summary + "\n"
print(table)
Path(args.out).write_text(table)
print(f"Saved to {args.out}")