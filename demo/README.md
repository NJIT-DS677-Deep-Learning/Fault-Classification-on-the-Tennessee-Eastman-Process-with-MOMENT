# Demo

| File | Contents |
|---|---|
| `Yalamanchi_demo.ipynb` | Self-contained demo notebook (no GPU needed) |

The notebook:

1. Shows sensor readings before and after a fault starts
2. Runs PCA monitoring live on a few test runs and shows the replication against published results
3. Shows why MOMENT's per-window normalization was turned off
4. Shows the sweep results: macro F1 and detection ROC-AUC vs training data size, and confusion matrices
5. Optionally trains MOMENT for one epoch, only if a GPU is available

## How to run

1. Place the four TEP CSV files in `data/` (see `data/README.md`).
2. Install the requirements and a notebook kernel:

```bash
pip install -r requirements.txt
pip install ipykernel
```

3. Open `demo/Yalamanchi_demo.ipynb` in Jupyter or VS Code and run all cells. Without a GPU, it takes a few minutes; the first run also converts the CSVs to Parquet.

The results section reads `experiments/analysis/`, produced by `python experiments/analyze.py` after the sweep.