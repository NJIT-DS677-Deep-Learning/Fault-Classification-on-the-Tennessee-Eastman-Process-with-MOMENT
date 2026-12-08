"""Load and prepare the extended TEP dataset (Rieth et al., 2017)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SENSORS = [f"xmeas_{i}" for i in range(1, 42)] + [f"xmv_{i}" for i in range(1, 12)]

# The fault is switched on after this sample in every run
FAULT_START = {"train": 20, "test": 160}

FILES = {
    "train": ("TEP_FaultFree_Training.csv", "TEP_Faulty_Training.csv"),
    "test": ("TEP_FaultFree_Testing.csv", "TEP_Faulty_Testing.csv"),
}


def csv_to_parquet(csv_path, parquet_path):
    """One-time conversion to a format that loads much faster."""
    writer = None
    for chunk in pd.read_csv(csv_path, chunksize=500_000):
        chunk[SENSORS] = chunk[SENSORS].astype("float32")
        table = pa.Table.from_pandas(chunk, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(parquet_path, table.schema)
        writer.write_table(table)
    writer.close()


def read_runs(path, runs):
    """Read only the chosen simulation runs. Converts the CSV to Parquet the first time."""
    path = Path(path)
    parquet_path = path.with_suffix(".parquet")
    if not parquet_path.exists():
        print(f"Converting {path.name} to Parquet (one time only)...", flush=True)
        csv_to_parquet(path, parquet_path)
    runs = [int(r) for r in runs]
    return pd.read_parquet(parquet_path, filters=[("simulationRun", "in", runs)])


def load_split(data_dir, split, runs):
    """Load fault-free and faulty runs for 'train' or 'test' and add labels.

    label = 0 before the fault starts, otherwise the fault number.
    """
    normal_file, faulty_file = FILES[split]
    df = pd.concat([
        read_runs(Path(data_dir) / normal_file, runs),
        read_runs(Path(data_dir) / faulty_file, runs),
    ], ignore_index=True)

    df["label"] = np.where(df["sample"] > FAULT_START[split], df["faultNumber"], 0)
    return df


def split_runs(seed=0, n_val=50):
    """Shuffle run numbers 1-500 and hold some out for validation."""
    rng = np.random.default_rng(seed)
    runs = rng.permutation(np.arange(1, 501))
    return runs[n_val:], runs[:n_val]  # train_pool, val_runs


def subset(train_pool, pct):
    """Take the first pct% of the pool, so smaller subsets sit inside larger ones."""
    k = max(1, round(len(train_pool) * pct / 100))
    return train_pool[:k]


def fit_scaler(df):
    """Mean and std of each sensor, using normal data only."""
    normal = df.loc[df["label"] == 0, SENSORS]
    return normal.mean().to_numpy(), normal.std().replace(0, 1).to_numpy()


def make_windows(df, mean, std, window=64, stride=8):
    """Cut each run into windows that end at time t. Each window gets the label of its last sample."""
    X, y = [], []
    for _, run in df.groupby(["faultNumber", "simulationRun"]):
        run = run.sort_values("sample")
        values = ((run[SENSORS].to_numpy() - mean) / std).astype(np.float32)
        labels = run["label"].to_numpy()
        for end in range(window - 1, len(run), stride):
            X.append(values[end - window + 1:end + 1].T)  # shape: (52 sensors, window)
            y.append(labels[end])
    return np.stack(X), np.array(y)