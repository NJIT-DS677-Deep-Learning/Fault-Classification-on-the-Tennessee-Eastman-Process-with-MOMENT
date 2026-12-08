"""Train MOMENT (pretrained or from scratch) on a share of the TEP training runs.

Example:
    python experiments/train.py --model pretrained --data_pct 5 --seed 1
"""

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import fit_scaler, load_split, make_windows, split_runs, subset
from src.model import build_model

parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=["pretrained", "scratch"], required=True)
parser.add_argument("--data_pct", type=float, required=True, help="share of training runs: 1, 5, 10, 25 or 100")
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--data_dir", default="data")
parser.add_argument("--window", type=int, default=64, help="must be a multiple of 8")
parser.add_argument("--train_stride", type=int, default=8, help="steps between training windows")
parser.add_argument("--eval_stride", type=int, default=16, help="steps between validation/test windows")
parser.add_argument("--epochs", type=int, default=10)
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--val_runs", type=int, default=10, help="validation runs per class")
parser.add_argument("--test_runs", type=int, default=50, help="test runs per class")
parser.add_argument("--bf16", action="store_true", help="faster mixed precision (A100 and newer GPUs)")
parser.add_argument("--no_checkpointing", action="store_true", help="faster, uses more GPU memory")
parser.add_argument("--no_window_norm", action="store_true", help="turn off MOMENT's per-window normalization")
parser.add_argument("--log_every", type=int, default=20, help="print progress every N batches")
parser.add_argument("--out_dir", default="experiments/results")
args = parser.parse_args()

torch.manual_seed(args.seed)
np.random.seed(args.seed)
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
use_bf16 = args.bf16 and device == "cuda" and torch.cuda.is_bf16_supported()
print(f"Device: {device}, bf16: {use_bf16}", flush=True)


def autocast():
    return torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()


# 1. Data: training subset, validation runs, fixed test runs
train_pool, val_pool = split_runs()
train_df = load_split(args.data_dir, "train", subset(train_pool, args.data_pct))
val_df = load_split(args.data_dir, "train", val_pool[:args.val_runs])
test_ids = np.random.default_rng(0).choice(np.arange(1, 501), args.test_runs, replace=False)
test_df = load_split(args.data_dir, "test", test_ids)

mean, std = fit_scaler(train_df)
X_train, y_train = make_windows(train_df, mean, std, window=args.window, stride=args.train_stride)
X_val, y_val = make_windows(val_df, mean, std, window=args.window, stride=args.eval_stride)
X_test, y_test = make_windows(test_df, mean, std, window=args.window, stride=args.eval_stride)
print(f"Windows: train {len(X_train)}, val {len(X_val)}, test {len(X_test)}", flush=True)


def batches(X, y, shuffle):
    data = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    return DataLoader(data, batch_size=args.batch_size, shuffle=shuffle)


def predict(model, X, y):
    """Class probabilities for every window."""
    model.eval()
    probs = []
    with torch.no_grad(), autocast():
        for xb, _ in batches(X, y, shuffle=False):
            logits = model(x_enc=xb.to(device)).logits.float()
            probs.append(torch.softmax(logits, dim=1).cpu())
    return torch.cat(probs).numpy()


# 2. Train, keeping the version with the best validation macro F1
model = build_model(
    pretrained=args.model == "pretrained",
    window_norm=not args.no_window_norm,
    checkpointing=not args.no_checkpointing,
).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
loss_fn = torch.nn.CrossEntropyLoss()

best_f1, best_state, history = -1.0, None, []
start = time.time()
for epoch in range(1, args.epochs + 1):
    model.train()
    total = 0.0
    epoch_start = time.time()
    n_batches = len(batches(X_train, y_train, shuffle=False))
    for step, (xb, yb) in enumerate(batches(X_train, y_train, shuffle=True), start=1):
        with autocast():
            logits = model(x_enc=xb.to(device)).logits
        loss = loss_fn(logits.float(), yb.to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(xb)

        if step % args.log_every == 0 or step == n_batches:
            elapsed = time.time() - epoch_start
            remaining = elapsed / step * (n_batches - step)
            print(f"  Epoch {epoch}, batch {step}/{n_batches}, loss {loss.item():.4f}, "
                  f"{elapsed / 60:.1f} min elapsed, about {remaining / 60:.1f} min left in this epoch", flush=True)

    val_f1 = f1_score(y_val, predict(model, X_val, y_val).argmax(1), average="macro")
    history.append({"epoch": epoch, "train_loss": total / len(X_train), "val_macro_f1": val_f1})
    print(f"Epoch {epoch}: loss {total / len(X_train):.4f}, val macro F1 {val_f1:.4f}", flush=True)
    if val_f1 > best_f1:
        best_f1 = val_f1
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

# 3. Test with the best version
model.load_state_dict(best_state)
probs = predict(model, X_test, y_test)
pred = probs.argmax(1)

results = {
    "model": args.model,
    "data_pct": args.data_pct,
    "seed": args.seed,
    "macro_f1": f1_score(y_test, pred, average="macro"),
    "recall_per_class": dict(enumerate(recall_score(y_test, pred, average=None, labels=range(21), zero_division=0).tolist())),
    "detection_auc": roc_auc_score(y_test != 0, 1 - probs[:, 0]),  # normal vs any fault
    "macro_auc": roc_auc_score(y_test, probs, multi_class="ovr", labels=range(21)),
    "confusion_matrix": confusion_matrix(y_test, pred, labels=range(21)).tolist(),
    "best_val_macro_f1": best_f1,
    "train_windows": len(X_train),
    "train_minutes": (time.time() - start) / 60,
    "history": history,
    "settings": vars(args),
}

tag = "_nonorm" if args.no_window_norm else ""
out = Path(args.out_dir) / f"{args.model}{tag}_{args.data_pct:g}pct_seed{args.seed}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(results, indent=2))
print(f"\nTest macro F1: {results['macro_f1']:.4f}")
print(f"Detection ROC-AUC: {results['detection_auc']:.4f}")
print(f"Saved to {out}")