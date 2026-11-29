"""Train the LSTM state model on seq2point's held-out predictions.

    python -m src.models.train_state --appliance "dish washer" --epochs 15

Validation is house 2 while training is house 1, so the split tests whether
the state model generalises across houses rather than across time.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluate.metrics import DEFAULT_THRESHOLDS
from src.models.state_lstm import StateLSTM

MODEL_DIR = Path("models")
SEQ_LEN = 512          # ~51 min at 6s - long enough for a full cycle


def to_sequences(power, states, seq_len=SEQ_LEN, stride=None):
    """Cut aligned arrays into non-overlapping sequences by default."""
    stride = stride or seq_len
    n = (len(power) - seq_len) // stride + 1
    if n <= 0:
        return np.empty((0, seq_len), "float32"), np.empty((0, seq_len), "float32")
    X = np.stack([power[i * stride:i * stride + seq_len] for i in range(n)])
    y = np.stack([states[i * stride:i * stride + seq_len] for i in range(n)])
    return X.astype("float32"), y.astype("float32")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--appliance", default="dish washer")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--pos-weight", type=float, default=None,
                    help="override the inverse class frequency default")
    args = ap.parse_args()

    appliance = args.appliance
    slug = appliance.replace(" ", "_")
    cfg = DEFAULT_THRESHOLDS[appliance]

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("device:", device)

    pairs = pd.read_csv("data/processed/state_pairs_%s.csv" % slug,
                        index_col=0, parse_dates=True)
    print("loaded %d samples" % len(pairs))

    # Scale input by the appliance's typical peak so the LSTM sees O(1)
    # values. Fixed from training data, saved with the checkpoint.
    scale = float(np.percentile(pairs["pred"], 99.9)) or 1.0

    splits = {}
    for house, grp in pairs.groupby("house"):
        power = (grp["pred"].to_numpy() / scale)
        states = (grp["truth"].to_numpy() > cfg["on_power"]).astype("float32")
        splits[house] = to_sequences(power, states)
        print("  house %d: %d sequences, %.2f%% on"
              % (house, len(splits[house][0]), 100 * states.mean()))

    houses = sorted(splits)
    Xtr, ytr = splits[houses[0]]
    Xva, yva = splits[houses[-1]] if len(houses) > 1 else (Xtr[-100:], ytr[-100:])
    print("train house %d / val house %d" % (houses[0], houses[-1]))

    # The inverse class frequency (~40) punishes missed positives so hard
    # that the model fires on anything: recall 0.99, precision 0.48. Lower
    # values trade recall back for precision.
    pos = float(ytr.mean())
    pw = args.pos_weight if args.pos_weight else (1 - pos) / max(pos, 1e-6)
    pos_weight = torch.tensor([pw], device=device)
    print("pos_weight: %.1f" % pw)

    train_dl = DataLoader(
        TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
        batch_size=args.batch_size, shuffle=True)
    val_dl = DataLoader(
        TensorDataset(torch.from_numpy(Xva), torch.from_numpy(yva)),
        batch_size=args.batch_size)

    model = StateLSTM(hidden=args.hidden, layers=args.layers).to(device)
    print(model.describe())

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    MODEL_DIR.mkdir(exist_ok=True)
    out = MODEL_DIR / ("state_lstm_%s.pt" % slug)
    best = float("inf")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tl = 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            tl += loss.item() * len(xb)
        tl /= len(train_dl.dataset)

        model.eval()
        vl, tp, fp, fn = 0.0, 0, 0, 0
        with torch.no_grad():
            for xb, yb in val_dl:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                vl += loss_fn(logits, yb).item() * len(xb)
                p = (torch.sigmoid(logits) > 0.5)
                t = yb > 0.5
                tp += int((p & t).sum()); fp += int((p & ~t).sum())
                fn += int((~p & t).sum())
        vl /= len(val_dl.dataset)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0

        marker = ""
        if vl < best:
            best = vl
            torch.save({"state_dict": model.state_dict(), "scale": scale,
                        "appliance": appliance, "pos_weight": pw,
                        "args": vars(args)}, out)
            marker = "  <- saved"

        print("epoch %2d  train %.4f  val %.4f  val_f1 %.3f  prec %.3f  rec %.3f  %.0fs%s"
              % (epoch, tl, vl, f1, prec, rec, time.time() - t0, marker))

    print("best val loss %.4f -> %s" % (best, out))


if __name__ == "__main__":
    main()