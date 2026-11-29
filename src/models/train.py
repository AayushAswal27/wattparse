"""Train seq2point, holding one house out entirely.

    python -m src.models.train --appliance kettle --test-house 5 --seed 0

Writes models/seq2point_<appliance>[_suffix].pt with the weights, the
normalisation constants and the config.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.data.align import align
from src.data.windows import Normaliser, make_windows
from src.evaluate.metrics import DEFAULT_THRESHOLDS
from src.models.seq2point import Seq2Point

H5 = "data/raw/ukdale.h5"
MODEL_DIR = Path("models")

# Every house that records each appliance. The test house is removed at
# runtime, so one table serves any split.
APPLIANCE_HOUSES = {
    "kettle": [1, 2, 3, 4, 5],
    "microwave": [1, 2, 4, 5],
    "dish washer": [1, 2, 5],
    "fridge freezer": [1, 5],
    "washer dryer": [1, 5],
}

# Full recorded extent per house, except house 1 which spans 2012-2017 and is
# capped so it does not dominate the mix.
HOUSE_WINDOWS = {
    1: ("2013-01-01", "2014-01-01"),
    2: ("2013-02-17", "2013-10-10"),
    3: ("2013-02-27", "2013-04-08"),
    4: ("2013-03-09", "2013-10-01"),
    5: ("2014-06-29", "2014-11-13"),
}

# make_state_data.py imports these.
TRAIN_HOUSES = {a: [h for h in hs if h != 5]
                for a, hs in APPLIANCE_HOUSES.items()}
TRAIN_WINDOWS = HOUSE_WINDOWS


def train_houses(appliance, test_house):
    """Houses recording this appliance, minus the held-out one."""
    return [h for h in APPLIANCE_HOUSES[appliance] if h != test_house]


def balance(X, y, on_power, keep_off_ratio=4.0, seed=0):
    """Keep every window where the appliance is on, subsample the rest.

    Around 1% of windows are positive. Under plain MSE, 'predict zero' is
    then a near-optimal solution - excellent MAE, zero F1.
    """
    rng = np.random.default_rng(seed)
    on = y > on_power
    n_on = int(on.sum())
    if n_on == 0:
        raise ValueError("no positive windows - check the on_power threshold")
    off_idx = np.flatnonzero(~on)
    n_keep = min(len(off_idx), int(n_on * keep_off_ratio))
    keep = np.concatenate([np.flatnonzero(on),
                           rng.choice(off_idx, n_keep, replace=False)])
    keep.sort()
    return X[keep], y[keep]


def build_dataset(appliance, stride, keep_off_ratio, test_house=5,
                  val_frac=0.2, seed=0, only_houses=None):
    """Windows from every training house, split per-house by time.

    Not a random split: neighbouring sliding windows share almost all their
    samples, so a random split puts near-duplicates on both sides and the
    validation loss stops meaning anything.

    Split per house before concatenating, or validation becomes the tail of
    whichever house comes last.
    """
    on_power = DEFAULT_THRESHOLDS[appliance]["on_power"]
    Xtr, ytr, Xva, yva = [], [], [], []

    houses = only_houses or train_houses(appliance, test_house)
    for house in houses:
        start, end = HOUSE_WINDOWS[house]
        df = align(H5, house, appliance, start=start, end=end)
        if df.empty:
            print("  house %d: no data, skipping" % house)
            continue
        X, y = make_windows(df, appliance, stride=stride)
        if len(X) == 0:
            continue
        X, y = balance(X, y, on_power, keep_off_ratio, seed=seed)

        cut = int(len(X) * (1 - val_frac))
        Xtr.append(X[:cut]); ytr.append(y[:cut])
        Xva.append(X[cut:]); yva.append(y[cut:])
        print("  house %d: %d train / %d val" % (house, cut, len(X) - cut))

    if not Xtr:
        raise SystemExit("no training data for that appliance/split")

    return (np.concatenate(Xtr), np.concatenate(ytr),
            np.concatenate(Xva), np.concatenate(yva))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--appliance", default="kettle")
    ap.add_argument("--test-house", type=int, default=5,
                    help="held out entirely; every other house trains")
    ap.add_argument("--only-houses", default=None,
                    help="comma-separated subset of training houses")
    ap.add_argument("--tag", default=None,
                    help="checkpoint suffix, for experiment runs")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--stride", type=int, default=6)
    ap.add_argument("--keep-off-ratio", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0,
                    help="run several seeds to report mean +/- std")
    ap.add_argument("--dilated", action="store_true",
                    help="use dilations (1,4,16,32,64) instead of published")
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("device:", device, "| seed:", args.seed)

    # Seeds weight init, batch shuffling and the negative-window subsample.
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    only = ([int(h) for h in args.only_houses.split(",")]
            if args.only_houses else None)

    print("building windows for '%s' (test house %d)"
          % (args.appliance, args.test_house))
    Xtr, ytr, Xva, yva = build_dataset(
        args.appliance, args.stride, args.keep_off_ratio,
        test_house=args.test_house, seed=args.seed, only_houses=only)
    print("train %d / val %d" % (len(Xtr), len(Xva)))

    norm = Normaliser().fit(Xtr, ytr)
    Xtr, ytr = norm.transform(Xtr, ytr)
    Xva, yva = norm.transform(Xva, yva)

    train_dl = DataLoader(
        TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
        batch_size=args.batch_size, shuffle=True)
    val_dl = DataLoader(
        TensorDataset(torch.from_numpy(Xva), torch.from_numpy(yva)),
        batch_size=args.batch_size)

    dilations = (1, 4, 16, 32, 64) if args.dilated else (1, 1, 1, 1, 1)
    model = Seq2Point(dilations=dilations).to(device)
    print(model.describe())

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    MODEL_DIR.mkdir(exist_ok=True)
    slug = args.appliance.replace(" ", "_")
    suffix = ("_" + args.tag) if args.tag else (
        "" if args.test_house == 5 else "_h%d" % args.test_house)
    out = MODEL_DIR / ("seq2point_%s%s.pt" % (slug, suffix))
    best = float("inf")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        model.train()
        train_loss = 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            train_loss += loss.item() * len(xb)
        train_loss /= len(train_dl.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_dl:
                xb, yb = xb.to(device), yb.to(device)
                val_loss += loss_fn(model(xb), yb).item() * len(xb)
        val_loss /= len(val_dl.dataset)

        marker = ""
        if val_loss < best:
            best = val_loss
            torch.save({"state_dict": model.state_dict(),
                        "normaliser": norm.to_dict(),
                        "dilations": dilations,
                        "appliance": args.appliance,
                        "test_house": args.test_house,
                        "train_houses": only or train_houses(
                            args.appliance, args.test_house),
                        "seed": args.seed,
                        "args": vars(args)}, out)
            marker = "  <- saved"

        print("epoch %2d  train %.5f  val %.5f  %.0fs%s"
              % (epoch, train_loss, val_loss, time.time() - t0, marker))

    print("best val loss %.5f -> %s" % (best, out))


if __name__ == "__main__":
    main()