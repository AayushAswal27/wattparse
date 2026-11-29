"""Generate training pairs for the LSTM state model.

The LSTM learns to clean up seq2point's noisy output, so it must be trained
on that output - not on ground-truth power. Running it over the periods
seq2point trained on would produce unrealistically clean predictions and
teach the LSTM to fix errors it will not see at test time, so the windows
here are deliberately after the training windows in src/models/train.py.

    python -m src.models.make_state_data --appliance "dish washer"

Writes data/processed/state_pairs_<appliance>.csv with columns
house, pred, truth.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from src.data.align import align
from src.data.windows import WINDOW, Normaliser, make_windows
from src.evaluate.cross_house import predict
from src.models.seq2point import Seq2Point
from src.models.train import TRAIN_HOUSES

H5 = "data/raw/ukdale.h5"
OUT_DIR = Path("data/processed")

# Deliberately AFTER the seq2point training windows, which end 2013-07-01
# (house 1), 2013-08-01 (house 2), 2013-04-08 (house 3), 2013-10-01 (house 4).
# Held-out periods only, or the LSTM trains on predictions that are better
# than anything it will see at test time.
STATE_WINDOWS = {
    1: ("2013-08-01", "2013-12-01"),
    2: ("2013-08-01", "2013-10-10"),
    3: (None, None),                    # too short, nothing left after training
    4: (None, None),                    # training window covers its full extent
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--appliance", default="dish washer")
    ap.add_argument("--checkpoint", default=None)
    args = ap.parse_args()

    appliance = args.appliance
    slug = appliance.replace(" ", "_")
    ckpt_path = Path(args.checkpoint or ("models/seq2point_%s.pt" % slug))

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = Seq2Point(dilations=tuple(ckpt["dilations"])).to(device)
    model.load_state_dict(ckpt["state_dict"])
    norm = Normaliser.from_dict(ckpt["normaliser"])
    print("loaded", ckpt_path)

    frames = []
    for house in TRAIN_HOUSES[appliance]:
        start, end = STATE_WINDOWS.get(house, (None, None))
        if start is None:
            print("  house %d: no held-out window, skipping" % house)
            continue

        df = align(H5, house, appliance, start=start, end=end)
        if df.empty:
            print("  house %d: no data in %s..%s" % (house, start, end))
            continue

        X, y = make_windows(df, appliance, stride=1)
        if len(X) == 0:
            continue

        half = WINDOW // 2
        idx = df.index[half:half + len(y)]
        frames.append(pd.DataFrame({
            "house": house,
            "pred": predict(model, X, norm, device),
            "truth": y,
        }, index=idx))
        print("  house %d: %d samples (%s to %s)" % (house, len(y), start, end))

    if not frames:
        raise SystemExit("no held-out data - widen STATE_WINDOWS")

    out = pd.concat(frames)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / ("state_pairs_%s.csv" % slug)
    out.to_csv(path)
    print("wrote %s (%d rows)" % (path, len(out)))
    print(out.describe())


if __name__ == "__main__":
    main()