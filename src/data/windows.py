"""Turn aligned traces into seq2point training pairs.

Each sample is (599 mains readings, appliance power at the midpoint). The
model sees ~60 minutes of context at 6s and predicts the centre point, so it
has both past and future around the sample it is deciding.
"""

from __future__ import annotations

import numpy as np

WINDOW = 599


def make_windows(df, appliance, window=WINDOW, stride=1):
    """Return X (n, window) float32 and y (n,) float32.

    Windows containing any NaN in either trace are dropped - a forward-filled
    gap is fabricated data and a NaN target is meaningless.
    """
    if window % 2 == 0:
        raise ValueError("window must be odd so it has a single midpoint")

    mains = df["mains"].to_numpy(dtype="float32")
    target = df[appliance].to_numpy(dtype="float32")
    n = len(mains) - window + 1
    if n <= 0:
        return (np.empty((0, window), "float32"), np.empty(0, "float32"))

    # Sliding view is a view, not a copy - no memory blowup on long records.
    X = np.lib.stride_tricks.sliding_window_view(mains, window)
    y = target[window // 2 : window // 2 + n]

    keep = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
    X, y = X[keep], y[keep]

    if stride > 1:
        X, y = X[::stride], y[::stride]
    return np.ascontiguousarray(X), np.ascontiguousarray(y)


class Normaliser:
    """Standardise mains, scale the target by a fixed appliance maximum.

    Fit on training houses only. Fitting on test data leaks the test
    distribution into training and inflates every number you report.
    """

    def __init__(self, target_max=None):
        self.mains_mean = None
        self.mains_std = None
        self.target_max = target_max

    def fit(self, X, y):
        self.mains_mean = float(X.mean())
        self.mains_std = float(X.std())
        if self.target_max is None:
            self.target_max = float(np.percentile(y, 99.9)) or 1.0
        return self

    def transform(self, X, y=None):
        Xn = (X - self.mains_mean) / self.mains_std
        if y is None:
            return Xn.astype("float32")
        return Xn.astype("float32"), (y / self.target_max).astype("float32")

    def inverse_target(self, y):
        """Back to watts, for scoring against the raw ground truth."""
        return y * self.target_max

    def to_dict(self):
        return {"mains_mean": self.mains_mean, "mains_std": self.mains_std,
                "target_max": self.target_max}

    @classmethod
    def from_dict(cls, d):
        n = cls(target_max=d["target_max"])
        n.mains_mean, n.mains_std = d["mains_mean"], d["mains_std"]
        return n