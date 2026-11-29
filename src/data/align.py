"""Put mains and one appliance on a common timebase."""

from __future__ import annotations

import pandas as pd

from src.data.load_ukdale import load_appliance, load_mains

# Appliances whose signature is a short sharp spike. Averaging these when
# downsampling smears the spike away, so take the max instead.
SPIKY = {"kettle", "microwave", "toaster", "hair dryer", "clothes iron"}


def align(h5, building, appliance, start=None, end=None,
          period_s=6, max_gap_s=180):
    """Return a DataFrame with columns ['mains', appliance] on one grid.

    Both series are binned onto the same regular grid, then short gaps are
    forward-filled. Gaps longer than max_gap_s are left as NaN - filling them
    would invent appliance runs that never happened.
    """
    mains = load_mains(h5, building, start, end)
    app = load_appliance(h5, building, appliance, start, end)
    if mains.empty or app.empty:
        return pd.DataFrame(columns=["mains", appliance])

    rule = f"{period_s}s"
    how = "max" if appliance in SPIKY else "mean"

    m = getattr(mains.resample(rule), how)().rename("mains")
    a = getattr(app.resample(rule), how)().rename(appliance)

    df = pd.concat([m, a], axis=1)

    # Only the span where both meters were actually recording.
    lo = max(m.first_valid_index(), a.first_valid_index())
    hi = min(m.last_valid_index(), a.last_valid_index())
    df = df.loc[lo:hi]

    limit = max(1, int(max_gap_s // period_s))
    return df.ffill(limit=limit)


def gap_report(df, period_s=6):
    """How much of the aligned frame is missing, and the worst run of NaNs."""
    out = {}
    for col in df.columns:
        na = df[col].isna()
        runs = (na != na.shift()).cumsum()[na]
        longest = runs.value_counts().max() if len(runs) else 0
        out[col] = {
            "missing_pct": round(100 * na.mean(), 2),
            "longest_gap_min": round(longest * period_s / 60, 1),
        }
    return pd.DataFrame(out).T


def busiest_day(h5, building, appliance, threshold=1000):
    """Find the day with the most appliance activity - a good window to plot."""
    app = load_appliance(h5, building, appliance)
    if app.empty:
        raise ValueError(f"no {appliance} data for building {building}")
    on = (app > threshold).resample("1D").sum()
    day = on.idxmax()
    return day.normalize(), day.normalize() + pd.Timedelta(days=1)