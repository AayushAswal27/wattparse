"""
load_ukdale.py
==============

Read the NILMTK-format UK-DALE HDF5 file **without importing NILMTK**.

Why no NILMTK here?
-------------------
`ukdale.h5` is, underneath, just a PyTables/pandas HDFStore. NILMTK is a
convenience layer over it. NILMTK's dependency set (old pandas, hmmlearn,
nilm_metadata) fights with a modern PyTorch environment. We only need NILMTK
in Phase 2 for the CO/FHMM baselines, and that can live in its own conda env.

Layout of ukdale.h5
-------------------
    /building1/elec/meter1     <- pandas DataFrame, tz-aware UTC DatetimeIndex
    /building1/elec/meter2        columns are a MultiIndex:
    ...                              ('power', 'active')
    /building5/elec/meter26          ('power', 'apparent')
                                     ('voltage', '')

Metadata lives in PyTables node attributes, not in the tables themselves:

    store.root._v_attrs.metadata            -> dataset-level metadata
    store.root.building1._v_attrs.metadata  -> {'elec_meters': ..., 'appliances': ...}

`elec_meters` maps meter instance -> {'site_meter': True} for mains, or
{'submeter_of': 1} for appliance channels.
`appliances` is a list of {'type': 'kettle', 'instance': 1, 'meters': [10]}.
An appliance can span more than one meter, hence `meters` is a list.

Usage
-----
    from src.data.load_ukdale import audit, load_mains, load_appliance

    audit("data/raw/ukdale.h5")                       # what is actually in here?

    mains  = load_mains("data/raw/ukdale.h5", 1,
                        start="2013-04-01", end="2013-04-02")
    kettle = load_appliance("data/raw/ukdale.h5", 1, "kettle",
                            start="2013-04-01", end="2013-04-02")

Run the audit from the command line:

    python -m src.data.load_ukdale data/raw/ukdale.h5
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import pandas as pd
import tables

# UK-DALE was recorded in the UK. Timestamps in the HDF5 are UTC; occupancy
# logic (Phase 4) needs local wall-clock time, so keep this handy.
DATASET_TZ = "Europe/London"

# Preferred AC types, in the order we will accept them. UK-DALE mains for
# houses 1, 2 and 5 is apparent power; submeters are active power.
MAINS_AC_PREFERENCE = ("apparent", "active")
SUBMETER_AC_PREFERENCE = ("active", "apparent")


# --------------------------------------------------------------------------- #
# Low-level store access
# --------------------------------------------------------------------------- #

def _decode(x):
    """UK-DALE was written in 2017; half its attributes are bytes."""
    if isinstance(x, bytes):
        return x.decode("utf-8", "replace")
    if isinstance(x, (list, tuple)):
        return type(x)(_decode(i) for i in x)
    if isinstance(x, dict):
        return {_decode(k): _decode(v) for k, v in x.items()}
    return x


@contextmanager
def open_store(path):
    """Open ukdale.h5 read-only via PyTables.

    Not pd.HDFStore: the 2017 file stores `pandas_type` as bytes and modern
    pandas raises TypeError on every read. We go straight to the tables.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download ukdale.h5.zip from the CEDA archive "
            f"and unzip it into data/raw/."
        )
    h5 = tables.open_file(str(path), mode="r")
    try:
        yield h5
    finally:
        h5.close()


def list_buildings(path):
    with open_store(path) as h5:
        found = set()
        for node in h5.root._v_groups:
            if node.startswith("building"):
                found.add(int(node[len("building"):]))
    return sorted(found)


def list_meters(path, building):
    with open_store(path) as h5:
        try:
            elec = h5.get_node(f"/building{building}/elec")
        except tables.NoSuchNodeError:
            return []
        return sorted(
            int(n[len("meter"):]) for n in elec._v_groups if n.startswith("meter")
        )


def building_metadata(path, building):
    with open_store(path) as h5:
        node = h5.get_node(f"/building{building}")
        return dict(_decode(getattr(node._v_attrs, "metadata", {}) or {}))


def _epoch_unit(value):
    """Infer whether the int64 index is in s, ms, us or ns.

    pandas has changed its default resolution over the years and UK-DALE
    predates the current one, so guess from magnitude rather than trust it.
    A 2013 timestamp is ~1.4e9 seconds.
    """
    v = abs(int(value))
    if v < 1e11:
        return "s"
    if v < 1e14:
        return "ms"
    if v < 1e17:
        return "us"
    return "ns"


def _columns(table):
    """Column names for values_block_0, as a list of ('power', ac_type) tuples."""
    kind = _decode(getattr(table._v_attrs, "values_block_0_kind", None))
    if kind:
        return [tuple(c) if isinstance(c, (list, tuple)) else (c, "") for c in kind]
    axes = _decode(getattr(table._v_attrs, "non_index_axes", []))
    for axis, names in axes:
        if axis == 1:
            return [tuple(n) if isinstance(n, (list, tuple)) else (n, "") for n in names]
    return []


def _read_table(h5, building, meter, start=None, end=None):
    """Read one meter node into a DataFrame. Filters on the raw int64 index."""
    key = f"/building{building}/elec/meter{meter}/table"
    try:
        table = h5.get_node(key)
    except tables.NoSuchNodeError:
        raise KeyError(f"/building{building}/elec/meter{meter} not in file")

    if table.nrows == 0:
        return pd.DataFrame()

    unit = _epoch_unit(table[0]["index"])
    scale = {"s": 1e9, "ms": 1e6, "us": 1e3, "ns": 1}[unit]

    if start is not None or end is not None:
        clauses = []
        if start is not None:
            lo = int(pd.Timestamp(start).tz_localize(None).value / scale)
            clauses.append(f"(index >= {lo})")
        if end is not None:
            hi = int(pd.Timestamp(end).tz_localize(None).value / scale)
            clauses.append(f"(index < {hi})")
        rows = table.read_where(" & ".join(clauses))
    else:
        rows = table.read()

    if len(rows) == 0:
        return pd.DataFrame()

    idx = pd.to_datetime(rows["index"].astype("int64"), unit=unit, utc=True)
    values = rows["values_block_0"]
    cols = _columns(table) or [("power", "active")]
    cols = cols[: values.shape[1]]
    return pd.DataFrame(values[:, : len(cols)], index=idx,
                        columns=pd.MultiIndex.from_tuples(cols))


def _table_bounds(path, building, meter):
    """First and last timestamp of a meter without reading it. O(1)."""
    with open_store(path) as h5:
        table = h5.get_node(f"/building{building}/elec/meter{meter}/table")
        if table.nrows == 0:
            return None, None, 0
        unit = _epoch_unit(table[0]["index"])
        first = pd.to_datetime(int(table[0]["index"]), unit=unit, utc=True)
        last = pd.to_datetime(int(table[-1]["index"]), unit=unit, utc=True)
        return first, last, table.nrows


# --------------------------------------------------------------------------- #
# Interpreting the metadata
# --------------------------------------------------------------------------- #

def mains_meters(path: str | Path, building: int) -> list[int]:
    """
    Meter instances flagged as site meters (the whole-building aggregate).

    Falls back to [1] if metadata is missing - in UK-DALE meter1 is always
    mains - but warns, because silently guessing on the input signal is
    exactly the kind of thing that produces a fake result later.
    """
    meta = building_metadata(path, building)
    elec_meters = meta.get("elec_meters", {})
    mains = [int(inst) for inst, m in elec_meters.items() if m.get("site_meter")]
    if not mains:
        print(
            f"[warn] building {building}: no site_meter flag in metadata, "
            f"falling back to meter1 as mains. Verify this before trusting results.",
            file=sys.stderr,
        )
        return [1]
    return sorted(mains)


def appliance_map(path: str | Path, building: int) -> dict[str, list[int]]:
    """
    Map appliance type -> list of meter instances recording it.

    Appliance *types* are the NILMTK-metadata names: 'kettle', 'fridge',
    'washing machine', 'dish washer', 'microwave', etc. Two instances of the
    same type in one house (two fridges) are merged into one entry, because
    for disaggregation you care about total 'fridge' power, not fridge #2.
    """
    meta = building_metadata(path, building)
    out: dict[str, list[int]] = {}
    for app in meta.get("appliances", []):
        app_type = app.get("type")
        meters = [int(m) for m in app.get("meters", [])]
        if not app_type or not meters:
            continue
        out.setdefault(app_type, []).extend(meters)
    return {k: sorted(set(v)) for k, v in sorted(out.items())}


# --------------------------------------------------------------------------- #
# Loading power series
# --------------------------------------------------------------------------- #

def _pick_column(df: pd.DataFrame, preference: tuple[str, ...]) -> tuple:
    """
    Choose which ('power', ac_type) column to use.

    UK-DALE meters do not all carry the same measurement. Rather than assume,
    pick the first available in preference order and fail loudly if none of
    them exist - a silent wrong column is a whole week of debugging.
    """
    power_cols = [c for c in df.columns if c[0] == "power"]
    for ac in preference:
        if ("power", ac) in power_cols:
            return ("power", ac)
    if power_cols:
        return power_cols[0]
    raise ValueError(f"No power column found. Columns present: {list(df.columns)}")


def load_meter(
    path,
    building,
    meter,
    start=None,
    end=None,
    ac_preference=SUBMETER_AC_PREFERENCE,
    tz=None,
):
    """Load one meter as a float Series of watts, named 'meter{n}'.

    start/end are pushed down to the table scan, so asking for one day out of
    house 1's four years does not pull four years into RAM. Returns an empty
    Series if the meter has no data in the window - houses have gaps, and a
    gap is data, not an error.
    """
    with open_store(path) as h5:
        df = _read_table(h5, building, meter, start, end)

    if df.empty:
        return pd.Series(dtype="float64", name=f"meter{meter}")

    col = _pick_column(df, ac_preference)
    series = df[col].astype("float64")
    series.name = f"meter{meter}"
    series = series[~series.index.duplicated(keep="first")].sort_index()

    if tz is not None:
        series.index = series.index.tz_convert(tz)
    return series


def load_mains(
    path: str | Path,
    building: int,
    start=None,
    end=None,
    tz: str | None = None,
) -> pd.Series:
    """Load the whole-building aggregate. Multiple site meters are summed."""
    meters = mains_meters(path, building)
    parts = [
        load_meter(path, building, m, start, end, MAINS_AC_PREFERENCE, tz)
        for m in meters
    ]
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.Series(dtype="float64", name="mains")
    total = parts[0] if len(parts) == 1 else pd.concat(parts, axis=1).sum(axis=1)
    total.name = "mains"
    return total


def load_appliance(
    path: str | Path,
    building: int,
    appliance: str,
    start=None,
    end=None,
    tz: str | None = None,
) -> pd.Series:
    """
    Load one appliance type. If it spans several meters, they are summed on a
    union index with forward-fill, because two submeters rarely share a
    timestamp exactly.
    """
    amap = appliance_map(path, building)
    if appliance not in amap:
        raise KeyError(
            f"'{appliance}' not in building {building}. Available: {sorted(amap)}"
        )
    parts = [
        load_meter(path, building, m, start, end, SUBMETER_AC_PREFERENCE, tz)
        for m in amap[appliance]
    ]
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.Series(dtype="float64", name=appliance)
    if len(parts) == 1:
        total = parts[0]
    else:
        total = pd.concat(parts, axis=1).ffill().fillna(0.0).sum(axis=1)
    total.name = appliance
    return total


def sample_period(series: pd.Series, quantile: float = 0.5) -> float:
    """
    Median gap between consecutive samples, in seconds.

    Median not mean: UK-DALE has multi-hour dropouts that would drag a mean
    to nonsense. This is how you find out whether a meter is 1s, 6s or 8s
    without trusting the docs.
    """
    if len(series) < 2:
        return float("nan")
    deltas = series.index.to_series().diff().dt.total_seconds().dropna()
    return float(deltas.quantile(quantile))


# --------------------------------------------------------------------------- #
# The audit - run this first, before you write any alignment code
# --------------------------------------------------------------------------- #

def audit(path, probe_days=1):
    """Per-building summary: date range, meter count, mains sample period,
    appliances present.

    Run this before writing any alignment code. A per-appliance model can only
    be trained on houses that recorded that appliance, and the UK-DALE houses
    are very uneven in both length and channel count.
    """
    rows = []
    for b in list_buildings(path):
        meters = list_meters(path, b)
        amap = appliance_map(path, b)
        mains_id = mains_meters(path, b)[0]

        first, last, nrows = _table_bounds(path, b, mains_id)
        span = (last - first).total_seconds() / 86400 if first is not None else 0.0

        probe_end = first + pd.Timedelta(hours=6) if first is not None else None
        probe = load_meter(path, b, mains_id, start=first, end=probe_end,
                           ac_preference=MAINS_AC_PREFERENCE)

        rows.append({
            "building": b,
            "n_meters": len(meters),
            "start": None if first is None else first.date(),
            "end": None if last is None else last.date(),
            "span_days": round(span, 1),
            "mains_rows": nrows,
            "mains_period_s": round(sample_period(probe), 2),
            "n_appliance_types": len(amap),
            "appliances": ", ".join(sorted(amap)),
        })

    df = pd.DataFrame(rows).set_index("building")
    with pd.option_context("display.width", 200):
        print(df.drop(columns=["appliances"]).to_string())
        print()
        for b, row in df.iterrows():
            print(f"  building {b}: {row['appliances']}")
    return df


def appliance_availability(path: str | Path) -> pd.DataFrame:
    """
    Boolean matrix: appliance type x building. This is the table that decides
    your train/test split. If your target appliance is missing from a house,
    that house cannot be in the split for that appliance.
    """
    maps = {b: appliance_map(path, b) for b in list_buildings(path)}
    types = sorted({t for m in maps.values() for t in m})
    df = pd.DataFrame(
        {b: [t in m for t in types] for b, m in maps.items()}, index=types
    )
    df.columns.name = "building"
    df.index.name = "appliance"
    return df


if __name__ == "__main__":
    h5 = sys.argv[1] if len(sys.argv) > 1 else "data/raw/ukdale.h5"
    print(f"Auditing {h5}\n")
    audit(h5)
    print("\nAppliance availability (this decides your cross-house split):\n")
    print(appliance_availability(h5).to_string())