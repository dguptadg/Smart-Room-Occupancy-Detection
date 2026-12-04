"""Label-free input framing and the paper's frozen feature calculations."""
import numpy as np
import pandas as pd


FIELDS = ["co2", "temp", "tvoc", "motion", "eco2"]
FRAME = pd.Timedelta(seconds=30)
WARMUP = pd.Timedelta(minutes=10)
HISTORY = 60
SEQUENCE = 20
SENSOR_AGGREGATES = {
    "co2": ("co2", "mean"),
    "tvoc": ("tvoc", "mean"),
    "eco2": ("eco2", "mean"),
    "temp": ("temp", "mean"),
    "motion_frac": ("motion", "mean"),
    "motion_any": ("motion", "max"),
    "n_samples": ("co2", "size"),
}
ALIASES = {"temperature": "temp", "pir": "motion"}


def valid_values(values):
    co2, temp, tvoc, motion, eco2 = values
    return (np.isfinite(values).all() and 300 <= co2 <= 10000
            and 0 <= temp <= 60 and tvoc >= 0 and eco2 >= 0
            and motion in (0, 1))


def read_csv(path, name, *, day_first=False):
    source = pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip")
    source.columns = [ALIASES.get(s.strip().lower(), s.strip().lower())
                      for s in source.columns]
    if source.columns.duplicated().any():
        raise ValueError("Input has duplicate column names after mapping the logger headers")
    needed = ["timestamp", *FIELDS]
    absent = set(needed) - set(source.columns)
    if absent:
        raise ValueError(f"Missing input columns: {', '.join(sorted(absent))}")
    raw = source[needed].copy()
    try:
        ts = pd.to_datetime(raw.timestamp, format="mixed", dayfirst=day_first, errors="coerce")
    except ValueError as exc:
        raise ValueError("Use local-room timestamps without timezone suffixes") from exc
    if not pd.api.types.is_datetime64_dtype(ts.dtype):
        raise ValueError("Use local-room timestamps without timezone suffixes")
    raw["timestamp"] = ts
    raw["session"] = source.session.astype("string").str.strip() if "session" in source else name
    for field in FIELDS:
        raw[field] = pd.to_numeric(raw[field], errors="coerce")
    valid = (
        raw.timestamp.notna() & raw.session.notna() & raw.session.ne("")
        & np.isfinite(raw[FIELDS].to_numpy(dtype=float)).all(axis=1)
        & raw.co2.between(300, 10000) & raw.temp.between(0, 60)
        & raw.tvoc.ge(0) & raw.eco2.ge(0) & raw.motion.isin([0, 1])
    )
    good = raw.loc[valid].drop_duplicates().sort_values(["session", "timestamp"], kind="stable")
    if good.empty:
        raise ValueError("No valid timestamped samples in the input")
    for session, group in good.groupby("session", sort=False):
        if group.timestamp.duplicated().mean() > .5:
            raise ValueError(f"{session}: predominantly repeated timestamps. Export sample-level acquisition times.")
    return good.reset_index(drop=True), len(raw) - len(good)


def aggregate(raw):
    """Mean analog readings, mean/max PIR, and sample count within each bin."""
    bins = raw.assign(frame_start=raw.timestamp.dt.floor("30s"))
    return bins.groupby("frame_start", sort=True).agg(**SENSOR_AGGREGATES).reset_index()


def streak_minutes(condition):
    groups = (condition != condition.shift()).cumsum()
    count = condition.groupby(groups).cumcount() + 1
    return count.where(condition, 0).astype(float) / 2


def features(frames):
    """Engineer one contiguous retained segment, preserving segment-start state."""
    g = frames.reset_index(drop=True).copy()
    g["co2_rate"] = g.co2.diff(10) / 5.0
    g["co2_rate_1m"] = g.co2.diff(2) / 1.0
    g["co2_rate_10m"] = g.co2.diff(20) / 10.0
    g["tvoc_rate"] = g.tvoc.diff(4) / 2.0
    g["temp_rate"] = g.temp.diff(20) / 10.0
    for name, width in (("co2", 20), ("tvoc", 4)):
        g[f"{name}_roll_mean"] = g[name].rolling(width, min_periods=1).mean()
        g[f"{name}_roll_std"] = g[name].rolling(width, min_periods=2).std()

    idx = np.arange(len(g))
    last = pd.Series(np.where(g.motion_any.to_numpy() == 1, idx, np.nan)).ffill().fillna(-20)
    g["time_since_motion_s"] = np.minimum((idx - last.to_numpy()) * 30, 3600.0)
    g["motion_density_10m"] = g.motion_any.rolling(20, min_periods=1).mean()
    for minutes in (1, 3, 5, 10):
        g[f"motion_hold_{minutes}m"] = g.motion_any.rolling(minutes * 2, min_periods=1).max()
    for width, suffix in ((2, "60s"), (10, "5m"), (30, "15m")):
        g[f"motion_count_{suffix}"] = g.motion_frac.rolling(width, min_periods=1).sum() * 10

    denominator = g.co2 - 380 + 1.0
    # Preserve the research formula. A singular live snapshot is marked unavailable.
    g["tvoc_co2_ratio"] = g.tvoc / denominator
    g.loc[denominator.eq(0), "tvoc_co2_ratio"] = np.inf
    g["eco2_co2_div"] = g.eco2 - g.co2
    for column in ("co2", "tvoc", "temp"):
        base = g[column].rolling(60, min_periods=20).quantile(.10)
        g[f"{column}_dev"] = g[column] - base.ffill().fillna(g[column].iloc[0])
    gas_up = (g.co2_rate > 5) | (g.tvoc_rate > 8)
    g["gas_up_no_motion"] = (gas_up & (g.time_since_motion_s > 120)).astype(int)
    g["motion_no_gas"] = ((g.motion_any == 1) & (g.co2_dev < 20) & (g.tvoc_dev < 20)).astype(int)
    g["gas_index"] = g.co2_dev / 100.0 + g.tvoc_dev / 50.0
    g["co2_persist_min"] = streak_minutes(g.co2_dev > 40)
    g["tvoc_persist_min"] = streak_minutes(g.tvoc_dev > 30)
    g["co2_fall_persist_min"] = streak_minutes(g.co2_rate < -2)
    hour = g.frame_start.dt.hour + g.frame_start.dt.minute / 60.0
    g["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    g["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return g.fillna(0)


def model_inputs(feature_table, endpoints, channels, snapshot):
    temporal_frames = feature_table[channels].to_numpy(dtype=np.float32)
    indices = endpoints[:, None] - np.arange(SEQUENCE - 1, -1, -1)
    temporal = temporal_frames[indices]
    latest = feature_table[snapshot].to_numpy(dtype=np.float32)[endpoints]
    return temporal, latest
