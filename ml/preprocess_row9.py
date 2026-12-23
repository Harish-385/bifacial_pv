"""Rebuild BEST Row 9 from the 15-minute DuraMAT export using pandas and NumPy."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


FIELDS = {
    "row9Gpoa_front": "front_W_m2",
    "row9Gpoa_rear": "rear_W_m2",
    "row9tmod": "module_C",
    "row9dcv": "dc_voltage_V",
    "row9dci": "dc_current_A",
    "row9dcp": "dc_power_kW",
    "SRRL Tower Dry Bulb Temp [deg C]": "srrl_air_C",
    "SRRL Avg Wind Speed @ 6ft [m/s]": "srrl_wind_m_s",
}
START = "2019-07-01"
TEST_START = "2020-07-01"


def preprocess(source):
    # The first column has a blank heading. Preserve original CSV row numbers
    # before filtering and sorting, counting the header as line 1.
    raw = pd.read_csv(source, skip_blank_lines=False, low_memory=False)
    ts = pd.to_datetime(raw.iloc[:, 0], format="%Y-%m-%d %H:%M:%S")
    if ts.isna().any() or ts.duplicated().any() or (ts != ts.dt.floor("15min")).any():
        raise ValueError("Expected unique, nonempty timestamps on a 15-minute grid")
    values = raw[list(FIELDS)].rename(columns=FIELDS).apply(pd.to_numeric)
    daylight = values.front_W_m2 >= 100
    keep = daylight & (values.dc_power_kW > 0)
    df = values.loc[keep].copy()
    if df.empty or not np.isfinite(df.to_numpy()).all():
        raise ValueError("No usable rows or missing/nonfinite retained measurements")
    df.insert(0, "timestamp", ts.loc[keep])
    df["hour_decimal"] = df.timestamp.dt.hour + df.timestamp.dt.minute / 60
    df["day_of_year"] = df.timestamp.dt.dayofyear
    # Diagnostic columns only. Never include these in the predictor list.
    df["rear_front_ratio"] = (df.rear_W_m2 / df.front_W_m2).round(7)
    vi = df.dc_voltage_V * df.dc_current_A / 1000
    df["vi_power_kW"] = vi.round(9)
    df["abs_gap_kW"] = (vi - df.dc_power_kW).abs().round(9)
    df["source_csv_line"] = df.index + 2
    df["split"] = np.where(df.timestamp < TEST_START, "train", "test")
    df = df.sort_values("timestamp").reset_index(drop=True)
    # The experiment excludes the early period with atypical power/current.
    model = df.loc[df.timestamp >= START].copy()
    report = {
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "pandas": pd.__version__, "numpy": np.__version__,
        "raw_rows": len(raw), "front_at_least_100": int(daylight.sum()),
        "positive_power_after_front_filter": len(df),
        "excluded_before_start": len(df) - len(model),
        "model_start": START, "test_start": TEST_START,
        "model_rows": len(model), "split_counts": model.split.value_counts().to_dict(),
    }
    return df, model, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    parser.add_argument("--reference", type=Path, help="Check all values before writing")
    args = parser.parse_args()
    full, model, report = preprocess(args.source)
    if args.reference:
        reference = pd.read_csv(args.reference, parse_dates=["timestamp"])
        pd.testing.assert_frame_equal(full, reference, check_exact=True, check_dtype=False)
        report["reference_check"] = f"Exact match across {len(full.columns)} columns"
    outputs = [args.out / name for name in
               ("row9_filtered.csv", "row9_model.csv", "preprocessing.json")]
    for path in outputs:
        if path.resolve() in (args.source.resolve(), args.reference and args.reference.resolve()):
            parser.error("Choose an output directory separate from input files")
    args.out.mkdir(parents=True, exist_ok=True)
    for frame, path in zip((full, model), outputs):
        frame.to_csv(path, index=False, lineterminator="\n")
    summary = json.dumps(report, indent=2)
    outputs[2].write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
