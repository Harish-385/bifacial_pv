"""Generate matched Row 9 regression datasets. Pass the original BEST CSV as argument."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pvlib

BASE = ["front_W_m2", "module_C", "srrl_air_C", "srrl_wind_m_s",
        "zenith", "azimuth", "hour_decimal", "day_of_year"]
WEATHER = {
    "SRRL Albedo (CMP11)": "albedo",
    "SRRL Global CMP22 (vent/cor) [W/m^2]": "ghi",
    "SRRL Diffuse 8-48 (vent) [W/m^2]": "dhi",
    "SRRL Direct CHP1-1 [W/m^2]": "dni",
}
TARGETS = ["rear_W_m2", "dc_power_kW"]
FEATURES = {"baseline": BASE, "enhanced": BASE + list(WEATHER.values()) + ["diffuse_fraction"]}


def build(source, folder):
    meta = json.loads((folder / "preprocessing.json").read_text())
    if hashlib.sha256(source.read_bytes()).hexdigest() != meta["source_sha256"]:
        raise ValueError("Source differs from preprocessing input")
    d = pd.read_csv(folder / "row9_model.csv", parse_dates=["timestamp"])
    raw = pd.read_csv(source, low_memory=False)
    rows = raw.iloc[d.source_csv_line - 2].reset_index(drop=True)
    ts = d.timestamp
    pd.testing.assert_series_equal(ts, pd.to_datetime(rows.iloc[:, 0]), check_names=False)
    if not ts.is_monotonic_increasing or ts.duplicated().any() or ts.min() < pd.Timestamp(meta["model_start"]):
        raise ValueError("Unexpected timestamp order or range")
    if not (d.split == np.where(ts < meta["test_start"], "train", "test")).all():
        raise ValueError("Invalid chronological split")
    if d.split.value_counts().to_dict() != meta["split_counts"]:
        raise ValueError("Unexpected split counts")

    site = json.loads(Path(__file__).with_name("row9_site.json").read_text())
    sun = pvlib.solarposition.get_solarposition(ts.dt.tz_localize("Etc/GMT+7"),
                                              site["latitude"], site["longitude"], altitude=1764)
    d["zenith"] = sun.apparent_zenith.to_numpy()
    d["azimuth"] = sun.azimuth.to_numpy()
    for column, name in WEATHER.items():
        d[name] = pd.to_numeric(rows[column])
    if not np.isfinite(d[["albedo", "ghi", "dhi", "dni"]]).all().all() or (d[["ghi","dhi","dni"]] < 0).any().any():
        raise ValueError("Check missing or negative irradiance values")

    # Keep measured irradiances unchanged. Only use earlier data for low-light gaps.
    ratio = d.dhi / d.ghi.where(d.ghi >= 10)
    audit = d[["timestamp", "split", "source_csv_line", "albedo", "ghi", "dhi"]].copy()
    audit["albedo_clipped"] = ~d.albedo.between(0, 1)
    audit["fraction_clipped"] = ratio > 1
    audit["low_ghi"] = d.ghi < 10
    d["albedo"] = d.albedo.clip(0, 1)
    frac = ratio.clip(0, 1)
    prior = ts.diff().eq(pd.Timedelta("15min")) & d.split.eq(d.split.shift())
    d["diffuse_fraction"] = frac.fillna(frac.shift().where(prior))
    audit["diffuse_fraction"] = d.diffuse_fraction
    flags = ["albedo_clipped", "fraction_clipped", "low_ghi"]
    counts = audit[flags].sum().to_dict()
    print(counts, audit.loc[audit.low_ghi].to_string(index=False))
    if not np.isfinite(d[FEATURES["enhanced"] + TARGETS]).all().all():
        raise ValueError("Nonfinite model input or target. Check preceding 15-minute observation.")

    out = folder / "features"
    out.mkdir(exist_ok=True)
    for name, predictors in FEATURES.items():
        frame = d[["timestamp", "split", *predictors, *TARGETS]]
        frame.to_csv(out / f"{name}.csv", index=False, lineterminator="\n")
    audit[audit[flags].any(axis=1)].to_csv(out / "adjustments.csv", index=False)
    info = dict(site=site, features=FEATURES, targets=TARGETS, metadata=["timestamp","split"],
                source_sha256=meta["source_sha256"], split_counts=meta["split_counts"],
                pvlib=pvlib.__version__, adjustments=counts,
                policy="Bound albedo and DHI/GHI to [0,1]. For GHI below 10 W/m2 use the preceding 15-minute fraction within the same split.")
    (out / "manifest.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    build(parser.parse_args().raw, Path(__file__).resolve().parents[1] / "data/processed")
