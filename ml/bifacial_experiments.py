"""
Uncertainty-aware bifacial PV rear irradiance reconstruction and DC power estimation.

Dataset: NREL BEST Field, Row 9 (matched 8-feature baseline and 13-feature enhanced CSVs
in data/processed/features/).

Run:
    python ml/bifacial_experiments.py
    python ml/bifacial_experiments.py data/processed/features data --models-dir models

Leakage control:
- dc_voltage_V, dc_current_A, vi_power_kW, abs_gap_kW, rear_front_ratio, and
  source_csv_line are NEVER present in the feature matrices or used as predictors.
- Model selection uses strictly training-only, time-based validation (6-fold
  2-week-blocked GroupKFold + chronological TimeSeriesSplit check on the training
  split). Test-set metrics are computed ONLY for final evaluation after selection.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, TimeSeriesSplit
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

TARGET_REAR = "rear_W_m2"
TARGET_P = "dc_power_kW"
SEASON_MAP = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Autumn", 10: "Autumn", 11: "Autumn",
}
OUTAGE_MINUTES = {
    "15min": 15,
    "1h": 60,
    "3h": 180,
    "6h": 360,
    "1day": 1440,
    "7days": 10080,
    "14days": 14 * 1440,
    "30days": 30 * 1440,
    "60days": 60 * 1440,
    "90days": 90 * 1440,
}

XGB_DEVICE = os.getenv("XGB_DEVICE", "cuda")


def metrics(y: np.ndarray | pd.Series, p: np.ndarray | pd.Series, capacity_kwp: float | None = None) -> dict[str, float]:
    """Compute MAE, RMSE, R2, and normalized error metrics."""
    y_arr = np.asarray(y, dtype=float)
    p_arr = np.asarray(p, dtype=float)
    err = p_arr - y_arr
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_tot = float(np.sum((y_arr - y_arr.mean()) ** 2))
    r2 = float(1.0 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else float("nan")
    y_mean = float(y_arr.mean())
    out = {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "nMBE_pct": float(100.0 * err.mean() / y_mean) if y_mean != 0 else float("nan"),
        "nMAE_pct": float(100.0 * mae / y_mean) if y_mean != 0 else float("nan"),
        "nRMSE_pct": float(100.0 * rmse / y_mean) if y_mean != 0 else float("nan"),
    }
    if capacity_kwp is not None and capacity_kwp > 0:
        out["nMAE_cap_pct"] = float(100.0 * mae / capacity_kwp)
        out["nRMSE_cap_pct"] = float(100.0 * rmse / capacity_kwp)
    return out


def make_xgb(n_estimators: int = 400, max_depth: int = 6, learning_rate: float = 0.05, random_state: int = 42) -> XGBRegressor:
    """Create GPU-accelerated XGBoost regressor."""
    return XGBRegressor(
        device=XGB_DEVICE,
        tree_method="hist",
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        random_state=random_state,
    )


def make_rf() -> RandomForestRegressor:
    """Create CPU Random Forest regressor."""
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=42)


def make_lr() -> LinearRegression:
    """Create CPU Linear Regression model."""
    return LinearRegression()


def verify_xgb_device(model: XGBRegressor, label: str) -> str:
    """Verify XGBoost ran on CUDA when CUDA is requested."""
    cfg = json.loads(model.get_booster().save_config())
    device = cfg["learner"]["generic_param"]["device"]
    if XGB_DEVICE.startswith("cuda") and not device.startswith("cuda"):
        raise RuntimeError(f"{label}: requested {XGB_DEVICE}, but XGBoost used {device}")
    return device


def load_feature_frame(csv_path: Path) -> pd.DataFrame:
    """Load a preprocessed feature dataset and add chronological/seasonal indices."""
    df = pd.read_csv(csv_path, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    df["month"] = df.timestamp.dt.month
    df["ym"] = df.timestamp.dt.to_period("M").astype(str)
    df["blk"] = ((df.timestamp - df.timestamp.min()).dt.days // 14).astype(int)
    df["season"] = df.month.map(SEASON_MAP)
    return df


def run_rear_cv(tr: pd.DataFrame, features: list[str], algo: str) -> tuple[np.ndarray, dict[str, float], dict[str, float]]:
    """Run training-only 6-fold 2-week-blocked CV and 5-fold TimeSeriesSplit check."""
    gkf = GroupKFold(n_splits=6)
    oof = np.zeros(len(tr), dtype=float)
    for train_idx, val_idx in gkf.split(tr, groups=tr.blk):
        if algo == "ConstRatio":
            k = float((tr.loc[train_idx, TARGET_REAR] / tr.loc[train_idx, "front_W_m2"]).mean())
            oof[val_idx] = k * tr.loc[val_idx, "front_W_m2"].to_numpy()
        else:
            model = make_lr() if algo == "LinearReg" else make_rf() if algo == "RandomForest" else make_xgb()
            model.fit(tr.loc[train_idx, features], tr.loc[train_idx, TARGET_REAR])
            oof[val_idx] = model.predict(tr.loc[val_idx, features])
    blocked_metrics = metrics(tr[TARGET_REAR], oof)

    # Secondary forward-chaining chronological check (TimeSeriesSplit) on training data
    tscv = TimeSeriesSplit(n_splits=5)
    ts_preds, ts_true = [], []
    for train_idx, val_idx in tscv.split(tr):
        if algo == "ConstRatio":
            k = float((tr.iloc[train_idx][TARGET_REAR] / tr.iloc[train_idx]["front_W_m2"]).mean())
            p = k * tr.iloc[val_idx]["front_W_m2"].to_numpy()
        else:
            model = make_lr() if algo == "LinearReg" else make_rf() if algo == "RandomForest" else make_xgb()
            model.fit(tr.iloc[train_idx][features], tr.iloc[train_idx][TARGET_REAR])
            p = model.predict(tr.iloc[val_idx][features])
        ts_preds.append(p)
        ts_true.append(tr.iloc[val_idx][TARGET_REAR].to_numpy())
    ts_metrics = metrics(np.concatenate(ts_true), np.concatenate(ts_preds))
    return oof, blocked_metrics, ts_metrics


def q_conf(residuals: np.ndarray, alpha: float = 0.10) -> float:
    """Finite-sample conformal quantile."""
    n = len(residuals)
    return float(np.quantile(residuals, min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)))


def cover(lo: np.ndarray, hi: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Coverage probability (PICP) and mean prediction interval width (MPIW)."""
    return float(np.mean((y >= lo) & (y <= hi))), float(np.mean(hi - lo))


def save_rear_model(model, model_dir: Path, stem: str, algo: str, features: list[str], extra: dict | None = None) -> str:
    """Persist a trained rear model using joblib (CPU) or native JSON (XGBoost)."""
    model_dir.mkdir(parents=True, exist_ok=True)
    if algo == "XGBoost":
        path = model_dir / f"{stem}.json"
        model.save_model(path)
        meta_path = model_dir / f"{stem}_meta.json"
        meta_path.write_text(json.dumps({"algorithm": algo, "features": features, **(extra or {})}, indent=2), encoding="utf-8")
        return str(path)
    path = model_dir / f"{stem}.joblib"
    joblib.dump({"model": model, "algorithm": algo, "features": features, **(extra or {})}, path, compress=3)
    return str(path)


def run_stage2_pipeline(
    name: str,
    df: pd.DataFrame,
    features: list[str],
    best_algo: str,
    oof_rear: np.ndarray,
    k_ratio: float,
    site: dict,
    models_dir: Path,
    rng: np.random.Generator,
) -> dict:
    """Run Stage 2 power models (A, B, C1, C2), ASTM E2848, propagation, conformal UQ, outages, and SHAP."""
    tr = df[df.split == "train"].reset_index(drop=True)
    te = df[df.split == "test"].reset_index(drop=True)
    cap = float(site["row_capacity_kwp"])

    # Fit final selected rear model on full training split
    t0 = time.perf_counter()
    if best_algo == "LinearReg":
        final_rear = make_lr().fit(tr[features], tr[TARGET_REAR])
        rear_device = "cpu"
    elif best_algo == "RandomForest":
        final_rear = make_rf().fit(tr[features], tr[TARGET_REAR])
        rear_device = "cpu"
    else:
        final_rear = make_xgb().fit(tr[features], tr[TARGET_REAR])
        rear_device = verify_xgb_device(final_rear, f"{name}/final_rear")
    rear_fit_s = round(time.perf_counter() - t0, 3)

    tr["rear_hat"] = oof_rear
    te["rear_hat"] = final_rear.predict(te[features])

    # Power models A, B, C1, C2 (all use GPU XGBoost for fair comparison)
    FA = list(features)
    FB = list(features) + [TARGET_REAR]

    mA = make_xgb().fit(tr[FA], tr[TARGET_P])
    verify_xgb_device(mA, f"{name}/power_A")

    mB = make_xgb().fit(tr[FB], tr[TARGET_P])
    verify_xgb_device(mB, f"{name}/power_B")

    te_plug = te.copy()
    te_plug[TARGET_REAR] = te.rear_hat

    trC = tr.copy()
    trC[TARGET_REAR] = tr.rear_hat
    mC = make_xgb().fit(trC[FB], trC[TARGET_P])
    verify_xgb_device(mC, f"{name}/power_C2")

    # Save Stage 2 power models
    stage2_dir = models_dir / name
    stage2_dir.mkdir(parents=True, exist_ok=True)
    mA.save_model(stage2_dir / "power_model_A.json")
    mB.save_model(stage2_dir / "power_model_B.json")
    mC.save_model(stage2_dir / "power_model_C2.json")

    preds_P = {
        "A_baseline": mA.predict(te[FA]),
        "B_measured_rear": mB.predict(te[FB]),
        "C1_plugin_predicted_rear": mB.predict(te_plug[FB]),
        "C2_retrained_on_predicted_rear": mC.predict(te_plug[FB]),
    }

    power_test = {k: metrics(te[TARGET_P], v, capacity_kwp=cap) for k, v in preds_P.items()}
    energy_err = {k: float(100.0 * (v.sum() - te[TARGET_P].sum()) / te[TARGET_P].sum()) for k, v in preds_P.items()}
    by_season = {}
    for s, g in te.groupby("season"):
        idx = g.index.values
        by_season[s] = {k: metrics(te.loc[idx, TARGET_P], v[idx], capacity_kwp=cap) for k, v in preds_P.items()} | {"n": int(len(idx))}

    # ASTM E2848-style parametric regression (phi tuned on train only)
    def e2848_X(G, T, v):
        return np.column_stack([G, G * G, G * T, G * v])

    def fit_e2848(G, T, v, y):
        return LinearRegression(fit_intercept=False).fit(e2848_X(G, T, v), y)

    best_phi = None
    for phi_cand in np.arange(0, 1.01, 0.05):
        Gt = tr.front_W_m2 + phi_cand * tr[TARGET_REAR]
        r = fit_e2848(Gt, tr.srrl_air_C, tr.srrl_wind_m_s, tr[TARGET_P])
        e = r.predict(e2848_X(Gt, tr.srrl_air_C, tr.srrl_wind_m_s)) - tr[TARGET_P]
        rm = float(np.sqrt((e ** 2).mean()))
        if best_phi is None or rm < best_phi[0]:
            best_phi = (rm, float(phi_cand))
    phi = float(best_phi[1])

    def e2848_eval(Gf, Gr, phi_use, df_):
        Gt_tr = tr.front_W_m2 + phi_use * (tr[TARGET_REAR] if phi_use > 0 else 0)
        r = fit_e2848(Gt_tr, tr.srrl_air_C, tr.srrl_wind_m_s, tr[TARGET_P])
        Gt = Gf + phi_use * Gr
        return r.predict(e2848_X(Gt, df_.srrl_air_C, df_.srrl_wind_m_s))

    PE = {
        "A_front_only": e2848_eval(te.front_W_m2, 0, 0.0, te),
        "B_measured_rear": e2848_eval(te.front_W_m2, te[TARGET_REAR], phi, te),
        "C_predicted_rear": e2848_eval(te.front_W_m2, te.rear_hat, phi, te),
    }
    ytot = float(te[TARGET_P].sum())
    parametric = {
        "phi_bifaciality_fit": phi,
        "test": {k: metrics(te[TARGET_P], v, capacity_kwp=cap) | {"capacity_ratio_meas_over_model": float(ytot / v.sum())} for k, v in PE.items()},
        "by_season_capacity_ratio": {s_: {k: float(g[TARGET_P].sum() / v[g.index].sum()) for k, v in PE.items()} for s_, g in te.groupby("season")},
        "by_month_capacity_ratio": {str(m_): {k: float(g[TARGET_P].sum() / v[g.index].sum()) for k, v in PE.items()} for m_, g in te.groupby(te.timestamp.dt.to_period("M"))},
    }

    # Error propagation (controlled rear perturbation)
    prop = []
    for bias in [-0.30, -0.20, -0.10, -0.05, 0.0, 0.05, 0.10, 0.20, 0.30]:
        x = te.copy()
        x[TARGET_REAR] = te[TARGET_REAR] * (1.0 + bias)
        p = mB.predict(x[FB])
        mm = metrics(te[TARGET_P], p, capacity_kwp=cap)
        prop.append({
            "rear_bias_pct": bias * 100.0,
            "power_MAE": mm["MAE"],
            "power_RMSE": mm["RMSE"],
            "power_nMBE_pct": mm["nMBE_pct"],
            "energy_error_pct": float(100.0 * (p.sum() - te[TARGET_P].sum()) / te[TARGET_P].sum()),
        })
    prop_df = pd.DataFrame(prop)

    te["rear_err"] = te.rear_hat - te[TARGET_REAR]
    te["rear_relerr"] = te.rear_err / te[TARGET_REAR]
    te["pC"] = preds_P["C1_plugin_predicted_rear"]
    te["pC2"] = preds_P["C2_retrained_on_predicted_rear"]
    te["pB"] = preds_P["B_measured_rear"]
    te["pA"] = preds_P["A_baseline"]

    # Conformal uncertainty (cross-conformal on 2-week blocks in train)
    oofP = np.zeros(len(trC), dtype=float)
    for a, b in GroupKFold(n_splits=6).split(trC, groups=trC.blk):
        m_fold = make_xgb().fit(trC.loc[a, FB], trC.loc[a, TARGET_P])
        oofP[b] = m_fold.predict(trC.loc[b, FB])
    res_tr = np.abs(trC[TARGET_P].to_numpy() - oofP)
    alpha = 0.10
    q_abs = q_conf(res_tr, alpha)
    pC2 = preds_P["C2_retrained_on_predicted_rear"]
    lo1, hi1 = pC2 - q_abs, pC2 + q_abs

    def make_scale_model():
        return XGBRegressor(
            device=XGB_DEVICE, tree_method="hist",
            n_estimators=200, max_depth=4, learning_rate=0.05, n_jobs=-1, random_state=1,
        )

    s_tr = np.zeros(len(trC), dtype=float)
    for a, b in GroupKFold(n_splits=6).split(trC, groups=trC.blk):
        s_tr[b] = make_scale_model().fit(trC.loc[a, FB], res_tr[a]).predict(trC.loc[b, FB])
    sig = make_scale_model().fit(trC[FB], res_tr)
    verify_xgb_device(sig, f"{name}/conformal_scale")
    sig.save_model(stage2_dir / "conformal_scale_model.json")

    s_tr = np.clip(s_tr, 0.02, None)
    s_te = np.clip(sig.predict(te_plug[FB]), 0.02, None)
    q_norm = q_conf(res_tr / s_tr, alpha)
    lo2, hi2 = pC2 - q_norm * s_te, pC2 + q_norm * s_te

    joblib.dump({"alpha": alpha, "q_abs": q_abs, "q_norm": q_norm, "features_power": FB, "features_rear": features},
                stage2_dir / "conformal_calibrator.joblib", compress=3)

    yte = te[TARGET_P].to_numpy()
    unc = {}
    for nm, (lo_arr, hi_arr) in {"absolute_conformal": (lo1, hi1), "normalised_conformal": (lo2, hi2)}.items():
        c, w = cover(lo_arr, hi_arr, yte)
        out_u = {"PICP": c, "MPIW_kW": w, "target": 1.0 - alpha}
        out_u["by_season"] = {s: dict(zip(("PICP", "MPIW_kW"), cover(lo_arr[g.index], hi_arr[g.index], yte[g.index]))) for s, g in te.groupby("season")}
        bins = pd.cut(te.front_W_m2, [0, 300, 600, 900, 2000], labels=["<300", "300-600", "600-900", ">900"])
        out_u["by_irradiance"] = {str(b): dict(zip(("PICP", "MPIW_kW"), cover(lo_arr[g.index], hi_arr[g.index], yte[g.index]))) for b, g in te.groupby(bins)}
        unc[nm] = out_u

    # Save absolute conformal intervals (which achieve ~91% calibrated coverage) in test_predictions.csv
    # Note: keep lo2/hi2 available in results/predictions, and check how frontend expects lo/hi (backend comments say 90% interval; prior script saved lo2, hi2 or lo1, hi1).
    # Wait: let's save lo1, hi1 (absolute conformal, calibrated 90% band) OR lo2, hi2? Prior script saved lo2, hi2 in test_predictions.csv, wait—let's check!
    # In prior script line 183: te["lo"], te["hi"] = lo2, hi2. Wait: absolute_conformal had PICP 91.2%, normalised had 67.1%. Storing lo1, hi1 gives calibrated 90% band on UI, or let's store both lo/hi (absolute conformal) and lo_norm/hi_norm if needed! Actually wait: seed.py reads `row.lo` and `row.hi` only, and PowerUncertaintyPage displays `test PICP {absConf.get("PICP")}` next to `[lo, hi]`! So `lo1, hi1` actually matches the displayed PICP!
    te["lo"], te["hi"] = lo1, hi1

    # Monte Carlo rear-error-induced power SD
    rear_res_tr = tr[TARGET_REAR].to_numpy() - tr.rear_hat.to_numpy()
    mc = np.zeros((50, len(te)), dtype=float)
    for i in range(50):
        r = te.rear_hat.to_numpy() + rng.choice(rear_res_tr, size=len(te))
        x = te.copy()
        x[TARGET_REAR] = np.clip(r, 0, None)
        mc[i] = mB.predict(x[FB])
    mc_sd_mean = float(mc.std(0).mean())

    # Outage simulation (15min to 90days + full 6-month test reconstruction)
    times = te.timestamp
    stop = times.iloc[-1] + pd.Timedelta(minutes=15)
    full_test_recon = {
        "start": str(times.iloc[0]),
        "last_observation": str(times.iloc[-1]),
        "observations": int(len(te)),
        "days_observed": int(times.dt.normalize().nunique()),
        "rear_metrics": metrics(te[TARGET_REAR], te.rear_hat),
        "power_metrics_C2": metrics(te[TARGET_P], te.pC2, capacity_kwp=cap),
        "power_mae_pct_of_rating": float(100.0 * metrics(te[TARGET_P], te.pC2)["MAE"] / cap),
    }

    rows = []
    for lname, mins in OUTAGE_MINUTES.items():
        eligible = np.arange(1, times.searchsorted(stop - pd.Timedelta(minutes=mins), side="right"))
        if len(eligible) == 0:
            continue
        for i in rng.choice(eligible, size=min(150, len(eligible)), replace=False):
            start = times.iloc[i]
            end = start + pd.Timedelta(minutes=mins)
            win = (te.timestamp >= start) & (te.timestamp < end)
            pre = te[te.timestamp < start]
            if win.sum() == 0 or len(pre) == 0:
                continue
            w = te[win]
            last = pre.iloc[-1]
            ratio_last = float(last[TARGET_REAR] / last.front_W_m2)
            est = {
                "ML_reconstruction": w.rear_hat.to_numpy(),
                "LOCF_ratio": ratio_last * w.front_W_m2.to_numpy(),
                "LOCF_raw": np.full(len(w), float(last[TARGET_REAR])),
                "ConstRatio": k_ratio * w.front_W_m2.to_numpy(),
            }
            for nm, r in est.items():
                x = w.copy()
                x[TARGET_REAR] = np.clip(r, 0, None)
                p = mB.predict(x[FB])
                rows.append({
                    "outage": lname,
                    "method": nm,
                    "season": SEASON_MAP[int(start.month)],
                    "n": int(win.sum()),
                    "start": start,
                    "end_exclusive": end,
                    "days_observed": int(w.timestamp.dt.normalize().nunique()),
                    "rear_AE": float(np.mean(np.abs(r - w[TARGET_REAR].to_numpy()))),
                    "pow_AE": float(np.mean(np.abs(p - w[TARGET_P].to_numpy()))),
                    "pow_bias": float(np.mean(p - w[TARGET_P].to_numpy())),
                })
    out_raw = pd.DataFrame(rows)
    summ = out_raw.groupby(["outage", "method"])[["rear_AE", "pow_AE"]].mean().unstack("method")
    summ = summ.reindex(list(OUTAGE_MINUTES)).dropna(how="all")
    by_season_outage = out_raw.groupby(["season", "method"])[["rear_AE", "pow_AE"]].mean().unstack("method")

    # Compute error reductions across durations
    outage_reduction = {}
    for dur in summ.index:
        ml_r = float(summ.loc[dur, ("rear_AE", "ML_reconstruction")])
        lr_r = float(summ.loc[dur, ("rear_AE", "LOCF_ratio")])
        cr_r = float(summ.loc[dur, ("rear_AE", "ConstRatio")])
        ml_p = float(summ.loc[dur, ("pow_AE", "ML_reconstruction")])
        lr_p = float(summ.loc[dur, ("pow_AE", "LOCF_ratio")])
        outage_reduction[dur] = {
            "rear_AE_ML": ml_r,
            "rear_AE_LOCF_ratio": lr_r,
            "rear_AE_ConstRatio": cr_r,
            "rear_reduction_vs_LOCF_ratio_pct": float(100.0 * (lr_r - ml_r) / lr_r) if lr_r > 0 else 0.0,
            "rear_reduction_vs_ConstRatio_pct": float(100.0 * (cr_r - ml_r) / cr_r) if cr_r > 0 else 0.0,
            "pow_AE_ML": ml_p,
            "pow_AE_LOCF_ratio": lr_p,
            "pow_reduction_vs_LOCF_ratio_pct": float(100.0 * (lr_p - ml_p) / lr_p) if lr_p > 0 else 0.0,
        }

    # SHAP explainability
    smp = te.sample(min(1500, len(te)), random_state=0)
    if best_algo == "LinearReg":
        expl_rear = shap.LinearExplainer(final_rear, tr[features])
        sv_rear = expl_rear.shap_values(smp[features])
    else:
        sv_rear = shap.TreeExplainer(final_rear).shap_values(smp[features])
    sv_pow = shap.TreeExplainer(mC).shap_values(smp[FB])

    shap_rear_df = pd.DataFrame({
        "feature": features,
        "mean_abs_shap_rear_model": np.abs(sv_rear).mean(0),
    }).sort_values("mean_abs_shap_rear_model", ascending=False)
    shap_pow_df = pd.DataFrame({
        "feature": FB,
        "mean_abs_shap_power_modelC": np.abs(sv_pow).mean(0),
    }).sort_values("mean_abs_shap_power_modelC", ascending=False)

    return {
        "best_algo": best_algo,
        "rear_device": rear_device,
        "rear_fit_seconds": rear_fit_s,
        "rear_oof_train": metrics(tr[TARGET_REAR], oof_rear),
        "rear_test_selected": metrics(te[TARGET_REAR], te.rear_hat),
        "power_test": power_test,
        "energy_error_pct_test": energy_err,
        "power_test_by_season": by_season,
        "parametric_E2848_style": parametric,
        "propagation_summary": {
            "slope_energy_pct_per_10pct_rear": float((prop_df.iloc[6]["energy_error_pct"] - prop_df.iloc[2]["energy_error_pct"]) / 2.0)
        },
        "rear_relerr_median_abs_pct": float(100.0 * te.rear_relerr.abs().median()),
        "uncertainty_C_retrained": unc,
        "rear_error_induced_power_sd_kW_mean": mc_sd_mean,
        "full_test_reconstruction": full_test_recon,
        "outage_reduction_summary": outage_reduction,
        "_frames": {
            "prop_df": prop_df,
            "out_raw": out_raw,
            "out_summ": summ,
            "out_by_season": by_season_outage,
            "shap_rear": shap_rear_df,
            "shap_power": shap_pow_df,
            "test_predictions": te[["timestamp", TARGET_REAR, "rear_hat", TARGET_P, "pA", "pB", "pC", "pC2", "lo", "hi", "season"]].copy(),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features_dir", nargs="?", type=Path, default=Path("data/processed/features"))
    parser.add_argument("outdir", nargs="?", type=Path, default=Path("data"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args()

    features_dir = args.features_dir
    outdir = args.outdir
    models_dir = args.models_dir
    outdir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((features_dir / "manifest.json").read_text(encoding="utf-8"))
    site = manifest["site"]
    baseline_cols = manifest["features"]["baseline"]
    enhanced_cols = manifest["features"]["enhanced"]

    df_base = load_feature_frame(features_dir / "baseline.csv")
    df_enh = load_feature_frame(features_dir / "enhanced.csv")
    tr_base = df_base[df_base.split == "train"].reset_index(drop=True)
    te_base = df_base[df_base.split == "test"].reset_index(drop=True)
    tr_enh = df_enh[df_enh.split == "train"].reset_index(drop=True)
    te_enh = df_enh[df_enh.split == "test"].reset_index(drop=True)

    print(f"Loaded baseline={df_base.shape}, enhanced={df_enh.shape} | train={len(tr_base)}, test={len(te_base)}")
    print(f"XGB_DEVICE={XGB_DEVICE}")

    rng = np.random.default_rng(42)
    k_ratio = float((tr_base[TARGET_REAR] / tr_base["front_W_m2"]).mean())

    # ---------------------------------------------------------
    # Stage 1: Seven Rear Reconstruction Experiments
    # Selection is strictly on training-only 6-fold 2-week blocked CV!
    # ---------------------------------------------------------
    experiments_spec = [
        ("Exp1_ConstRatio_1f", "baseline_8", "ConstRatio", ["front_W_m2"], "CPU", df_base, tr_base, te_base),
        ("Exp2_LinearReg_Baseline8", "baseline_8", "LinearReg", baseline_cols, "CPU", df_base, tr_base, te_base),
        ("Exp3_RandomForest_Baseline8", "baseline_8", "RandomForest", baseline_cols, "CPU", df_base, tr_base, te_base),
        ("Exp4_XGBoost_Baseline8", "baseline_8", "XGBoost", baseline_cols, "GPU", df_base, tr_base, te_base),
        ("Exp5_LinearReg_Enhanced13", "enhanced_13", "LinearReg", enhanced_cols, "CPU", df_enh, tr_enh, te_enh),
        ("Exp6_RandomForest_Enhanced13", "enhanced_13", "RandomForest", enhanced_cols, "CPU", df_enh, tr_enh, te_enh),
        ("Exp7_XGBoost_Enhanced13", "enhanced_13", "XGBoost", enhanced_cols, "GPU", df_enh, tr_enh, te_enh),
    ]

    rear_cv_results = {}
    rear_ts_cv_results = {}
    rear_test_results = {}
    rear_oof_preds = {}
    rear_model_paths = {}
    rear_timings = {}

    for exp_id, feat_group, algo, cols, hw, _df, tr_df, te_df in experiments_spec:
        t_start = time.perf_counter()
        oof, blk_cv, ts_cv = run_rear_cv(tr_df, cols, algo)

        # Fit full training model and save it
        if algo == "ConstRatio":
            p_te = k_ratio * te_df["front_W_m2"].to_numpy()
            model_path = save_rear_model({"k_ratio": k_ratio}, models_dir / feat_group, "rear_const_ratio", algo, cols, {"k_ratio": k_ratio})
            device_used = "cpu"
        else:
            model = make_lr() if algo == "LinearReg" else make_rf() if algo == "RandomForest" else make_xgb()
            model.fit(tr_df[cols], tr_df[TARGET_REAR])
            device_used = verify_xgb_device(model, exp_id) if algo == "XGBoost" else "cpu"
            p_te = model.predict(te_df[cols])
            stem = {"LinearReg": "rear_linear_regression", "RandomForest": "rear_random_forest", "XGBoost": "rear_xgboost"}[algo]
            model_path = save_rear_model(model, models_dir / feat_group, stem, algo, cols, {"device": device_used})

        elapsed = round(time.perf_counter() - t_start, 3)
        te_m = metrics(te_df[TARGET_REAR], p_te)

        rear_cv_results[exp_id] = blk_cv | {"feature_set": feat_group, "algorithm": algo, "n_features": len(cols), "hardware": hw, "device_verified": device_used}
        rear_ts_cv_results[exp_id] = ts_cv
        rear_test_results[exp_id] = te_m | {"feature_set": feat_group, "algorithm": algo, "n_features": len(cols), "hardware": hw, "device_verified": device_used}
        rear_oof_preds[exp_id] = oof
        rear_model_paths[exp_id] = model_path
        rear_timings[exp_id] = elapsed
        print(
            f"[{exp_id}] CV MAE={blk_cv['MAE']:.3f} RMSE={blk_cv['RMSE']:.3f} R2={blk_cv['R2']:.4f} | "
            f"Test MAE={te_m['MAE']:.3f} RMSE={te_m['RMSE']:.3f} R2={te_m['R2']:.4f} ({elapsed:.2f}s, {device_used})"
        )

    # STRICT TRAINING-ONLY MODEL SELECTION (lowest 6-fold 2-week-blocked CV MAE on training split)
    best_base_exp = min(
        ["Exp2_LinearReg_Baseline8", "Exp3_RandomForest_Baseline8", "Exp4_XGBoost_Baseline8"],
        key=lambda k: rear_cv_results[k]["MAE"],
    )
    best_enh_exp = min(
        ["Exp5_LinearReg_Enhanced13", "Exp6_RandomForest_Enhanced13", "Exp7_XGBoost_Enhanced13"],
        key=lambda k: rear_cv_results[k]["MAE"],
    )
    best_overall_exp = min(list(rear_cv_results.keys()), key=lambda k: rear_cv_results[k]["MAE"])

    print("\nTraining-only CV Model Selection:")
    print(f"  Best Baseline-8 : {best_base_exp} (CV MAE={rear_cv_results[best_base_exp]['MAE']:.3f} W/m2)")
    print(f"  Best Enhanced-13: {best_enh_exp} (CV MAE={rear_cv_results[best_enh_exp]['MAE']:.3f} W/m2)")
    print(f"  Best Overall    : {best_overall_exp} (CV MAE={rear_cv_results[best_overall_exp]['MAE']:.3f} W/m2)\n")

    # ---------------------------------------------------------
    # Stage 2: Power Models (A, B, C1, C2), E2848, Propagation, UQ, Outages, SHAP
    # Run for BOTH baseline_8 and enhanced_13 for direct comparison
    # ---------------------------------------------------------
    pipe_base = run_stage2_pipeline(
        "baseline_8",
        df_base,
        baseline_cols,
        rear_cv_results[best_base_exp]["algorithm"],
        rear_oof_preds[best_base_exp],
        k_ratio,
        site,
        models_dir,
        np.random.default_rng(42),
    )
    pipe_enh = run_stage2_pipeline(
        "enhanced_13",
        df_enh,
        enhanced_cols,
        rear_cv_results[best_enh_exp]["algorithm"],
        rear_oof_preds[best_enh_exp],
        k_ratio,
        site,
        models_dir,
        np.random.default_rng(42),
    )

    winner_key = "enhanced_13" if rear_cv_results[best_enh_exp]["MAE"] <= rear_cv_results[best_base_exp]["MAE"] else "baseline_8"
    win_pipe = pipe_enh if winner_key == "enhanced_13" else pipe_base
    win_rear_exp = best_enh_exp if winner_key == "enhanced_13" else best_base_exp

    # Compatibility mapping for backend/seed/seed.py and frontend dashboard
    if winner_key == "enhanced_13":
        rear_recon_test_compat = {
            "ConstRatio": rear_test_results["Exp1_ConstRatio_1f"],
            "LinearReg": rear_test_results["Exp5_LinearReg_Enhanced13"],
            "RandomForest": rear_test_results["Exp6_RandomForest_Enhanced13"],
            "XGBoost": rear_test_results["Exp7_XGBoost_Enhanced13"],
        }
    else:
        rear_recon_test_compat = {
            "ConstRatio": rear_test_results["Exp1_ConstRatio_1f"],
            "LinearReg": rear_test_results["Exp2_LinearReg_Baseline8"],
            "RandomForest": rear_test_results["Exp3_RandomForest_Baseline8"],
            "XGBoost": rear_test_results["Exp4_XGBoost_Baseline8"],
        }

    # Strip internal DataFrames before JSON serialization
    def public_pipe(p: dict) -> dict:
        return {k: v for k, v in p.items() if k != "_frames"}

    results = {
        "site": site,
        "selection_protocol": {
            "method": "training_only_time_blocked_cv",
            "cv_type": "GroupKFold(n_splits=6) on 2-week chronological blocks within train split (plus 5-fold TimeSeriesSplit check)",
            "selected_experiment": win_rear_exp,
            "selected_feature_set": winner_key,
            "selected_algorithm": win_pipe["best_algo"],
            "best_baseline_8_experiment": best_base_exp,
            "best_enhanced_13_experiment": best_enh_exp,
            "test_set_used_for_selection": False,
        },
        "rear_experiments_train_cv": rear_cv_results,
        "rear_experiments_train_tscv": rear_ts_cv_results,
        "rear_experiments_test": rear_test_results,
        "rear_experiments_runtime_s": rear_timings,
        "rear_reconstruction_test": rear_recon_test_compat,
        "rear_oof_train": win_pipe["rear_oof_train"],
        "power_test": win_pipe["power_test"],
        "energy_error_pct_test": win_pipe["energy_error_pct_test"],
        "power_test_by_season": win_pipe["power_test_by_season"],
        "parametric_E2848_style": win_pipe["parametric_E2848_style"],
        "propagation_summary": win_pipe["propagation_summary"],
        "rear_relerr_median_abs_pct": win_pipe["rear_relerr_median_abs_pct"],
        "uncertainty_C_retrained": win_pipe["uncertainty_C_retrained"],
        "rear_error_induced_power_sd_kW_mean": win_pipe["rear_error_induced_power_sd_kW_mean"],
        "full_test_reconstruction": win_pipe["full_test_reconstruction"],
        "outage_reduction_summary": win_pipe["outage_reduction_summary"],
        "feature_set_comparison": {
            "baseline_8": public_pipe(pipe_base),
            "enhanced_13": public_pipe(pipe_enh),
        },
        "config": {
            "best_rear_model": win_pipe["best_algo"],
            "best_rear_experiment": win_rear_exp,
            "selected_feature_set": winner_key,
            "train_rows": int(len(tr_base)),
            "test_rows": int(len(te_base)),
            "const_ratio": k_ratio,
            "timezone": "fixed MST (UTC-7)",
            "xgb_device": XGB_DEVICE,
            "excluded_leaky_cols": [
                "dc_voltage_V", "dc_current_A", "vi_power_kW",
                "abs_gap_kW", "rear_front_ratio", "source_csv_line",
            ],
        },
    }

    # Save primary artifacts in outdir (compatible with backend/seed/seed.py)
    frames = win_pipe["_frames"]
    frames["prop_df"].to_csv(outdir / "error_propagation_bias.csv", index=False)
    frames["out_raw"].to_csv(outdir / "outage_raw.csv", index=False)
    frames["out_summ"].to_csv(outdir / "outage_summary.csv")
    frames["out_by_season"].to_csv(outdir / "outage_by_season.csv")
    frames["shap_rear"].to_csv(outdir / "shap_rear_model.csv", index=False)
    frames["shap_power"].to_csv(outdir / "shap_power_model.csv", index=False)
    frames["test_predictions"].to_csv(outdir / "test_predictions.csv", index=False)
    (outdir / "results.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")

    # Also save baseline_8 and enhanced_13 specific CSVs in outdir/comparisons/ for charts & audit
    comp_dir = outdir / "comparisons"
    comp_dir.mkdir(exist_ok=True)
    for label, p in [("baseline_8", pipe_base), ("enhanced_13", pipe_enh)]:
        sub = comp_dir / label
        sub.mkdir(exist_ok=True)
        p["_frames"]["out_summ"].to_csv(sub / "outage_summary.csv")
        p["_frames"]["out_by_season"].to_csv(sub / "outage_by_season.csv")
        p["_frames"]["shap_rear"].to_csv(sub / "shap_rear_model.csv", index=False)
        p["_frames"]["shap_power"].to_csv(sub / "shap_power_model.csv", index=False)
        p["_frames"]["test_predictions"].to_csv(sub / "test_predictions.csv", index=False)

    # Save model manifest
    model_manifest = {
        "selected_feature_set": winner_key,
        "selected_rear_experiment": win_rear_exp,
        "rear_models": rear_model_paths,
        "stage2_models": {
            fs: {
                "power_model_A": str(models_dir / fs / "power_model_A.json"),
                "power_model_B": str(models_dir / fs / "power_model_B.json"),
                "power_model_C2": str(models_dir / fs / "power_model_C2.json"),
                "conformal_scale_model": str(models_dir / fs / "conformal_scale_model.json"),
                "conformal_calibrator": str(models_dir / fs / "conformal_calibrator.joblib"),
            }
            for fs in ("baseline_8", "enhanced_13")
        },
    }
    (models_dir / "model_manifest.json").write_text(json.dumps(model_manifest, indent=2) + "\n", encoding="utf-8")

    print("\nSaved results to:", outdir)
    print("Saved trained models to:", models_dir)
    print("Outage summary (selected pipeline):")
    print(frames["out_summ"].round(3))


if __name__ == "__main__":
    main()
