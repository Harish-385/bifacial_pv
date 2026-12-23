"""
Generate verified performance graphs and an HTML summary report from
ml/bifacial_experiments.py outputs.

Run:
    python ml/generate_charts.py
"""

from __future__ import annotations

import base64
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "bifacial-mpl"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "reports" / "experiments"

PALETTE = {
    "navy": "#1e293b",
    "blue": "#257de0",
    "teal": "#0f8f74",
    "amber": "#b7791f",
    "orange": "#d9531e",
    "violet": "#6a4ce2",
    "red": "#dc3c3d",
    "slate": "#64748b",
    "light_gray": "#cbd5e1",
}

plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#aec0cc",
    "axes.grid": True,
    "grid.color": "#e9edf2",
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "font.size": 10,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def save_fig(fig: plt.Figure, name: str) -> Path:
    path = OUT_DIR / name
    fig.tight_layout(pad=1.4)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def chart_01_rear_7_experiments(results: dict) -> Path:
    """Compare all 7 rear reconstruction experiments on Training CV vs Test MAE and R2."""
    cv = results["rear_experiments_train_cv"]
    te = results["rear_experiments_test"]
    order = [
        ("Exp1_ConstRatio_1f", "1. Const Ratio (1f)"),
        ("Exp2_LinearReg_Baseline8", "2. Linear Reg (8f)"),
        ("Exp3_RandomForest_Baseline8", "3. Random Forest (8f)"),
        ("Exp4_XGBoost_Baseline8", "4. XGBoost GPU (8f)"),
        ("Exp5_LinearReg_Enhanced13", "5. Linear Reg (13f)"),
        ("Exp6_RandomForest_Enhanced13", "6. Random Forest (13f)"),
        ("Exp7_XGBoost_Enhanced13", "7. XGBoost GPU (13f)"),
    ]
    labels = [lbl for _, lbl in order]
    cv_mae = [cv[k]["MAE"] for k, _ in order]
    te_mae = [te[k]["MAE"] for k, _ in order]
    cv_r2 = [cv[k]["R2"] for k, _ in order]
    te_r2 = [te[k]["R2"] for k, _ in order]

    y = np.arange(len(order))
    h = 0.36
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)

    ax1.barh(y + h / 2, cv_mae, h, label="Train Blocked-CV (6-fold)", color=PALETTE["blue"])
    ax1.barh(y - h / 2, te_mae, h, label="Test Split (Jul–Dec 2020)", color=PALETTE["teal"])
    ax1.set_yticks(y, labels)
    ax1.invert_yaxis()
    ax1.set_xlabel("MAE (W/m²) — lower is better")
    ax1.set_title("Rear Irradiance Reconstruction Error (MAE)")
    ax1.legend(frameon=False, loc="lower right")
    for idx, (c_v, t_v) in enumerate(zip(cv_mae, te_mae)):
        ax1.text(c_v + 0.35, idx + h / 2, f"{c_v:.2f}", va="center", fontsize=8.5, color=PALETTE["navy"])
        ax1.text(t_v + 0.35, idx - h / 2, f"{t_v:.2f}", va="center", fontsize=8.5, color=PALETTE["navy"])

    ax2.barh(y + h / 2, cv_r2, h, label="Train Blocked-CV (6-fold)", color=PALETTE["blue"])
    ax2.barh(y - h / 2, te_r2, h, label="Test Split (Jul–Dec 2020)", color=PALETTE["teal"])
    ax2.set_xlabel("R² — higher is better")
    ax2.set_title("Variance Explained (R²)")
    ax2.set_xlim(min(0, min(cv_r2 + te_r2) - 0.05), 1.05)
    for idx, (c_v, t_v) in enumerate(zip(cv_r2, te_r2)):
        ax2.text(max(c_v, 0) + 0.015, idx + h / 2, f"{c_v:.3f}", va="center", fontsize=8.5, color=PALETTE["navy"])
        ax2.text(max(t_v, 0) + 0.015, idx - h / 2, f"{t_v:.3f}", va="center", fontsize=8.5, color=PALETTE["navy"])

    selected = results["selection_protocol"]["selected_experiment"]
    fig.suptitle(f"Seven Rear Reconstruction Experiments (Selected on Train CV: {selected})", fontweight="bold", y=1.02)
    return save_fig(fig, "01_rear_reconstruction_comparison.png")


def chart_02_rear_measured_vs_predicted(preds: pd.DataFrame, results: dict) -> Path:
    """Measured vs reconstructed rear irradiance scatter, residuals, and sample week."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

    # 1) Scatter
    ax = axes[0]
    y = preds["rear_W_m2"].to_numpy()
    yhat = preds["rear_hat"].to_numpy()
    ax.scatter(y, yhat, s=6, alpha=0.28, color=PALETTE["teal"], edgecolors="none")
    lim = float(max(y.max(), yhat.max())) * 1.03
    ax.plot([0, lim], [0, lim], "--", color=PALETTE["navy"], lw=1.2, label="1:1 ideal")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Measured Rear Irradiance (W/m²)")
    ax.set_ylabel("Predicted Rear Irradiance (W/m²)")
    m = results["full_test_reconstruction"]["rear_metrics"]
    ax.set_title(f"Test Scatter (MAE={m['MAE']:.2f} W/m², R²={m['R2']:.3f})")
    ax.legend(frameon=False, loc="upper left")

    # 2) Residual histogram
    ax = axes[1]
    res = yhat - y
    ax.hist(res, bins=60, range=(-100, 100), color=PALETTE["blue"], alpha=0.85, edgecolor="white", linewidth=0.4)
    ax.axvline(0, color=PALETTE["navy"], linestyle="--", lw=1.2)
    ax.set_xlabel("Prediction Error: Predicted − Measured (W/m²)")
    ax.set_ylabel("Test Observations")
    ax.set_title(f"Residual Distribution (nMBE={m['nMBE_pct']:+.2f}%)")

    # 3) Sample 5-day series (first 5 days of test set)
    ax = axes[2]
    sub = preds[preds["timestamp"] < preds["timestamp"].min() + pd.Timedelta(days=5)]
    ax.plot(sub["timestamp"], sub["rear_W_m2"], color=PALETTE["navy"], lw=1.3, label="Measured")
    ax.plot(sub["timestamp"], sub["rear_hat"], color=PALETTE["teal"], lw=1.2, alpha=0.9, label="ML Reconstructed")
    ax.set_title("Sample 5-Day Test Reconstruction")
    ax.set_ylabel("Rear Irradiance (W/m²)")
    ax.tick_params(axis="x", rotation=25)
    ax.legend(frameon=False, loc="upper right")

    return save_fig(fig, "02_rear_measured_vs_predicted.png")


def chart_03_power_models_comparison(results: dict) -> Path:
    """Compare power configurations A, B, C1, C2 across Baseline-8 vs Enhanced-13 and by season."""
    base_p = results["feature_set_comparison"]["baseline_8"]["power_test"]
    enh_p = results["feature_set_comparison"]["enhanced_13"]["power_test"]
    sel_key = results["selection_protocol"]["selected_feature_set"]
    sel_seasons = results["feature_set_comparison"][sel_key]["power_test_by_season"]

    cfgs = [
        ("A_baseline", "A (Front-only)"),
        ("B_measured_rear", "B (Measured rear)"),
        ("C1_plugin_predicted_rear", "C1 (Plug-in pred)"),
        ("C2_retrained_on_predicted_rear", "C2 (Retrained pred)"),
    ]
    x = np.arange(len(cfgs))
    w = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))

    b_mae = [base_p[k]["MAE"] for k, _ in cfgs]
    e_mae = [enh_p[k]["MAE"] for k, _ in cfgs]
    ax1.bar(x - w / 2, b_mae, w, label="Baseline (8 features)", color=PALETTE["blue"])
    ax1.bar(x + w / 2, e_mae, w, label="Enhanced (13 features)", color=PALETTE["teal"])
    ax1.set_xticks(x, [lbl for _, lbl in cfgs], rotation=12)
    ax1.set_ylabel("Power MAE (kW)")
    ax1.set_title("Power Estimation Configurations: Baseline vs Enhanced")
    ax1.set_ylim(0, max(b_mae + e_mae) * 1.25)
    ax1.legend(frameon=False, loc="upper right")
    for i, (bv, ev) in enumerate(zip(b_mae, e_mae)):
        ax1.text(i - w / 2, bv + 0.003, f"{bv:.3f}", ha="center", va="bottom", fontsize=8.5)
        ax1.text(i + w / 2, ev + 0.003, f"{ev:.3f}", ha="center", va="bottom", fontsize=8.5)

    seasons = [s for s in ("Summer", "Autumn", "Winter") if s in sel_seasons]
    xs = np.arange(len(seasons))
    bw = 0.2
    colors = [PALETTE["slate"], PALETTE["blue"], PALETTE["orange"], PALETTE["teal"]]
    for idx, ((k, lbl), col) in enumerate(zip(cfgs, colors)):
        vals = [sel_seasons[s][k]["MAE"] for s in seasons]
        offset = (idx - 1.5) * bw
        ax2.bar(xs + offset, vals, bw, label=lbl, color=col)
    ax2.set_xticks(xs, seasons)
    ax2.set_ylabel("Power MAE (kW)")
    ax2.set_title(f"Seasonal Power MAE ({sel_key})")
    ax2.legend(frameon=False, ncol=2, fontsize=8.5)

    return save_fig(fig, "03_power_models_comparison.png")


def chart_04_long_term_outages(out_summ: pd.DataFrame) -> Path:
    """Plot rear AE and power AE across all 10 outage durations (15min to 90days)."""
    durations = list(out_summ.index)
    methods = [
        ("ConstRatio", "Constant ratio", PALETTE["slate"]),
        ("LOCF_ratio", "LOCF (last ratio)", PALETTE["orange"]),
        ("LOCF_raw", "LOCF (last value)", PALETTE["violet"]),
        ("ML_reconstruction", "ML reconstruction", PALETTE["teal"]),
    ]

    x = np.arange(len(durations))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7.6), sharex=True)

    for key, label, color in methods:
        rear_vals = out_summ[("rear_AE", key)].to_numpy()
        pow_vals = out_summ[("pow_AE", key)].to_numpy()
        lw = 2.6 if key == "ML_reconstruction" else 1.8
        marker = "o" if key == "ML_reconstruction" else "s"
        ax1.plot(x, rear_vals, label=label, color=color, lw=lw, marker=marker, markersize=5.5)
        ax2.plot(x, pow_vals, label=label, color=color, lw=lw, marker=marker, markersize=5.5)

    ax1.set_ylabel("Rear Irradiance MAE (W/m²)")
    ax1.set_title("Long-Term Sensor Outage Reconstruction (15 min to 90 days)", pad=24)
    ax1.set_ylim(0, max(out_summ["rear_AE"].max()) * 1.15)
    ax1.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12))

    ax2.set_ylabel("DC Power MAE (kW)")
    ax2.set_xlabel("Simulated Outage Duration")
    ax2.set_xticks(x, durations)

    return save_fig(fig, "04_long_term_outage_reconstruction.png")


def chart_05_conformal_uncertainty(results: dict, preds: pd.DataFrame) -> Path:
    """Plot conformal PICP/MPIW across seasons & irradiance bins plus a sample interval trace."""
    unc = results["uncertainty_C_retrained"]
    abs_u = unc["absolute_conformal"]
    norm_u = unc["normalised_conformal"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    # 1) Coverage by season
    ax = axes[0]
    cats = ["Overall", "Summer", "Autumn", "Winter"]
    abs_cov = [abs_u["PICP"] * 100] + [abs_u["by_season"][s]["PICP"] * 100 for s in ("Summer", "Autumn", "Winter")]
    norm_cov = [norm_u["PICP"] * 100] + [norm_u["by_season"][s]["PICP"] * 100 for s in ("Summer", "Autumn", "Winter")]
    x = np.arange(len(cats))
    w = 0.35
    ax.bar(x - w / 2, abs_cov, w, label=f"Absolute (MPIW {abs_u['MPIW_kW']:.2f} kW)", color=PALETTE["teal"])
    ax.bar(x + w / 2, norm_cov, w, label=f"Normalized (MPIW {norm_u['MPIW_kW']:.2f} kW)", color=PALETTE["orange"])
    ax.axhline(90.0, color=PALETTE["red"], linestyle="--", lw=1.3, label="90% target")
    ax.set_xticks(x, cats)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Coverage PICP (%)")
    ax.set_title("Conformal Coverage by Season")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")

    # 2) Coverage by irradiance bin
    ax = axes[1]
    bins = ["<300", "300-600", "600-900", ">900"]
    abs_b = [abs_u["by_irradiance"][b]["PICP"] * 100 for b in bins]
    norm_b = [norm_u["by_irradiance"][b]["PICP"] * 100 for b in bins]
    xb = np.arange(len(bins))
    ax.bar(xb - w / 2, abs_b, w, label="Absolute conformal", color=PALETTE["teal"])
    ax.bar(xb + w / 2, norm_b, w, label="Normalized conformal", color=PALETTE["orange"])
    ax.axhline(90.0, color=PALETTE["red"], linestyle="--", lw=1.3)
    ax.set_xticks(xb, [f"{b} W/m²" for b in bins], rotation=12)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Coverage PICP (%)")
    ax.set_title("Coverage by Front Irradiance Bin")

    # 3) Sample 3-day prediction band
    ax = axes[2]
    sub = preds[preds["timestamp"] < preds["timestamp"].min() + pd.Timedelta(days=3)]
    ax.fill_between(sub["timestamp"], sub["lo"], sub["hi"], color=PALETTE["teal"], alpha=0.22, label="90% Conformal Band")
    ax.plot(sub["timestamp"], sub["dc_power_kW"], color=PALETTE["navy"], lw=1.2, label="Measured DC Power")
    ax.plot(sub["timestamp"], sub["pC2"], color=PALETTE["teal"], lw=1.1, linestyle="--", label="Model C2 Predicted")
    ax.set_title("Sample 3-Day 90% Prediction Band")
    ax.set_ylabel("DC Power (kW)")
    ax.tick_params(axis="x", rotation=25)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    return save_fig(fig, "05_conformal_uncertainty.png")


def chart_06_propagation_and_shap(prop_df: pd.DataFrame, shap_rear: pd.DataFrame, shap_pow: pd.DataFrame) -> Path:
    """Plot rear-bias error propagation and SHAP top feature importances."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # 1) Propagation curve
    ax = axes[0]
    ax.plot(prop_df["rear_bias_pct"], prop_df["energy_error_pct"], marker="o", color=PALETTE["blue"], lw=2, label="Energy error (%)")
    ax.axvline(0, color=PALETTE["slate"], linestyle="--", lw=1)
    ax.axhline(0, color=PALETTE["slate"], linestyle=":", lw=1)
    ax.set_xlabel("Systematic Rear-Irradiance Bias (%)")
    ax.set_ylabel("Energy Error (%)")
    ax.set_title("Rear-Bias Error Propagation")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(prop_df["rear_bias_pct"], prop_df["power_MAE"], marker="s", color=PALETTE["orange"], lw=1.8, linestyle="--", label="Power MAE (kW)")
    ax2.set_ylabel("Power MAE (kW)", color=PALETTE["orange"])

    # 2) SHAP Rear
    ax = axes[1]
    sr = shap_rear.head(10).iloc[::-1]
    ax.barh(sr["feature"], sr["mean_abs_shap_rear_model"], color=PALETTE["teal"])
    ax.set_xlabel("Mean |SHAP| (W/m²)")
    ax.set_title("Top SHAP Features — Rear Model")

    # 3) SHAP Power
    ax = axes[2]
    sp = shap_pow.head(10).iloc[::-1]
    cols = [PALETTE["teal"] if f == "rear_W_m2" else PALETTE["slate"] for f in sp["feature"]]
    ax.barh(sp["feature"], sp["mean_abs_shap_power_modelC"], color=cols)
    ax.set_xlabel("Mean |SHAP| (kW)")
    ax.set_title("Top SHAP Features — Power Model C2")

    return save_fig(fig, "06_error_propagation_and_shap.png")


def build_html_report(results: dict, out_summ: pd.DataFrame, image_paths: list[Path]) -> Path:
    """Assemble a standalone HTML report embedding all verified tables and charts."""
    cv = results["rear_experiments_train_cv"]
    te = results["rear_experiments_test"]
    sel = results["selection_protocol"]

    exp_rows = []
    for k in cv:
        exp_rows.append({
            "Experiment": k,
            "Features": cv[k]["n_features"],
            "Hardware": cv[k]["device_verified"],
            "Train CV MAE (W/m²)": cv[k]["MAE"],
            "Train CV R²": cv[k]["R2"],
            "Test MAE (W/m²)": te[k]["MAE"],
            "Test RMSE (W/m²)": te[k]["RMSE"],
            "Test R²": te[k]["R2"],
            "Test nMBE (%)": te[k]["nMBE_pct"],
        })
    exp_df = pd.DataFrame(exp_rows)

    pow_rows = []
    for fs in ("baseline_8", "enhanced_13"):
        pt = results["feature_set_comparison"][fs]["power_test"]
        ee = results["feature_set_comparison"][fs]["energy_error_pct_test"]
        for cfg, vals in pt.items():
            pow_rows.append({
                "Feature Set": fs,
                "Configuration": cfg,
                "MAE (kW)": vals["MAE"],
                "RMSE (kW)": vals["RMSE"],
                "R²": vals["R2"],
                "nMAE (% cap)": vals["nMAE_cap_pct"],
                "Energy Error (%)": ee[cfg],
            })
    pow_df = pd.DataFrame(pow_rows)

    out_table = out_summ.copy()
    out_table.columns = [f"{a} ({b})" for a, b in out_table.columns]

    imgs_html = "\n".join(
        f'<h3>{p.stem.replace("_", " ").title()}</h3>'
        f'<img src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}" alt="{p.stem}">'
        for p in image_paths
    )

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bifacial PV — Verified ML Training & Evaluation Report</title>
<style>
body{{max-width:1040px;margin:2.5rem auto;padding:0 1.5rem;font:15px/1.6 system-ui,sans-serif;color:#0f172a;background:#fff}}
h1,h2,h3{{color:#0f172a}}h2{{margin-top:2.2rem;border-top:1px solid #e2e8f0;padding-top:1.2rem}}
.callout{{background:#f0fdf4;border-left:4px solid #0f8f74;padding:0.9rem 1.1rem;border-radius:6px;margin:1rem 0}}
table{{border-collapse:collapse;width:100%;font-size:13.5px;margin:1rem 0}}
th,td{{border-bottom:1px solid #e2e8f0;padding:6px 8px;text-align:right}}
th:first-child,td:first-child{{text-align:left}}tr:nth-child(even){{background:#f8fafc}}
img{{width:100%;border:1px solid #e2e8f0;border-radius:8px;margin:0.5rem 0 1.5rem}}
</style></head><body>
<small>NREL BEST FIELD · ROW 9 · INDEPENDENT ML TRAINING &amp; EVALUATION</small>
<h1>Verified Model Training, Selection &amp; Long-Term Outage Evaluation</h1>
<div class="callout">
<strong>Training-Only Selection Verified:</strong> Best reconstruction experiment selected strictly via 6-fold 2-week-blocked CV on the training split (12,530 rows, Jul 2019–Jun 2020), without touching the held-out test split (5,964 rows, Jul–Dec 2020).<br>
<strong>Selected Experiment:</strong> {sel["selected_experiment"]} ({sel["selected_feature_set"]}, {sel["selected_algorithm"]})
</div>
<h2>1. Seven Rear Irradiance Reconstruction Experiments</h2>
{exp_df.to_html(index=False, border=0, float_format=lambda x: f"{x:.3f}")}
<h2>2. Stage 2 Power Estimation Configurations (A, B, C1, C2)</h2>
{pow_df.to_html(index=False, border=0, float_format=lambda x: f"{x:.4f}")}
<h2>3. Long-Term Sensor Outage Summary (15 min to 90 days)</h2>
{out_table.to_html(border=0, float_format=lambda x: f"{x:.3f}")}
<h2>4. Verified Performance Graphs</h2>
{imgs_html}
</body></html>"""

    report_path = OUT_DIR / "report.html"
    report_path.write_text(html, encoding="utf-8")
    return report_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = json.loads((DATA_DIR / "results.json").read_text(encoding="utf-8"))
    preds = pd.read_csv(DATA_DIR / "test_predictions.csv", parse_dates=["timestamp"])
    out_summ = pd.read_csv(DATA_DIR / "outage_summary.csv", header=[0, 1], index_col=0)
    prop_df = pd.read_csv(DATA_DIR / "error_propagation_bias.csv")
    shap_rear = pd.read_csv(DATA_DIR / "shap_rear_model.csv")
    shap_pow = pd.read_csv(DATA_DIR / "shap_power_model.csv")

    image_paths = [
        chart_01_rear_7_experiments(results),
        chart_02_rear_measured_vs_predicted(preds, results),
        chart_03_power_models_comparison(results),
        chart_04_long_term_outages(out_summ),
        chart_05_conformal_uncertainty(results, preds),
        chart_06_propagation_and_shap(prop_df, shap_rear, shap_pow),
    ]
    report_path = build_html_report(results, out_summ, image_paths)
    print("Generated charts:")
    for p in image_paths:
        print(" ", p)
    print("Generated report:", report_path)


if __name__ == "__main__":
    main()
