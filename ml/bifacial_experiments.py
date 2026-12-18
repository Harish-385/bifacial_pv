"""
Uncertainty-aware bifacial PV power estimation with reconstructed rear irradiance.
Dataset: NREL BEST field, Row 9 (cleaned CSV). Run:  python3 -I bifacial_experiments.py <csv> <outdir>

Leakage control: dc_voltage, dc_current, vi_power, abs_gap, rear_front_ratio, source_csv_line are NEVER used as inputs
(power = V*I, ratio contains the rear target).
"""
import sys, json, warnings
import numpy as np, pandas as pd, pvlib
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor
warnings.filterwarnings("ignore")

CSV, OUT = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(42)

# ---------------------------------------------------------------- data
df = pd.read_csv(CSV, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
# Data-quality fix: before 2019-07-01 power per unit irradiance is ~2x the rest of the record (same voltage, ~2x current):
# a configuration change, so June 2019 is not comparable with later data and is excluded.
n0 = len(df); df = df[df.timestamp >= "2019-07-01"].reset_index(drop=True); print("dropped pre-2019-07-01 rows:", n0 - len(df))
t = df.timestamp.dt.tz_localize("Etc/GMT+7")                  # fixed MST, verified against sun position
sp = pvlib.solarposition.get_solarposition(t, 39.7399, -105.1727, altitude=1764)
df["zenith"] = sp.apparent_zenith.values
df["azimuth"] = sp.azimuth.values
df["month"] = df.timestamp.dt.month
df["ym"] = df.timestamp.dt.to_period("M").astype(str)
df["blk"] = ((df.timestamp - df.timestamp.min()).dt.days // 14).astype(int)   # 2-week blocks for blocked CV
season = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
          6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}
df["season"] = df.month.map(season)

ENV = ["front_W_m2", "module_C", "srrl_air_C", "srrl_wind_m_s", "zenith", "azimuth", "hour_decimal", "day_of_year"]
TARGET_REAR, TARGET_P = "rear_W_m2", "dc_power_kW"
tr = df[df.split == "train"].reset_index(drop=True)
te = df[df.split == "test"].reset_index(drop=True)
print("train", tr.shape, "test", te.shape)

def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    e = p - y
    return dict(MAE=float(np.mean(np.abs(e))), RMSE=float(np.sqrt(np.mean(e**2))),
                R2=float(1 - np.sum(e**2) / np.sum((y - y.mean())**2)),
                nMBE_pct=float(100 * e.mean() / y.mean()))

def xgb():
    return XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                        colsample_bytree=0.8, n_jobs=-1, random_state=42)
def rf():
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=42)

results = {}
# ---------------------------------------------------------------- 1. rear irradiance reconstruction
# Baseline "constant ratio": rear = mean(train rear/front) * front   (no ML, no physics geometry)
k_ratio = (tr[TARGET_REAR] / tr.front_W_m2).mean()
rear_models = {"ConstRatio": None, "LinearReg": LinearRegression(), "RandomForest": rf(), "XGBoost": xgb()}
rear_pred_te, rear_res = {}, {}
for name, m in rear_models.items():
    if m is None:
        p = k_ratio * te.front_W_m2.values
    else:
        m.fit(tr[ENV], tr[TARGET_REAR]); p = m.predict(te[ENV])
    rear_pred_te[name] = p
    rear_res[name] = metrics(te[TARGET_REAR], p)
results["rear_reconstruction_test"] = rear_res
best_rear = min(("RandomForest", "XGBoost"), key=lambda n: rear_res[n]["MAE"])
print("rear results", json.dumps(rear_res, indent=1), "best", best_rear)

# out-of-fold rear predictions on train (month-blocked) so Model C sees realistic reconstruction error
gkf = GroupKFold(n_splits=6)
oof_rear = np.zeros(len(tr))
for a, b in gkf.split(tr, groups=tr.blk):
    m = xgb() if best_rear == "XGBoost" else rf()
    m.fit(tr.loc[a, ENV], tr.loc[a, TARGET_REAR]); oof_rear[b] = m.predict(tr.loc[b, ENV])
tr["rear_hat"] = oof_rear
final_rear = xgb() if best_rear == "XGBoost" else rf()
final_rear.fit(tr[ENV], tr[TARGET_REAR])
te["rear_hat"] = final_rear.predict(te[ENV])
results["rear_oof_train"] = metrics(tr[TARGET_REAR], oof_rear)

# ---------------------------------------------------------------- 2. power models A / B / C
def power_model():  # same learner for every model => fair comparison
    return xgb()
FA, FB = ENV, ENV + [TARGET_REAR]
mA = power_model().fit(tr[FA], tr[TARGET_P])
mB = power_model().fit(tr[FB], tr[TARGET_P])
# C1 "plug-in": reference model B (trained on measured rear) fed with predicted rear
te_plug = te.copy(); te_plug[TARGET_REAR] = te.rear_hat
# C2 "retrained": power model trained on OOF-predicted rear
trC = tr.copy(); trC[TARGET_REAR] = tr.rear_hat
mC = power_model().fit(trC[FB], trC[TARGET_P])
P = {"A_baseline": mA.predict(te[FA]),
     "B_measured_rear": mB.predict(te[FB]),
     "C1_plugin_predicted_rear": mB.predict(te_plug[FB]),
     "C2_retrained_on_predicted_rear": mC.predict(te_plug[FB])}
results["power_test"] = {k: metrics(te[TARGET_P], v) for k, v in P.items()}
# energy (sum) error, i.e. impact on yield / capacity-test style quantities
results["energy_error_pct_test"] = {k: float(100 * (v.sum() - te[TARGET_P].sum()) / te[TARGET_P].sum()) for k, v in P.items()}
by_season = {}
for s, g in te.groupby("season"):
    idx = g.index.values
    by_season[s] = {k: metrics(te.loc[idx, TARGET_P], v[idx]) for k, v in P.items()} | {"n": int(len(idx))}
results["power_test_by_season"] = by_season
print(json.dumps(results["power_test"], indent=1))


# ---------------------------------------------------------------- 3b. ASTM-E2848 / IEC-61724 style parametric regression (capacity-test model)
# P = Geff*(a1 + a2*Geff + a3*Tamb + a4*wind),  Geff = G_front + phi*G_rear ;  phi tuned on train with MEASURED rear
def e2848_X(G, T, v): return np.column_stack([G, G * G, G * T, G * v])
def fit_e2848(G, T, v, y): return LinearRegression(fit_intercept=False).fit(e2848_X(G, T, v), y)
best = None
for phi in np.arange(0, 1.01, 0.05):
    Gt = tr.front_W_m2 + phi * tr[TARGET_REAR]
    r = fit_e2848(Gt, tr.srrl_air_C, tr.srrl_wind_m_s, tr[TARGET_P]); e = r.predict(e2848_X(Gt, tr.srrl_air_C, tr.srrl_wind_m_s)) - tr[TARGET_P]
    rm = np.sqrt((e**2).mean())
    if best is None or rm < best[0]: best = (rm, phi)
phi = float(best[1])
def e2848(Gf, Gr, phi_use, df_):
    Gt_tr = tr.front_W_m2 + phi_use * (tr[TARGET_REAR] if phi_use > 0 else 0)
    r = fit_e2848(Gt_tr, tr.srrl_air_C, tr.srrl_wind_m_s, tr[TARGET_P])
    Gt = Gf + phi_use * Gr
    return r.predict(e2848_X(Gt, df_.srrl_air_C, df_.srrl_wind_m_s))
PE = {"A_front_only": e2848(te.front_W_m2, 0, 0.0, te),
      "B_measured_rear": e2848(te.front_W_m2, te[TARGET_REAR], phi, te),
      "C_predicted_rear": e2848(te.front_W_m2, te.rear_hat, phi, te)}
ytot = te[TARGET_P].sum()
results["parametric_E2848_style"] = {"phi_bifaciality_fit": phi,
    "test": {k: metrics(te[TARGET_P], v) | {"capacity_ratio_meas_over_model": float(ytot / v.sum())} for k, v in PE.items()},
    "by_season_capacity_ratio": {s_: {k: float(g[TARGET_P].sum() / v[g.index].sum()) for k, v in PE.items()} for s_, g in te.groupby("season")},
    "by_month_capacity_ratio": {str(m_): {k: float(g[TARGET_P].sum() / v[g.index].sum()) for k, v in PE.items()} for m_, g in te.groupby(te.timestamp.dt.to_period("M"))}}
print(json.dumps(results["parametric_E2848_style"], indent=1))

# ---------------------------------------------------------------- 3. error propagation (controlled rear perturbation)
prop = []
for bias in [-0.30, -0.20, -0.10, -0.05, 0, 0.05, 0.10, 0.20, 0.30]:
    x = te.copy(); x[TARGET_REAR] = te[TARGET_REAR] * (1 + bias)
    p = mB.predict(x[FB]); mm = metrics(te[TARGET_P], p)
    prop.append(dict(rear_bias_pct=bias * 100, power_MAE=mm["MAE"], power_RMSE=mm["RMSE"],
                     power_nMBE_pct=mm["nMBE_pct"], energy_error_pct=float(100 * (p.sum() - te[TARGET_P].sum()) / te[TARGET_P].sum())))
pd.DataFrame(prop).to_csv(f"{OUT}/error_propagation_bias.csv", index=False)
# sensitivity: d(power)/d(rear) in kW per 10% rear change relative to the unperturbed model B
results["propagation_summary"] = {"slope_energy_pct_per_10pct_rear": float((prop[6]["energy_error_pct"] - prop[2]["energy_error_pct"]) / 2)}

# empirical propagation: rear reconstruction error vs. power error per test row (binned)
te["rear_err"] = te.rear_hat - te[TARGET_REAR]
te["rear_relerr"] = te.rear_err / te[TARGET_REAR]
te["pC"] = P["C1_plugin_predicted_rear"]; te["pB"] = P["B_measured_rear"]; te["pA"] = P["A_baseline"]
te["pow_err_C"] = te.pC - te[TARGET_P]; te["pow_err_B"] = te.pB - te[TARGET_P]
results["rear_relerr_median_abs_pct"] = float(100 * te.rear_relerr.abs().median())

# ---------------------------------------------------------------- 4. uncertainty (cross-conformal style, month-blocked OOF residuals)
oofP = np.zeros(len(tr)); oofS = np.zeros(len(tr))
for a, b in GroupKFold(n_splits=6).split(trC, groups=trC.blk):
    m = power_model().fit(trC.loc[a, FB], trC.loc[a, TARGET_P]); oofP[b] = m.predict(trC.loc[b, FB])
res_tr = np.abs(trC[TARGET_P].values - oofP)
alpha = 0.10
def q_conf(r, a=alpha):
    n = len(r); return np.quantile(r, min(1, np.ceil((n + 1) * (1 - a)) / n))
# (i) plain absolute-residual conformal
q = q_conf(res_tr)
pC = P["C2_retrained_on_predicted_rear"]
lo1, hi1 = pC - q, pC + q
# (ii) locally weighted (normalised) conformal: scale model predicts |residual| from inputs
def scale_model(): return XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, n_jobs=-1, random_state=1)
s_tr = np.zeros(len(trC))
for a, b in GroupKFold(n_splits=6).split(trC, groups=trC.blk):          # out-of-fold scales (no self-scoring)
    s_tr[b] = scale_model().fit(trC.loc[a, FB], res_tr[a]).predict(trC.loc[b, FB])
sig = scale_model().fit(trC[FB], res_tr)
s_tr = np.clip(s_tr, 0.02, None); s_te = np.clip(sig.predict(te_plug[FB]), 0.02, None)
q2 = q_conf(res_tr / s_tr)
lo2, hi2 = pC - q2 * s_te, pC + q2 * s_te
def cover(lo, hi, y): return float(np.mean((y >= lo) & (y <= hi))), float(np.mean(hi - lo))
yte = te[TARGET_P].values
unc = {}
for nm, (lo, hi) in {"absolute_conformal": (lo1, hi1), "normalised_conformal": (lo2, hi2)}.items():
    c, w = cover(lo, hi, yte)
    out = {"PICP": c, "MPIW_kW": w, "target": 1 - alpha}
    out["by_season"] = {s: dict(zip(("PICP", "MPIW_kW"), cover(lo[g.index], hi[g.index], yte[g.index]))) for s, g in te.groupby("season")}
    bins = pd.cut(te.front_W_m2, [0, 300, 600, 900, 2000], labels=["<300", "300-600", "600-900", ">900"])
    out["by_irradiance"] = {str(b): dict(zip(("PICP", "MPIW_kW"), cover(lo[g.index], hi[g.index], yte[g.index]))) for b, g in te.groupby(bins)}
    unc[nm] = out
results["uncertainty_C_retrained"] = unc
te["lo"], te["hi"] = lo2, hi2
# direct (rear-error-propagated) alternative: Monte-Carlo over rear reconstruction error, then conformal on top is skipped; report spread
rear_res_tr = (tr[TARGET_REAR].values - tr.rear_hat.values)
mc = np.zeros((50, len(te)))
for i in range(50):
    r = te.rear_hat.values + rng.choice(rear_res_tr, size=len(te))   # resample empirical rear OOF errors
    x = te.copy(); x[TARGET_REAR] = np.clip(r, 0, None); mc[i] = mB.predict(x[FB])
te["mc_sd"] = mc.std(0)
results["rear_error_induced_power_sd_kW_mean"] = float(te.mc_sd.mean())

# ---------------------------------------------------------------- 5. outage simulation (calendar-time windows)
LEN = {"15min": 15, "1h": 60, "3h": 180, "6h": 360, "1day": 1440, "7days": 10080}
ts = te.timestamp.values
last_ratio_global = k_ratio
rows = []
for lname, mins in LEN.items():
    for _ in range(150):
        start = te.timestamp.iloc[rng.integers(0, len(te))]
        end = start + pd.Timedelta(minutes=mins)
        win = (te.timestamp >= start) & (te.timestamp < end)
        pre = tr_te = te[te.timestamp < start]
        if win.sum() == 0 or len(pre) == 0: continue
        w = te[win]
        last = pre.iloc[-1]                              # last measured (front, rear) before outage
        ratio_last = last[TARGET_REAR] / last.front_W_m2
        est = {"ML_reconstruction": w.rear_hat.values,
               "LOCF_ratio": ratio_last * w.front_W_m2.values,
               "LOCF_raw": np.full(len(w), last[TARGET_REAR]),
               "ConstRatio": k_ratio * w.front_W_m2.values}
        for nm, r in est.items():
            x = w.copy(); x[TARGET_REAR] = np.clip(r, 0, None)
            p = mB.predict(x[FB])
            rows.append(dict(outage=lname, method=nm, season=season[start.month], n=int(win.sum()),
                             rear_AE=float(np.mean(np.abs(r - w[TARGET_REAR].values))),
                             pow_AE=float(np.mean(np.abs(p - w[TARGET_P].values))),
                             pow_bias=float(np.mean(p - w[TARGET_P].values))))
out = pd.DataFrame(rows); out.to_csv(f"{OUT}/outage_raw.csv", index=False)
summ = out.groupby(["outage", "method"])[["rear_AE", "pow_AE"]].mean().unstack("method")
summ = summ.loc[list(LEN)]
summ.to_csv(f"{OUT}/outage_summary.csv")
out.groupby(["season", "method"])[["rear_AE", "pow_AE"]].mean().unstack("method").to_csv(f"{OUT}/outage_by_season.csv")
print(summ.round(3))

# ---------------------------------------------------------------- 6. explainability
import shap
smp = te.sample(1500, random_state=0)
sv_rear = shap.TreeExplainer(final_rear).shap_values(smp[ENV])
sv_pow = shap.TreeExplainer(mC).shap_values(smp[FB])
pd.DataFrame({"feature": ENV, "mean_abs_shap_rear_model": np.abs(sv_rear).mean(0)}).sort_values("mean_abs_shap_rear_model", ascending=False).to_csv(f"{OUT}/shap_rear_model.csv", index=False)
pd.DataFrame({"feature": FB, "mean_abs_shap_power_modelC": np.abs(sv_pow).mean(0)}).sort_values("mean_abs_shap_power_modelC", ascending=False).to_csv(f"{OUT}/shap_power_model.csv", index=False)

# ---------------------------------------------------------------- save
results["config"] = dict(best_rear_model=best_rear, train_rows=len(tr), test_rows=len(te), const_ratio=float(k_ratio),
                         timezone="fixed MST (UTC-7)", excluded_leaky_cols=["dc_voltage_V", "dc_current_A", "vi_power_kW", "abs_gap_kW", "rear_front_ratio", "source_csv_line"])
json.dump(results, open(f"{OUT}/results.json", "w"), indent=1)
te[["timestamp", TARGET_REAR, "rear_hat", TARGET_P, "pA", "pB", "pC", "lo", "hi", "season"]].to_csv(f"{OUT}/test_predictions.csv", index=False)
print("done")
