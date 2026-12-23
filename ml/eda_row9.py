"""Run python ml/eda_row9.py PATH_TO_RAW_CSV after preprocessing."""
import argparse
import base64
import hashlib
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "row9-mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("raw", type=Path)
args = parser.parse_args()
src = root / "data/processed"
out = root / "reports/row9"
out.mkdir(parents=True, exist_ok=True)
meta = json.loads((src / "preprocessing.json").read_text())
if hashlib.sha256(args.raw.read_bytes()).hexdigest() != meta["source_sha256"]:
    raise ValueError("Raw file differs from preprocessing source")
raw = pd.read_csv(args.raw, low_memory=False)
time = pd.to_datetime(raw.iloc[:, 0])
d = pd.read_csv(src / "row9_model.csv", parse_dates=["timestamp"])
rows = raw.iloc[d.source_csv_line - 2].reset_index(drop=True)
pd.testing.assert_series_equal(pd.to_datetime(rows.iloc[:, 0]), d.timestamp, check_names=False)
for key, name in zip(["dni", "dhi", "ghi", "albedo"],
                     ["SRRL Direct CHP1-1", "SRRL Diffuse 8-48", "SRRL Global CMP22", "SRRL Albedo"]):
    col, = [c for c in rows if c.startswith(name)]
    d[key] = pd.to_numeric(rows[col], errors="coerce")
d = d.rename(columns={"front_W_m2":"front", "rear_W_m2":"rear", "dc_power_kW":"power",
                      "module_C":"module", "srrl_air_C":"air", "srrl_wind_m_s":"wind"})
train = d[d.split == "train"]
test = d[d.split == "test"]
if train.timestamp.max() >= test.timestamp.min() or d.timestamp.duplicated().any():
    raise ValueError("Check chronological split and duplicates")
cols = ["front","rear","power","module","air","wind","dni","dhi","ghi","albedo"]
stats = {}
for name, part in [("all",d),("train",train),("test",test)]:
    stats[name] = part[cols].describe(percentiles=[.05,.25,.5,.75,.95]).T.assign(
        missing=part[cols].isna().sum())
    part[cols].corr().to_csv(out / f"correlations_{name}.csv")
summary = pd.concat(stats, names=["sample","variable"])
summary.to_csv(out / "statistics.csv")
monthly = d.groupby([d.timestamp.dt.strftime("%Y-%m").rename("month"),"split"]).agg(
    observations=("rear","size"), days=("timestamp",lambda x:x.dt.date.nunique()),
    rear_mean=("rear","mean"), rear_p95=("rear",lambda x:x.quantile(.95)),
    front_mean=("front","mean"), power_mean=("power","mean"), albedo_mean=("albedo","mean")
).reset_index()
monthly.to_csv(out / "monthly.csv",index=False)
step = pd.Timedelta("15min")
gaps = pd.DataFrame({"last_record":time.shift(),"next_record":time,
                     "missing_intervals":time.diff() // step - 1})
gaps = gaps[gaps.missing_intervals > 0].sort_values("missing_intervals",ascending=False)
gaps.to_csv(out / "raw_gaps.csv",index=False)
flags = pd.DataFrame({"albedo_outside_0_1":~d.albedo.between(0,1),
                      "rear_above_front":d.rear>d.front,"ghi_below_10":d.ghi<10,
                      "absolute_VI_gap_above_10W":d.abs_gap_kW>.01})
pd.concat([d[["timestamp","split","source_csv_line",*cols,"abs_gap_kW"]],flags],
          axis=1).loc[flags.any(axis=1)].to_csv(out / "review_rows.csv",index=False)
valid = d[d.albedo.between(0,1)]
groups = valid.groupby(["split",(valid.albedo>=.5).rename("high_albedo")]).rear.agg(["size","mean","median"])
groups.to_csv(out / "albedo_groups.csv")
peak = d.loc[d.rear.idxmax()]
print(groups,flags.sum(),gaps.head(1),gaps.missing_intervals.sum(),sep="\n")

blue, teal, gold = "#244d79","#08796f","#b75519"
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#aec0cc","font.size":10,"axes.axisbelow":True})
html = ["""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Row 9 | Exploratory analysis</title><style>
body{max-width:960px;margin:3em auto;padding:0 4%;color:#183449;font:16px/1.55 system-ui}
h1,h2{line-height:1.2}h2{margin-top:2em;border-top:1px solid #ccdadd;padding-top:1em}
b,small{color:#08796f}img{width:100%}table{border-collapse:collapse;font-size:14px;width:100%}
th,td{text-align:right;padding:6px;border-bottom:1px solid #dde6e9}tr:nth-child(even){background:#f4f8f9}
div{overflow:auto}@media print{img,table{break-inside:avoid}h2{break-after:avoid}}</style>
<small>BEST FIELD &nbsp; / &nbsp; ROW 9 &nbsp; / &nbsp; EXPLORATORY DATA ANALYSIS</small>
<h1>What changes the light reaching the rear panel?</h1>"""]
def section(title,body):
    html.append(f"<h2>{title}</h2><p>{body}</p>")

def chart(name,alt):
    path = out / (name+".png")
    plt.tight_layout(pad=1.3)
    plt.savefig(path,dpi=155)
    plt.close()
    encoded = base64.b64encode(path.read_bytes()).decode()
    html.append(f'<img alt="{alt}" src="data:image/png;base64,{encoded}">')

def table(frame):
    html.append("<div>"+frame.to_html(border=0,float_format=lambda x:f"{x:,.2f}")+"</div>")

low, high = groups.loc[("train",False)], groups.loc[("train",True)]
html.append(f"""<p>In training observations with albedo from 0 to 1, mean rear irradiance was
<b>{high['mean']:.1f} W/m²</b> at albedo ≥ 0.50 and <b>{low['mean']:.1f} W/m²</b> below 0.50.
This descriptive comparison does not isolate the effects of season or sunlight. Evaluate albedo
on training folds before deciding whether to add it to the model.</p>""")
section("Which observations are included?",f"""The export has {len(raw):,} timestamps from {time.min()} to {time.max()}.
On its 15-minute grid, {int(gaps.missing_intervals.sum()):,} slots are absent across {len(gaps)} gaps.
These gaps precede all filtering. Their cause is unknown. The longest gaps appear below.""")
table(gaps.head(5).set_index("last_record").astype({"missing_intervals":int}))
html.append(f"""<p>Front irradiance ≥ 100 W/m² leaves {meta['front_at_least_100']:,} observations.
Positive DC power leaves {meta['positive_power_after_front_filter']:,}. Excluding June 2019 leaves
{len(d):,} rows with {d.timestamp.duplicated().sum()} duplicate timestamps and
{d[cols].isna().sum().sum()} missing values across the ten variables below.
These data describe generating conditions only. A gap in this filtered sample does not establish sensor failure.</p>""")
table(stats["all"][["mean","std","min","50%","95%","max","missing"]])
html.append("<p>Front, rear, DNI, DHI and GHI use W/m². Power uses kW, temperatures °C and wind m/s. Albedo is a fraction. All times follow the source clock (fixed MST in the experiment).</p>")
section("Training and test periods",f"""Training uses {len(train):,} observations from July 2019 through June 2020.
Testing uses {len(test):,} from July through December 2020. Monthly means weight each retained reading equally.
Different seasonal coverage limits direct comparisons. Neither curve represents energy yield.""")
fig,axes=plt.subplots(2,1,figsize=(10,5),sharex=True)
for ax,col,label in zip(axes,["rear_mean","power_mean"],["Rear (W/m²)","DC power (kW)"]):
    for split,color in [("train",teal),("test",gold)]:
        sub=monthly[monthly.split==split]
        ax.plot(sub.index,sub[col],"o-",color=color,label=split.title())
    ax.set_ylabel(label)
    ax.grid(axis="y",alpha=.25)
axes[0].legend(ncol=2)
axes[1].set_xticks(monthly.index, monthly.month,rotation=45,ha="right")
chart("monthly","Monthly rear irradiance and power by split")
section("Front sunlight, temperature and power","Each point is a training observation. The spread in rear irradiance at similar front readings is a reason to test extra weather inputs. Temperature and sunlight change together, so this plot cannot measure a temperature effect on its own.")
fig,axes=plt.subplots(1,3,figsize=(11,3.6))
for ax,x,y,xlabel,ylabel in zip(axes,["front","front","module"],["rear","power","power"],
        ["Front (W/m²)","Front (W/m²)","Module (°C)"],["Rear (W/m²)","DC power (kW)","DC power (kW)"]):
    ax.scatter(train[x],train[y],s=3,alpha=.16,color=blue,edgecolors="none")
    ax.set(xlabel=xlabel,ylabel=ylabel)
chart("relationships","Training scatter plots for front, rear, power and temperature")
section("Daily pattern and seasonal spread","Hourly means use retained training records. Monthly boxes show the middle half of rear readings, the median and whiskers up to 1.5 times the interquartile range. Dots beyond the whiskers remain in the dataset.")
fig,axes=plt.subplots(1,2,figsize=(10,3.8))
hour=train.groupby(train.timestamp.dt.hour).power.mean()
axes[0].bar(hour.index,hour,color=teal)
axes[0].set(xlabel="Hour of day",ylabel="Mean DC power (kW)")
axes[1].boxplot([g.rear for _,g in train.groupby(train.timestamp.dt.month)],flierprops={"markersize":2,"alpha":.2},medianprops={"color":gold})
axes[1].set(xlabel="Calendar month (1 = January)",ylabel="Rear (W/m²)")
chart("patterns","Hourly power and monthly rear distributions")
section("Ground reflectivity and the largest rear reading",f"""The highest rear reading occurred at {peak.timestamp} ({peak.split}).
Rear irradiance reached {peak.rear:.2f} W/m², front irradiance was {peak.front:.2f} W/m² and SRRL albedo was {peak.albedo:.3f}.
The weather station recorded high reflectivity. Snow cover and sensor accuracy cannot be established from these values alone.
The left plot uses training data only. The right plot shows retained observations on the peak day.""")
fig,axes=plt.subplots(1,2,figsize=(10,3.8))
a=valid[valid.split=="train"]
axes[0].scatter(a.albedo,a.rear,s=4,color=teal,alpha=.2,edgecolors="none")
axes[0].axvline(.5,color=gold,ls="--")
axes[0].set(xlabel="SRRL albedo",ylabel="Rear (W/m²)")
day=d[d.timestamp.dt.date==peak.timestamp.date()]
for col,color in [("front",blue),("rear",gold)]:
    axes[1].scatter(day.hour_decimal,day[col],s=14,label=col.title(),color=color)
axes[1].set(xlabel="Hour on "+str(peak.timestamp.date()),ylabel="Irradiance (W/m²)")
axes[1].legend()
chart("reflectivity","Albedo and rear readings, with the peak day shown separately")
html.append("<p>High albedo means ≥ 0.50 for this exploratory comparison. Rows outside 0–1 are excluded from this table only. Mean and median refer to rear irradiance in W/m².</p>")
table(groups)
section("Training correlations","Pearson coefficients describe linear associations. Rear irradiance and power are targets. Exclude voltage, current, derived power, error and rear-to-front ratio from training inputs to avoid leakage.")
fig,ax=plt.subplots(figsize=(8,6))
corr=train[cols].corr()
ax.imshow(corr,cmap="BrBG",vmin=-1,vmax=1)
ax.set_xticks(range(len(cols)),cols,rotation=40,ha="right")
ax.set_yticks(range(len(cols)),cols)
for (i,j),v in np.ndenumerate(corr.values):
    ax.text(j,i,f"{v:.2f}",ha="center",va="center",color="white" if abs(v)>.62 else "#183449",fontsize=9)
chart("correlations","Pearson correlation matrix for ten training variables")
section("Checks before training",f"""Review {flags.albedo_outside_0_1.sum()} albedo readings outside 0–1 before use.
Flag {flags.ghi_below_10.sum()} observations with GHI below 10 W/m² before dividing DHI by GHI.
Rear exceeded front in {flags.rear_above_front.sum()} observations.
Measured power differed from voltage times current by over 10 W in {flags.absolute_VI_gap_above_10W.sum()} observations.
These are review thresholds, not automatic exclusions. See review_rows.csv for original line numbers.""")
html.append("""<p>Compare the original eight inputs with additional weather features on identical chronological training folds. Since this test period has already been explored, reserve new dates for an independent confirmation. No model was fitted here.</p>""")
(out/"report.html").write_text("\n".join(html),encoding="utf-8")

