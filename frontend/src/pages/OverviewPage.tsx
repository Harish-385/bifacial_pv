import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  ArrowRight,
  BarChart3,
  CheckCircle2,
  ChevronRight,
  Cpu,
  Database,
  MonitorSmartphone,
  Server,
  ShieldCheck,
  Sun,
  Zap,
} from "lucide-react";
import { api, HealthResponse, MetricRow } from "../api";
import { ErrorState, LoadingState } from "../components/StatusState";
import { ModelName } from "../components/chartTheme";
import { formatInt, formatNum, formatPct } from "../utils/format";

function findMetric(
  rows: MetricRow[],
  task: string,
  model: string,
  metric: string,
  scope = "test"
): number | undefined {
  return rows.find(
    (r) =>
      r.task === task &&
      r.model === model &&
      r.metric === metric &&
      r.scope === scope
  )?.value;
}

export function OverviewPage() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [metrics, setMetrics] = useState<MetricRow[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      const [h, m] = await Promise.all([api.health(), api.metrics()]);
      setHealth(h);
      setMetrics(m.items);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load overview");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  if (loading) return <LoadingState message="Loading project summary and metrics..." />;
  if (error) return <ErrorState message={error} onRetry={load} />;

  const trainRows = findMetric(metrics, "summary", "config", "train_rows", "overall");
  const testRows = findMetric(metrics, "summary", "config", "test_rows", "overall");
  const rfMae = findMetric(metrics, "rear", "RandomForest", "MAE", "test");
  const rfR2 = findMetric(metrics, "rear", "RandomForest", "R2", "test");
  const constMae = findMetric(metrics, "rear", "ConstRatio", "MAE", "test");

  const pAMae = findMetric(metrics, "power", "A_baseline", "MAE", "test");
  const pBMae = findMetric(metrics, "power", "B_measured_rear", "MAE", "test");
  const pC1Mae = findMetric(metrics, "power", "C1_plugin_predicted_rear", "MAE", "test");
  const pC2Mae = findMetric(metrics, "power", "C2_retrained_on_predicted_rear", "MAE", "test");

  const pAR2 = findMetric(metrics, "power", "A_baseline", "R2", "test");
  const pBR2 = findMetric(metrics, "power", "B_measured_rear", "R2", "test");
  const pC1R2 = findMetric(metrics, "power", "C1_plugin_predicted_rear", "R2", "test");
  const pC2R2 = findMetric(metrics, "power", "C2_retrained_on_predicted_rear", "R2", "test");

  const pAEnergy = findMetric(metrics, "power", "A_baseline", "energy_error_pct", "test");
  const pBEnergy = findMetric(metrics, "power", "B_measured_rear", "energy_error_pct", "test");
  const pC1Energy = findMetric(metrics, "power", "C1_plugin_predicted_rear", "energy_error_pct", "test");
  const pC2Energy = findMetric(metrics, "power", "C2_retrained_on_predicted_rear", "energy_error_pct", "test");

  const picp = findMetric(metrics, "uncertainty", "absolute_conformal", "PICP", "test");
  const mpiw = findMetric(metrics, "uncertainty", "absolute_conformal", "MPIW_kW", "test");
  const target = findMetric(metrics, "uncertainty", "absolute_conformal", "target", "test");
  const slope = findMetric(
    metrics,
    "summary",
    "propagation",
    "slope_energy_pct_per_10pct_rear",
    "overall"
  );

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Executive Dashboard</h1>
          <p className="page-subtitle">
            Live summary of rear-side irradiance reconstruction, DC power benchmarks,
            and calibrated conformal uncertainty on NREL BEST Field Row 9.
          </p>
        </div>
        <div className="header-actions">
          <Link to="/data" className="btn">
            <Database size={14} /> Data Explorer
          </Link>
          <Link to="/experiments" className="btn btn-primary">
            <BarChart3 size={14} /> Outage &amp; SHAP
          </Link>
        </div>
      </div>

      {/* Headline KPI strip sourced strictly from /api/health and /api/metrics */}
      <div className="grid-cards">
        <div className="card">
          <div className="kpi-top">
            <div className="kpi-label">Seeded Records</div>
            <div className="kpi-icon icon-amber">
              <Database size={17} />
            </div>
          </div>
          <div className="kpi-value">
            {formatInt(health?.counts.measurements)}
          </div>
          <div className="kpi-foot">
            Train: {formatInt(trainRows)} · Test: {formatInt(testRows)} (15-min)
          </div>
        </div>

        <div className="card">
          <div className="kpi-top">
            <div className="kpi-label">Best Rear Reconstruction (RF)</div>
            <div className="kpi-icon icon-blue">
              <Sun size={17} />
            </div>
          </div>
          <div className="kpi-value">
            {formatNum(rfMae, 2)}
            <span className="kpi-unit">W/m²</span>
          </div>
          <div className="kpi-foot">
            R² {formatNum(rfR2, 3)} vs ConstRatio MAE {formatNum(constMae, 2)} W/m²
          </div>
        </div>

        <div className="card">
          <div className="kpi-top">
            <div className="kpi-label">Power Model C₂ (Retrained)</div>
            <div className="kpi-icon icon-emerald">
              <Zap size={17} />
            </div>
          </div>
          <div className="kpi-value">
            {formatNum(pC2Mae, 3)}
            <span className="kpi-unit">kW</span>
          </div>
          <div className="kpi-foot">
            R² {formatNum(pC2R2, 4)} · Energy err {formatPct(pC2Energy, 2)}
          </div>
        </div>

        <div className="card">
          <div className="kpi-top">
            <div className="kpi-label">
              Conformal Interval (Target {formatPct((target ?? 0) * 100, 0)})
            </div>
            <div className="kpi-icon icon-slate">
              <ShieldCheck size={17} />
            </div>
          </div>
          <div className="kpi-value">{formatPct((picp ?? 0) * 100, 1)}</div>
          <div className="kpi-foot">
            Mean width (MPIW): {formatNum(mpiw, 3)} kW · Bias slope:{" "}
            {formatPct(slope, 2)} / 10% rear
          </div>
        </div>
      </div>

      <div className="grid-2">
        {/* Problem & Methodology */}
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Problem &amp; Research Pipeline</h2>
              <p className="card-subtitle">
                Handling rear pyranometer outages without losing power calibration
              </p>
            </div>
          </div>
          <p className="card-text">
            Bifacial photovoltaic systems harvest irradiance on both front and rear faces.
            When the rear reference cell fails or experiences an outage, standard
            front-only power models (<strong>Model A</strong>) lose rear-gain visibility,
            while naive constant-ratio imputation introduces systematic energy bias.
          </p>
          <p className="card-text">
            This workflow reconstructs rear irradiance using solar geometry and
            meteorological features (<strong>Random Forest</strong>), feeds out-of-fold
            reconstructions into a leakage-free XGBoost power model (<strong>Model C</strong>),
            and wraps predictions in split-conformal intervals calibrated on residuals.
          </p>
          <div className="header-actions" style={{ marginTop: "1.1rem" }}>
            <Link to="/rear" className="btn btn-primary">
              Inspect Rear Reconstruction <ArrowRight size={15} />
            </Link>
            <Link to="/power" className="btn">
              Power &amp; Outage Demo <ArrowRight size={15} />
            </Link>
          </div>
        </div>

        {/* Results Summary Card from /api/metrics */}
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Results Summary</h2>
              <p className="card-subtitle">
                Test-set performance across models ({formatInt(health?.counts.predictions)} rows)
              </p>
            </div>
            <span className="pill pill-emerald">
              <CheckCircle2 size={14} /> Precomputed
            </span>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th className="num">MAE (kW)</th>
                  <th className="num">R²</th>
                  <th className="num">Energy Error</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>
                    <ModelName model="A_baseline" />
                  </td>
                  <td className="num">{formatNum(pAMae, 4)}</td>
                  <td className="num">{formatNum(pAR2, 4)}</td>
                  <td className="num">{formatPct(pAEnergy, 2)}</td>
                </tr>
                <tr>
                  <td>
                    <ModelName model="B_measured_rear" />
                  </td>
                  <td className="num">{formatNum(pBMae, 4)}</td>
                  <td className="num">{formatNum(pBR2, 4)}</td>
                  <td className="num">{formatPct(pBEnergy, 2)}</td>
                </tr>
                <tr>
                  <td>
                    <ModelName model="C1_plugin_predicted_rear" />
                  </td>
                  <td className="num">{formatNum(pC1Mae, 4)}</td>
                  <td className="num">{formatNum(pC1R2, 4)}</td>
                  <td className="num">{formatPct(pC1Energy, 2)}</td>
                </tr>
                <tr>
                  <td>
                    <ModelName model="C2_retrained_on_predicted_rear" />
                  </td>
                  <td className="num">{formatNum(pC2Mae, 4)}</td>
                  <td className="num">{formatNum(pC2R2, 4)}</td>
                  <td className="num">{formatPct(pC2Energy, 2)}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* System Architecture Diagram */}
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">System Architecture</h2>
            <p className="card-subtitle">
              Offline ML artifacts seeded into PostgreSQL and served via FastAPI + React
            </p>
          </div>
        </div>
        <div className="arch-flow">
          <div className="arch-node">
            <Cpu size={22} color="#d97706" aria-hidden="true" />
            <div className="arch-node-title">Offline ML Pipeline</div>
            <div className="arch-node-sub">
              bifacial_experiments.py → CSV &amp; results.json
            </div>
          </div>
          <ChevronRight className="arch-arrow" size={20} aria-hidden="true" />
          <div className="arch-node">
            <Database size={22} color="#0284c7" aria-hidden="true" />
            <div className="arch-node-title">PostgreSQL</div>
            <div className="arch-node-sub">
              seed.py loads 6 tables (ts ≥ 2019-07-01)
            </div>
          </div>
          <ChevronRight className="arch-arrow" size={20} aria-hidden="true" />
          <div className="arch-node">
            <Server size={22} color="#0f8f74" aria-hidden="true" />
            <div className="arch-node-title">FastAPI REST</div>
            <div className="arch-node-sub">
              7 GET endpoints + auto downsampling
            </div>
          </div>
          <ChevronRight className="arch-arrow" size={20} aria-hidden="true" />
          <div className="arch-node">
            <MonitorSmartphone size={22} color="#257de0" aria-hidden="true" />
            <div className="arch-node-title">React + Recharts</div>
            <div className="arch-node-sub">
              Landing page + 5 diagnostic views
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
