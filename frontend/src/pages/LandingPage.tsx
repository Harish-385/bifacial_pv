import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  ArrowRight,
  BarChart3,
  Cpu,
  Database,
  LayoutDashboard,
  LineChart,
  ShieldCheck,
  Sun,
  Zap,
} from "lucide-react";
import { api, HealthResponse, MetricRow } from "../api";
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

const PIPELINE = [
  {
    icon: Database,
    title: "Clean Telemetry & Solar Geometry",
    text: "Excludes pre-July 2019 configuration shifts and leaky electrical columns (voltage, current, ratio), augmenting 8 environmental & pvlib solar angles.",
  },
  {
    icon: Sun,
    title: "Virtual Rear-Irradiance Sensor",
    text: "Benchmarks Constant Ratio, Linear Regression, XGBoost, and Random Forest with 2-week blocked out-of-fold predictions for realistic error flow.",
  },
  {
    icon: ShieldCheck,
    title: "Power Models & Conformal UQ",
    text: "Compares front-only Model A, oracle Model B, reconstructed Model C, and ASTM E2848 capacity regression wrapped in 90% conformal bands.",
  },
  {
    icon: Cpu,
    title: "Outage & SHAP Attribution",
    text: "Stress-tests 15-min to 7-day sensor failures against LOCF baselines, maps rear bias propagation, and explains drivers via TreeSHAP.",
  },
];

const MODULES = [
  {
    to: "/dashboard",
    icon: LayoutDashboard,
    tone: "icon-amber",
    name: "Dashboard Overview",
    tag: "Executive summary",
    desc: "Headline KPIs, Model A/B/C1/C2 benchmark table, and full PostgreSQL → FastAPI → React system architecture.",
  },
  {
    to: "/data",
    icon: Database,
    tone: "icon-blue",
    name: "Data Explorer",
    tag: "Telemetry",
    desc: "Inspect front/rear irradiance, DC power, module/air temperature, and wind speed with automatic 15m / 1h / 1d downsampling.",
  },
  {
    to: "/rear",
    icon: Sun,
    tone: "icon-emerald",
    name: "Rear Irradiance Prediction",
    tag: "Virtual sensor",
    desc: "Compare measured vs reconstructed rear irradiance curves alongside MAE, RMSE, R², and nMBE across all tested models.",
  },
  {
    to: "/power",
    icon: Zap,
    tone: "icon-slate",
    name: "Power & Conformal Uncertainty",
    tag: "Outage simulation",
    desc: "Interactively toggle a rear-sensor outage window, inspect 90% conformal interval bands, and compare seasonal coverage.",
  },
  {
    to: "/experiments",
    icon: BarChart3,
    tone: "icon-slate",
    name: "Experiments & SHAP",
    tag: "Attribution & stress tests",
    desc: "Analyze -30% to +30% rear-bias propagation, 15m–7d outage decay charts, and SHAP feature importance rankings.",
  },
];

export function LandingPage() {
  const [sensorMode, setSensorMode] = useState<"normal" | "outage">("outage");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [metrics, setMetrics] = useState<MetricRow[]>([]);
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);

  useEffect(() => {
    let active = true;
    Promise.all([api.health(), api.metrics()])
      .then(([h, m]) => {
        if (!active) return;
        setHealth(h);
        setMetrics(m.items);
        setApiOnline(true);
      })
      .catch(() => {
        if (!active) return;
        setApiOnline(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const rfMae = findMetric(metrics, "rear", "RandomForest", "MAE", "test");
  const rfR2 = findMetric(metrics, "rear", "RandomForest", "R2", "test");
  const picp = findMetric(metrics, "uncertainty", "absolute_conformal", "PICP", "test");
  const pC2R2 = findMetric(metrics, "power", "C2_retrained_on_predicted_rear", "R2", "test");

  const isOutage = sensorMode === "outage";
  const pending = apiOnline === null ? "…" : "—";

  // Schematic colours: blue = measured rear path, teal = virtual-sensor path.
  const rearPath = isOutage ? "#2dd4bf" : "#60a5fa";

  return (
    <main id="main" className="landing-root">
      {/* ---------------- Hero ---------------- */}
      <section className="hero-section" aria-labelledby="hero-title">
        <div className="hero-inner">
          <div>
            <h1 id="hero-title" className="hero-title">
              Virtual Rear-Irradiance Sensing &amp;{" "}
              <span className="hero-em">Conformal Power Uncertainty</span>
            </h1>

            <p className="hero-desc">
              Rear-side pyranometers on bifacial solar arrays are costly and prone
              to outages. This platform reconstructs rear irradiance from front-side
              and weather telemetry, propagates error into DC power estimation, and
              quantifies calibrated 90% prediction intervals—ready for live analysis.
            </p>

            <div className="hero-actions">
              <Link to="/dashboard" className="btn-hero-primary">
                <LayoutDashboard size={18} aria-hidden="true" />
                Open Live Dashboard
                <ArrowRight size={17} aria-hidden="true" />
              </Link>
              <Link to="/power" className="btn-hero-secondary">
                <Zap size={17} aria-hidden="true" />
                Try Outage Simulator
              </Link>
              <Link to="/experiments" className="btn-hero-secondary">
                <LineChart size={17} aria-hidden="true" />
                View Experiments
              </Link>
            </div>

            <dl className="hero-stats">
              <div className="hero-stat">
                <dt>
                  {apiOnline === false
                    ? "Start the backend for live counts"
                    : "15-min field records"}
                </dt>
                <dd>{apiOnline && health ? formatInt(health.counts.measurements) : pending}</dd>
              </div>
              <div className="hero-stat">
                <dt>
                  RF rear MAE{rfR2 !== undefined ? ` · R² ${formatNum(rfR2, 2)}` : ""}
                </dt>
                <dd>
                  {apiOnline && rfMae !== undefined ? `${formatNum(rfMae, 2)} W/m²` : pending}
                </dd>
              </div>
              <div className="hero-stat">
                <dt>
                  Conformal coverage
                  {pC2R2 !== undefined ? ` · P R² ${formatNum(pC2R2, 3)}` : ""}
                </dt>
                <dd>{apiOnline && picp !== undefined ? formatPct(picp * 100, 1) : pending}</dd>
              </div>
            </dl>
            <p className="hero-source">
              Source data: NREL BEST Field, Row 9 · Bifacial PV Research Platform
            </p>
          </div>

          {/* Interactive bifacial schematic */}
          <div className="hero-visual-card">
            <div className="hero-visual-top">
              <div>
                <div className="hero-visual-title">Interactive System Schematic</div>
                <div className="hero-visual-sub">
                  Toggle rear sensor state to see virtual fallback
                </div>
              </div>
              <div className="mode-toggle" role="group" aria-label="Rear sensor state">
                <button
                  type="button"
                  aria-pressed={!isOutage}
                  onClick={() => setSensorMode("normal")}
                >
                  Normal
                </button>
                <button
                  type="button"
                  className="is-outage"
                  aria-pressed={isOutage}
                  onClick={() => setSensorMode("outage")}
                >
                  Rear Outage
                </button>
              </div>
            </div>

            <svg
              viewBox="0 0 460 255"
              width="100%"
              role="img"
              aria-label={`Bifacial PV schematic. Rear sensor ${
                isOutage ? "offline; ML virtual sensor feeding Model C" : "online; Model B active"
              }.`}
              style={{ display: "block" }}
            >
              {/* Sun */}
              <circle cx="62" cy="46" r="29" fill="#f59e0b" opacity="0.14" />
              <circle cx="62" cy="46" r="20" fill="#f59e0b" />
              <text x="62" y="90" textAnchor="middle" fill="#fcd34d" fontSize="10.5" fontWeight="600">
                Front POA
              </text>

              {/* Front rays */}
              <line x1="84" y1="54" x2="152" y2="95" stroke="#fbbf24" strokeWidth="2" strokeDasharray="4 3" />
              <line x1="80" y1="64" x2="144" y2="110" stroke="#fbbf24" strokeWidth="2" strokeDasharray="4 3" />

              {/* Ground & albedo */}
              <rect x="20" y="206" width="420" height="30" rx="6" fill="#1a2740" stroke="rgba(148,163,184,0.25)" />
              <text x="160" y="225" textAnchor="middle" fill="#94a3b8" fontSize="10.5">
                Ground Albedo &amp; Diffuse Sky Reflection
              </text>
              <line x1="115" y1="204" x2="155" y2="145" stroke={rearPath} strokeWidth="2" strokeDasharray="4 3" />
              <line x1="200" y1="204" x2="178" y2="145" stroke={rearPath} strokeWidth="2" strokeDasharray="4 3" />

              {/* Tilted bifacial module: glass face with cell divisions, rear face highlighted */}
              <g transform="translate(168, 118) rotate(-26)">
                <rect x="-56" y="-8" width="112" height="16" rx="3" fill="#1e40af" stroke="#93c5fd" strokeWidth="1.25" />
                <path d="M-28 -8V8M0 -8V8M28 -8V8" stroke="#93c5fd" strokeOpacity="0.45" strokeWidth="1" />
                <line x1="-52" y1="8" x2="52" y2="8" stroke={rearPath} strokeWidth="2.5" />
              </g>
              <line x1="168" y1="126" x2="168" y2="206" stroke="#64748b" strokeWidth="4" />

              {/* Rear sensor status */}
              <rect
                x="248"
                y="22"
                width="192"
                height="62"
                rx="10"
                fill={isOutage ? "rgba(220, 60, 61, 0.16)" : "rgba(37, 125, 224, 0.18)"}
                stroke={isOutage ? "#f87171" : "#60a5fa"}
                strokeWidth="1.2"
              />
              <text x="262" y="44" fill={isOutage ? "#fca5a5" : "#93c5fd"} fontSize="11" fontWeight="700">
                {isOutage ? "REAR SENSOR: OFFLINE" : "REAR SENSOR: ONLINE"}
              </text>
              <text x="262" y="62" fill="#cbd5e1" fontSize="10.2">
                {isOutage ? "Using ML Virtual Sensor (RF)" : "Direct Rear Pyranometer Read"}
              </text>
              <text x="262" y="76" fill="#94a3b8" fontSize="9.5">
                {isOutage ? "Model B unavailable → Model C active" : "Oracle Model B active"}
              </text>

              {/* Power + conformal UQ */}
              <rect x="248" y="104" width="192" height="86" rx="10" fill="rgba(15, 143, 116, 0.16)" stroke="#2dd4bf" strokeWidth="1.2" />
              <text x="262" y="125" fill="#5eead4" fontSize="11" fontWeight="700">
                POWER &amp; 90% CONFORMAL UQ
              </text>
              <text x="262" y="144" fill="#e2e8f0" fontSize="10.2">
                • Front POA + Solar Geometry + Met
              </text>
              <text x="262" y="160" fill="#e2e8f0" fontSize="10.2">
                • XGBoost Power → [lo, hi] kW band
              </text>
              <text x="262" y="177" fill="#99f6e4" fontSize="9" fontWeight="600">
                {isOutage ? "Zero blind spots across 15m–7d outages" : "Baseline benchmark for propagation"}
              </text>

              <line x1="215" y1="120" x2="246" y2="138" stroke="#94a3b8" strokeWidth="1.6" strokeDasharray="3 3" />
            </svg>
          </div>
        </div>
      </section>

      {/* ---------------- Pipeline ---------------- */}
      <section className="landing-section" aria-labelledby="pipeline-title">
        <div className="section-head">
          <h2 id="pipeline-title" className="section-title">
            How the Pipeline Works
          </h2>
          <p className="section-sub">
            Four reproducible stages transform raw NREL BEST field telemetry into
            leakage-free power predictions with calibrated uncertainty bounds.
          </p>
        </div>

        <ol className="pipeline">
          {PIPELINE.map(({ icon: Icon, title, text }, i) => (
            <li key={title} className="pipeline-step">
              <div className="pipeline-marker">
                <span className="pipeline-num" aria-hidden="true">
                  {i + 1}
                </span>
                <Icon size={17} aria-hidden="true" />
              </div>
              <h3 className="pipeline-title">{title}</h3>
              <p className="pipeline-text">{text}</p>
            </li>
          ))}
        </ol>
      </section>

      {/* ---------------- Module directory ---------------- */}
      <section className="landing-section" aria-labelledby="modules-title">
        <div className="section-head">
          <h2 id="modules-title" className="section-title">
            Explore Every Analytical View
          </h2>
          <p className="section-sub">
            Jump straight to the executive dashboard or inspect individual
            diagnostic modules served live from PostgreSQL &amp; FastAPI.
          </p>
        </div>

        <nav className="module-list" aria-label="Analytical views">
          {MODULES.map(({ to, icon: Icon, tone, name, tag, desc }) => (
            <Link key={to} to={to} className="module-row">
              <span className={`icon-box ${tone}`} aria-hidden="true">
                <Icon size={18} />
              </span>
              <span>
                <span className="module-name">
                  {name}
                  <span className="pill">{tag}</span>
                </span>
                <span className="module-desc">{desc}</span>
              </span>
              <span className="module-path" aria-hidden="true">
                {to}
              </span>
              <ArrowRight className="module-arrow" size={18} aria-hidden="true" />
            </Link>
          ))}
        </nav>

        <div className="cta-banner">
          <div>
            <h2 className="cta-title">Launch the Full Bifacial PV Analytics Dashboard</h2>
            <p className="cta-sub">
              All metrics and curves are dynamically queried from FastAPI &amp; PostgreSQL.
            </p>
          </div>
          <Link to="/dashboard" className="btn-hero-primary">
            Go to Dashboard
            <ArrowRight size={17} aria-hidden="true" />
          </Link>
        </div>
      </section>
    </main>
  );
}
