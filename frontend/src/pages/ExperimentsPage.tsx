import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  LabelList,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, ImportanceRow, OutageRow, PropagationRow } from "../api";
import { ErrorState, LoadingState } from "../components/StatusState";
import {
  AXIS_PROPS,
  FEATURE_LABELS,
  GRID_PROPS,
  INK,
  LEGEND_PROPS,
  OUTAGE_LABELS,
  SERIES,
  TOOLTIP_PROPS,
} from "../components/chartTheme";

const OUTAGE_ORDER = ["15min", "1h", "3h", "6h", "1day", "7days", "14days", "30days", "60days", "90days"];

/* Bar order is the validated adjacency order: gray, orange, violet, teal. */
const METHODS: Array<{ key: string; name: string; color: string }> = [
  { key: "ConstRatio", name: "Constant ratio", color: SERIES.modelA },
  { key: "LOCF_ratio", name: "LOCF (last ratio)", color: SERIES.locfRatio },
  { key: "LOCF_raw", name: "LOCF (last value)", color: SERIES.locfRaw },
  { key: "ML_reconstruction", name: "ML reconstruction", color: SERIES.virtual },
];

const BIAS_TICKS = [-30, -20, -10, 0, 10, 20, 30];
const MINI_MARGIN = { top: 10, right: 16, bottom: 0, left: 0 };

const dotStyle = { r: 4, fill: SERIES.rear, stroke: "#ffffff", strokeWidth: 2 };
const activeDotStyle = { r: 5, fill: SERIES.rear, stroke: "#ffffff", strokeWidth: 2 };

function featureLabel(f: string) {
  return FEATURE_LABELS[f] ?? f;
}

export function ExperimentsPage() {
  const [propagation, setPropagation] = useState<PropagationRow[]>([]);
  const [outage, setOutage] = useState<OutageRow[]>([]);
  const [rearShap, setRearShap] = useState<ImportanceRow[]>([]);
  const [powerShap, setPowerShap] = useState<ImportanceRow[]>([]);
  const [outageMetric, setOutageMetric] = useState<"rear_ae" | "pow_ae">("rear_ae");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [propRes, outRes, rShapRes, pShapRes] = await Promise.all([
        api.propagation(),
        api.outageSummary(),
        api.importance("rear"),
        api.importance("power"),
      ]);
      setPropagation(propRes.items);
      setOutage(outRes.items);
      setRearShap(rShapRes.items);
      setPowerShap(pShapRes.items);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load experiment results");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const outageChartData = useMemo(() => {
    const byOutage = new Map<string, Record<string, string | number>>();
    for (const o of OUTAGE_ORDER) {
      byOutage.set(o, { outage: o });
    }
    for (const row of outage) {
      const target = byOutage.get(row.outage) ?? { outage: row.outage };
      target[row.method] = row[outageMetric];
      byOutage.set(row.outage, target);
    }
    return Array.from(byOutage.values());
  }, [outage, outageMetric]);

  const rearShapData = useMemo(
    () => rearShap.map((r) => ({ ...r, label: featureLabel(r.feature) })),
    [rearShap]
  );
  const powerShapData = useMemo(
    () => powerShap.map((r) => ({ ...r, label: featureLabel(r.feature) })),
    [powerShap]
  );

  if (loading) return <LoadingState message="Loading experiment analyses..." />;
  if (error) return <ErrorState message={error} onRetry={loadAll} />;

  const outageUnit = outageMetric === "rear_ae" ? "W/m²" : "kW";

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Experiments &amp; Attribution</h1>
          <p className="page-subtitle">
            Rear-bias error propagation, outage-duration robustness, and SHAP feature importance.
          </p>
        </div>
      </div>

      <div className="grid-2">
        {/* Error propagation: two aligned charts instead of one dual-axis chart */}
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Rear-Bias Error Propagation</h2>
              <p className="card-subtitle">
                Model B fed with measured rear irradiance scaled by a systematic bias
              </p>
            </div>
          </div>

          <div className="mini-chart">
            <h3 className="mini-chart-title">Power MAE (kW)</h3>
            <div className="chart-box" style={{ height: 170 }}>
              <ResponsiveContainer>
                <LineChart data={propagation} margin={MINI_MARGIN}>
                  <CartesianGrid {...GRID_PROPS} />
                  <XAxis
                    {...AXIS_PROPS}
                    dataKey="rear_bias_pct"
                    type="number"
                    domain={[-30, 30]}
                    ticks={BIAS_TICKS}
                    unit="%"
                  />
                  <YAxis {...AXIS_PROPS} axisLine={false} width={52} tickFormatter={(v: number) => v.toFixed(2)} />
                  <ReferenceLine x={0} stroke={INK.reference} strokeDasharray="6 4" strokeWidth={1.5} />
                  <Tooltip
                    {...TOOLTIP_PROPS}
                    labelFormatter={(v) => `Rear bias ${v}%`}
                    formatter={(value: number) => [`${value.toFixed(3)} kW`, "Power MAE"]}
                  />
                  <Line
                    type="monotone"
                    dataKey="power_mae"
                    name="Power MAE"
                    stroke={SERIES.rear}
                    strokeWidth={2}
                    dot={dotStyle}
                    activeDot={activeDotStyle}
                    isAnimationActive={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="mini-chart">
            <h3 className="mini-chart-title">Energy error (%)</h3>
            <div className="chart-box" style={{ height: 214 }}>
              <ResponsiveContainer>
                <LineChart data={propagation} margin={MINI_MARGIN}>
                  <CartesianGrid {...GRID_PROPS} />
                  <XAxis
                    {...AXIS_PROPS}
                    dataKey="rear_bias_pct"
                    type="number"
                    domain={[-30, 30]}
                    ticks={BIAS_TICKS}
                    unit="%"
                    label={{
                      value: "Systematic rear-irradiance bias",
                      position: "insideBottom",
                      offset: 0,
                      fill: INK.muted,
                      fontSize: 12,
                    }}
                    height={50}
                  />
                  <YAxis {...AXIS_PROPS} axisLine={false} width={52} unit="%" />
                  <ReferenceLine y={0} stroke={INK.axis} strokeWidth={1} />
                  <ReferenceLine
                    x={0}
                    stroke={INK.reference}
                    strokeDasharray="6 4"
                    strokeWidth={1.5}
                    label={{ value: "No bias", position: "insideTopLeft", fill: INK.secondary, fontSize: 11 }}
                  />
                  <Tooltip
                    {...TOOLTIP_PROPS}
                    labelFormatter={(v) => `Rear bias ${v}%`}
                    formatter={(value: number) => [`${value.toFixed(2)}%`, "Energy error"]}
                  />
                  <Line
                    type="monotone"
                    dataKey="energy_error_pct"
                    name="Energy error"
                    stroke={SERIES.rear}
                    strokeWidth={2}
                    dot={dotStyle}
                    activeDot={activeDotStyle}
                    isAnimationActive={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>

        {/* Outage-length sensitivity */}
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Outage-Length Sensitivity</h2>
              <p className="card-subtitle">
                Mean absolute error across simulated sensor outage durations
              </p>
            </div>
            <div className="segmented" role="group" aria-label="Outage error metric">
              <button
                type="button"
                aria-pressed={outageMetric === "rear_ae"}
                onClick={() => setOutageMetric("rear_ae")}
              >
                Rear (W/m²)
              </button>
              <button
                type="button"
                aria-pressed={outageMetric === "pow_ae"}
                onClick={() => setOutageMetric("pow_ae")}
              >
                Power (kW)
              </button>
            </div>
          </div>
          <div className="chart-box" style={{ height: 380 }}>
            <ResponsiveContainer>
              <BarChart
                data={outageChartData}
                margin={{ top: 8, right: 8, bottom: 0, left: 0 }}
                barGap={2}
                barCategoryGap="22%"
              >
                <CartesianGrid {...GRID_PROPS} />
                <XAxis
                  {...AXIS_PROPS}
                  dataKey="outage"
                  tickFormatter={(v: string) => OUTAGE_LABELS[v] ?? v}
                />
                <YAxis {...AXIS_PROPS} axisLine={false} unit={` ${outageUnit}`} width={74} />
                <Tooltip
                  {...TOOLTIP_PROPS}
                  cursor={{ fill: "rgba(15, 23, 42, 0.04)" }}
                  labelFormatter={(v) => `Outage: ${OUTAGE_LABELS[String(v)] ?? v}`}
                  formatter={(value: number, name: string) => [
                    outageMetric === "rear_ae"
                      ? `${value.toFixed(2)} W/m²`
                      : `${value.toFixed(3)} kW`,
                    name,
                  ]}
                />
                <Legend {...LEGEND_PROPS} iconType="square" iconSize={10} />
                {METHODS.map(({ key, name, color }) => (
                  <Bar
                    key={key}
                    dataKey={key}
                    name={name}
                    fill={color}
                    maxBarSize={22}
                    radius={[4, 4, 0, 0]}
                    isAnimationActive={false}
                  />
                ))}
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* SHAP feature importance */}
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">SHAP Importance — Rear Model</h2>
              <p className="card-subtitle">Mean |SHAP| contribution to predicted rear irradiance (W/m²)</p>
            </div>
          </div>
          <div className="chart-box" style={{ height: 320 }}>
            <ResponsiveContainer>
              <BarChart data={rearShapData} layout="vertical" margin={{ top: 4, right: 48, bottom: 0, left: 8 }}>
                <CartesianGrid {...GRID_PROPS} vertical horizontal={false} />
                <XAxis {...AXIS_PROPS} type="number" />
                <YAxis
                  {...AXIS_PROPS}
                  axisLine={false}
                  type="category"
                  dataKey="label"
                  width={150}
                  tick={{ fill: INK.secondary, fontSize: 12.5 }}
                />
                <Tooltip
                  {...TOOLTIP_PROPS}
                  cursor={{ fill: "rgba(15, 23, 42, 0.04)" }}
                  formatter={(value: number) => [`${value.toFixed(2)} W/m²`, "Mean |SHAP|"]}
                />
                <Bar
                  dataKey="value"
                  name="Mean |SHAP|"
                  fill={SERIES.virtual}
                  maxBarSize={18}
                  radius={[0, 4, 4, 0]}
                  isAnimationActive={false}
                >
                  <LabelList
                    dataKey="value"
                    position="right"
                    formatter={(v: number) => v.toFixed(1)}
                    style={{ fill: INK.secondary, fontSize: 12 }}
                  />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">SHAP Importance — Power Model C</h2>
              <p className="card-subtitle">
                Mean |SHAP| contribution (kW) · the predicted-rear input is highlighted
              </p>
            </div>
          </div>
          <div className="chart-box" style={{ height: 320 }}>
            <ResponsiveContainer>
              <BarChart data={powerShapData} layout="vertical" margin={{ top: 4, right: 52, bottom: 0, left: 8 }}>
                <CartesianGrid {...GRID_PROPS} vertical horizontal={false} />
                <XAxis {...AXIS_PROPS} type="number" />
                <YAxis
                  {...AXIS_PROPS}
                  axisLine={false}
                  type="category"
                  dataKey="label"
                  width={150}
                  tick={{ fill: INK.secondary, fontSize: 12.5 }}
                />
                <Tooltip
                  {...TOOLTIP_PROPS}
                  cursor={{ fill: "rgba(15, 23, 42, 0.04)" }}
                  formatter={(value: number) => [`${value.toFixed(4)} kW`, "Mean |SHAP|"]}
                />
                <Bar
                  dataKey="value"
                  name="Mean |SHAP|"
                  maxBarSize={18}
                  radius={[0, 4, 4, 0]}
                  isAnimationActive={false}
                >
                  {powerShapData.map((row) => (
                    <Cell
                      key={row.feature}
                      fill={row.feature === "rear_W_m2" ? SERIES.virtual : SERIES.neutral}
                    />
                  ))}
                  <LabelList
                    dataKey="value"
                    position="right"
                    formatter={(v: number) => v.toFixed(3)}
                    style={{ fill: INK.secondary, fontSize: 12 }}
                  />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
}
