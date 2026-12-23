import { useCallback, useEffect, useMemo, useState } from "react";
import { AlertTriangle } from "lucide-react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ReferenceArea,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, MetricRow, PredictionPoint, PredictionsResponse } from "../api";
import { DateRangeBar } from "../components/DateRangeBar";
import { ErrorState, LoadingState } from "../components/StatusState";
import {
  AXIS_PROPS,
  GRID_PROPS,
  INK,
  LEGEND_PROPS,
  ModelName,
  SERIES,
} from "../components/chartTheme";
import { addDaysIso, formatNum, formatPct, formatTimeTick } from "../utils/format";

interface ChartPowerPoint extends PredictionPoint {
  loBase: number;
  bandSpan: number;
  pBDisplay: number | null;
  inOutage: boolean;
}

interface PowerMetricRow {
  model: string;
  MAE?: number;
  RMSE?: number;
  R2?: number;
  nMBE_pct?: number;
  energy_error_pct?: number;
}

function TooltipRow({
  color,
  label,
  value,
  dashed = false,
}: {
  color: string;
  label: string;
  value: string;
  dashed?: boolean;
}) {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 8, padding: "1px 0" }}>
      <span
        aria-hidden="true"
        style={{
          width: 14,
          height: 0,
          borderTop: `2px ${dashed ? "dashed" : "solid"} ${color}`,
          flexShrink: 0,
        }}
      />
      <span style={{ color: INK.secondary, flex: 1 }}>{label}</span>
      <strong style={{ color: INK.primary, fontWeight: 600, fontVariantNumeric: "tabular-nums" }}>
        {value}
      </strong>
    </div>
  );
}

function PowerTooltip({
  active,
  payload,
  label,
}: {
  active?: boolean;
  payload?: Array<{ payload: ChartPowerPoint }>;
  label?: string;
}) {
  if (!active || !payload || payload.length === 0) return null;
  const pt = payload[0].payload;
  return (
    <div
      style={{
        background: "#ffffff",
        border: "1px solid #e2e8f0",
        borderRadius: 10,
        padding: "0.65rem 0.85rem",
        fontSize: 13,
        minWidth: 210,
        maxWidth: "calc(100vw - 32px)",
        boxShadow: "0 8px 24px rgba(15, 23, 42, 0.10)",
      }}
    >
      <div style={{ fontWeight: 600, color: INK.primary, marginBottom: 6 }}>
        {String(label).replace("T", " ")}
        {pt.inOutage && (
          <span className="pill pill-red" style={{ marginLeft: 6 }}>
            Rear sensor offline
          </span>
        )}
      </div>
      <TooltipRow color={SERIES.measured} label="Measured DC" value={`${formatNum(pt.dc_power_kw, 3)} kW`} />
      <TooltipRow color={SERIES.modelA} dashed label="Model A · front-only" value={`${formatNum(pt.p_a, 3)} kW`} />
      <TooltipRow
        color={SERIES.rear}
        label="Model B · measured rear"
        value={pt.inOutage ? "unavailable" : `${formatNum(pt.p_b, 3)} kW`}
      />
      <TooltipRow color={SERIES.virtual} label="Model C · predicted rear" value={`${formatNum(pt.p_c, 3)} kW`} />
      <div style={{ marginTop: 6, paddingTop: 6, borderTop: "1px solid #e2e8f0", color: INK.secondary }}>
        90% interval{" "}
        <strong style={{ color: INK.primary, fontWeight: 600, fontVariantNumeric: "tabular-nums" }}>
          [{formatNum(pt.lo, 3)}, {formatNum(pt.hi, 3)}] kW
        </strong>
      </div>
    </div>
  );
}

export function PowerUncertaintyPage() {
  const [start, setStart] = useState("");
  const [end, setEnd] = useState("");
  const [minDate, setMinDate] = useState("");
  const [maxDate, setMaxDate] = useState("");
  const [predResp, setPredResp] = useState<PredictionsResponse | null>(null);
  const [powerMetrics, setPowerMetrics] = useState<MetricRow[]>([]);
  const [uncertaintyMetrics, setUncertaintyMetrics] = useState<MetricRow[]>([]);
  const [outageEnabled, setOutageEnabled] = useState(true);
  const [outageFractionStart, setOutageFractionStart] = useState(35);
  const [outageFractionWidth, setOutageFractionWidth] = useState(25);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(async (s?: string, e?: string, init = false) => {
    setLoading(true);
    setError(null);
    try {
      const [preds, pMetrics, uMetrics] = await Promise.all([
        api.predictions(s || undefined, e || undefined),
        api.metrics("power", "test"),
        api.metrics("uncertainty", "test"),
      ]);
      setPowerMetrics(pMetrics.items);
      setUncertaintyMetrics(uMetrics.items);

      if (init && preds.min_ts && preds.max_ts) {
        const minD = preds.min_ts.slice(0, 10);
        const maxD = preds.max_ts.slice(0, 10);
        const defaultEnd = addDaysIso(minD, 6);
        const clampedEnd = defaultEnd > maxD ? maxD : defaultEnd;
        setMinDate(minD);
        setMaxDate(maxD);
        setStart(minD);
        setEnd(clampedEnd);
        const windowed = await api.predictions(minD, clampedEnd);
        setPredResp(windowed);
      } else {
        setPredResp(preds);
      }
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to load power predictions"
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadData(undefined, undefined, true);
  }, [loadData]);

  const handleRangeChange = (nextStart: string, nextEnd: string) => {
    setStart(nextStart);
    setEnd(nextEnd);
    loadData(nextStart, nextEnd, false);
  };

  const { chartData, outageStartTs, outageEndTs } = useMemo(() => {
    const items = predResp?.items ?? [];
    if (items.length === 0) {
      return { chartData: [] as ChartPowerPoint[], outageStartTs: "", outageEndTs: "" };
    }
    const startIdx = Math.min(
      items.length - 1,
      Math.max(0, Math.floor((outageFractionStart / 100) * items.length))
    );
    const endIdx = Math.min(
      items.length - 1,
      Math.max(
        startIdx + 1,
        Math.floor(((outageFractionStart + outageFractionWidth) / 100) * items.length)
      )
    );
    const oStart = items[startIdx].ts;
    const oEnd = items[endIdx].ts;

    const mapped: ChartPowerPoint[] = items.map((d, idx) => {
      const inOutage = outageEnabled && idx >= startIdx && idx <= endIdx;
      return {
        ...d,
        loBase: d.lo,
        bandSpan: Math.max(0, d.hi - d.lo),
        pBDisplay: inOutage ? null : d.p_b,
        inOutage,
      };
    });
    return { chartData: mapped, outageStartTs: oStart, outageEndTs: oEnd };
  }, [predResp, outageEnabled, outageFractionStart, outageFractionWidth]);

  const powerTableRows = useMemo(() => {
    const grouped = new Map<string, PowerMetricRow>();
    for (const r of powerMetrics) {
      const row = grouped.get(r.model) ?? { model: r.model };
      (row as unknown as Record<string, unknown>)[r.metric] = r.value;
      grouped.set(r.model, row);
    }
    return Array.from(grouped.values());
  }, [powerMetrics]);

  const absConf = useMemo(() => {
    const map = new Map<string, number>();
    for (const r of uncertaintyMetrics) {
      if (r.model === "absolute_conformal") map.set(r.metric, r.value);
    }
    return map;
  }, [uncertaintyMetrics]);

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Power Estimation &amp; Conformal Uncertainty</h1>
          <p className="page-subtitle">
            Comparing measured DC power against front-only Model A, oracle Model B,
            reconstructed Model C, and the calibrated 90% prediction band.
          </p>
        </div>
      </div>

      <DateRangeBar
        start={start}
        end={end}
        minDate={minDate}
        maxDate={maxDate}
        resolution={predResp?.resolution}
        totalRaw={predResp?.total_raw_points}
        returned={predResp?.returned_points}
        busy={loading && !!predResp}
        onChange={handleRangeChange}
      />

      {/* Simulated Rear-Sensor Outage Controls */}
      <div className="controls-bar">
        <label className="toggle-switch">
          <input
            type="checkbox"
            checked={outageEnabled}
            onChange={(e) => setOutageEnabled(e.target.checked)}
          />
          <span>Simulate rear-sensor outage</span>
          {outageEnabled && (
            <span className="pill pill-red">
              <AlertTriangle size={13} aria-hidden="true" /> Model B offline during window
            </span>
          )}
        </label>

        {outageEnabled && (
          <div className="control-group">
            <label className="control-label" htmlFor="outage-start">
              Starts at
            </label>
            <input
              id="outage-start"
              type="range"
              min={5}
              max={75}
              value={outageFractionStart}
              aria-valuetext={`${outageFractionStart}% into the window`}
              onChange={(e) => setOutageFractionStart(Number(e.target.value))}
            />
            <output className="control-value" htmlFor="outage-start">
              {outageFractionStart}%
            </output>
            <label className="control-label" htmlFor="outage-width">
              Lasts
            </label>
            <input
              id="outage-width"
              type="range"
              min={10}
              max={50}
              value={outageFractionWidth}
              aria-valuetext={`${outageFractionWidth}% of the window`}
              onChange={(e) => setOutageFractionWidth(Number(e.target.value))}
            />
            <output className="control-value" htmlFor="outage-width">
              {outageFractionWidth}%
            </output>
          </div>
        )}
      </div>

      {loading && !predResp && <LoadingState message="Loading power curves and uncertainty bands..." />}
      {error && (
        <ErrorState message={error} onRetry={() => loadData(start, end, false)} />
      )}

      {!error && predResp && (
        <div className={`refresh-wrap${loading ? " is-refreshing" : ""}`} aria-busy={loading}>
          <div className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">DC Power: Measured vs Models A / B / C &amp; 90% Band</h2>
                <p className="card-subtitle">
                  Teal band is Model C&apos;s [lo, hi] conformal interval (test PICP{" "}
                  {formatPct((absConf.get("PICP") ?? 0) * 100, 1)}, MPIW{" "}
                  {formatNum(absConf.get("MPIW_kW"), 3)} kW)
                </p>
              </div>
            </div>
            <div className="chart-box" style={{ height: 410 }}>
              <ResponsiveContainer>
                <ComposedChart data={chartData} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
                  <CartesianGrid {...GRID_PROPS} />
                  <XAxis
                    {...AXIS_PROPS}
                    dataKey="ts"
                    tickFormatter={(v: string) => formatTimeTick(v, predResp.resolution)}
                    minTickGap={48}
                  />
                  <YAxis {...AXIS_PROPS} axisLine={false} unit=" kW" width={64} />
                  <Tooltip content={<PowerTooltip />} cursor={{ stroke: "#94a3b8", strokeWidth: 1 }} />
                  <Legend {...LEGEND_PROPS} />

                  {outageEnabled && outageStartTs && outageEndTs && (
                    <ReferenceArea
                      x1={outageStartTs}
                      x2={outageEndTs}
                      fill={SERIES.outage}
                      fillOpacity={0.07}
                      stroke={SERIES.outage}
                      strokeOpacity={0.5}
                      strokeDasharray="6 4"
                      label={{
                        value: "Rear sensor offline (simulated)",
                        position: "insideTop",
                        fill: "#991b1b",
                        fontSize: 12,
                        fontWeight: 600,
                      }}
                    />
                  )}

                  <Area
                    type="monotone"
                    dataKey="loBase"
                    stackId="band"
                    stroke="none"
                    fill="transparent"
                    legendType="none"
                    isAnimationActive={false}
                  />
                  <Area
                    type="monotone"
                    dataKey="bandSpan"
                    stackId="band"
                    name="90% conformal band (Model C)"
                    stroke="none"
                    fill={SERIES.virtual}
                    fillOpacity={0.14}
                    legendType="square"
                    isAnimationActive={false}
                  />

                  <Line
                    type="monotone"
                    legendType="plainline"
                    dataKey="dc_power_kw"
                    name="Measured power"
                    stroke={SERIES.measured}
                    dot={false}
                    strokeWidth={2}
                    isAnimationActive={false}
                  />
                  <Line
                    type="monotone"
                    legendType="plainline"
                    dataKey="p_a"
                    name="Model A · front-only"
                    stroke={SERIES.modelA}
                    strokeDasharray="5 4"
                    dot={false}
                    strokeWidth={1.5}
                    isAnimationActive={false}
                  />
                  <Line
                    type="monotone"
                    legendType="plainline"
                    dataKey="pBDisplay"
                    name="Model B · measured rear"
                    stroke={SERIES.rear}
                    dot={false}
                    strokeWidth={2}
                    connectNulls={false}
                    isAnimationActive={false}
                  />
                  <Line
                    type="monotone"
                    legendType="plainline"
                    dataKey="p_c"
                    name="Model C · predicted rear"
                    stroke={SERIES.virtual}
                    dot={false}
                    strokeWidth={2}
                    isAnimationActive={false}
                  />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">Test-Split Power Model Metrics</h2>
                <p className="card-subtitle">
                  Lower MAE / RMSE and energy error closer to 0% are better · source{" "}
                  <code>/api/metrics?task=power&amp;scope=test</code>
                </p>
              </div>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th className="num">MAE (kW)</th>
                    <th className="num">RMSE (kW)</th>
                    <th className="num">R²</th>
                    <th className="num">nMBE</th>
                    <th className="num">Energy Error</th>
                  </tr>
                </thead>
                <tbody>
                  {powerTableRows.map((r) => (
                    <tr key={r.model}>
                      <td>
                        <ModelName model={r.model} />
                      </td>
                      <td className="num">{formatNum(r.MAE, 4)}</td>
                      <td className="num">{formatNum(r.RMSE, 4)}</td>
                      <td className="num">{formatNum(r.R2, 4)}</td>
                      <td className="num">{formatPct(r.nMBE_pct, 2)}</td>
                      <td className="num">{formatPct(r.energy_error_pct, 2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
