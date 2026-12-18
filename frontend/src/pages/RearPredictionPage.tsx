import { useCallback, useEffect, useMemo, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, MetricRow, PredictionsResponse } from "../api";
import { DateRangeBar } from "../components/DateRangeBar";
import { ErrorState, LoadingState } from "../components/StatusState";
import {
  AXIS_PROPS,
  GRID_PROPS,
  LEGEND_PROPS,
  ModelName,
  SERIES,
  TOOLTIP_PROPS,
} from "../components/chartTheme";
import { addDaysIso, formatNum, formatPct, formatTimeTick } from "../utils/format";

interface RearMetricRow {
  model: string;
  scope: string;
  MAE?: number;
  RMSE?: number;
  R2?: number;
  nMBE_pct?: number;
}

export function RearPredictionPage() {
  const [start, setStart] = useState("");
  const [end, setEnd] = useState("");
  const [minDate, setMinDate] = useState("");
  const [maxDate, setMaxDate] = useState("");
  const [predResp, setPredResp] = useState<PredictionsResponse | null>(null);
  const [rearMetrics, setRearMetrics] = useState<MetricRow[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(async (s?: string, e?: string, init = false) => {
    setLoading(true);
    setError(null);
    try {
      const [preds, metrics] = await Promise.all([
        api.predictions(s || undefined, e || undefined),
        api.metrics("rear"),
      ]);
      setRearMetrics(metrics.items);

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
        err instanceof Error ? err.message : "Failed to load rear predictions"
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

  const tableRows = useMemo(() => {
    const grouped = new Map<string, RearMetricRow>();
    for (const r of rearMetrics) {
      const key = `${r.model}|${r.scope}`;
      const existing = grouped.get(key) ?? { model: r.model, scope: r.scope };
      (existing as unknown as Record<string, unknown>)[r.metric] = r.value;
      grouped.set(key, existing);
    }
    return Array.from(grouped.values());
  }, [rearMetrics]);

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Rear Irradiance Reconstruction</h1>
          <p className="page-subtitle">
            Measured rear-side irradiance vs Random Forest reconstruction across the test split.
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

      {loading && !predResp && <LoadingState message="Loading rear irradiance predictions..." />}
      {error && (
        <ErrorState message={error} onRetry={() => loadData(start, end, false)} />
      )}

      {!error && predResp && (
        <div className={`refresh-wrap${loading ? " is-refreshing" : ""}`} aria-busy={loading}>
          <div className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">Measured vs Predicted Rear Irradiance (W/m²)</h2>
                <p className="card-subtitle">
                  Out-of-sample reconstruction using front irradiance, solar position, and weather
                </p>
              </div>
            </div>
            <div className="chart-box" style={{ height: 380 }}>
              <ResponsiveContainer>
                <LineChart data={predResp.items} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
                  <CartesianGrid {...GRID_PROPS} />
                  <XAxis
                    {...AXIS_PROPS}
                    dataKey="ts"
                    tickFormatter={(v: string) => formatTimeTick(v, predResp.resolution)}
                    minTickGap={48}
                  />
                  <YAxis {...AXIS_PROPS} axisLine={false} width={48} />
                  <Tooltip
                    {...TOOLTIP_PROPS}
                    labelFormatter={(v) => String(v).replace("T", " ")}
                    formatter={(value: number, name: string) => [
                      `${value.toFixed(2)} W/m²`,
                      name,
                    ]}
                  />
                  <Legend {...LEGEND_PROPS} />
                  <Line
                    type="monotone"
                    legendType="plainline"
                    dataKey="rear_w_m2"
                    name="Measured rear"
                    stroke={SERIES.rear}
                    dot={false}
                    strokeWidth={2}
                    isAnimationActive={false}
                  />
                  <Line
                    type="monotone"
                    legendType="plainline"
                    dataKey="rear_hat"
                    name="Predicted rear (RF virtual sensor)"
                    stroke={SERIES.virtual}
                    dot={false}
                    strokeWidth={2}
                    isAnimationActive={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">Rear Reconstruction Model Comparison</h2>
                <p className="card-subtitle">
                  Lower MAE / RMSE is better · source <code>/api/metrics?task=rear</code>
                </p>
              </div>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Scope</th>
                    <th className="num">MAE (W/m²)</th>
                    <th className="num">RMSE (W/m²)</th>
                    <th className="num">R²</th>
                    <th className="num">nMBE</th>
                  </tr>
                </thead>
                <tbody>
                  {tableRows.map((row) => (
                    <tr key={`${row.model}-${row.scope}`}>
                      <td>
                        <ModelName model={row.model} />
                        {row.model === "RandomForest" && row.scope === "test" && (
                          <span
                            className="pill pill-emerald"
                            style={{ marginLeft: "0.5rem" }}
                          >
                            Best
                          </span>
                        )}
                      </td>
                      <td>
                        <span className="pill">{row.scope === "oof_train" ? "train · out-of-fold" : row.scope}</span>
                      </td>
                      <td className="num">{formatNum(row.MAE, 2)}</td>
                      <td className="num">{formatNum(row.RMSE, 2)}</td>
                      <td className="num">{formatNum(row.R2, 4)}</td>
                      <td className="num">{formatPct(row.nMBE_pct, 2)}</td>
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
