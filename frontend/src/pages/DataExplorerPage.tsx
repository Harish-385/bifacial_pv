import { useCallback, useEffect, useState } from "react";
import { Info } from "lucide-react";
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
import { api, SeriesResponse } from "../api";
import { DateRangeBar } from "../components/DateRangeBar";
import { ErrorState, LoadingState } from "../components/StatusState";
import {
  AXIS_PROPS,
  GRID_PROPS,
  LEGEND_PROPS,
  SERIES,
  TOOLTIP_PROPS,
} from "../components/chartTheme";
import { formatInt, formatTimeTick } from "../utils/format";

const CHART_MARGIN = { top: 8, right: 12, bottom: 0, left: 0 };
const tsLabel = (v: unknown) => String(v).replace("T", " ");
const RES_WORD: Record<string, string> = { "15m": "15-min", "1h": "hourly", "1d": "daily" };

export function DataExplorerPage() {
  const [start, setStart] = useState("");
  const [end, setEnd] = useState("");
  const [minDate, setMinDate] = useState("");
  const [maxDate, setMaxDate] = useState("");
  const [resp, setResp] = useState<SeriesResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const fetchSeries = useCallback(async (s?: string, e?: string) => {
    setLoading(true);
    setError(null);
    try {
      const data = await api.series(s || undefined, e || undefined);
      setResp(data);
      if (data.min_ts && data.max_ts) {
        const minD = data.min_ts.slice(0, 10);
        const maxD = data.max_ts.slice(0, 10);
        setMinDate(minD);
        setMaxDate(maxD);
        if (!s) setStart(minD);
        if (!e) setEnd(maxD);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load measurements");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchSeries();
  }, [fetchSeries]);

  const handleRangeChange = (nextStart: string, nextEnd: string) => {
    setStart(nextStart);
    setEnd(nextEnd);
    fetchSeries(nextStart, nextEnd);
  };

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Data Explorer</h1>
          <p className="page-subtitle">
            NREL BEST Row 9 irradiance, meteorological sensors, and DC power measurements.
          </p>
        </div>
      </div>

      <div className="alert-banner">
        <Info size={20} style={{ flexShrink: 0, marginTop: 2 }} aria-hidden="true" />
        <div>
          <strong>June 2019 Exclusion Note:</strong> Records prior to{" "}
          <code>2019-07-01</code> were excluded during database seeding because
          pre-July 2019 data exhibited roughly 2× DC current per unit irradiance due
          to an array configuration change, making it non-comparable with the rest of
          the record.
        </div>
      </div>

      <DateRangeBar
        start={start}
        end={end}
        minDate={minDate}
        maxDate={maxDate}
        resolution={resp?.resolution}
        totalRaw={resp?.total_raw_points}
        returned={resp?.returned_points}
        busy={loading && !!resp}
        onChange={handleRangeChange}
      />

      {loading && !resp && <LoadingState message="Querying measurement series..." />}
      {error && <ErrorState message={error} onRetry={() => fetchSeries(start, end)} />}

      {!error && resp && (
        <div className={`refresh-wrap${loading ? " is-refreshing" : ""}`} aria-busy={loading}>
          <div className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">Front &amp; Rear Irradiance (W/m²)</h2>
                <p className="card-subtitle">
                  Showing {formatInt(resp.returned_points)} {RES_WORD[resp.resolution] ?? resp.resolution} points
                  (from {formatInt(resp.total_raw_points)} raw 15-min observations)
                </p>
              </div>
            </div>
            <div className="chart-box" style={{ height: 340 }}>
              <ResponsiveContainer>
                <LineChart data={resp.items} margin={CHART_MARGIN}>
                  <CartesianGrid {...GRID_PROPS} />
                  <XAxis {...AXIS_PROPS} dataKey="ts" tickFormatter={(v: string) => formatTimeTick(v, resp.resolution)} minTickGap={48} />
                  <YAxis {...AXIS_PROPS} axisLine={false} width={48} />
                  <Tooltip
                    {...TOOLTIP_PROPS}
                    labelFormatter={tsLabel}
                    formatter={(value: number, name: string) => [`${value.toFixed(1)} W/m²`, name]}
                  />
                  <Legend {...LEGEND_PROPS} />
                  <Line
                    type="monotone"
                    legendType="plainline"
                    dataKey="front_w_m2"
                    name="Front irradiance"
                    stroke={SERIES.front}
                    dot={false}
                    strokeWidth={2}
                    isAnimationActive={false}
                  />
                  <Line
                    type="monotone"
                    legendType="plainline"
                    dataKey="rear_w_m2"
                    name="Rear irradiance"
                    stroke={SERIES.rear}
                    dot={false}
                    strokeWidth={2}
                    isAnimationActive={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="grid-3">
            <div className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">DC Power Output (kW)</h2>
                  <p className="card-subtitle">Measured string power over the selected window</p>
                </div>
              </div>
              <div className="chart-box" style={{ height: 260 }}>
                <ResponsiveContainer>
                  <LineChart data={resp.items} margin={CHART_MARGIN}>
                    <CartesianGrid {...GRID_PROPS} />
                    <XAxis {...AXIS_PROPS} dataKey="ts" tickFormatter={(v: string) => formatTimeTick(v, resp.resolution)} minTickGap={56} />
                    <YAxis {...AXIS_PROPS} axisLine={false} width={40} />
                    <Tooltip
                      {...TOOLTIP_PROPS}
                      labelFormatter={tsLabel}
                      formatter={(value: number) => [`${value.toFixed(3)} kW`, "DC power"]}
                    />
                    <Line
                      type="monotone"
                      dataKey="dc_power_kw"
                      name="Measured DC power"
                      stroke={SERIES.measured}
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
                  <h2 className="card-title">Temperature (°C)</h2>
                  <p className="card-subtitle">Module and ambient air</p>
                </div>
              </div>
              <div className="chart-box" style={{ height: 260 }}>
                <ResponsiveContainer>
                  <LineChart data={resp.items} margin={CHART_MARGIN}>
                    <CartesianGrid {...GRID_PROPS} />
                    <XAxis {...AXIS_PROPS} dataKey="ts" tickFormatter={(v: string) => formatTimeTick(v, resp.resolution)} minTickGap={56} />
                    <YAxis {...AXIS_PROPS} axisLine={false} width={40} />
                    <Tooltip
                      {...TOOLTIP_PROPS}
                      labelFormatter={tsLabel}
                      formatter={(value: number, name: string) => [`${value.toFixed(1)} °C`, name]}
                    />
                    <Legend {...LEGEND_PROPS} />
                    <Line
                      type="monotone"
                      legendType="plainline"
                      dataKey="module_c"
                      name="Module"
                      stroke={SERIES.moduleTemp}
                      dot={false}
                      strokeWidth={2}
                      isAnimationActive={false}
                    />
                    <Line
                      type="monotone"
                      legendType="plainline"
                      dataKey="air_c"
                      name="Air"
                      stroke={SERIES.airTemp}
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
                  <h2 className="card-title">Wind Speed (m/s)</h2>
                  <p className="card-subtitle">SRRL met station</p>
                </div>
              </div>
              <div className="chart-box" style={{ height: 260 }}>
                <ResponsiveContainer>
                  <LineChart data={resp.items} margin={CHART_MARGIN}>
                    <CartesianGrid {...GRID_PROPS} />
                    <XAxis {...AXIS_PROPS} dataKey="ts" tickFormatter={(v: string) => formatTimeTick(v, resp.resolution)} minTickGap={56} />
                    <YAxis {...AXIS_PROPS} axisLine={false} width={40} />
                    <Tooltip
                      {...TOOLTIP_PROPS}
                      labelFormatter={tsLabel}
                      formatter={(value: number) => [`${value.toFixed(2)} m/s`, "Wind"]}
                    />
                    <Line
                      type="monotone"
                      dataKey="wind_ms"
                      name="Wind speed"
                      stroke={SERIES.wind}
                      dot={false}
                      strokeWidth={1.75}
                      isAnimationActive={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
