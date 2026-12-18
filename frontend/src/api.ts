export interface HealthResponse {
  status: string;
  database: string;
  counts: {
    measurements: number;
    predictions: number;
    model_metrics: number;
    outage_results: number;
    propagation: number;
    feature_importance: number;
  };
}

export interface MeasurementPoint {
  ts: string;
  front_w_m2: number;
  rear_w_m2: number;
  module_c: number;
  air_c: number;
  wind_ms: number;
  dc_power_kw: number;
  split: string;
  season: string;
}

export interface SeriesResponse {
  resolution: "15m" | "1h" | "1d";
  total_raw_points: number;
  returned_points: number;
  min_ts: string | null;
  max_ts: string | null;
  items: MeasurementPoint[];
}

export interface PredictionPoint {
  ts: string;
  front_w_m2: number;
  rear_w_m2: number;
  rear_hat: number;
  dc_power_kw: number;
  p_a: number;
  p_b: number;
  p_c: number;
  lo: number;
  hi: number;
  season: string;
}

export interface PredictionsResponse {
  resolution: "15m" | "1h" | "1d";
  total_raw_points: number;
  returned_points: number;
  min_ts: string | null;
  max_ts: string | null;
  items: PredictionPoint[];
}

export interface MetricRow {
  task: string;
  model: string;
  scope: string;
  metric: string;
  value: number;
}

export interface OutageRow {
  outage: string;
  method: string;
  rear_ae: number;
  pow_ae: number;
}

export interface PropagationRow {
  rear_bias_pct: number;
  power_mae: number;
  energy_error_pct: number;
}

export interface ImportanceRow {
  model: string;
  feature: string;
  value: number;
}

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/$/, "");

async function getJson<T>(path: string): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`);
  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw new Error(`Request failed (${res.status}): ${body || res.statusText}`);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () => getJson<HealthResponse>("/api/health"),

  series: (start?: string, end?: string, resolution = "auto") => {
    const params = new URLSearchParams();
    if (start) params.set("start", start);
    if (end) params.set("end", end);
    if (resolution) params.set("resolution", resolution);
    return getJson<SeriesResponse>(`/api/series?${params.toString()}`);
  },

  predictions: (start?: string, end?: string, resolution = "auto") => {
    const params = new URLSearchParams();
    if (start) params.set("start", start);
    if (end) params.set("end", end);
    if (resolution) params.set("resolution", resolution);
    return getJson<PredictionsResponse>(`/api/predictions?${params.toString()}`);
  },

  metrics: (task?: string, scope?: string) => {
    const params = new URLSearchParams();
    if (task) params.set("task", task);
    if (scope) params.set("scope", scope);
    const qs = params.toString();
    return getJson<{ items: MetricRow[] }>(`/api/metrics${qs ? `?${qs}` : ""}`);
  },

  outageSummary: () =>
    getJson<{ items: OutageRow[] }>("/api/outage-summary"),

  propagation: () =>
    getJson<{ items: PropagationRow[] }>("/api/propagation"),

  importance: (model?: "rear" | "power") => {
    const qs = model ? `?model=${model}` : "";
    return getJson<{ items: ImportanceRow[] }>(`/api/importance${qs}`);
  },
};
