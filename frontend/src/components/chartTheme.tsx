import type { ReactNode } from "react";

/*
 * Shared chart styling. Every series colour below was run through the dataviz
 * palette validator (light mode, white surface) in the pairs that share a chart:
 *   rear/Model B  #257de0  +  virtual/Model C  #0f8f74          -> pass
 *   front         #b7791f  +  rear             #257de0          -> pass
 *   module temp   #dc3c3d  +  air temp         #6a4ce2          -> pass
 *   LOCF ratio    #d9531e  +  LOCF raw #6a4ce2 + ML #0f8f74     -> pass
 * All clear 3:1 against the white chart surface.
 *
 * Colour follows the entity everywhere: blue = measured rear path (sensor, Model B),
 * teal = virtual-sensor path (predicted rear, Model C, its interval), ink = measured power.
 */
export const SERIES = {
  measured: "#1e293b",
  front: "#b7791f",
  rear: "#257de0",
  virtual: "#0f8f74",
  modelA: "#8b95a5",
  locfRatio: "#d9531e",
  locfRaw: "#6a4ce2",
  moduleTemp: "#dc3c3d",
  airTemp: "#6a4ce2",
  wind: "#475569",
  neutral: "#64748b",
  outage: "#dc3c3d",
} as const;

export const INK = {
  primary: "#0f172a",
  secondary: "#475569",
  muted: "#64748b",
  grid: "#e9edf2",
  axis: "#cbd5e1",
  reference: "#64748b",
} as const;

/** Solid hairline grid, horizontal only. */
export const GRID_PROPS = {
  stroke: INK.grid,
  vertical: false,
} as const;

export const AXIS_PROPS = {
  stroke: INK.axis,
  tickLine: false,
  tick: { fill: INK.muted, fontSize: 12 },
} as const;

export const TOOLTIP_PROPS = {
  contentStyle: {
    background: "#ffffff",
    border: "1px solid #e2e8f0",
    borderRadius: 10,
    boxShadow: "0 8px 24px rgba(15, 23, 42, 0.10)",
    fontSize: 13,
    padding: "0.6rem 0.8rem",
  },
  labelStyle: { color: INK.primary, fontWeight: 600, marginBottom: 4 },
  itemStyle: { color: INK.secondary, padding: "1px 0" },
  cursor: { stroke: "#94a3b8", strokeWidth: 1 },
} as const;

/** Legend text stays in ink; the coloured key beside it carries identity. */
export function legendText(value: ReactNode) {
  return <span style={{ color: INK.secondary, fontSize: 13 }}>{value}</span>;
}

/* Series set their own legendType (lines: "plainline", which keeps dash styles). */
export const LEGEND_PROPS = {
  iconSize: 18,
  wrapperStyle: { paddingTop: 10 },
  formatter: legendText,
};

/* ---------------- Human-readable names for model keys ---------------- */

interface ModelMeta {
  short?: string;
  name: string;
  color: string;
}

export const MODEL_META: Record<string, ModelMeta> = {
  A_baseline: { short: "A", name: "Front-only baseline", color: SERIES.modelA },
  B_measured_rear: { short: "B", name: "Measured rear (oracle)", color: SERIES.rear },
  C1_plugin_predicted_rear: {
    short: "C₁",
    name: "Plug-in predicted rear",
    color: SERIES.virtual,
  },
  C2_retrained_on_predicted_rear: {
    short: "C₂",
    name: "Retrained on predicted rear",
    color: SERIES.virtual,
  },
  ConstRatio: { name: "Constant ratio", color: SERIES.modelA },
  LinearReg: { name: "Linear regression", color: SERIES.neutral },
  RandomForest: { name: "Random forest", color: SERIES.virtual },
  XGBoost: { name: "XGBoost", color: SERIES.neutral },
};

export function ModelName({ model }: { model: string }) {
  const meta = MODEL_META[model];
  if (!meta) return <span>{model}</span>;
  return (
    <span className="model-name" title={model}>
      <span className="swatch" style={{ background: meta.color }} aria-hidden="true" />
      {meta.short && <span className="model-short">{meta.short}</span>}
      <span>{meta.name}</span>
    </span>
  );
}

export const FEATURE_LABELS: Record<string, string> = {
  front_W_m2: "Front irradiance",
  rear_W_m2: "Rear irradiance",
  zenith: "Solar zenith",
  azimuth: "Solar azimuth",
  srrl_air_C: "Air temperature",
  srrl_wind_m_s: "Wind speed",
  module_C: "Module temperature",
  hour_decimal: "Hour of day",
  day_of_year: "Day of year",
  albedo: "Ground albedo",
  ghi: "Global horizontal (GHI)",
  dhi: "Diffuse horizontal (DHI)",
  dni: "Direct normal (DNI)",
  diffuse_fraction: "Diffuse fraction",
};

export const OUTAGE_LABELS: Record<string, string> = {
  "15min": "15 min",
  "1h": "1 h",
  "3h": "3 h",
  "6h": "6 h",
  "1day": "1 day",
  "7days": "7 days",
  "14days": "14 days",
  "30days": "30 days",
  "60days": "60 days",
  "90days": "90 days",
};
