export function formatNum(val: number | undefined | null, digits = 3): string {
  if (val === undefined || val === null || Number.isNaN(val)) return "—";
  return val.toFixed(digits);
}

export function formatInt(val: number | undefined | null): string {
  if (val === undefined || val === null || Number.isNaN(val)) return "—";
  return Math.round(val).toLocaleString();
}

export function formatPct(val: number | undefined | null, digits = 2): string {
  if (val === undefined || val === null || Number.isNaN(val)) return "—";
  return `${val.toFixed(digits)}%`;
}

export function formatShortTs(iso: string): string {
  if (!iso) return "";
  const [datePart, timePart] = iso.split("T");
  if (!timePart) return datePart;
  return `${datePart.slice(5)} ${timePart.slice(0, 5)}`;
}

/** Axis tick for a time series: daily points drop the meaningless 00:00. */
export function formatTimeTick(iso: string, resolution?: string): string {
  if (!iso) return "";
  if (resolution === "1d") return iso.slice(0, 10);
  return formatShortTs(iso);
}

export function addDaysIso(dateStr: string, days: number): string {
  const d = new Date(`${dateStr}T00:00:00`);
  d.setDate(d.getDate() + days);
  return d.toISOString().slice(0, 10);
}
