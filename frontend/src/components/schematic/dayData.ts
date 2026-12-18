import type { PredictionPoint } from "../../api";

/** One 15-minute record of the test set, keyed by decimal hour (MST). */
export interface DayFrame {
  hour: number;
  front: number;
  rear: number;
  rearHat: number;
  dc: number;
  pB: number;
  pC: number;
  lo: number;
  hi: number;
}

export const DAYS = [
  { date: "2020-07-01", short: "1 Jul · clear", display: "1 Jul 2020", label: "1 Jul 2020, clear sky", dayOfYear: 183 },
  {
    date: "2020-07-02",
    short: "2 Jul · midday cloud",
    display: "2 Jul 2020",
    label: "2 Jul 2020, cloud from late morning",
    dayOfYear: 184,
  },
] as const;

export function pointHour(ts: string): number {
  const time = ts.split("T")[1] ?? "00:00";
  const [h, m] = time.split(":").map(Number);
  return (h || 0) + (m || 0) / 60;
}

export function toFrames(items: PredictionPoint[]): DayFrame[] {
  return items
    .map((p) => ({
      hour: pointHour(p.ts),
      front: p.front_w_m2,
      rear: p.rear_w_m2,
      rearHat: p.rear_hat,
      dc: p.dc_power_kw,
      pB: p.p_b,
      pC: p.p_c,
      lo: p.lo,
      hi: p.hi,
    }))
    .sort((a, b) => a.hour - b.hour);
}

/**
 * Illustrative clear-sky day used only when the API is unreachable.
 * The card labels these values as illustrative, never as measurements.
 */
export function syntheticDay(): DayFrame[] {
  const frames: DayFrame[] = [];
  for (let h = 5.5; h <= 17.5001; h += 0.25) {
    const s = Math.max(0, Math.sin((Math.PI * (h - 5.0)) / 14));
    const front = 990 * Math.pow(s, 1.25);
    const rear = 0.115 * front + 6 * s;
    const rearHat = rear * (1 + 0.06 * Math.sin(h * 1.7));
    const dc = front * 0.0072;
    const pC = dc * 1.015;
    frames.push({
      hour: h,
      front,
      rear,
      rearHat,
      dc,
      pB: dc * 1.02,
      pC,
      lo: Math.max(0, pC - 0.32),
      hi: pC + 0.32,
    });
  }
  return frames;
}

export function interpolate(frames: DayFrame[], hour: number): DayFrame {
  if (frames.length === 0) {
    return { hour, front: 0, rear: 0, rearHat: 0, dc: 0, pB: 0, pC: 0, lo: 0, hi: 0 };
  }
  if (hour <= frames[0].hour) return { ...frames[0], hour };
  const last = frames[frames.length - 1];
  if (hour >= last.hour) return { ...last, hour };
  let i = 0;
  while (i < frames.length - 2 && frames[i + 1].hour <= hour) i++;
  const a = frames[i];
  const b = frames[i + 1];
  const t = (hour - a.hour) / Math.max(1e-6, b.hour - a.hour);
  const mix = (x: number, y: number) => x + (y - x) * t;
  return {
    hour,
    front: mix(a.front, b.front),
    rear: mix(a.rear, b.rear),
    rearHat: mix(a.rearHat, b.rearHat),
    dc: mix(a.dc, b.dc),
    pB: mix(a.pB, b.pB),
    pC: mix(a.pC, b.pC),
    lo: mix(a.lo, b.lo),
    hi: mix(a.hi, b.hi),
  };
}

/** The real 15-minute record closest to `hour` (readouts show measured slots, not blends). */
export function nearest(frames: DayFrame[], hour: number): DayFrame | null {
  if (frames.length === 0) return null;
  let best = frames[0];
  for (const f of frames) {
    if (Math.abs(f.hour - hour) < Math.abs(best.hour - hour)) best = f;
  }
  return best;
}

export function formatClock(hour: number): string {
  const total = Math.round(hour * 60);
  const h = Math.floor(total / 60);
  const m = total % 60;
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}`;
}
