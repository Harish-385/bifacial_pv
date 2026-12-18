import { addDaysIso, formatInt } from "../utils/format";

interface DateRangeBarProps {
  start: string;
  end: string;
  minDate: string;
  maxDate: string;
  resolution?: "15m" | "1h" | "1d";
  totalRaw?: number;
  returned?: number;
  busy?: boolean;
  onChange: (nextStart: string, nextEnd: string) => void;
}

const PRESETS: Array<{ label: string; days: number | null }> = [
  { label: "7 days", days: 6 },
  { label: "30 days", days: 29 },
  { label: "90 days", days: 89 },
  { label: "Full range", days: null },
];

const RESOLUTION_LABEL: Record<string, string> = {
  "15m": "15-min",
  "1h": "Hourly",
  "1d": "Daily",
};

export function DateRangeBar({
  start,
  end,
  minDate,
  maxDate,
  resolution,
  totalRaw,
  returned,
  busy = false,
  onChange,
}: DateRangeBarProps) {
  const applyDays = (days: number | null) => {
    if (days === null) {
      onChange(minDate, maxDate);
      return;
    }
    const base = minDate || start;
    const targetEnd = addDaysIso(base, days);
    onChange(base, maxDate && targetEnd > maxDate ? maxDate : targetEnd);
  };

  const isPresetActive = (days: number | null) => {
    if (!start || !end || !minDate) return false;
    if (days === null) {
      return start === minDate && end === maxDate;
    }
    const expectedEnd = addDaysIso(minDate, days);
    const clampedEnd = maxDate && expectedEnd > maxDate ? maxDate : expectedEnd;
    return start === minDate && end === clampedEnd;
  };

  return (
    <div className="controls-bar">
      <div className="control-group">
        <label className="control-label" htmlFor="range-start">
          Start
        </label>
        <input
          id="range-start"
          type="date"
          className="date-input"
          value={start}
          min={minDate}
          max={end || maxDate}
          onChange={(e) => onChange(e.target.value, end)}
        />
        <label className="control-label" htmlFor="range-end">
          End
        </label>
        <input
          id="range-end"
          type="date"
          className="date-input"
          value={end}
          min={start || minDate}
          max={maxDate}
          onChange={(e) => onChange(start, e.target.value)}
        />
      </div>

      <div className="control-group">
        <div className="segmented" role="group" aria-label="Quick date range">
          {PRESETS.map(({ label, days }) => (
            <button
              key={label}
              type="button"
              aria-pressed={isPresetActive(days)}
              onClick={() => applyDays(days)}
            >
              {label}
            </button>
          ))}
        </div>
        {busy ? (
          <span className="busy-indicator" role="status">
            <span className="spinner" aria-hidden="true" />
            Updating…
          </span>
        ) : (
          resolution && (
            <span className="pill pill-blue" title="Points shown / raw 15-min points in range">
              {RESOLUTION_LABEL[resolution] ?? resolution} · {formatInt(returned)} of{" "}
              {formatInt(totalRaw)} pts
            </span>
          )
        )}
      </div>
    </div>
  );
}
