import {
  Component,
  Suspense,
  lazy,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { Pause, Play, RotateCcw } from "lucide-react";
import { api } from "../../api";
import { DAYS, formatClock, interpolate, nearest, syntheticDay, toFrames, type DayFrame } from "./dayData";
import type { SceneFrame } from "./scene3d";
import { SchematicSvg } from "./SchematicSvg";
import { trackerDegrees } from "./solar";

const Scene3DCanvas = lazy(() => import("./Scene3DCanvas"));

/** A 12-hour test day replays in ~24 s. */
const HOURS_PER_SECOND = 0.5;
const REDUCED_MOTION_QUERY = "(prefers-reduced-motion: reduce)";

type Source = "loading" | "api" | "illustrative";
interface DayEntry {
  frames: DayFrame[];
  source: Exclude<Source, "loading">;
}

function prefersReducedMotion() {
  return typeof window !== "undefined" && !!window.matchMedia?.(REDUCED_MOTION_QUERY).matches;
}

function usePrefersReducedMotion() {
  const [reduced, setReduced] = useState(prefersReducedMotion);
  useEffect(() => {
    const mq = window.matchMedia?.(REDUCED_MOTION_QUERY);
    if (!mq) return;
    const onChange = () => setReduced(mq.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);
  return reduced;
}

function webglAvailable() {
  try {
    const canvas = document.createElement("canvas");
    const gl = canvas.getContext("webgl2") || canvas.getContext("webgl");
    if (!gl) return false;
    gl.getExtension("WEBGL_lose_context")?.loseContext();
    return true;
  } catch {
    return false;
  }
}

/** Falls back to the 2D schematic if the 3D chunk fails to load or throws while rendering. */
class SceneBoundary extends Component<
  { fallback: ReactNode; onError: () => void; children: ReactNode },
  { failed: boolean }
> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  componentDidCatch() {
    this.props.onError();
  }
  render() {
    return this.state.failed ? this.props.fallback : this.props.children;
  }
}

const fmt0 = (v: number) => Math.round(v).toLocaleString();
const fmt2 = (v: number) => v.toFixed(2);
const signed = (v: number, digits = 0) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(digits)}`;

export function BifacialSchematic() {
  const reducedMotion = usePrefersReducedMotion();
  const startHour = prefersReducedMotion() ? 11.5 : 9;

  const [outage, setOutage] = useState(false);
  const [dayIndex, setDayIndex] = useState(0);
  const [frames, setFrames] = useState<DayFrame[]>([]);
  const [source, setSource] = useState<Source>("loading");
  const [playing, setPlaying] = useState(() => !prefersReducedMotion());
  const [slot, setSlot] = useState(startHour);
  const [use3d, setUse3d] = useState(webglAvailable);
  const [interacted, setInteracted] = useState(false);
  const [resetToken, setResetToken] = useState(0);
  const [inView, setInView] = useState(true);

  const cardRef = useRef<HTMLDivElement>(null);
  const cache = useRef(new Map<string, DayEntry>());
  const clock = useRef(startHour);
  const slotRef = useRef(startHour);
  const framesRef = useRef<DayFrame[]>([]);
  const frameRef = useRef<SceneFrame>({ hour: startHour, front: 0, rear: 0 });

  const day = DAYS[dayIndex];

  /** Moves the playhead. The scene reads `frameRef` each frame; React re-renders per 15-min slot. */
  const setClock = useCallback((hour: number, force = false) => {
    clock.current = hour;
    const f = interpolate(framesRef.current, hour);
    frameRef.current = { hour, front: f.front, rear: f.rear };
    const s = Math.round(hour * 4) / 4;
    if (force || s !== slotRef.current) {
      slotRef.current = s;
      setSlot(s);
    }
  }, []);

  // Load the selected test day (cached; synthetic and clearly labelled if the API is down).
  useEffect(() => {
    let active = true;
    const apply = (entry: DayEntry) => {
      if (!active) return;
      framesRef.current = entry.frames;
      setFrames(entry.frames);
      setSource(entry.source);
      const first = entry.frames[0]?.hour ?? 5.5;
      const last = entry.frames[entry.frames.length - 1]?.hour ?? 17.5;
      setClock(Math.min(Math.max(clock.current, first), last), true);
    };
    const cached = cache.current.get(day.date);
    if (cached) {
      apply(cached);
    } else {
      setSource("loading");
      api
        .predictions(day.date, day.date, "15m")
        .then((r) => {
          const parsed = toFrames(r.items);
          const entry: DayEntry =
            parsed.length >= 8 ? { frames: parsed, source: "api" } : { frames: syntheticDay(), source: "illustrative" };
          if (entry.source === "api") cache.current.set(day.date, entry);
          apply(entry);
        })
        .catch(() => apply({ frames: syntheticDay(), source: "illustrative" }));
    }
    return () => {
      active = false;
    };
  }, [day.date, setClock]);

  // Pause playback when the card is off screen.
  useEffect(() => {
    const el = cardRef.current;
    if (!el || typeof IntersectionObserver === "undefined") return;
    const io = new IntersectionObserver((entries) => setInView(entries.some((e) => e.isIntersecting)));
    io.observe(el);
    return () => io.disconnect();
  }, []);

  useEffect(() => {
    if (reducedMotion) setPlaying(false);
  }, [reducedMotion]);

  // Playback clock.
  useEffect(() => {
    if (!playing || !inView || frames.length < 2) return;
    const first = frames[0].hour;
    const last = frames[frames.length - 1].hour;
    let raf = 0;
    let prev = performance.now();
    const tick = (now: number) => {
      const dt = Math.min(0.1, (now - prev) / 1000);
      prev = now;
      let h = clock.current + dt * HOURS_PER_SECOND;
      if (h > last) h = first;
      setClock(h);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, inView, frames, setClock]);

  const rec = useMemo(() => nearest(frames, slot), [frames, slot]);
  const firstHour = frames[0]?.hour ?? 5.5;
  const lastHour = frames[frames.length - 1]?.hour ?? 17.5;
  const maxFront = useMemo(() => Math.max(1100, ...frames.map((f) => f.front)), [frames]);
  const tilt = trackerDegrees(slot, day.dayOfYear);
  const tiltText = Math.abs(tilt) < 1 ? "Tracker level" : `Tracker ${Math.abs(Math.round(tilt))}° ${tilt > 0 ? "east" : "west"}`;

  const statusText = outage
    ? "Rear sensor offline. RF virtual sensor feeds Model C."
    : "Rear sensor online. Model B uses the measured rear irradiance.";
  const sceneLabel = `3D view of the bifacial tracker row at ${formatClock(slot)} MST on ${day.label}. ${statusText}`;

  const fallback = (
    <div className="schem-fallback">
      <SchematicSvg outage={outage} />
    </div>
  );

  return (
    <div className="hero-visual-card schem-card" ref={cardRef}>
      <div className="hero-visual-top">
        <div>
          <div className="hero-visual-title">Live system schematic</div>
          <div className="hero-visual-sub">
            {source === "illustrative" ? (
              <span className="schem-flag">Illustrative values · API offline</span>
            ) : (
              <>Test-set replay · {day.display} · 15-min data</>
            )}
          </div>
        </div>
        <div className="mode-toggle" role="group" aria-label="Rear sensor state">
          <button type="button" aria-pressed={!outage} onClick={() => setOutage(false)}>
            Normal
          </button>
          <button type="button" className="is-outage" aria-pressed={outage} onClick={() => setOutage(true)}>
            Rear Outage
          </button>
        </div>
      </div>

      <div className="schem-stage" data-outage={outage || undefined}>
        <div className="schem-viewport" role="img" aria-label={sceneLabel}>
          {use3d ? (
            <SceneBoundary fallback={fallback} onError={() => setUse3d(false)}>
              <Suspense fallback={<div className="schem-loading">Loading 3D scene…</div>}>
                <Scene3DCanvas
                  outage={outage}
                  dayOfYear={day.dayOfYear}
                  reducedMotion={reducedMotion}
                  frameRef={frameRef}
                  resetToken={resetToken}
                  onInteract={() => setInteracted(true)}
                  onFail={() => setUse3d(false)}
                />
              </Suspense>
            </SceneBoundary>
          ) : (
            fallback
          )}
        </div>

        <p className="schem-status" aria-live="polite">
          <span className="schem-status-dot" aria-hidden="true" />
          {outage ? (
            <>
              <strong>Rear sensor offline</strong>
              <span className="schem-status-sub">RF virtual sensor → Model C</span>
            </>
          ) : (
            <>
              <strong>Rear sensor online</strong>
              <span className="schem-status-sub">Measured rear → Model B</span>
            </>
          )}
        </p>

        {use3d && (
          <div className="schem-view-ctrl">
            {interacted ? (
              <button
                type="button"
                className="schem-icon-btn"
                onClick={() => {
                  setResetToken((t) => t + 1);
                  setInteracted(false);
                }}
                aria-label="Reset camera view"
                title="Reset view"
              >
                <RotateCcw size={14} aria-hidden="true" />
                <span>Reset view</span>
              </button>
            ) : (
              <span className="schem-hint">Drag to rotate</span>
            )}
          </div>
        )}
      </div>

      <ul className="schem-legend" aria-label="Legend">
        <li>
          <span className="schem-key schem-key-dot" style={{ background: "#fbbf24" }} aria-hidden="true" />
          Direct sun on front
        </li>
        <li>
          <span className="schem-key schem-key-dot" style={{ background: "#cbd5e1" }} aria-hidden="true" />
          Ground-reflected on rear
        </li>
        {outage ? (
          <>
            <li>
              <span className="schem-key schem-key-line" style={{ background: "#2dd4bf" }} aria-hidden="true" />
              Virtual-sensor data
            </li>
            <li>
              <span className="schem-key schem-key-line is-dashed" style={{ color: "#f87171" }} aria-hidden="true" />
              Lost rear link
            </li>
          </>
        ) : (
          <li>
            <span className="schem-key schem-key-line" style={{ background: "#60a5fa" }} aria-hidden="true" />
            Measured rear data
          </li>
        )}
      </ul>

      <dl className="schem-readouts" data-outage={outage || undefined}>
        <div className="schem-readout">
          <dt>Front POA</dt>
          <dd>
            <span className="schem-value">{rec ? fmt0(rec.front) : "—"}</span>
            <span className="schem-unit">W/m²</span>
          </dd>
          <dd className="schem-note">{tiltText}</dd>
        </div>
        <div className="schem-readout">
          <dt>Rear irradiance</dt>
          <dd>
            <span className="schem-value">{rec ? fmt0(outage ? rec.rearHat : rec.rear) : "—"}</span>
            <span className="schem-unit">W/m²</span>
          </dd>
          <dd className="schem-note">
            <span className={`schem-tag ${outage ? "is-virtual" : "is-measured"}`}>{outage ? "RF estimate" : "Measured"}</span>
            {rec ? (outage ? `withheld ${fmt0(rec.rear)} · Δ ${signed(rec.rearHat - rec.rear)}` : "rear pyranometer") : "—"}
          </dd>
        </div>
        <div className="schem-readout">
          <dt>DC power</dt>
          <dd>
            <span className="schem-value">{rec ? fmt2(outage ? rec.pC : rec.pB) : "—"}</span>
            <span className="schem-unit">kW</span>
          </dd>
          <dd className="schem-note">
            <span className={`schem-tag ${outage ? "is-virtual" : "is-measured"}`}>{outage ? "Model C" : "Model B"}</span>
            {rec
              ? outage
                ? `90% band ${fmt2(rec.lo)}–${fmt2(rec.hi)} · measured ${fmt2(rec.dc)} (${
                    rec.dc >= rec.lo && rec.dc <= rec.hi ? "inside" : "outside"
                  })`
                : `measured ${fmt2(rec.dc)} kW`
              : "—"}
          </dd>
        </div>
      </dl>

      <div className="schem-timeline">
        <button
          type="button"
          className="schem-play"
          onClick={() => setPlaying((p) => !p)}
          aria-label={playing ? "Pause day replay" : "Play day replay"}
          disabled={frames.length < 2}
        >
          {playing ? <Pause size={15} aria-hidden="true" /> : <Play size={15} aria-hidden="true" />}
        </button>
        <output className="schem-clock" aria-label="Replay time">
          {formatClock(slot)}
          <span>MST</span>
        </output>
        <div className="schem-scrub">
          <svg className="schem-bars" viewBox={`0 0 ${Math.max(1, frames.length)} 20`} preserveAspectRatio="none" aria-hidden="true">
            {frames.map((f, i) => (
              <rect
                key={f.hour}
                x={i + 0.14}
                width={0.72}
                y={20 - (f.front / maxFront) * 20}
                height={(f.front / maxFront) * 20}
                className={rec && f.hour === rec.hour ? "is-current" : undefined}
              />
            ))}
          </svg>
          <input
            type="range"
            min={firstHour}
            max={lastHour}
            step={0.25}
            value={Math.min(Math.max(slot, firstHour), lastHour)}
            onChange={(e) => setClock(Number(e.target.value), true)}
            aria-label="Time of day"
            aria-valuetext={`${formatClock(slot)} MST`}
            disabled={frames.length < 2}
          />
        </div>
      </div>

      <div className="schem-dayrow">
        <span id="schem-day-label">Test day</span>
        <div className="segmented schem-days" role="group" aria-labelledby="schem-day-label">
          {DAYS.map((d, i) => (
            <button key={d.date} type="button" aria-pressed={i === dayIndex} onClick={() => setDayIndex(i)}>
              {d.short}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
