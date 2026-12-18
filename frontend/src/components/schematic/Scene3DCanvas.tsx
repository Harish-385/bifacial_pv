import { useEffect, useRef } from "react";
import { BifacialScene, type SceneFrame } from "./scene3d";

export interface Scene3DCanvasProps {
  outage: boolean;
  dayOfYear: number;
  reducedMotion: boolean;
  /** Read every animation frame, so playback never re-renders React. */
  frameRef: React.MutableRefObject<SceneFrame>;
  /** Incremented by the parent to animate the camera back to its default view. */
  resetToken: number;
  onInteract: () => void;
  onFail: () => void;
}

/** Owns the WebGL scene. Loaded lazily so three.js stays out of the main bundle. */
export default function Scene3DCanvas({
  outage,
  dayOfYear,
  reducedMotion,
  frameRef,
  resetToken,
  onInteract,
  onFail,
}: Scene3DCanvasProps) {
  const hostRef = useRef<HTMLDivElement>(null);
  const sceneRef = useRef<BifacialScene | null>(null);
  const latest = useRef({ outage, dayOfYear, reducedMotion, onInteract, onFail });
  latest.current = { outage, dayOfYear, reducedMotion, onInteract, onFail };

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    let scene: BifacialScene;
    try {
      scene = new BifacialScene(host, {
        getFrame: () => frameRef.current,
        dayOfYear: latest.current.dayOfYear,
        reducedMotion: latest.current.reducedMotion,
        outage: latest.current.outage,
        onInteract: () => latest.current.onInteract(),
      });
    } catch {
      latest.current.onFail();
      return;
    }
    sceneRef.current = scene;
    return () => {
      scene.dispose();
      sceneRef.current = null;
    };
  }, [frameRef]);

  useEffect(() => {
    sceneRef.current?.setMode(outage);
  }, [outage]);

  useEffect(() => {
    sceneRef.current?.setDayOfYear(dayOfYear);
  }, [dayOfYear]);

  useEffect(() => {
    sceneRef.current?.setReducedMotion(reducedMotion);
  }, [reducedMotion]);

  useEffect(() => {
    if (resetToken > 0) sceneRef.current?.resetView();
  }, [resetToken]);

  return <div ref={hostRef} className="s3d-host" />;
}
