/* Solar geometry for the NREL BEST field (Golden, CO). No three.js imports, so the
   main bundle can use it without pulling in the 3D chunk. */

export const D2R = Math.PI / 180;
const SITE_LAT = 39.74 * D2R;
/* Local mean time (MST, no DST). Longitude 105.18 W adds ~0.7 min; the early-July
   equation of time adds ~4 min. */
const SOLAR_NOON_MST = 12.08;
export const TRACK_LIMIT_DEG = 52;

/** Sun direction as east / north / up unit components at a decimal MST hour. */
export function sunVector(hour: number, dayOfYear: number) {
  const decl = 23.44 * D2R * Math.sin((2 * Math.PI * (284 + dayOfYear)) / 365);
  const h = (hour - SOLAR_NOON_MST) * 15 * D2R;
  const up = Math.sin(SITE_LAT) * Math.sin(decl) + Math.cos(SITE_LAT) * Math.cos(decl) * Math.cos(h);
  const east = -Math.cos(decl) * Math.sin(h);
  const north = Math.sin(decl) * Math.cos(SITE_LAT) - Math.cos(decl) * Math.sin(SITE_LAT) * Math.cos(h);
  return { east, north, up };
}

/**
 * Ideal rotation of a north–south single-axis tracker, in radians (positive = facing east),
 * before the mechanical limit. `up` is the sine of the solar elevation.
 */
export function trackingAngle(hour: number, dayOfYear: number) {
  const s = sunVector(hour, dayOfYear);
  return { angle: Math.atan2(s.east, Math.max(1e-3, s.up)), up: s.up };
}

/** Tracker rotation after the mechanical limit, in degrees, for display. */
export function trackerDegrees(hour: number, dayOfYear: number) {
  const { angle } = trackingAngle(hour, dayOfYear);
  const deg = angle / D2R;
  return Math.max(-TRACK_LIMIT_DEG, Math.min(TRACK_LIMIT_DEG, deg));
}
