import type { Point, Result, Step } from "./types";

export const YD = 0.9144;
export const DISTANCES = [
  { label: "5 yd", m: 5 * YD }, { label: "10 yd", m: 10 * YD }, { label: "10 m", m: 10 },
];

/** Marker position (fractions of the displayed image) to pixels of the ORIGINAL video frame. */
export function toVideoPx(p: Point, width: number, height: number): [number, number] {
  return [Math.round(p.fx * width), Math.round(p.fy * height)];
}

/** Pointer position inside a rect to a clamped fraction. */
export function pointInRect(clientX: number, clientY: number, r: { left: number; top: number; width: number; height: number }): Point {
  const c = (v: number) => Math.max(0, Math.min(1, v));
  return { fx: c((clientX - r.left) / r.width), fy: c((clientY - r.top) / r.height) };
}

/** Client-side mirror of the server's checks, so the person sees the problem before they wait. */
export function calibrationProblem(a: Point, b: Point, w: number, h: number): string | null {
  const dx = Math.abs(a.fx - b.fx) * w, dy = Math.abs(a.fy - b.fy) * h;
  if (dx < 0.1 * w) return "The cones are too close together in the picture to set the scale.";
  if (dy > 0.15 * dx) return "Mark the base of each cone, on the same line of the lane.";
  return null;
}

export type Metric = { key: string; label: string; value: string; unit: string; note: string; avail: boolean; sd?: string; n?: number };

const f = (v: number, d: number) => v.toFixed(d);

/** Rows for the run summary. A metric the server withheld shows as unavailable, never as zero. */
export function metricRows(res: Result): Metric[] {
  const s = res.summary;
  const full = s.mode === "full";
  const mk = (key: string, label: string, stat: { mean: number; sd: number; n: number } | null | undefined,
              scale: number, d: number, unit: string, note: string, timing: boolean): Metric => {
    if (!stat || (timing && !full)) return { key, label, value: "—", unit: "", note: timing && !full ? `Needs 120 fps or higher` : "Not available", avail: false };
    return { key, label, value: f(stat.mean * scale, d), unit, note, avail: true, sd: f(stat.sd * scale, d), n: stat.n };
  };
  const rows = [
    mk("step_freq_hz", "Step frequency", s.step_freq_hz, 1, 2, "steps/s", "Average over the run", false),
    mk("step_length_m", "Step length", s.step_length_m, 1, 2, "m", "Average over the run", false),
    mk("trunk_lean_td_deg", "Trunk lean", s.trunk_lean_td_deg, 1, 0, "deg", "At touchdown, average", false),
    mk("gct_s", "Ground contact time", s.gct_s, 1000, 0, "ms", "Each step", true),
    mk("flight_before_s", "Flight time", s.flight_before_s, 1000, 0, "ms", "Each step", true),
    mk("overstride_m", "Foot ahead of hips", s.overstride_m, 100, 0, "cm", "At touchdown", true),
    mk("shin_angle_td_deg", "Shin angle at touchdown", s.shin_angle_td_deg, 1, 0, "deg", "90 is vertical", true),
  ];
  const asym = s.gct_asymmetry_pct;
  rows.push(full && typeof asym === "number"
    ? { key: "gct_asymmetry_pct", label: "Left and right balance", value: f(asym, 0), unit: "% apart", note: "Contact time", avail: true }
    : { key: "gct_asymmetry_pct", label: "Left and right balance", value: "—", unit: "", note: full ? "Not enough steps on each side" : "Needs 120 fps or higher", avail: false });
  return rows;
}

export type Stance = { x: number; w: number; bx: number; bw: number; row: 0 | 1; side: "L" | "R" };
export const STRIP_W = 320;

/** One second of contacts on a ruler with one tick per frame. Pale edges are +-1 frame. */
export function stripGeometry(steps: Step[], fps: number) {
  if (!steps.length || !(fps > 0)) return { ticks: [] as number[], stances: [] as Stance[], t0: 0 };
  const t0 = steps[0].touchdown_frame / fps;
  const frames = Math.round(fps);
  const ticks = Array.from({ length: frames + 1 }, (_, i) => (i / frames) * STRIP_W);
  const e = STRIP_W / fps;
  const stances = steps
    .map((s) => ({ a: s.touchdown_frame / fps - t0, b: s.toe_off_frame / fps - t0, side: s.side }))
    .filter((s) => s.a < 1)
    .map((s, i): Stance => {
      const x = s.a * STRIP_W, w = Math.min(1, s.b) * STRIP_W - x;
      return { x, w, bx: x - e, bw: w + 2 * e, row: (i % 2) as 0 | 1, side: s.side };
    });
  return { ticks, stances, t0 };
}

export const LABELS: Record<string, string> = {
  not_side_on: "The athlete is not filmed side-on.",
  angled_view: "The camera angle looks diagonal, not side-on.",
  athlete_not_found: "No athlete was found in the clip.",
  athlete_too_small: "The athlete is too small in the frame.",
  athlete_small: "The athlete is fairly small in the frame; step it closer if you can.",
};

const FMT: Record<string, [label: string, scale: number, d: number, unit: string]> = {
  gct_s: ["Ground contact time", 1000, 0, "ms"], flight_before_s: ["Flight time", 1000, 0, "ms"], step_freq_hz: ["Step frequency", 1, 2, "steps/s"],
  step_length_m: ["Step length", 1, 2, "m"], stride_length_m: ["Stride length", 1, 2, "m"], shin_angle_td_deg: ["Shin angle at touchdown", 1, 0, "deg"],
  shin_angle_to_deg: ["Shin angle at toe-off", 1, 0, "deg"], overstride_m: ["Foot ahead of hips", 100, 0, "cm"], overstride_pct_leg: ["Foot ahead of hips", 1, 0, "% of leg"],
  trunk_lean_td_deg: ["Trunk lean", 1, 0, "deg"],
};
/** A stored value (seconds, metres, degrees) shown the way the results screen shows it. */
export function fmtMetric(key: string, v: number | null | undefined): { label: string; text: string } {
  const f = FMT[key];
  if (!f || v == null) return { label: key, text: "not measured" };
  return { label: f[0], text: `${(v * f[1]).toFixed(f[2])} ${f[3]}` };
}
