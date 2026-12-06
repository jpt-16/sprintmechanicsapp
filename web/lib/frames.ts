/** Illustration only: one true ground contact, seen at different frame rates. */
export const TRUE_TD_S = 0.06;
export const TRUE_TO_S = 0.158;          // 98 ms on the ground
export const WINDOW_S = 0.25;
export const RATES = [30, 60, 120, 240] as const;

export function contactAt(fps: number) {
  const td = Math.round(TRUE_TD_S * fps), to = Math.round(TRUE_TO_S * fps);
  const frameMs = 1000 / fps;
  return { td, to, frames: to - td, frameMs, measuredMs: ((to - td) / fps) * 1000, edgeMs: frameMs, ticks: Math.floor(WINDOW_S * fps) + 1 };
}
