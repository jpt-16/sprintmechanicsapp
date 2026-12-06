"use client";
import { useEffect, useRef, useState } from "react";
import { RATES, WINDOW_S, contactAt } from "@/lib/frames";

const W = 520, H = 150, PAD = 8;

export default function FrameRuler() {
  const [fps, setFps] = useState<number>(30);
  const touched = useRef(false);

  // The page's one orchestrated moment: step from 30 to 240 fps once, unless the person takes over.
  useEffect(() => {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) { setFps(240); return; }
    const timers = [60, 120, 240].map((r, i) => setTimeout(() => { if (!touched.current) setFps(r); }, 1300 + i * 750));
    return () => timers.forEach(clearTimeout);
  }, []);

  const c = contactAt(fps);
  const x = (f: number) => PAD + (f / fps / WINDOW_S) * (W - 2 * PAD);
  const e = (W - 2 * PAD) / (WINDOW_S * fps);
  const ticks = Array.from({ length: c.ticks }, (_, i) => i);
  const coarse = fps <= 60;

  return <figure className="ruler" aria-label="The same ground contact filmed at four frame rates">
    <div role="radiogroup" aria-label="Frame rate" className="rates">
      {RATES.map((r) => <button key={r} role="radio" aria-checked={fps === r} onClick={() => { touched.current = true; setFps(r); }}>{r}<span> fps</span></button>)}
    </div>
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`One foot contact on a ruler with a tick for every frame at ${fps} frames per second. The contact is ${c.frames} frames long.`}>
      <g stroke="#9AA9B7" strokeWidth={fps > 120 ? 0.8 : 1.4}>
        {ticks.map((f) => <line key={f} x1={x(f)} x2={x(f)} y1={84} y2={fps > 120 ? 98 : 104} />)}
      </g>
      <rect className="edge" x={x(c.td) - e} y={30} width={x(c.to) - x(c.td) + 2 * e} height={46} fill="#1F63D6" opacity=".2" />
      <rect className="body" x={x(c.td)} y={30} width={x(c.to) - x(c.td)} height={46} fill="#1F63D6" />
      <text x={PAD} y={132} fontSize="12" fill="#4B5B6B">0 ms</text>
      <text x={W - PAD} y={132} fontSize="12" fill="#4B5B6B" textAnchor="end">{Math.round(WINDOW_S * 1000)} ms</text>
      <text x={(x(c.td) + x(c.to)) / 2} y={58} fontSize="15" fontWeight="700" fill="#fff" textAnchor="middle">{c.frames} {c.frames === 1 ? "frame" : "frames"}</text>
    </svg>
    <dl className="read">
      <div><dt>Each frame is</dt><dd>{c.frameMs.toFixed(c.frameMs < 10 ? 1 : 0)} ms</dd></div>
      <div><dt>Contact reads as</dt><dd>{coarse ? "not reliable" : `${Math.round(c.measuredMs)} ms`}</dd></div>
      <div><dt>Each edge could be off by</dt><dd>{c.edgeMs.toFixed(c.edgeMs < 10 ? 1 : 0)} ms</dd></div>
    </dl>
    <figcaption>{coarse
      ? "The pale edges cover as much as the contact itself. SpeedLens shows step frequency and length at this speed, and withholds contact time."
      : "The pale edges are a small part of the contact, so contact time can be reported."} Illustration of one 98 ms contact, not real data.</figcaption>
  </figure>;
}
