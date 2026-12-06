"use client";
import { useEffect, useRef, useState } from "react";
import { deleteClip, explainRun, frameUrl, getJob, startAnalysis, uploadClip } from "@/lib/api";
import { DISTANCES, LABELS, fmtMetric, STRIP_W, calibrationProblem, metricRows, pointInRect, stripGeometry, toVideoPx, type Metric } from "@/lib/logic";
import type { Advice, AdviceItem, ClipReport, Issue, Job, Moment, Point, Result } from "@/lib/types";

const tone = (sev: string) => (sev === "reject" ? "var(--bad)" : sev === "warn" ? "var(--warn)" : "var(--ok)");

/* ---------- 1. choose and check ---------- */
export function Upload({ onChecked, onBack }: { onChecked: (id: string, r: ClipReport) => void; onBack: () => void }) {
  const [prog, setProg] = useState<number | null>(null);
  const [err, setErr] = useState<string | null>(null);
  async function pick(f: File | undefined) {
    if (!f) return;
    setErr(null); setProg(0);
    try { const { id, report } = await uploadClip(f, setProg); onChecked(id, report); }
    catch (e) { setErr((e as Error).message); setProg(null); }
  }
  return <>
    <button className="link" onClick={onBack}>Film guide</button>
    <h1>Choose a clip</h1>
    <p>The clip is checked as soon as it uploads: frame rate, steadiness and picture quality.</p>
    <label className="btn" style={{ cursor: "pointer", marginTop: 8 }}>
      {prog === null ? "Choose a video" : `Uploading ${Math.round(prog * 100)}%`}
      <input type="file" accept="video/*" hidden disabled={prog !== null} onChange={(e) => pick(e.target.files?.[0])} />
    </label>
    {prog !== null && <div className="prog" role="progressbar" aria-valuenow={Math.round(prog * 100)}><div style={{ width: `${prog * 100}%` }} /></div>}
    {err && <div className="note bad" role="alert">{err}</div>}
    <p style={{ marginTop: 16, fontSize: 14 }}>On iPhone, a clip picked from Photos can be converted by Safari and lose its slow-motion frame rate. If the check reports a low frame rate for a clip you filmed in Slo-mo, send the original with AirDrop or save it to Files, then choose it from there.</p>
  </>;
}

export function Check({ report, onContinue, onAgain }: { report: ClipReport; onContinue: () => void; onAgain: () => void }) {
  const fps = report.measured_fps;
  const rejected = report.level === "reject";
  return <>
    <h1>Check your clip</h1>
    <p>{fps ? `${fps.toFixed(0)} fps measured from the file's timestamps.` : "Frame rate could not be measured."}</p>
    <div className="card">
      {report.issues.length === 0 && <div className="row"><Dot c="var(--ok)" /><div><b>No problems found</b></div></div>}
      {report.issues.map((i: Issue) => <div className="row" key={i.code}><Dot c={tone(i.severity)} /><div><b style={{ display: "block" }}>{i.code.replace(/_/g, " ")}</b><span style={{ color: "var(--mute)", fontSize: 15 }}>{i.message}</span></div></div>)}
    </div>
    {report.level === "summary" && <div className="note"><b style={{ display: "block", marginBottom: 4 }}>Contact times can't be measured at this frame rate</b>
      You can still get step frequency, step length and trunk lean averaged over the run.</div>}
    {rejected
      ? <><div className="note bad" role="alert">This clip can't be analysed. Film it again following the guide.</div><button className="btn" onClick={onAgain}>Film guide</button></>
      : <><button className="btn" onClick={onContinue}>{report.level === "summary" ? "Continue with run summary only" : "Continue"}</button>
          {report.level === "summary" && <button className="btn ghost" onClick={onAgain}>Film again at 240 fps</button>}</>}
  </>;
}
const Dot = ({ c }: { c: string }) => <svg width="22" height="22" viewBox="0 0 22 22" aria-hidden style={{ flex: "none", marginTop: 1 }}><circle cx="11" cy="11" r="10" fill={c} /></svg>;

/* ---------- 2. mark cones ---------- */
export function Calibrate({ id, report, onStart, onBack }: { id: string; report: ClipReport; onStart: (a: Point, b: Point, dist: number) => Promise<void>; onBack: () => void }) {
  const [frame, setFrame] = useState(0);
  const [a, setA] = useState<Point>({ fx: 0.25, fy: 0.75 });
  const [b, setB] = useState<Point>({ fx: 0.75, fy: 0.75 });
  const [d, setD] = useState(0);
  const [custom, setCustom] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const box = useRef<HTMLDivElement>(null);
  const drag = useRef<"a" | "b" | null>(null);
  const meters = d >= 0 ? DISTANCES[d].m : parseFloat(custom);
  const problem = calibrationProblem(a, b, report.width, report.height) ?? (!(meters >= 0.5 && meters <= 100) ? "Enter the distance between the cones in metres." : null);
  const move = (e: React.PointerEvent) => { if (drag.current && box.current) (drag.current === "a" ? setA : setB)(pointInRect(e.clientX, e.clientY, box.current.getBoundingClientRect())); };
  const pin = (k: "a" | "b", p: Point) => <div className="pin" role="slider" tabIndex={0} aria-label={`Cone ${k === "a" ? "one" : "two"} marker`} style={{ left: `${p.fx * 100}%`, top: `${p.fy * 100}%` }}
    onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); drag.current = k; }} onPointerUp={() => (drag.current = null)}
    onKeyDown={(e) => { const s = e.shiftKey ? 0.05 : 0.01, set = k === "a" ? setA : setB, cur = k === "a" ? a : b;
      const dx = e.key === "ArrowRight" ? s : e.key === "ArrowLeft" ? -s : 0, dy = e.key === "ArrowDown" ? s : e.key === "ArrowUp" ? -s : 0;
      if (dx || dy) { e.preventDefault(); set({ fx: Math.max(0, Math.min(1, cur.fx + dx)), fy: Math.max(0, Math.min(1, cur.fy + dy)) }); } }}><i /></div>;
  async function go() {
    setBusy(true); setErr(null);
    try { await onStart(a, b, meters); } catch (e) { setErr((e as Error).message); setBusy(false); }
  }
  return <>
    <button className="link" onClick={onBack}>Check your clip</button>
    <h1>Mark the two cones</h1>
    <p>Drag each marker to the base of a cone, then say how far apart the cones are.</p>
    <div className="frame" ref={box} onPointerMove={move}>
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={frameUrl(id, frame)} alt="A frame from your clip" draggable={false} />
      <svg style={{ position: "absolute", inset: 0, width: "100%", height: "100%", pointerEvents: "none" }} viewBox="0 0 1 1" preserveAspectRatio="none">
        <line x1={a.fx} y1={a.fy} x2={b.fx} y2={b.fy} stroke="#F26B21" strokeWidth="0.006" vectorEffect="non-scaling-stroke" style={{ strokeWidth: 2 }} strokeDasharray="0.02 0.015" />
      </svg>
      {pin("a", a)}{pin("b", b)}
    </div>
    {report.n_frames > 1 && <label style={{ display: "block", marginTop: 10, fontSize: 14, color: "var(--mute)" }}>Frame
      <input type="range" min={0} max={report.n_frames - 1} value={frame} onChange={(e) => setFrame(+e.target.value)} style={{ width: "100%" }} aria-label="Choose a frame" /></label>}
    <div className="seg" role="radiogroup" aria-label="Distance between the cones">
      {DISTANCES.map((x, i) => <button key={x.label} role="radio" aria-checked={d === i} onClick={() => setD(i)}>{x.label}<br /><span style={{ fontWeight: 400, fontSize: 13, color: "var(--mute)" }}>{x.m.toFixed(2)} m</span></button>)}
      <button role="radio" aria-checked={d === -1} onClick={() => setD(-1)}>Other</button>
    </div>
    {d === -1 && <input inputMode="decimal" aria-label="Distance in metres" placeholder="Distance in metres" value={custom} onChange={(e) => setCustom(e.target.value)} style={{ width: "100%", minHeight: 48, marginTop: 10, borderRadius: 12, border: "1px solid var(--line)", padding: "0 12px" }} />}
    <p style={{ marginTop: 12, fontSize: 14 }}>The cones must sit in the running lane. Cones placed nearer the camera give the wrong scale.</p>
    {problem && <div className="note" role="status">{problem}</div>}
    {err && <div className="note bad" role="alert">{err}</div>}
    <button className="btn" disabled={!!problem || busy} onClick={go}>{busy ? "Starting" : "Analyze run"}</button>
  </>;
}

/* ---------- 3. wait, then results ---------- */
export function Running({ job }: { job: Job | null }) {
  return <><h1>Analyzing</h1><p aria-live="polite">{job?.stage === "pose" ? "Finding the athlete's joints in every frame. This takes a minute or two." : job?.stage === "analysis" ? "Measuring each step." : "Waiting to start."}</p><div className="prog"><div style={{ width: job?.stage === "analysis" ? "85%" : job?.stage === "pose" ? "45%" : "10%" }} /></div></>;
}

export function Rejected({ job, onAgain }: { job: Job; onAgain: () => void }) {
  const issues = job.quality?.pose?.issues ?? [];
  return <><h1>Can't analyze this clip</h1>
    <div className="card" style={{ marginTop: 12 }}>{issues.map((i) => <div className="row" key={i.code}><Dot c="var(--bad)" /><span>{LABELS[i.code] ?? i.message}</span></div>)}
      {!issues.length && <div className="row">The clip didn't pass the picture check.</div>}</div>
    <button className="btn" onClick={onAgain}>Film guide</button></>;
}

export function Failed({ message, onAgain }: { message: string; onAgain: () => void }) {
  return <><h1>Something went wrong</h1><div className="note bad" role="alert">{message}</div><button className="btn" onClick={onAgain}>Try another clip</button></>;
}

export function Results({ id, res, onDone }: { id: string; res: Result; onDone: () => void }) {
  const [open, setOpen] = useState<Metric | null>(null);
  const rows = metricRows(res), full = res.mode === "full";
  const g = stripGeometry(res.steps, res.fps), frameMs = 1000 / res.fps;
  const total = res.steps.length;
  return <>
    <h1>{full ? "Run analysis" : "Run summary"}</h1>
    <div style={{ padding: "10px 14px", borderRadius: 12, background: "#E6EDF3", fontSize: 14, color: "#2B3A48" }}>Accuracy has not yet been validated against hand-labelled footage. Treat these numbers as estimates. {total} steps found at {res.fps.toFixed(0)} fps.</div>
    {res.warnings.map((w, i) => <div className="note" key={i}>{w}</div>)}

    {g.stances.length > 0 && <div className="card" style={{ marginTop: 16, padding: "14px 14px 12px" }}>
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 8 }}><b>Contacts in one second</b><span style={{ fontSize: 13, color: "var(--mute)" }}>{res.fps.toFixed(0)} fps</span></div>
      <svg viewBox={`0 0 ${STRIP_W} 86`} width="100%" role="img" aria-label="Foot contacts drawn on a ruler with one tick per video frame" style={{ display: "block" }}>
        <path d={g.ticks.map((x) => `M${x.toFixed(2)} 40v10`).join("")} stroke="#9AA9B7" strokeWidth={res.fps < 100 ? 1.2 : 0.4} fill="none" />
        {g.stances.map((s, i) => { const y = s.row ? 46 : 10, fill = s.side === "L" ? "#1F63D6" : "#F26B21";
          return <g key={i}><rect x={s.bx} y={y} width={s.bw} height={26} fill={fill} opacity=".22" /><rect x={s.x} y={y} width={s.w} height={26} fill={fill} opacity={full ? 0.9 : 0.35} /></g>; })}
        <text x="0" y="82" fontSize="11" fill="#4B5B6B">0 s</text><text x={STRIP_W} y="82" textAnchor="end" fontSize="11" fill="#4B5B6B">1 s</text>
      </svg>
      <div style={{ display: "flex", gap: 16, fontSize: 13, color: "var(--mute)", marginTop: 4 }}><span><b style={{ color: "#1F63D6" }}>■</b> Left foot</span><span><b style={{ color: "#F26B21" }}>■</b> Right foot</span><span>Pale edges: ±1 frame</span></div>
      <p style={{ margin: "8px 0 0", fontSize: 14, color: "#2B3A48" }}>{full ? `Each tick is ${frameMs.toFixed(0)} ms. The pale edges are a small part of a contact, so contact time can be reported.` : `Each tick is ${frameMs.toFixed(0)} ms and a contact is only a few ticks long, so contact time is not reported.`}</p>
    </div>}

    <h2>Run summary</h2>
    <div className="card">{rows.map((m) => <button className="metric" key={m.key} onClick={() => setOpen(m)} aria-haspopup="dialog">
      <span style={{ flex: 1 }}><b style={{ display: "block", color: m.avail ? "var(--ink)" : "#6B7B8B" }}>{m.label}</b><span style={{ fontSize: 13, color: "var(--mute)" }}>{m.note}</span></span>
      <span className="num" style={{ color: m.avail ? "var(--ink)" : "#6B7B8B" }}>{m.value}<span style={{ fontSize: 13, fontWeight: 500, color: "var(--mute)" }}> {m.unit}</span></span></button>)}</div>

    <Breakdown id={id} res={res} />
    <p style={{ margin: "18px 0 0", fontSize: 13 }}>{res.disclaimer}</p>
    <button className="btn ghost" onClick={onDone}>Analyze another clip</button>

    {open && <><div className="scrim" onClick={() => setOpen(null)} />
      <div className="sheet" role="dialog" aria-modal="true" aria-label={open.label}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}><h2 style={{ margin: 0 }}>{open.label}</h2><button className="link" onClick={() => setOpen(null)}>Done</button></div>
        <div className="card" style={{ marginTop: 12 }}>
          {[["Value", open.avail ? `${open.value} ${open.unit}` : "Not available"],
            ...(open.avail && open.sd ? [["Spread between steps (1 SD)", `${open.sd} ${open.unit}`], ["Steps used", String(open.n)]] : []),
            ["Clip frame rate", `${res.fps.toFixed(0)} fps (${frameMs.toFixed(1)} ms a frame)`], ["Compared with hand labels", "Not yet"]]
            .map(([k, v]) => <div className="row" key={k} style={{ justifyContent: "space-between" }}><span style={{ color: "var(--mute)" }}>{k}</span><b>{v}</b></div>)}
        </div>
        {!open.avail && <p style={{ marginTop: 12, fontSize: 14 }}>This clip is too coarse to measure it. Film again at 120 fps or higher.</p>}
      </div></>}
  </>;
}

/* ---------- state machine ---------- */
export type Step = "guide" | "phones" | "upload" | "check" | "calibrate" | "running" | "results" | "rejected" | "failed";
export function useJobPolling(id: string | null, active: boolean, onJob: (j: Job) => void, onError: (m: string) => void) {
  useEffect(() => {
    if (!id || !active) return;
    let stop = false, t: ReturnType<typeof setTimeout>;
    const tick = async () => {
      try {
        const j = await getJob(id);
        if (stop) return;
        onJob(j);
        if (j.status === "queued" || j.status === "running") t = setTimeout(tick, 1500);
      } catch (e) { if (!stop) onError((e as Error).message); }
    };
    tick();
    return () => { stop = true; clearTimeout(t); };
  }, [id, active]); // eslint-disable-line react-hooks/exhaustive-deps
}
export { deleteClip, startAnalysis, toVideoPx };

/* ---------- breakdown: coach-written advice matched to measured moments ---------- */
function Advice({ it }: { it: AdviceItem }) {
  return <div style={{ marginTop: 10, padding: 12, borderRadius: 12, background: "var(--bg)", fontSize: 15 }}>
    <b>{it.title}</b>
    {it.cause && <p style={{ margin: "6px 0 0", color: "#2B3A48" }}><b>Likely cause:</b> {it.cause}</p>}
    {it.cue && <p style={{ margin: "6px 0 0", color: "#2B3A48" }}><b>Cue:</b> {it.cue}</p>}
    {!!it.drills?.length && <ul style={{ margin: "6px 0 0", paddingLeft: 18, color: "#2B3A48" }}>{it.drills.map((d) => <li key={d.name}><b>{d.name}.</b> {d.how}</li>)}</ul>}
    <p style={{ margin: "8px 0 0", fontSize: 12.5 }}>Written by {it.reviewed_by}, reviewed {it.reviewed_on}.</p>
  </div>;
}

function Breakdown({ id, res }: { id: string; res: Result }) {
  const adv: Advice | undefined = res.advice;
  const [sel, setSel] = useState<Moment | null>(null);
  const [ai, setAi] = useState<{ state: "idle" | "busy" | "off" | "none" | "done" | "err"; text?: string }>({ state: "idle" });
  const steps = res.steps, last = steps.length ? steps[steps.length - 1].touchdown_s : 1, first = steps.length ? steps[0].touchdown_s : 0;
  const span = Math.max(last - first, 0.001), flagged = new Map((adv?.moments ?? []).map((m) => [m.step, m]));
  async function summarise() {
    setAi({ state: "busy" });
    try { const r = await explainRun(id); setAi(!r.available ? { state: "off" } : r.summary ? { state: "done", text: r.summary } : { state: "none" }); }
    catch { setAi({ state: "err" }); }
  }
  return <>
    <h2>Breakdown</h2>
    {!adv?.library_items
      ? <div className="card" style={{ padding: 16, fontSize: 15, color: "var(--mute)" }}>No coaching advice has been added yet, so nothing is flagged. Cues and drills appear here only after a coach has written and approved them.</div>
      : <>
        {adv.run.length > 0 && <div className="card" style={{ padding: 16 }}><b>Across the run</b>
          {adv.run.map((r) => <div key={r.id}><p style={{ margin: "8px 0 0", fontSize: 14 }}>{fmtMetric(r.metric, r.value).label}: {fmtMetric(r.metric, r.value).text} on average.</p>{adv.items[r.id] && <Advice it={adv.items[r.id]} />}</div>)}</div>}
        <div className="card" style={{ padding: 16, marginTop: 12 }}>
          <b>Step by step</b>
          <p style={{ margin: "4px 0 10px", fontSize: 14 }}>{flagged.size ? "Tap a highlighted step to see its frame." : "No step matched a coach rule."}</p>
          <div role="group" aria-label="Steps in order" style={{ position: "relative", height: 44 }}>
            <div style={{ position: "absolute", left: 0, right: 0, top: 20, height: 2, background: "var(--line)" }} />
            {steps.map((s) => { const m = flagged.get(s.step), x = ((s.touchdown_s - first) / span) * 100, col = s.side === "L" ? "#1F63D6" : "#F26B21";
              return <button key={s.step} disabled={!m} aria-label={`Step ${s.step}, ${s.side === "L" ? "left" : "right"} foot${m ? ", flagged" : ""}`} onClick={() => m && setSel(m)}
                style={{ position: "absolute", left: `calc(${x}% - 14px)`, top: 6, width: 28, height: 28, borderRadius: "50%", padding: 0, border: m ? "3px solid var(--ink)" : "0", background: col, opacity: m ? 1 : 0.3, cursor: m ? "pointer" : "default" }} />; })}
          </div>
        </div></>}
    {sel && adv && <div className="card" style={{ padding: 16, marginTop: 12 }} aria-live="polite">
      <b>Step {sel.step}, {sel.side === "L" ? "left" : "right"} foot, {sel.time_s.toFixed(2)} s</b>
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={frameUrl(id, sel.frame, 720)} alt={`Frame at touchdown of step ${sel.step}`} style={{ width: "100%", borderRadius: 12, marginTop: 8, display: "block" }} />
      {sel.hits.map((h) => { const f = fmtMetric(h.metric, h.value); return <div key={h.id + h.metric}>
        <p style={{ margin: "10px 0 0", fontSize: 14 }}>{f.label}: <b>{f.text}</b>{h.run_mean != null && <> (run average {fmtMetric(h.metric, h.run_mean).text})</>}</p>
        {adv.items[h.id] && <Advice it={adv.items[h.id]} />}</div>; })}
      <button className="link" onClick={() => setSel(null)}>Close</button>
    </div>}
    <div className="card" style={{ padding: 16, marginTop: 12 }}>
      <b>Plain-language summary</b>
      <p style={{ margin: "4px 0 8px", fontSize: 14 }}>An AI model restates the measurements only. It gives no advice, and the app discards any reply that adds a number it wasn't given.</p>
      {ai.state === "done" ? <p style={{ margin: 0, color: "var(--ink)" }}>{ai.text}</p>
        : <button className="btn ghost" style={{ marginTop: 0 }} disabled={ai.state === "busy"} onClick={summarise}>{ai.state === "busy" ? "Writing" : "Write a summary"}</button>}
      {ai.state === "off" && <p style={{ margin: "8px 0 0", fontSize: 14 }}>The summary isn't switched on for this server.</p>}
      {ai.state === "none" && <p style={{ margin: "8px 0 0", fontSize: 14 }}>The summary didn't pass the accuracy check, so none is shown. The measurements above are unchanged.</p>}
      {ai.state === "err" && <p style={{ margin: "8px 0 0", fontSize: 14 }}>The summary could not be written right now.</p>}
    </div>
  </>;
}
