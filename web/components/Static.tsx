// Screens with no live data yet: film guide, phone list, Athletes, Library. Copy follows the design canvas.
export const GUIDE = [
  { title: "Tripod, level, side-on", body: "Place the phone at hip height, square to the lane. No panning." },
  { title: "Two cones in the lane", body: "A known distance apart, such as 5 yards. They set the scale." },
  { title: "Whole body in frame", body: "Head to feet for the entire run, plain background, good light." },
  { title: "Slo-mo at 240 fps", body: "120 fps is the minimum for contact times. 30 fps gives a run summary only." },
];
const PHONES = [
  ["iPhone", "Camera, Slo-mo. Set Record Slo-mo to 1080p at 240 fps in Settings, Camera. Send the original file by AirDrop or Files, not a copy from Messages."],
  ["Samsung Galaxy", "Camera, More, Slow motion. Frame rate depends on the model."],
  ["Google Pixel", "Camera, Video, Slow motion. Frame rate depends on the model."],
  ["Other Android", "Look for a slow-motion mode in the camera app, then check the clip."],
];

export function Guide({ onStart, onPhones }: { onStart: () => void; onPhones: () => void }) {
  return <>
    <h1 style={{ fontSize: 34 }}>Film a sprint</h1>
    <p>Side-on, steady and in slow motion. Five minutes of setup decides how good the numbers are.</p>
    <ol style={{ listStyle: "none", margin: "20px 0 0", padding: 0, display: "flex", flexDirection: "column", gap: 14 }}>
      {GUIDE.map((g, i) => <li key={i} style={{ display: "flex", gap: 14, alignItems: "flex-start" }}>
        <span aria-hidden style={{ flex: "none", width: 28, height: 28, borderRadius: "50%", background: "var(--ink)", color: "#fff", display: "flex", alignItems: "center", justifyContent: "center", fontWeight: 700, fontSize: 14 }}>{i + 1}</span>
        <span><b style={{ display: "block" }}>{g.title}</b><span style={{ color: "var(--mute)", fontSize: 15 }}>{g.body}</span></span>
      </li>)}
    </ol>
    <button className="btn" style={{ marginTop: 26 }} onClick={onStart}>Choose a clip</button>
    <button className="btn ghost" onClick={onPhones}>Phones that work</button>
  </>;
}

export function Phones({ onBack }: { onBack: () => void }) {
  return <>
    <button className="link" onClick={onBack}>Film guide</button>
    <h1>Phones that work</h1>
    <p>Any phone that records video at 120 fps or higher. Your clip is checked when it uploads, so the frame rate in the file is what counts.</p>
    <div className="card">{PHONES.map(([n, how]) => <div className="row" key={n} style={{ flexDirection: "column", gap: 4 }}>
      <div style={{ display: "flex", justifyContent: "space-between", gap: 10 }}><b>{n}</b><span className="pill">Not tested yet</span></div>
      <span style={{ fontSize: 15, color: "var(--mute)" }}>{how}</span></div>)}</div>
    <p style={{ marginTop: 12, fontSize: 14 }}>A phone moves to Tested only after a clip from it has been run through the app and compared with hand labels. Phones that record 30 or 60 fps can still get a run summary.</p>
  </>;
}

export function Athletes() {
  const a = [["S1", "Sample athlete 1", "Under 18", "Consent on file"], ["S2", "Sample athlete 2", "Under 18", "Consent needed"], ["S3", "Sample athlete 3", "18 or over", "Own consent"]];
  return <>
    <h1 style={{ fontSize: 34 }}>Athletes</h1>
    <p>Clips of athletes under 18 need a guardian's consent before they upload.</p>
    <div className="card">{a.map(([i, n, age, c]) => <div className="row" key={n} style={{ alignItems: "center" }}>
      <span aria-hidden style={{ flex: "none", width: 40, height: 40, borderRadius: "50%", background: "#E6EDF3", display: "flex", alignItems: "center", justifyContent: "center", fontWeight: 700 }}>{i}</span>
      <span style={{ flex: 1 }}><b style={{ display: "block" }}>{n}</b><span style={{ fontSize: 14, color: "var(--mute)" }}>{age}</span></span>
      <span className="pill">{c}</span></div>)}</div>
    <div className="note">Preview only. Accounts, athlete profiles and consent records are not built yet, and nothing is saved here.</div>
  </>;
}

export function Library() {
  const f = [["Foot lands ahead of the hips", "Needs review"], ["Shin angle at touchdown", "Needs review"], ["Trunk lean", "Needs review"], ["Left and right balance", "Needs review"],
             ["Shoulder tension, arm swing", "Not built"], ["Foot and ankle alignment", "Not built"]];
  return <>
    <h1 style={{ fontSize: 34 }}>Library</h1>
    <p>Every cue and drill an athlete sees is written or approved by a coach here first. None are published yet.</p>
    <div className="card">{f.map(([n, s]) => <div className="row" key={n} style={{ alignItems: "center" }}>
      <span style={{ flex: 1 }}><b style={{ display: "block" }}>{n}</b><span style={{ fontSize: 14, color: "var(--mute)" }}>Cue and drills: none yet</span></span>
      <span className="pill">{s}</span></div>)}</div>
  </>;
}
