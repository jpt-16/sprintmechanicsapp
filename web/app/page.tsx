import Link from "next/link";

const STEPS = [
  ["Film it", "Phone on a tripod, side-on, in Slo-mo at 240 fps. Two cones in the lane set the scale."],
  ["Check it", "SpeedLens measures the real frame rate and rejects shaky, panned or re-compressed clips before wasting your time."],
  ["Read it", "Per-step ground contact, flight time, step length and frequency, shin angle, overstride and trunk lean."],
];
const MEASURES = ["Ground contact time", "Flight time", "Step length and frequency", "Shin angle at touchdown", "Foot ahead of the hips", "Trunk lean", "Left and right balance"];

export default function Landing() {
  return <div className="shell" style={{ maxWidth: 760 }}>
    <main className="page" style={{ paddingBottom: 48 }}>
      <header style={{ display: "flex", alignItems: "center", justifyContent: "space-between", margin: "8px 0 40px" }}>
        <span style={{ display: "flex", alignItems: "center", gap: 10, fontSize: 22, fontWeight: 700, letterSpacing: "-.02em" }}>
          <svg width="30" height="30" viewBox="0 0 34 34" aria-hidden><circle cx="17" cy="17" r="15" fill="none" stroke="#0F1B26" strokeWidth="2.5" /><path d="M8 13h18M8 17.5h18M8 22h18" stroke="#0F1B26" strokeWidth="2" strokeLinecap="round" opacity=".35" /><path d="M13 17.5h8" stroke="#F26B21" strokeWidth="3.5" strokeLinecap="round" /></svg>SpeedLens</span>
        <Link href="/app" className="link">Open the app</Link>
      </header>

      <span className="pill" style={{ background: "#FFF4E5", color: "#5A3A00" }}>Early preview</span>
      <h1 style={{ fontSize: "clamp(38px,8vw,60px)", margin: "14px 0 14px" }}>See how a sprint is really built.</h1>
      <p style={{ fontSize: 19, maxWidth: 560 }}>Film a run on your phone. SpeedLens finds every foot strike and measures the mechanics, no timing gates needed. Made for club and school coaches and the athletes they train.</p>
      <Link href="/app" className="btn" style={{ maxWidth: 320, textDecoration: "none", display: "flex", alignItems: "center", justifyContent: "center" }}>Analyze a run</Link>

      <h2 style={{ marginTop: 56 }}>How it works</h2>
      <ol style={{ listStyle: "none", padding: 0, margin: 0, display: "grid", gap: 12, gridTemplateColumns: "repeat(auto-fit,minmax(210px,1fr))" }}>
        {STEPS.map(([t, b], i) => <li key={t} className="card" style={{ padding: 18 }}>
          <span aria-hidden style={{ display: "inline-flex", width: 28, height: 28, borderRadius: "50%", background: "var(--ink)", color: "#fff", alignItems: "center", justifyContent: "center", fontWeight: 700, fontSize: 14 }}>{i + 1}</span>
          <b style={{ display: "block", margin: "10px 0 4px", fontSize: 18 }}>{t}</b><span style={{ color: "var(--mute)", fontSize: 15 }}>{b}</span></li>)}
      </ol>

      <h2 style={{ marginTop: 40 }}>What it measures</h2>
      <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>{MEASURES.map((m) => <span key={m} className="pill" style={{ fontSize: 14, padding: "6px 12px" }}>{m}</span>)}</div>

      <h2 style={{ marginTop: 40 }}>Honest about what it can't do yet</h2>
      <div className="card" style={{ padding: 18, display: "grid", gap: 10, fontSize: 15 }}>
        <span><b>Not validated yet.</b> Accuracy hasn't been measured against hand-labelled footage, so treat every number as an estimate until we publish that comparison.</span>
        <span><b>Needs real slow motion.</b> Contact times need 120 fps or higher. Clips at 30 or 60 fps get a run summary only. Screen recordings and re-posted videos can't be used.</span>
        <span><b>A coaching aid, not medical advice.</b> It does not diagnose injuries. Coaching cues and drills will only appear after a coach has reviewed them.</span>
        <span><b>Young athletes.</b> Clips of anyone under 18 need a guardian's consent. The app deletes your clip from the server when you tap Analyze another clip.</span>
      </div>

      <footer style={{ marginTop: 48, fontSize: 13, color: "var(--mute)" }}>SpeedLens is in early development. <Link href="/app" className="link" style={{ minHeight: 0, padding: 0 }}>Open the app</Link></footer>
    </main>
  </div>;
}
