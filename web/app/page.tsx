import Link from "next/link";
import FrameRuler from "@/components/FrameRuler";
import { GUIDE } from "@/components/Static";
import "./landing.css";

type Metric = [name: string, what: string, needs120: boolean];
const TRACKED: Metric[] = [
  ["Ground contact time", "How long each foot stays on the ground, step by step.", true],
  ["Flight time", "The time in the air between one contact and the next.", true],
  ["Step frequency", "Steps per second, averaged over the run.", false],
  ["Step length", "Distance between the landing points of the left and right foot, scaled from your cones.", false],
  ["Stride length", "Distance between two landings of the same foot.", false],
  ["Shin angle at touchdown and toe-off", "How far the shin leans from vertical as the foot lands and leaves. 90 degrees is vertical.", true],
  ["Foot ahead of the hips", "How far in front of the pelvis the ankle lands. A longer gap means the foot lands further out front.", true],
  ["Trunk lean", "How far the trunk leans forward from vertical at touchdown.", false],
  ["Left and right balance", "The difference in contact time between the two legs.", true],
];
const PLANNED = ["Shoulder tension and arm swing", "Foot and ankle alignment (needs a rear-view clip)"];
const SPECS: [string, string][] = [
  ["Camera", "A phone in slow-motion video mode. iPhone: Slo-mo. Android: Slow motion. Photo mode and screen recordings don't work."],
  ["Frame rate", "240 fps is best. 120 fps is the minimum for contact times. At 30 or 60 fps you get a run summary only."],
  ["Resolution", "1080p is ideal. We warn below 720p on the short side and reject below 480p."],
  ["Camera position", "On a tripod or a stack of books, at hip height, level, and square to the lane (side-on). It must not move or pan: more than 12% of the frame width of drift is rejected."],
  ["Subject", "One athlete, head to feet in frame for the whole run. They should fill at least a fifth of the frame height; under a tenth is rejected."],
  ["Cones", "Two cones in the running lane, a known distance apart such as 5 yards. You mark them on a frame in the app, and they set the scale."],
  ["Length", "At least one second of steady footage with the athlete running."],
  ["Light and background", "Bright daylight and a plain background. Slow motion needs a lot of light or the picture blurs."],
  ["File", "The original .mov, .mp4 or .m4v, up to 1 GB. Send it by AirDrop or Files, not Messages, and never a screen recording or a video downloaded from social media. Those are re-compressed to about 30 fps."],
];
const CHECKS = ["Real frame rate, measured from the file's timestamps", "Repeated or duplicated frames", "Camera movement", "Resolution", "Whether the athlete is side-on and big enough in frame"];
const LIMITS: [string, string][] = [
  ["Not validated yet", "We haven't compared SpeedLens against hand-labelled footage. Treat every number as an estimate until that comparison is published."],
  ["Needs real slow motion", "Contact times need 120 fps or higher. Clips at 30 or 60 fps get a run summary only. Screen recordings and re-posted videos can't be used."],
  ["Coaching aid, not medical advice", "It doesn't diagnose injuries. Cues and drills appear only after a coach has reviewed them."],
  ["Young athletes", "Clips of anyone under 18 need a guardian's consent. The app deletes your clip from the server when you tap Analyze another clip."],
];

export default function Landing() {
  return <div className="lp">
    <div className="wrap">
      <header className="top">
        <Link href="/" className="brand">
          <svg width="30" height="30" viewBox="0 0 34 34" aria-hidden><circle cx="17" cy="17" r="15" fill="none" stroke="#0F1B26" strokeWidth="2.5" /><path d="M8 13h18M8 17.5h18M8 22h18" stroke="#0F1B26" strokeWidth="2" strokeLinecap="round" opacity=".35" /><path d="M13 17.5h8" stroke="#F26B21" strokeWidth="3.5" strokeLinecap="round" /></svg>
          SpeedLens
        </Link>
        <span className="status">Early preview</span>
      </header>

      <section className="hero">
        <div>
          <h1 className="big">Contact time is counted in frames.</h1>
          <p className="lede">A foot is on the ground for about a tenth of a second. At 30 fps that's three frames. At 240 it's twenty-four. Film a sprint in slow motion and SpeedLens measures every step.</p>
          <Link href="/app" className="go">Analyze a run</Link>
          <a href="#film" className="go quiet">How to film it</a>
        </div>
        <FrameRuler />
      </section>
    </div>

    <div className="wrap">
      <section className="band" id="film">
        <h2>Five minutes of setup decides the numbers.</h2>
        <ol className="seq">{GUIDE.map((g) => <li key={g.title}><b>{g.title}</b><span>{g.body}</span></li>)}</ol>
      </section>

      <section className="band" id="requirements">
        <h2>What to film with.</h2>
        <dl className="limits">{SPECS.map(([t, d]) => <><dt key={t}>{t}</dt><dd>{d}</dd></>)}</dl>
        <p className="after">Before analysis, SpeedLens checks: {CHECKS.join("; ")}. If a clip fails, it says why and what to change.</p>
      </section>

      <section className="band" id="tracked">
        <h2>Everything we track.</h2>
        <ul className="tracked">{TRACKED.map(([n, w, k]) => <li key={n}><b>{n}</b><span>{w}</span><em>{k ? "Needs 120 fps or higher" : "Works at any frame rate"}</em></li>)}</ul>
        <p className="after">For every step we also keep the touchdown and toe-off frame, which foot it was, and a quality report for the clip. Every number comes with the frame rate it was measured at.</p>
        <p className="after"><b>Planned, not built:</b> {PLANNED.join("; ")}.</p>
      </section>

      <section className="band">
        <h2>What it can't do yet.</h2>
        <dl className="limits">{LIMITS.map(([t, d]) => <><dt key={t}>{t}</dt><dd>{d}</dd></>)}</dl>
      </section>

      <footer>SpeedLens is in early development. <Link href="/app">Open the app</Link></footer>
    </div>
  </div>;
}
