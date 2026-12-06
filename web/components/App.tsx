"use client";
import { useEffect, useState } from "react";
import { backendUp } from "@/lib/api";
import { Calibrate, Check, Failed, Rejected, Results, Running, Upload, deleteClip, startAnalysis, toVideoPx, useJobPolling, type Step } from "./Analyze";
import { Athletes, Guide, Library, Phones } from "./Static";
import type { ClipReport, Job, Point } from "@/lib/types";

const TABS = [
  { id: "analyze", label: "Analyze", icon: "M13 4a9 9 0 100 18 9 9 0 000-18zM8 13h10M13 8v10" },
  { id: "athletes", label: "Athletes", icon: "M9 12a4 4 0 100-8 4 4 0 000 8zM2 22c0-4 3-7 7-7s7 3 7 7M18 5a3.5 3.5 0 010 7M21 22c0-3-1.5-5.5-4-6.5" },
  { id: "library", label: "Library", icon: "M4 5a2 2 0 012-2h14v18H6a2 2 0 01-2-2zM4 19a2 2 0 012-2h14M9 8h7" },
] as const;

export default function App() {
  const [tab, setTab] = useState<(typeof TABS)[number]["id"]>("analyze");
  const [step, setStep] = useState<Step>("guide");
  const [id, setId] = useState<string | null>(null);
  const [report, setReport] = useState<ClipReport | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState("");
  const [up, setUp] = useState<boolean | null>(null);
  useEffect(() => { backendUp().then(setUp); }, []);

  useJobPolling(id, step === "running", (j) => {
    setJob(j);
    if (j.status === "done") setStep("results");
    else if (j.status === "rejected") setStep("rejected");
    else if (j.status === "failed") { setError(j.error ?? "The analysis failed."); setStep("failed"); }
  }, (m) => { setError(m); setStep("failed"); });

  // Clips are private video of possibly young athletes: delete the server copy when the person is done with it.
  function reset(to: Step = "guide") {
    if (id) void deleteClip(id);
    setId(null); setReport(null); setJob(null); setError(""); setStep(to);
  }

  async function start(a: Point, b: Point, dist: number) {
    if (!id || !report) return;
    await startAnalysis(id, { cone_a: toVideoPx(a, report.width, report.height), cone_b: toVideoPx(b, report.width, report.height), distance_m: dist });
    setJob(null); setStep("running");
  }

  let body: React.ReactNode = null;
  if (tab === "athletes") body = <Athletes />;
  else if (tab === "library") body = <Library />;
  else if (step === "guide") body = <Guide onStart={() => setStep("upload")} onPhones={() => setStep("phones")} />;
  else if (step === "phones") body = <Phones onBack={() => setStep("guide")} />;
  else if (step === "upload") body = <Upload onBack={() => setStep("guide")} onChecked={(i, r) => { setId(i); setReport(r); setStep("check"); }} />;
  else if (step === "check" && report) body = <Check report={report} onAgain={() => reset("guide")} onContinue={() => setStep("calibrate")} />;
  else if (step === "calibrate" && id && report) body = <Calibrate id={id} report={report} onBack={() => setStep("check")} onStart={start} />;
  else if (step === "running") body = <Running job={job} />;
  else if (step === "results" && job?.result) body = <Results id={id!} res={job.result} onDone={() => reset("upload")} />;
  else if (step === "rejected" && job) body = <Rejected job={job} onAgain={() => reset("guide")} />;
  else if (step === "failed") body = <Failed message={error} onAgain={() => reset("upload")} />;

  return <div className="shell">
    <main className="page">
      <div style={{ display: "flex", alignItems: "center", gap: 10, margin: "8px 0 20px" }}>
        <svg width="30" height="30" viewBox="0 0 34 34" aria-hidden><circle cx="17" cy="17" r="15" fill="none" stroke="#0F1B26" strokeWidth="2.5" /><path d="M8 13h18M8 17.5h18M8 22h18" stroke="#0F1B26" strokeWidth="2" strokeLinecap="round" opacity=".35" /><path d="M13 17.5h8" stroke="#F26B21" strokeWidth="3.5" strokeLinecap="round" /></svg>
        <a href="/" style={{ fontSize: 22, fontWeight: 700, letterSpacing: "-.02em", color: "inherit", textDecoration: "none" }}>SpeedLens</a>
      </div>
      {up === false && <div className="note bad" role="alert" style={{ marginTop: 0, marginBottom: 16 }}>The analysis server is not reachable right now, so clips can't be analysed. You can still read the guide.</div>}
      {body}
    </main>
    <nav className="bar" aria-label="Main">
      {TABS.map((t) => <button key={t.id} aria-current={tab === t.id ? "page" : undefined} onClick={() => setTab(t.id)}>
        <svg width="26" height="26" viewBox="0 0 26 26" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden><path d={t.icon} /></svg>{t.label}</button>)}
    </nav>
  </div>;
}
