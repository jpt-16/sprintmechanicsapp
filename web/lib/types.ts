export type Issue = { code: string; severity: "info" | "warn" | "reject" | string; message: string };
export type ClipReport = {
  level: "full" | "summary" | "reject";
  nominal_fps: number | null; measured_fps: number | null; n_frames: number;
  width: number; height: number; duration_s: number; timing_resolution_ms: number | null;
  issues: Issue[];
};
export type Stat = { mean: number; sd: number; n: number } | null;
export type Step = {
  step: number; side: "L" | "R"; touchdown_frame: number; toe_off_frame: number;
  touchdown_s: number; gct_s: number | null;
};
export type Summary = {
  mode: "full" | "summary"; timing_resolution_ms: number; n_contacts: number;
  gct_s?: Stat; flight_before_s?: Stat; step_freq_hz?: Stat; step_length_m?: Stat;
  shin_angle_td_deg?: Stat; overstride_m?: Stat; trunk_lean_td_deg?: Stat; gct_asymmetry_pct?: number | null;
};
export type AdviceItem = { title: string; cause?: string | null; cue?: string | null; drills?: { name: string; how: string }[] | null; reviewed_by?: string; reviewed_on?: string };
export type Moment = { step: number; side: "L" | "R"; frame: number; time_s: number; hits: { id: string; metric: string; value: number; run_mean: number | null }[] };
export type Advice = { items: Record<string, AdviceItem>; run: { id: string; metric: string; value: number }[]; moments: Moment[]; library_items: number };
export type Result = {
  advice?: Advice;
  fps: number; mode: "full" | "summary"; summary: Summary; steps: Step[]; warnings: string[];
  quality?: unknown; validation: { status: string }; disclaimer: string;
};
export type Job = {
  status: "queued" | "running" | "done" | "rejected" | "failed"; stage?: string | null;
  result?: Result; error?: string; quality?: { pose?: { issues: Issue[] } };
};
export type Point = { fx: number; fy: number };   // fraction of the frame, 0..1
