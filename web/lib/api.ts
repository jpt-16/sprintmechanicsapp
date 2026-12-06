import type { ClipReport, Job } from "./types";

// Empty: same-origin /api proxy (local dev). Set to the backend URL when hosted on Vercel, where the
// proxy cannot carry video (functions cap request bodies at about 4.5 MB).
export const API_BASE = (process.env.NEXT_PUBLIC_SPEEDLENS_API_URL ?? "").replace(/\/$/, "");
const url = (path: string) => `${API_BASE}${path}`;

async function asError(r: Response): Promise<Error> {
  let msg = `Request failed (${r.status})`;
  try {
    const j = await r.json();
    const d = j.detail;
    msg = typeof d === "string" ? d : d?.message ?? msg;
    const issues = d?.issues as { message: string }[] | undefined;
    if (issues?.length) msg += ": " + issues.map((i) => i.message).join(" ");
  } catch { /* not JSON */ }
  return new Error(msg);
}

export function uploadClip(file: File, onProgress: (f: number) => void): Promise<{ id: string; report: ClipReport }> {
  return new Promise((resolve, reject) => {
    const x = new XMLHttpRequest();
    const fd = new FormData();
    fd.append("file", file);
    x.open("POST", url("/api/clips"));
    x.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    x.onerror = () => reject(new Error("The upload failed. Check your connection and try again."));
    x.onload = () => {
      try {
        const j = JSON.parse(x.responseText);
        if (x.status >= 200 && x.status < 300) return resolve(j);
        const d = j.detail;
        reject(new Error(typeof d === "string" ? d : "The upload was refused."));
      } catch { reject(new Error(`Upload failed (${x.status}).`)); }
    };
    x.send(fd);
  });
}

export const frameUrl = (id: string, index: number, maxWidth = 1280) => url(`/api/clips/${id}/frame?index=${index}&max_width=${maxWidth}`);

export async function startAnalysis(id: string, body: { cone_a: [number, number]; cone_b: [number, number]; distance_m: number; direction?: string }) {
  const r = await fetch(url(`/api/clips/${id}/analyze`), { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) throw await asError(r);
}

export async function getJob(id: string): Promise<Job> {
  const r = await fetch(url(`/api/clips/${id}/result`), { cache: "no-store" });
  if (!r.ok) throw await asError(r);
  return r.json();
}

export async function backendUp(): Promise<boolean> {
  try { return (await fetch(url("/api/health"), { cache: "no-store" })).ok; } catch { return false; }
}

export async function explainRun(id: string): Promise<{ available: boolean; summary: string | null }> {
  const r = await fetch(url(`/api/clips/${id}/explain`), { method: "POST" });
  if (!r.ok) throw await asError(r);
  return r.json();
}

export async function deleteClip(id: string) { await fetch(url(`/api/clips/${id}`), { method: "DELETE" }); }
