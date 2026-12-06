// Forwards /api/* to the Python backend so the API key stays on the server.
// Streams request and response bodies; fine for development, put a real upload path in front for production.
import type { NextRequest } from "next/server";

export const dynamic = "force-dynamic";
const BASE = process.env.SPEEDLENS_API_URL ?? "http://127.0.0.1:8000";
const PASS = ["content-type", "content-length", "cache-control", "x-frame-width", "x-frame-height"];

async function forward(req: NextRequest, ctx: { params: Promise<{ path: string[] }> }) {
  const { path } = await ctx.params;
  if (path.some((p) => p === ".." || p === "." || p.includes("\\"))) return new Response("bad path", { status: 400 });
  const url = `${BASE}/api/${path.map(encodeURIComponent).join("/")}${req.nextUrl.search}`;
  const headers = new Headers();
  const ct = req.headers.get("content-type");
  if (ct) headers.set("content-type", ct);
  const cl = req.headers.get("content-length");
  if (cl) headers.set("content-length", cl);
  if (process.env.SPEEDLENS_API_KEY) headers.set("x-api-key", process.env.SPEEDLENS_API_KEY);
  const hasBody = req.method !== "GET" && req.method !== "HEAD";
  let upstream: Response;
  try {
    upstream = await fetch(url, { method: req.method, headers, body: hasBody ? req.body : undefined, duplex: "half", cache: "no-store" } as RequestInit);
  } catch {
    return Response.json({ detail: "The analysis server is not reachable." }, { status: 502 });
  }
  const out = new Headers();
  for (const h of PASS) { const v = upstream.headers.get(h); if (v) out.set(h, v); }
  return new Response(upstream.status === 204 ? null : upstream.body, { status: upstream.status, headers: out });
}
export { forward as GET, forward as POST, forward as DELETE };
