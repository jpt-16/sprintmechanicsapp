# Deploying SpeedLens

Two parts, hosted separately:

1. **Web app (this folder) on Vercel.** Landing page at `/`, app at `/app`.
2. **Python API (repo root) somewhere that can run it.** Pose estimation needs onnxruntime, about 2 GB RAM,
   several minutes per clip and disk for uploads. That does not fit Vercel functions. Use a container host
   (Fly.io, Railway, Render, a small VM) with a persistent volume for `SPEEDLENS_DATA`. `Dockerfile` at the
   repo root is a starting point and has not been build-tested.

## Vercel

Import the repo, set **Root Directory = `web`**, framework Next.js (auto). Environment variables:

| Name | Value |
|---|---|
| `NEXT_PUBLIC_SPEEDLENS_API_URL` | `https://<your-api-host>` (required on Vercel: functions reject request bodies over about 4.5 MB, so the browser must upload straight to the API) |

## API host

```
SPEEDLENS_CORS_ORIGINS=https://<your-vercel-domain>   # comma separated; nothing else may call the API from a browser
SPEEDLENS_DATA=/data
```

## Read before sharing the URL

- **There is no user login.** In direct mode the browser cannot hold the API key, so anyone who finds the
  API URL can upload video and use your compute. Put it behind an allow-list or access gate until real
  login is built, and do not post the URL publicly.
- Clips can show minors. Do not run a public instance before consent and retention are decided.
- Results are unvalidated. The UI says so; keep that.
