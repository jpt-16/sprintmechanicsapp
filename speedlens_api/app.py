"""SpeedLens API.

  uvicorn "speedlens_api.app:create_app" --factory --host 127.0.0.1 --port 8000

Flow: POST /api/clips (upload, runs the clip-quality gate) -> GET /api/clips/{id}/frame (a still
for the cone-marking screen) -> POST /api/clips/{id}/analyze (calibration + start a job) ->
GET /api/jobs/{job_id} (poll) -> result. DELETE /api/clips/{id} removes the video and results.

NOT SAFE TO EXPOSE PUBLICLY YET: there is no user accounts or per-user authorisation (only an
optional shared API key), clips are not tied to an owner, and nothing here has been reviewed for
handling minors' footage in production. Run it on localhost until auth is added.
"""

from __future__ import annotations

import hmac
import os
import shutil
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Response, UploadFile
from pydantic import BaseModel, Field, field_validator

from sprintlab.clipcheck import check_clip
from sprintlab.frames import FrameReader
from sprintlab.metrics import calibration_from_reference
from sprintlab.pipeline import Rejected, analyze, to_public
from sprintlab.pose import VideoInfo, probe_video, run_rtmpose

ALLOWED_EXT = {".mov", ".mp4", ".m4v"}
MAX_BYTES_DEFAULT = 1_000_000_000
MIN_CONE_SEPARATION = 0.10      # cones must be at least 10% of the frame width apart in the image
MAX_CONE_TILT = 0.15            # vertical offset of the two cone marks vs their horizontal gap


class Calibration(BaseModel):
    cone_a: tuple[float, float] = Field(description="pixel (x, y) in the full-resolution frame")
    cone_b: tuple[float, float]
    distance_m: float = Field(gt=0.5, lt=100)
    direction: str = "auto"

    @field_validator("direction")
    @classmethod
    def _dir(cls, v):
        if v not in ("auto", "ltr", "rtl"):
            raise ValueError("direction must be auto, ltr or rtl")
        return v


def create_app(data_dir: str | None = None, pose_fn=None, api_key: str | None = None, advice_path: str | None = None, llm_call=None,
               max_bytes: int = MAX_BYTES_DEFAULT, pose_mode: str = "performance",
               run_inline: bool = False) -> FastAPI:
    """pose_fn(video_path, info) -> (kp, conf, info); defaults to RTMPose. run_inline is for tests."""
    from .store import Store

    from sprintlab.advice import evaluate as match_advice, load_library
    library = load_library(advice_path or os.environ.get("SPEEDLENS_ADVICE", "advice/advice.json"))   # coach-written; empty if absent
    from sprintlab.explain import explain, http_call_from_env
    llm = llm_call or http_call_from_env()   # None unless configured: no model, no external calls
    store = Store(data_dir or os.environ.get("SPEEDLENS_DATA", "data"))
    api_key = api_key or os.environ.get("SPEEDLENS_API_KEY")
    executor = ThreadPoolExecutor(max_workers=1)   # pose is heavy: one job at a time
    app = FastAPI(title="SpeedLens API", version="0.1.0")
    origins = [o.strip() for o in os.environ.get("SPEEDLENS_CORS_ORIGINS", "").split(",") if o.strip()]
    if origins:   # browser uploads straight to this API (hosted front ends cannot proxy large videos)
        from fastapi.middleware.cors import CORSMiddleware
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST", "DELETE"],
                           allow_headers=["content-type", "x-api-key"],
                           expose_headers=["x-frame-width", "x-frame-height"])
    jobs_lock = threading.Lock()

    def default_pose(path, info):
        return run_rtmpose(path, info, mode=pose_mode, device=os.environ.get("SPEEDLENS_DEVICE", "cpu"))

    pose = pose_fn or default_pose

    def auth(x_api_key: str | None = Header(default=None)):
        if api_key and not (x_api_key and hmac.compare_digest(x_api_key, api_key)):
            raise HTTPException(401, "missing or wrong API key")

    def need_clip(clip_id: str) -> dict:
        if not store.exists(clip_id):
            raise HTTPException(404, "no such clip")
        meta = store.read_json(clip_id, "meta.json")
        if meta is None:
            raise HTTPException(404, "no such clip")
        return meta

    @app.get("/api/health")
    def health():
        return {"ok": True, "explain": llm is not None}

    @app.post("/api/clips", dependencies=[Depends(auth)])
    def upload_clip(file: UploadFile = File(...)):
        ext = os.path.splitext(file.filename or "")[1].lower()
        if ext not in ALLOWED_EXT:
            raise HTTPException(415, f"unsupported file type; use one of {sorted(ALLOWED_EXT)}")
        cid, d = store.create_clip()
        path = os.path.join(d, "video" + ext)    # the original file name is NOT kept
        size = 0
        try:
            with open(path, "wb") as out:
                while chunk := file.file.read(1 << 20):
                    size += len(chunk)
                    if size > max_bytes:
                        raise HTTPException(413, "file too large")
                    out.write(chunk)
            try:
                report = check_clip(path)
            except FileNotFoundError:
                raise HTTPException(422, "that file could not be read as a video")
        except Exception:
            store.delete_clip(cid)
            raise
        meta = {"id": cid, "status": "checked", "report": report.to_dict(), "ext": ext}
        store.write_json(cid, "meta.json", meta)
        return {"id": cid, "report": meta["report"]}

    @app.get("/api/clips/{clip_id}", dependencies=[Depends(auth)])
    def get_clip(clip_id: str):
        meta = need_clip(clip_id)
        return {**meta, "job": store.read_json(clip_id, "job.json")}

    @app.get("/api/clips/{clip_id}/frame", dependencies=[Depends(auth)])
    def get_frame(clip_id: str, index: int = Query(0, ge=0), max_width: int = Query(1280, ge=160, le=2560)):
        need_clip(clip_id)
        reader = FrameReader(store.video_path(clip_id), max_width=max_width)
        try:
            if index >= reader.n_frames:
                raise HTTPException(404, "no such frame")
            data = reader.jpeg(index)
            return Response(data, media_type="image/jpeg",
                            headers={"X-Frame-Width": str(reader.width), "X-Frame-Height": str(reader.height),
                                     "Cache-Control": "private, max-age=600"})
        except IndexError:
            raise HTTPException(404, "no such frame")
        finally:
            reader.close()

    def run_job(clip_id: str, cal: dict):
        def update(**kw):
            with jobs_lock:
                job = store.read_json(clip_id, "job.json") or {}
                job.update(kw)
                store.write_json(clip_id, "job.json", job)

        try:
            path = store.video_path(clip_id)
            meta = store.read_json(clip_id, "meta.json")
            report = meta["report"]
            info = probe_video(path)
            info.fps = report["measured_fps"] or info.fps     # real timing beats the file's nominal fps
            update(status="running", stage="pose")
            kp, conf, info = pose(path, info)
            update(stage="analysis")
            try:
                result = analyze(kp, conf, info, cal["mpp"], report, direction=cal["direction"])
            except Rejected as r:
                update(status="rejected", stage=None, quality=r.quality)
                return
            public = to_public(result, info, cal["mpp"])
            public["advice"] = match_advice(library, public["summary"], public["steps"])
            public["advice"]["library_version"] = library.version
            public["advice"]["library_items"] = len(library.items)
            update(status="done", stage=None, result=public)
        except Exception as e:   # noqa: BLE001 - a failed job must be reported, not crash the worker
            traceback.print_exc()
            update(status="failed", stage=None, error=f"analysis failed ({type(e).__name__})")

    @app.post("/api/clips/{clip_id}/analyze", status_code=202, dependencies=[Depends(auth)])
    def start_analysis(clip_id: str, cal: Calibration):
        meta = need_clip(clip_id)
        if meta["report"]["level"] == "reject":
            raise HTTPException(409, {"message": "this clip was rejected by the quality check",
                                      "issues": meta["report"]["issues"]})
        w, h = meta["report"]["width"], meta["report"]["height"]
        dx = abs(cal.cone_a[0] - cal.cone_b[0])
        dy = abs(cal.cone_a[1] - cal.cone_b[1])
        if not (0 <= min(cal.cone_a[0], cal.cone_b[0]) and max(cal.cone_a[0], cal.cone_b[0]) <= w
                and 0 <= min(cal.cone_a[1], cal.cone_b[1]) and max(cal.cone_a[1], cal.cone_b[1]) <= h):
            raise HTTPException(422, "cone marks must be inside the frame")
        if dx < MIN_CONE_SEPARATION * w:
            raise HTTPException(422, "the cone marks are too close together in the image to set the scale")
        if dy > MAX_CONE_TILT * dx:
            raise HTTPException(422, "the cone marks are at different heights; mark the base of each cone "
                                     "on the same line of the lane")
        mpp = calibration_from_reference(dx, cal.distance_m)
        with jobs_lock:   # check-and-claim in one step so two requests cannot both start a job
            job = store.read_json(clip_id, "job.json")
            if job and job.get("status") in ("queued", "running"):
                raise HTTPException(409, "an analysis is already running for this clip")
            store.write_json(clip_id, "job.json", {"status": "queued", "stage": None})
        args = (clip_id, {"mpp": mpp, "direction": cal.direction})
        if run_inline:
            run_job(*args)
        else:
            executor.submit(run_job, *args)
        return {"id": clip_id, "status": "queued", "meters_per_pixel": mpp}

    @app.get("/api/clips/{clip_id}/result", dependencies=[Depends(auth)])
    def get_result(clip_id: str):
        need_clip(clip_id)
        job = store.read_json(clip_id, "job.json")
        if not job:
            raise HTTPException(404, "no analysis has been started for this clip")
        return job

    @app.post("/api/clips/{clip_id}/explain", dependencies=[Depends(auth)])
    def explain_run(clip_id: str):
        need_clip(clip_id)
        job = store.read_json(clip_id, "job.json")
        if not job or job.get("status") != "done":
            raise HTTPException(409, "there is no finished analysis to explain")
        if llm is None:
            return {"available": False, "summary": None}
        return {"available": True, "summary": explain(job["result"], llm)}   # None if the guard rejected the reply

    @app.delete("/api/clips/{clip_id}", status_code=204, dependencies=[Depends(auth)])
    def delete_clip(clip_id: str):
        need_clip(clip_id)
        store.delete_clip(clip_id)
        return Response(status_code=204)

    return app
