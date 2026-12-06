import io
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from synth import make_sprint  # noqa: E402
from test_clipcheck import make_clip  # noqa: E402

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from sprintlab.keypoints import L_SHOULDER, R_SHOULDER  # noqa: E402
from speedlens_api.app import create_app  # noqa: E402

CAL = {"cone_a": [300, 600], "cone_b": [900, 600], "distance_m": 4.572}


def fake_pose(head_on=False, boom=False):
    def fn(path, info):
        if boom:
            raise RuntimeError("model exploded: /secret/path")
        kp, conf, _ = make_sprint(fps=int(round(info.fps)), duration=2.0)
        if head_on:
            kp[:, L_SHOULDER, 0] -= 90
            kp[:, R_SHOULDER, 0] += 90
        info.height = 720
        return kp, conf, info
    return fn


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    d = tmp_path_factory.mktemp("clips")
    return {"good": make_clip(str(d / "good.mp4"), 120), "slow": make_clip(str(d / "slow.mp4"), 30, seconds=3),
            "pan": make_clip(str(d / "pan.mp4"), 120, pan_px_per_frame=3.0)}


def client(tmp_path, **kw):
    kw.setdefault("pose_fn", fake_pose())
    return TestClient(create_app(str(tmp_path / "data"), run_inline=True, **kw))


def upload(c, path, name="clip.mp4", headers=None):
    with open(path, "rb") as f:
        return c.post("/api/clips", files={"file": (name, f, "video/mp4")}, headers=headers or {})


def test_full_flow_good_clip(tmp_path, clips):
    c = client(tmp_path)
    r = upload(c, clips["good"], name="My Name Athlete.mp4")
    assert r.status_code == 200
    cid, rep = r.json()["id"], r.json()["report"]
    assert rep["level"] == "full" and rep["measured_fps"] == pytest.approx(120, abs=1)
    stored = os.listdir(tmp_path / "data" / "clips" / cid)
    assert "video.mp4" in stored and not any("Athlete" in n for n in stored)   # original name not kept

    f = c.get(f"/api/clips/{cid}/frame?index=5&max_width=640")
    assert f.status_code == 200 and f.headers["content-type"] == "image/jpeg"
    assert f.headers["x-frame-width"] == "1280" and f.headers["x-frame-height"] == "720"
    assert c.get(f"/api/clips/{cid}/frame?index=99999").status_code == 404

    a = c.post(f"/api/clips/{cid}/analyze", json=CAL)
    assert a.status_code == 202 and a.json()["meters_per_pixel"] == pytest.approx(4.572 / 600)
    job = c.get(f"/api/clips/{cid}/result").json()
    assert job["status"] == "done"
    res = job["result"]
    assert res["mode"] == "full" and res["summary"]["gct_s"]["mean"] > 0
    assert res["validation"]["status"] == "not_validated" and "not medical advice" in res["disclaimer"]
    assert len(res["steps"]) >= 4 and res["quality"]["pose"]["issues"] == []


def test_low_fps_clip_gets_run_summary_only(tmp_path, clips):
    c = client(tmp_path, pose_fn=fake_pose())
    cid = upload(c, clips["slow"]).json()["id"]
    assert c.get(f"/api/clips/{cid}").json()["report"]["level"] == "summary"
    c.post(f"/api/clips/{cid}/analyze", json=CAL)
    res = c.get(f"/api/clips/{cid}/result").json()["result"]
    assert res["mode"] == "summary" and res["summary"]["gct_s"] is None
    assert res["summary"]["step_freq_hz"] is not None
    assert all(s["overstride_m"] is None for s in res["steps"])


def test_rejected_clip_cannot_be_analysed(tmp_path, clips):
    c = client(tmp_path)
    cid = upload(c, clips["pan"]).json()["id"]
    r = c.post(f"/api/clips/{cid}/analyze", json=CAL)
    assert r.status_code == 409 and any(i["code"] == "camera_pan" for i in r.json()["detail"]["issues"])


@pytest.mark.parametrize("cal, why", [
    ({"cone_a": [300, 600], "cone_b": [320, 600], "distance_m": 4.5}, "too close"),
    ({"cone_a": [300, 100], "cone_b": [900, 600], "distance_m": 4.5}, "different heights"),
    ({"cone_a": [300, 600], "cone_b": [9000, 600], "distance_m": 4.5}, "inside the frame"),
    ({"cone_a": [300, 600], "cone_b": [900, 600], "distance_m": -3}, None),
    ({"cone_a": [300, 600], "cone_b": [900, 600], "distance_m": 4.5, "direction": "up"}, None),
])
def test_bad_calibration_is_refused(tmp_path, clips, cal, why):
    c = client(tmp_path)
    cid = upload(c, clips["good"]).json()["id"]
    r = c.post(f"/api/clips/{cid}/analyze", json=cal)
    assert r.status_code == 422
    if why:
        assert why in r.text
    assert c.get(f"/api/clips/{cid}/result").status_code == 404      # nothing was started


def test_head_on_keypoints_end_as_rejected_job(tmp_path, clips):
    c = client(tmp_path, pose_fn=fake_pose(head_on=True))
    cid = upload(c, clips["good"]).json()["id"]
    c.post(f"/api/clips/{cid}/analyze", json=CAL)
    job = c.get(f"/api/clips/{cid}/result").json()
    assert job["status"] == "rejected" and "result" not in job
    assert any(i["code"] == "not_side_on" for i in job["quality"]["pose"]["issues"])


def test_failed_job_does_not_leak_internals(tmp_path, clips):
    c = client(tmp_path, pose_fn=fake_pose(boom=True))
    cid = upload(c, clips["good"]).json()["id"]
    c.post(f"/api/clips/{cid}/analyze", json=CAL)
    job = c.get(f"/api/clips/{cid}/result").json()
    assert job["status"] == "failed" and "secret" not in str(job) and "RuntimeError" in job["error"]


def test_upload_validation(tmp_path):
    c = client(tmp_path, max_bytes=2000)
    assert c.post("/api/clips", files={"file": ("a.exe", b"x", "application/octet-stream")}).status_code == 415
    r = c.post("/api/clips", files={"file": ("a.mp4", b"not a video at all", "video/mp4")})
    assert r.status_code == 422
    assert os.listdir(tmp_path / "data" / "clips") == []                 # failed upload leaves nothing behind
    assert c.post("/api/clips", files={"file": ("a.mp4", b"x" * 5000, "video/mp4")}).status_code == 413
    assert os.listdir(tmp_path / "data" / "clips") == []


def test_ids_are_validated_and_delete_removes_everything(tmp_path, clips):
    c = client(tmp_path)
    for bad in ["..", "abc", "0" * 31, "../../etc"]:
        assert c.get(f"/api/clips/{bad}").status_code in (404, 422)
    cid = upload(c, clips["good"]).json()["id"]
    c.post(f"/api/clips/{cid}/analyze", json=CAL)
    assert c.delete(f"/api/clips/{cid}").status_code == 204
    assert c.get(f"/api/clips/{cid}").status_code == 404
    assert not os.path.exists(tmp_path / "data" / "clips" / cid)


def test_api_key_is_enforced_when_set(tmp_path, clips):
    c = client(tmp_path, api_key="s3cret")
    assert upload(c, clips["good"]).status_code == 401
    assert upload(c, clips["good"], headers={"x-api-key": "wrong"}).status_code == 401
    assert upload(c, clips["good"], headers={"x-api-key": "s3cret"}).status_code == 200
    assert c.get("/api/health").status_code == 200       # health stays open


def test_second_analysis_while_running_is_refused(tmp_path, clips):
    c = client(tmp_path)
    cid = upload(c, clips["good"]).json()["id"]
    from speedlens_api.store import Store
    Store(str(tmp_path / "data")).write_json(cid, "job.json", {"status": "running"})
    assert c.post(f"/api/clips/{cid}/analyze", json=CAL).status_code == 409


def test_cors_only_for_configured_origins(tmp_path, monkeypatch):
    monkeypatch.setenv("SPEEDLENS_CORS_ORIGINS", "https://speedlens.example")
    c = client(tmp_path)
    ok = c.options("/api/clips", headers={"origin": "https://speedlens.example", "access-control-request-method": "POST"})
    assert ok.headers.get("access-control-allow-origin") == "https://speedlens.example"
    bad = c.options("/api/clips", headers={"origin": "https://evil.example", "access-control-request-method": "POST"})
    assert "access-control-allow-origin" not in bad.headers


def test_data_dir_comes_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("SPEEDLENS_DATA", str(tmp_path / "envdata"))
    c = TestClient(create_app(pose_fn=fake_pose(), run_inline=True))
    assert c.get("/api/health").status_code == 200 and os.path.isdir(tmp_path / "envdata")


def test_result_carries_only_coach_approved_advice(tmp_path, clips):
    import json
    lib = {"version": 3, "items": [
        {"id": "ok", "title": "Approved", "status": "approved", "reviewed_by": "Coach", "reviewed_on": "2026-01-01",
         "cause": "c", "cue": "q", "drills": [], "when": {"scope": "step", "metric": "step_length_m", "op": ">", "value": 0}},
        {"id": "dr", "title": "Draft", "status": "draft", "when": {"scope": "step", "metric": "step_length_m", "op": ">", "value": 0}}]}
    p = tmp_path / "advice.json"; p.write_text(json.dumps(lib))
    c = client(tmp_path, advice_path=str(p))
    cid = upload(c, clips["good"]).json()["id"]
    c.post(f"/api/clips/{cid}/analyze", json=CAL)
    adv = c.get(f"/api/clips/{cid}/result").json()["result"]["advice"]
    assert list(adv["items"]) == ["ok"] and adv["library_version"] == 3 and adv["moments"]
    none = client(tmp_path / "x", advice_path=str(tmp_path / "missing.json"))
    cid = upload(none, clips["good"]).json()["id"]
    none.post(f"/api/clips/{cid}/analyze", json=CAL)
    adv = none.get(f"/api/clips/{cid}/result").json()["result"]["advice"]
    assert adv["items"] == {} and adv["moments"] == [] and adv["library_items"] == 0


def test_explain_endpoint_is_off_by_default_and_guarded_when_on(tmp_path, clips, monkeypatch):
    for k in ("SPEEDLENS_LLM_URL", "SPEEDLENS_LLM_KEY", "SPEEDLENS_LLM_MODEL"):
        monkeypatch.delenv(k, raising=False)
    c = client(tmp_path / "off")
    assert c.get("/api/health").json()["explain"] is False
    cid = upload(c, clips["good"]).json()["id"]
    assert c.post(f"/api/clips/{cid}/explain").status_code == 409          # nothing analysed yet
    c.post(f"/api/clips/{cid}/analyze", json=CAL)
    assert c.post(f"/api/clips/{cid}/explain").json() == {"available": False, "summary": None}

    bad = client(tmp_path / "bad", llm_call=lambda s, u: "You should run faster, 999 ms.")
    cid = upload(bad, clips["good"]).json()["id"]
    bad.post(f"/api/clips/{cid}/analyze", json=CAL)
    assert bad.post(f"/api/clips/{cid}/explain").json() == {"available": True, "summary": None}
