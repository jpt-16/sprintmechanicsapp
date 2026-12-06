import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from synth import make_sprint  # noqa: E402
from test_clipcheck import make_clip  # noqa: E402

from sprintlab.cli import analyze_keypoints, main  # noqa: E402
from sprintlab.metrics import TIMING_SENSITIVE_SUMMARY_KEYS, gate_by_fps  # noqa: E402

MPP = 0.004


def test_low_fps_withholds_contact_timing_everywhere():
    kp, conf, _ = make_sprint(fps=60)
    res = analyze_keypoints(kp, conf, 60, MPP)
    s = res["summary"]
    assert s["mode"] == "summary" and s["timing_resolution_ms"] == pytest.approx(1000 / 60)
    for k in TIMING_SENSITIVE_SUMMARY_KEYS:
        assert s.get(k) is None, k
    assert all(r["gct_s"] is None and r["overstride_m"] is None and r["shin_angle_td_deg"] is None
               for r in res["rows"])
    # run-level averages survive
    assert s["step_freq_hz"] is not None and s["step_length_m"] is not None
    assert s["trunk_lean_td_deg"] is not None
    assert set(s["withheld"]) == set(TIMING_SENSITIVE_SUMMARY_KEYS)


def test_high_fps_keeps_everything():
    kp, conf, _ = make_sprint(fps=240)
    s = analyze_keypoints(kp, conf, 240, MPP)["summary"]
    assert s["mode"] == "full" and "withheld" not in s
    assert s["gct_s"]["mean"] > 0 and s["overstride_m"] is not None


def test_gate_does_not_mutate_its_input():
    rows = [{"gct_s": 0.1, "step_freq_hz": 4.0}]
    summ = {"gct_s": {"mean": 0.1}, "step_freq_hz": {"mean": 4.0}}
    gate_by_fps(rows, summ, 30)
    assert rows[0]["gct_s"] == 0.1 and summ["gct_s"] == {"mean": 0.1}


def test_boundary_is_inclusive_at_120():
    assert gate_by_fps([], {}, 120)[1]["mode"] == "full"
    assert gate_by_fps([], {}, 119.9)[1]["mode"] == "summary"


def test_cli_stops_on_a_rejected_clip_before_running_pose(tmp_path, capsys):
    clip = make_clip(str(tmp_path / "pan.mp4"), 120, pan_px_per_frame=3.0)
    with pytest.raises(SystemExit) as e:
        main([clip, "--meters-per-pixel", "0.004", "--out-dir", str(tmp_path / "o")])
    assert e.value.code == 2
    out = capsys.readouterr().out
    assert "REJECT" in out and "camera moved" in out and "Not analysing" in out
    assert not os.path.exists(tmp_path / "o" / "keypoints.npz")   # pose never ran


def test_cli_stops_on_head_on_keypoints_and_force_overrides(tmp_path, capsys):
    cv2 = pytest.importorskip("cv2")
    import json

    import numpy as np

    from sprintlab.keypoints import L_SHOULDER, R_SHOULDER
    from sprintlab.pose import VideoInfo, save_keypoints

    kp, conf, _ = make_sprint(fps=240, duration=1.0)
    kp[:, L_SHOULDER, 0] -= 90
    kp[:, R_SHOULDER, 0] += 90
    T = kp.shape[0]
    video = str(tmp_path / "blank.mp4")
    w = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 240, (640, 1080))
    for _ in range(T):
        w.write(np.zeros((1080, 640, 3), np.uint8))
    w.release()
    kfile = str(tmp_path / "kp.npz")
    save_keypoints(kfile, kp, conf, VideoInfo(240.0, T, 640, 1080, 0))
    out = str(tmp_path / "out")
    args = [video, "--meters-per-pixel", str(MPP), "--keypoints-in", kfile, "--out-dir", out, "--no-render"]
    with pytest.raises(SystemExit) as e:
        main(args)
    assert e.value.code == 2 and "facing the camera" in capsys.readouterr().out
    q = json.load(open(os.path.join(out, "quality.json")))
    assert any(i["code"] == "not_side_on" for i in q["pose"]["issues"])
    assert not os.path.exists(os.path.join(out, "metrics.json"))
    main(args + ["--force"])                                   # explicit override still works
    assert os.path.exists(os.path.join(out, "metrics.json"))
