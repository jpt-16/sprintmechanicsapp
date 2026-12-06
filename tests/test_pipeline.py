import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from synth import make_sprint  # noqa: E402

from sprintlab.cli import analyze_keypoints, main  # noqa: E402
from sprintlab.filters import butter_zero_phase, one_euro_series  # noqa: E402
from sprintlab.metrics import calibration_from_reference  # noqa: E402

MPP = 0.004


def _match(truth_contacts, found):
    """Pair each true contact with the nearest detected contact of the same side."""
    td_err, to_err, missed = [], [], 0
    for side, td, to in truth_contacts:
        cands = [c for c in found if c.side == side and abs(c.touchdown - td) <= 6]
        if not cands:
            missed += 1
            continue
        c = min(cands, key=lambda c: abs(c.touchdown - td))
        td_err.append(c.touchdown - td)
        to_err.append(c.toe_off - to)
    return np.array(td_err), np.array(to_err), missed


@pytest.mark.parametrize("direction", [1, -1])
def test_events_and_metrics_240fps(direction):
    kp, conf, truth = make_sprint(fps=240, direction=direction)
    res = analyze_keypoints(kp, conf, 240, MPP)
    td_err, to_err, missed = _match(truth["contacts"], res["contacts"])
    print(f"\n[dir {direction:+d}] contacts truth={len(truth['contacts'])} "
          f"found={len(res['contacts'])} missed={missed}")
    print(f"  touchdown error frames: mean {td_err.mean():+.2f}, max abs {np.abs(td_err).max()}")
    print(f"  toe-off   error frames: mean {to_err.mean():+.2f}, max abs {np.abs(to_err).max()}")
    assert missed == 0
    assert abs(len(res["contacts"]) - len(truth["contacts"])) <= 1
    assert np.abs(td_err).mean() <= 2.0 and np.abs(to_err).mean() <= 2.0

    s = res["summary"]
    print({k: round(v["mean"], 3) for k, v in s.items() if isinstance(v, dict) and v})
    assert s["gct_s"]["mean"] == pytest.approx(truth["gct"], abs=0.012)
    assert s["flight_before_s"]["mean"] == pytest.approx(truth["flight"], abs=0.015)
    assert s["step_freq_hz"]["mean"] == pytest.approx(truth["step_freq"], abs=0.3)
    assert s["step_length_m"]["mean"] == pytest.approx(truth["step_length"], abs=0.06)
    assert s["stride_length_m"]["mean"] == pytest.approx(truth["stride_length"], abs=0.08)
    assert s["shin_angle_td_deg"]["mean"] == pytest.approx(truth["shin_td"], abs=6)
    assert s["overstride_m"]["mean"] == pytest.approx(truth["overstride"], abs=0.06)
    assert s["trunk_lean_td_deg"]["mean"] == pytest.approx(truth["trunk"], abs=2.5)


def test_overstride_sign_flags_braking_landing():
    near, conf, _ = make_sprint(overstride=0.02)
    far, conf2, _ = make_sprint(overstride=0.35)
    a = analyze_keypoints(near, conf, 240, MPP)["summary"]["overstride_m"]["mean"]
    b = analyze_keypoints(far, conf2, 240, MPP)["summary"]["overstride_m"]["mean"]
    assert b > a + 0.2


def test_low_fps_warns():
    kp, conf, _ = make_sprint(fps=60)
    res = analyze_keypoints(kp, conf, 60, MPP)
    assert any("too coarse" in w for w in res["warnings"])


def test_zero_phase_filter_has_no_lag_unlike_one_euro():
    fps = 240
    t = np.arange(0, 2, 1 / fps)
    clean = np.sin(2 * np.pi * 3 * t)[:, None]
    noisy = clean + np.random.default_rng(1).normal(0, 0.1, clean.shape)
    rms = lambda y: float(np.sqrt(np.mean((y[20:-20] - clean[20:-20]) ** 2)))  # noqa: E731
    assert rms(butter_zero_phase(noisy, fps, 15)) < rms(one_euro_series(noisy, fps))


def test_calibration():
    assert calibration_from_reference(1000, 4.572) == pytest.approx(0.004572)
    with pytest.raises(ValueError):
        calibration_from_reference(0, 1)


def test_cli_end_to_end_from_saved_keypoints(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from sprintlab.pose import VideoInfo, save_keypoints

    kp, conf, _ = make_sprint(fps=240, duration=1.0)
    T = kp.shape[0]
    video = str(tmp_path / "blank.mp4")
    w = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 240, (640, 480))
    for _ in range(T):
        w.write(np.zeros((480, 640, 3), np.uint8))
    w.release()
    kfile = str(tmp_path / "kp.npz")
    save_keypoints(kfile, kp, conf, VideoInfo(240.0, T, 640, 480, 0))
    out = str(tmp_path / "out")
    main([video, "--meters-per-pixel", str(MPP), "--keypoints-in", kfile, "--out-dir", out])
    assert os.path.exists(os.path.join(out, "annotated.mp4"))
    data = json.load(open(os.path.join(out, "metrics.json")))
    assert data["summary"]["n_contacts"] >= 3
    assert os.path.exists(os.path.join(out, "steps.csv"))
