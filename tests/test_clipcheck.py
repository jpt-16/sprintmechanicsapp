import numpy as np
import pytest

from sprintlab import clipcheck as cc

cv2 = pytest.importorskip("cv2")


def make_clip(path, fps, seconds=2.0, pan_px_per_frame=0.0, tilt_px_per_frame=0.0, repeat=1, w=1280, h=720, seed=1):
    """Textured static background, one block running across it. pan shifts the background."""
    rng = np.random.default_rng(seed)
    bg = cv2.GaussianBlur(rng.integers(0, 255, (h * 3, w * 4, 3), dtype=np.uint8), (0, 0), 3)
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n = int(fps * seconds / repeat)
    for i in range(n):
        off = int(round(i * repeat * pan_px_per_frame))
        voff = int(round(i * repeat * tilt_px_per_frame)) + h
        frame = bg[voff:voff + h, off:off + w].copy()
        x = int((i * repeat / (fps * seconds)) * (w - 120))
        frame[300:500, x:x + 80] = 255
        for _ in range(repeat):
            out.write(frame)
    out.release()
    return path


def codes(r):
    return {i.code for i in r.issues}


def test_steady_high_fps_static_camera_is_full(tmp_path):
    r = cc.check_clip(make_clip(str(tmp_path / "a.mp4"), 120))
    assert r.level == "full", r.issues
    assert r.measured_fps == pytest.approx(120, abs=1)
    assert r.timing_resolution_ms == pytest.approx(1000 / 120, abs=0.1)
    assert r.camera_drift < cc.MAX_PAN_WARN and r.duplicate_fraction == 0


def test_30fps_is_summary_only_not_rejected(tmp_path):
    r = cc.check_clip(make_clip(str(tmp_path / "b.mp4"), 30, seconds=3))
    assert r.level == "summary" and "fps_low" in codes(r)


def test_panning_camera_is_rejected(tmp_path):
    r = cc.check_clip(make_clip(str(tmp_path / "c.mp4"), 120, pan_px_per_frame=3.0))
    assert r.level == "reject" and "camera_pan" in codes(r)


def test_repeated_frames_are_rejected(tmp_path):
    """A 60 fps file made by showing each picture twice (slowed or converted video)."""
    r = cc.check_clip(make_clip(str(tmp_path / "d.mp4"), 120, repeat=2))
    assert r.level == "reject" and "repeated_frames" in codes(r)
    assert r.duplicate_fraction > 0.4


def test_static_scene_alone_is_not_flagged_as_repeats():
    diffs = np.zeros(200)  # nothing moves at all: honest, not duplicated video
    assert cc.duplicate_fraction(diffs) == 0.0


def test_timing_segments_pick_longest_steady_stretch():
    t = np.concatenate([np.arange(60) * 1000 / 30, 2000 + np.arange(1, 481) * 1000 / 240])
    seg = cc.timing_segments(t)
    assert seg["fps"] == pytest.approx(240, rel=0.02)
    assert seg["end"] - seg["start"] > 400 and seg["coverage"] < 0.95


def test_uneven_timing_is_measured():
    rng = np.random.default_rng(0)
    iv = np.where(rng.random(400) < 0.3, 33.3, 8.33)     # screen-recorder-like mix
    seg = cc.timing_segments(np.concatenate([[0], np.cumsum(iv)]))
    assert seg is not None and (seg["jitter"] > cc.MAX_JITTER or seg["coverage"] < 0.6)


def test_quantised_phone_timestamps_are_not_jitter():
    """240 fps on a 600 Hz clock alternates 2- and 3-tick intervals; that is not uneven timing."""
    t = np.cumsum([0] + [2, 3] * 500) / 600 * 1000
    seg = cc.timing_segments(t)
    assert seg["fps"] == pytest.approx(240, rel=0.01) and seg["jitter"] == 0.0


def test_unreadable_inputs():
    with pytest.raises(FileNotFoundError):
        cc.check_clip("/nonexistent/clip.mp4")
    assert cc.timing_segments(np.array([0.0, 1.0])) is None
    assert cc.timing_segments(np.array([5.0, 5.0, 5.0, 5.0, 5.0])) is None  # no time passes


def test_cli_exit_code(tmp_path, capsys):
    p = make_clip(str(tmp_path / "e.mp4"), 120, pan_px_per_frame=3.0)
    assert cc.main([p]) == 2
    assert "camera_pan" in capsys.readouterr().out


def test_vertical_drift_is_caught_too(tmp_path):
    """Tilt moves the ground line in the image; the gate must see it, not only horizontal pans."""
    r = cc.check_clip(make_clip(str(tmp_path / "t.mp4"), 120, tilt_px_per_frame=1.5))
    assert "camera_pan" in codes(r) and r.level == "reject"
