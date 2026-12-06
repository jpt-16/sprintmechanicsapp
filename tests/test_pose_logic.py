"""Offline test of pose.py's own logic with a FAKE rtmlib model.

This does not test RTMPose (no weights are needed or used). It checks what is ours: frame
reading, the start/end window, following one athlete when a bystander is also detected,
and what happens on frames with no detection.
"""
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from vidutil import decode_index, write_index_video  # noqa: E402

pytest.importorskip("cv2")


def _run(tmp_path, monkeypatch, athlete_conf_first, start=10, end=50):
    from sprintlab import pose

    video = write_index_video(str(tmp_path / "v.mp4"), n=60, fps=120.0)

    class FakeBodyWithFeet:
        def __init__(self, **kw):
            pass

        def __call__(self, frame):
            i = decode_index(frame)                       # which frame are we looking at?
            if i == 25:                                   # detector misses everybody
                return np.zeros((0, 26, 2)), np.zeros((0, 26))
            athlete = np.full((26, 2), 100.0 + 5 * i)     # moves 5 px/frame
            bystander = np.full((26, 2), 900.0)           # static
            conf_a, conf_b = (athlete_conf_first, 0.8) if i <= start else (0.5, 0.8)
            persons = [(athlete, conf_a), (bystander, conf_b)]
            if i % 2:                                     # detector order is arbitrary
                persons.reverse()
            return (np.stack([p for p, _ in persons]), np.stack([np.full(26, c) for _, c in persons]))

    monkeypatch.setitem(sys.modules, "rtmlib", types.SimpleNamespace(BodyWithFeet=FakeBodyWithFeet))
    return pose.run_rtmpose(video, pose.probe_video(video), start_s=start / 120.0, end_s=end / 120.0)


def test_follows_the_athlete_through_confidence_changes_and_flags_gaps(tmp_path, monkeypatch):
    kp, conf, info = _run(tmp_path, monkeypatch, athlete_conf_first=0.95)
    assert info.start_frame == 10 and kp.shape == (40, 26, 2)
    assert np.isnan(kp[25 - 10]).all() and (conf[25 - 10] == 0).all()   # gap is flagged, not invented
    for t in range(40):
        if t != 15:   # athlete's confidence drops below the bystander's after frame 10: still followed
            assert kp[t, 0, 0] == pytest.approx(100.0 + 5 * (10 + t))


def test_KNOWN_LIMITATION_first_frame_picks_most_confident_person(tmp_path, monkeypatch):
    """If a bystander is more confident than the athlete in the FIRST frame, the bystander is
    followed for the whole clip. Documented in README; revisit with real footage."""
    kp, conf, info = _run(tmp_path, monkeypatch, athlete_conf_first=0.6)
    assert all(kp[t, 0, 0] == 900.0 for t in range(40) if t != 15)
