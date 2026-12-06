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
            body = np.stack([np.zeros(26), np.linspace(-90, 90, 26)], axis=1)   # ~180 px tall
            athlete = body + 100.0 + 5 * i                # moves 5 px/frame
            bystander = body + 900.0                      # static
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
            assert kp[t, 0, 0] == pytest.approx(100.0 + 5 * (10 + t))   # x is the same for every joint


def test_bystander_more_confident_than_athlete_is_not_followed(tmp_path, monkeypatch):
    """A static bystander who is more confident than the runner in every frame, including the
    first, must not be picked: the athlete is the person who travels across the frame."""
    kp, conf, info = _run(tmp_path, monkeypatch, athlete_conf_first=0.6)
    for t in range(40):
        if t != 15:
            assert kp[t, 0, 0] == pytest.approx(100.0 + 5 * (10 + t))   # x is the same for every joint


def _person(cx, cy=500.0, c=0.9):
    body = np.stack([np.full(26, cx), cy + np.linspace(-90, 90, 26)], axis=1)
    return body, np.full(26, c)


def _frames(spec):
    """spec: list per frame of [(cx, conf), ...]"""
    out = []
    for people in spec:
        if people:
            ks, ss = zip(*[_person(cx, c=c) for cx, c in people])
            out.append((np.stack(ks), np.stack(ss)))
        else:
            out.append((np.zeros((0, 26, 2)), np.zeros((0, 26))))
    return out


def test_select_athlete_empty_and_single_person():
    from sprintlab.pose import select_athlete

    kp, conf = select_athlete(_frames([[], [], []]))
    assert np.isnan(kp).all() and (conf == 0).all()
    kp, conf = select_athlete(_frames([[(100 + 10 * t, 0.8)] for t in range(20)]))
    assert np.allclose(kp[:, 0, 0], [100 + 10 * t for t in range(20)])


def test_select_athlete_prefers_the_runner_over_a_walking_bystander():
    from sprintlab.pose import select_athlete

    spec = [[(1000 + 0.5 * t, 0.99), (100 + 12 * t, 0.6)] for t in range(40)]   # walker is more confident
    kp, _ = select_athlete(_frames(spec))
    assert np.allclose(kp[:, 0, 0], [100 + 12 * t for t in range(40)])


def test_select_athlete_survives_a_detection_gap_and_keeps_the_track():
    from sprintlab.pose import select_athlete

    spec = [[(100 + 12 * t, 0.8), (1000, 0.95)] for t in range(40)]
    for t in (10, 11, 12):
        spec[t] = [(1000, 0.95)]                      # runner missed for 3 frames
    kp, conf = select_athlete(_frames(spec))
    assert np.isnan(kp[10:13]).all() and (conf[10:13] == 0).all()
    assert kp[20, 0, 0] == 100 + 12 * 20 and kp[9, 0, 0] == 100 + 12 * 9
