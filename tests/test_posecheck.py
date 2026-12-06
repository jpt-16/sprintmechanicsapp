import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from synth import make_sprint  # noqa: E402

from sprintlab import posecheck as pc  # noqa: E402
from sprintlab.keypoints import L_SHOULDER, R_SHOULDER  # noqa: E402

H = 1080


def codes(issues):
    return {i.code for i in issues}


def test_side_on_synthetic_passes():
    kp, conf, _ = make_sprint(fps=240)
    m, issues = pc.check_pose(kp, conf, frame_height=H)
    assert m["shoulder_ratio"] < 0.05 and m["height_fraction"] > 0.3
    assert issues == []


def test_head_on_is_rejected():
    kp, conf, _ = make_sprint(fps=240)
    kp[:, L_SHOULDER, 0] -= 90     # shoulders spread across the image like a head-on view
    kp[:, R_SHOULDER, 0] += 90
    _, issues = pc.check_pose(kp, conf, H)
    assert "not_side_on" in codes(issues)


def test_small_athlete_is_rejected_and_borderline_warns():
    kp, conf, _ = make_sprint(fps=240)
    _, issues = pc.check_pose(kp, conf, frame_height=H * 8)     # same athlete in a frame 8x taller
    assert "athlete_too_small" in codes(issues)
    _, issues = pc.check_pose(kp, conf, frame_height=H * 3.2)
    assert "athlete_small" in codes(issues)


def test_untracked_athlete_is_rejected():
    kp, conf, _ = make_sprint(fps=240)
    conf[:] = 0.05
    m, issues = pc.check_pose(kp, conf, H)
    assert codes(issues) == {"athlete_not_found"}
    nan_kp = np.full_like(kp, np.nan)
    assert codes(pc.check_pose(nan_kp, np.ones_like(conf), H)[1]) == {"athlete_not_found"}
