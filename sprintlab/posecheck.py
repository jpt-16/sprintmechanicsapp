"""Keypoint-level gate: is this a usable side-on view of one athlete? Runs after pose.

Two checks, both from the keypoints themselves:
  side-on    the shoulders overlap when seen from the side and spread when seen head-on, so
             |left shoulder x - right shoulder x| / torso length is small for a side-on view.
  size       the athlete's head-to-foot height as a fraction of the frame height; too small and
             the feet are a few pixels, so pose cannot place heel and toe.

Thresholds are provisional: set from TWO real clips (head-on 0.67 / 0.06, side-on 0.05 / 0.30
for ratio / height fraction) plus synthetic data. They separate those two clearly but have not
been tested on a range of camera angles (a 3/4 view will land in between).
"""

from __future__ import annotations

import numpy as np

from .clipcheck import Issue
from .keypoints import (HEAD, L_ANKLE, L_BIG_TOE, L_HEEL, L_SHOULDER, NECK, PELVIS, R_ANKLE,
                        R_BIG_TOE, R_HEEL, R_SHOULDER)

REJECT_SHOULDER_RATIO = 0.45
WARN_SHOULDER_RATIO = 0.30
REJECT_HEIGHT_FRAC = 0.10
WARN_HEIGHT_FRAC = 0.20
MIN_CONF = 0.3
MIN_USABLE_FRAC = 0.5      # share of frames where the torso points are tracked at all


def pose_metrics(kp: np.ndarray, conf: np.ndarray, frame_height: float) -> dict:
    torso_pts = [L_SHOULDER, R_SHOULDER, NECK, PELVIS, HEAD]
    ok = (conf[:, torso_pts].min(axis=1) > MIN_CONF) & np.isfinite(kp[:, torso_pts]).all(axis=(1, 2))
    out = {"usable_fraction": float(ok.mean()), "shoulder_ratio": None, "height_fraction": None}
    if ok.sum() < 5:
        return out
    shoulders = np.abs(kp[:, L_SHOULDER, 0] - kp[:, R_SHOULDER, 0])
    torso = np.linalg.norm(kp[:, NECK] - kp[:, PELVIS], axis=1)
    out["shoulder_ratio"] = float(np.median((shoulders / np.maximum(torso, 1e-6))[ok]))
    feet = [L_ANKLE, R_ANKLE, L_HEEL, R_HEEL, L_BIG_TOE, R_BIG_TOE]
    height = np.max(kp[:, feet, 1], axis=1) - kp[:, HEAD, 1]
    out["height_fraction"] = float(np.median(height[ok]) / max(frame_height, 1))
    return out


def check_pose(kp: np.ndarray, conf: np.ndarray, frame_height: float) -> tuple[dict, list[Issue]]:
    m = pose_metrics(kp, conf, frame_height)
    issues: list[Issue] = []
    if m["shoulder_ratio"] is None or m["usable_fraction"] < MIN_USABLE_FRAC:
        issues.append(Issue("athlete_not_found", "reject",
                            "The athlete's body was not tracked in most of the clip. Keep the whole body "
                            "in frame, with a plain background and good light."))
        return m, issues
    r, hf = m["shoulder_ratio"], m["height_fraction"]
    if r > REJECT_SHOULDER_RATIO:
        issues.append(Issue("not_side_on", "reject",
                            "The athlete is facing the camera, not running across the frame. Film from the "
                            "side, square to the lane."))
    elif r > WARN_SHOULDER_RATIO:
        issues.append(Issue("angled_view", "warn",
                            "The camera looks slightly angled to the lane; angles and lengths will be less "
                            "accurate. Film square to the lane."))
    if hf < REJECT_HEIGHT_FRAC:
        issues.append(Issue("athlete_too_small", "reject",
                            f"The athlete fills only {hf * 100:.0f}% of the frame height, too small to place "
                            "the feet. Move the camera closer or zoom in before filming."))
    elif hf < WARN_HEIGHT_FRAC:
        issues.append(Issue("athlete_small", "warn",
                            f"The athlete fills {hf * 100:.0f}% of the frame height; foot tracking may be "
                            "poor. Move closer if you can."))
    return m, issues
