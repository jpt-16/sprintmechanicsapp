"""Ground-contact event detection (touchdown / toe-off) from foot keypoints.

Assumptions (all must hold for the numbers to mean anything):
  * static, level, side-on camera (athlete runs across the frame, not toward the camera)
  * flat ground, so the ground is one horizontal line in the image
  * one athlete in frame

Method: a foot is "in contact" when (a) its lowest point is near the ground line and
(b) its speed in the image (the camera is static, so this is ground speed) is small compared
with the athlete's running speed. Runs of contact frames are cleaned up and become contacts.

Timing resolution is one frame (1/fps). At 240 fps that is 4.2 ms, at 60 fps 16.7 ms, which
is too coarse for ground-contact times of 80-120 ms. Prefer 120 fps or higher.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .keypoints import PELVIS, SIDES


@dataclass
class Contact:
    side: str        # "L" or "R"
    touchdown: int   # first frame in contact
    toe_off: int     # first frame back in the air (exclusive end of contact)

    def n_frames(self) -> int:
        return self.toe_off - self.touchdown


def detect_direction(kp: np.ndarray) -> int:
    """+1 if the athlete runs left-to-right in the image, -1 if right-to-left."""
    x = kp[:, PELVIS, 0]
    n = max(3, len(x) // 5)
    return 1 if np.median(x[-n:]) >= np.median(x[:n]) else -1


def normalize_direction(kp: np.ndarray, direction: str = "auto"):
    """Mirror x so the athlete always runs toward +x. Returns (kp_normalized, sign)."""
    if direction == "auto":
        sign = detect_direction(kp)
    elif direction == "ltr":
        sign = 1
    elif direction == "rtl":
        sign = -1
    else:
        raise ValueError("direction must be auto, ltr or rtl")
    out = kp.copy()
    out[..., 0] *= sign
    return out, sign


def leg_length_px(kp: np.ndarray) -> float:
    """Median hip-knee + knee-ankle length over both legs, in pixels."""
    lens = []
    for s in SIDES.values():
        thigh = np.linalg.norm(kp[:, s["hip"]] - kp[:, s["knee"]], axis=1)
        shank = np.linalg.norm(kp[:, s["knee"]] - kp[:, s["ankle"]], axis=1)
        lens.append(thigh + shank)
    return float(np.median(np.concatenate(lens)))


def _foot_centroid(kp: np.ndarray, side: str) -> np.ndarray:
    s = SIDES[side]
    return (kp[:, s["ankle"]] + kp[:, s["heel"]] + kp[:, s["toe"]]) / 3.0


def _foot_lowest_y(kp: np.ndarray, side: str) -> np.ndarray:
    """Image-y of the lowest foot point (largest y = closest to the ground)."""
    s = SIDES[side]
    return np.max(np.stack([kp[:, s["heel"], 1], kp[:, s["toe"], 1], kp[:, s["ankle"], 1]]), axis=0)


def _local_body_speed(kp: np.ndarray, fps: float) -> np.ndarray:
    """Pelvis horizontal speed in px/s, smoothed over ~0.2 s so it follows acceleration."""
    vx = np.abs(np.gradient(kp[:, PELVIS, 0]) * fps)
    w = max(3, int(round(0.2 * fps)))
    kernel = np.ones(w) / w
    return np.convolve(np.pad(vx, (w // 2, w - 1 - w // 2), mode="edge"), kernel, mode="valid")


def _runs(mask: np.ndarray):
    """Yield (start, end_exclusive) for each run of True."""
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0]
    return list(zip(starts, ends))


def _close_gaps(mask: np.ndarray, max_gap: int) -> np.ndarray:
    out = mask.copy()
    for (s, e), (s2, _e2) in zip(_runs(mask)[:-1], _runs(mask)[1:]):
        if s2 - e <= max_gap:
            out[e:s2] = True
    return out


def detect_contacts(kp: np.ndarray, fps: float, rel_speed_thr: float = 0.25,
                    ground_tol_frac: float = 0.03, min_contact_s: float = 0.04,
                    max_contact_s: float = 0.40):
    """Return (contacts sorted by touchdown, debug dict).

    kp must already be direction-normalized and smoothed.
    rel_speed_thr: foot speed below this fraction of the athlete's speed counts as planted.
    ground_tol_frac: how close to the ground line (fraction of leg length) the foot must be.
    """
    T = kp.shape[0]
    leg = leg_length_px(kp)
    body_speed = _local_body_speed(kp, fps)
    thr = np.maximum(rel_speed_thr * body_speed, 0.6 * leg)  # px/s; floor ~0.5 m/s

    lowest = {side: _foot_lowest_y(kp, side) for side in SIDES}
    ground_y = float(np.percentile(np.concatenate(list(lowest.values())), 95))

    max_gap = max(1, int(round(0.008 * fps)))
    min_frames = max(2, int(round(min_contact_s * fps)))
    max_frames = int(round(max_contact_s * fps))

    contacts: list[Contact] = []
    debug = {"leg_px": leg, "ground_y": ground_y, "thr": thr}
    for side in SIDES:
        foot = _foot_centroid(kp, side)
        speed = np.linalg.norm(np.gradient(foot, axis=0), axis=1) * fps
        near_ground = (ground_y - lowest[side]) < ground_tol_frac * leg
        mask = near_ground & (speed < thr)
        mask = _close_gaps(mask, max_gap)
        for s, e in _runs(mask):
            if min_frames <= (e - s) <= max_frames:
                contacts.append(Contact(side, int(s), int(e)))
        debug[f"speed_{side}"] = speed
    contacts.sort(key=lambda c: c.touchdown)
    return contacts, debug
