"""Shared post-pose pipeline used by both the CLI and the API.

keypoints -> pose gate -> analysis (events, metrics, fps gate) -> public result dict.
Keeping this in one place means the two front ends cannot drift apart on what gets rejected,
withheld or labelled.
"""

from __future__ import annotations

import json

import numpy as np

from .cli import analyze_keypoints
from .posecheck import check_pose

VALIDATION = {
    "status": "not_validated",
    "note": ("Event timing and metrics have not yet been compared with hand-labelled real footage. "
             "Treat numbers as estimates, not measurements."),
}
DISCLAIMER = ("SpeedLens is a coaching aid, not medical advice. If something hurts, stop and talk to "
              "a coach or a clinician.")


class Rejected(Exception):
    """The clip failed the keypoint-level gate. ``quality`` explains why."""

    def __init__(self, quality: dict):
        super().__init__("clip rejected by the quality gate")
        self.quality = quality


def _plain(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not serialisable: {type(o)}")


def analyze(kp, conf, info, mpp: float, video_report: dict | None = None, *, skip_check: bool = False,
            force: bool = False, direction: str = "auto", filter_method: str = "butter",
            cutoff_hz: float = 15.0) -> dict:
    """Run the pose gate and the analysis. Returns analyze_keypoints' dict plus ``quality``.

    Raises Rejected if the pose gate rejects and ``force`` is not set.
    """
    quality = {"video": video_report, "pose": None}
    if not skip_check:
        metrics, issues = check_pose(kp, conf, info.height)
        quality["pose"] = {"metrics": metrics, "issues": [i.__dict__ for i in issues]}
        if any(i.severity == "reject" for i in issues) and not force:
            raise Rejected(quality)
    result = analyze_keypoints(kp, conf, info.fps, mpp, filter_method, cutoff_hz, direction)
    result["quality"] = quality
    return result


def to_public(result: dict, info, mpp: float) -> dict:
    """The JSON-safe object a client receives. No arrays, no internals."""
    out = {
        "fps": info.fps,
        "meters_per_pixel": mpp,
        "mode": result["summary"].get("mode"),
        "summary": result["summary"],
        "steps": result["rows"],
        "warnings": result["warnings"],
        "quality": result.get("quality"),
        "validation": VALIDATION,
        "disclaimer": DISCLAIMER,
    }
    return json.loads(json.dumps(out, default=_plain))
