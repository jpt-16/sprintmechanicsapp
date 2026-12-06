"""Video-level quality gate: decide, before pose estimation, what a clip can support.

  python -m sprintlab.clipcheck clip.mp4

Levels:
  full     frame rate and timing good enough for contact-time metrics
  summary  usable for run-level averages only (step frequency, step length, trunk lean)
  reject   timing or camera problems make the numbers unreliable; ask for a new clip

What it checks, all from the file itself:
  * real frame timestamps, not the nominal fps (phones lie; slow-mo exports often say 30)
  * uneven frame timing (screen recordings, re-encodes) and repeated frames (slowed or
    frame-rate-converted video, where the true timing is unknown)
  * the longest stretch at one steady frame rate (iPhone slow-mo files can mix rates)
  * camera panning (the pipeline assumes a fixed camera and one horizontal ground line)
  * resolution

Known limits (found by review, not yet fixed):
  * Camera motion is the median motion of tracked background corners. If the athlete fills
    more than about half the frame, the median follows the athlete and a steady camera can
    read as panning. The film guide asks for the whole body in frame, which keeps this rare.
  * Screen recordings are caught only indirectly (low fps, repeated frames, panning). A clean
    60 fps screen recording of a real 120 fps video is not detectable from timing alone.
  * Digital zoom / focal changes are not detected.

Thresholds are constants below. They were set from reasoning plus a handful of real clips
(see tests/test_clipcheck.py) and have NOT been validated on a large set. Treat them as
starting points, not as measured error rates.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field

import numpy as np

MIN_FULL_FPS = 120.0       # below this, one frame is >8 ms: too coarse for ~100 ms contacts
MIN_ANY_FPS = 25.0         # below this nothing useful can be measured
TIMING_TOL = 0.25          # an interval within +-25% of the segment median is "on rate"
MAX_JITTER = 0.05          # more than 5% off-rate intervals inside the segment = uneven timing
MAX_DUP_FRACTION = 0.30    # share of repeated frames (among frames with motion) that rejects
DUP_REL = 0.10             # a pair is "the same picture" if it differs < 10% of the clip's typical change
MIN_MOTION_DIFF = 0.10     # mean abs gray difference (0-255) below which a pair is just noise
MAX_PAN_REJECT = 0.12      # cumulative camera drift as a fraction of frame width
MAX_PAN_WARN = 0.04
MIN_SEGMENT_S = 1.0
MIN_SHORT_SIDE = 720
REJECT_SHORT_SIDE = 480


@dataclass
class Issue:
    code: str
    severity: str  # "reject" | "limit" | "warn"
    message: str


@dataclass
class ClipReport:
    level: str = "full"
    nominal_fps: float = 0.0
    measured_fps: float = 0.0
    n_frames: int = 0
    width: int = 0
    height: int = 0
    duration_s: float = 0.0
    timing_jitter: float = 0.0
    duplicate_fraction: float = 0.0
    camera_drift: float = 0.0
    usable_start: int = 0       # first / last frame of the steady-rate stretch (inclusive)
    usable_end: int = 0
    timing_resolution_ms: float = 0.0
    issues: list = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


def timing_segments(t_ms: np.ndarray, tol: float = TIMING_TOL, window: int = 15):
    """Longest stretch of frames at one steady rate.

    Returns dict(fps, start, end, jitter, coverage) or None if there are too few frames.
    start/end are frame indices, inclusive. A new segment starts when the rolling-median
    frame interval moves more than ``tol`` away from the segment's first value.
    """
    t = np.asarray(t_ms, float)
    if len(t) < 4:
        return None
    d = np.diff(t)
    if (d <= 0).any():  # timestamps must increase; broken files are rejected upstream
        d = np.where(d <= 0, np.nan, d)
        if np.isnan(d).all():
            return None
        d = np.where(np.isnan(d), np.nanmedian(d), d)
    pad = window // 2
    padded = np.pad(d, pad, mode="edge")
    rm = np.array([np.median(padded[i:i + window]) for i in range(len(d))])
    segs, start, ref = [], 0, rm[0]
    for i in range(1, len(d)):
        if abs(rm[i] - ref) / ref > tol:
            segs.append((start, i))
            start, ref = i, rm[i]
    segs.append((start, len(d)))
    s, e = max(segs, key=lambda x: x[1] - x[0])
    seg = d[s:e]
    med = float(np.median(seg))
    jitter = float(np.mean(np.abs(seg - med) / med > tol))
    return {"fps": 1000.0 / med, "start": int(s), "end": int(e), "jitter": jitter,
            "coverage": float((e - s) / len(d))}


def duplicate_fraction(diffs: np.ndarray) -> float:
    """Share of near-identical consecutive frames among frames that have motion nearby.

    ``diffs`` are mean absolute grey differences between consecutive frames. The test is
    relative to the clip's own typical frame-to-frame change (scene brightness and speed vary
    too much for a fixed number), and only pairs with motion within +-5 frames are counted:
    an athlete standing still at the start gives small differences for honest reasons.
    """
    d = np.asarray(diffs, float)
    moving = d[d > MIN_MOTION_DIFF]
    if len(moving) < 10:
        return 0.0
    typical = float(np.median(moving))
    k = 5
    padded = np.pad(d, k, mode="edge")
    active = np.array([padded[i:i + 2 * k + 1].max() > 0.5 * typical for i in range(len(d))])
    if active.sum() < 10:
        return 0.0
    return float(np.mean(d[active] < max(0.02, DUP_REL * typical)))


def camera_drift(shifts: np.ndarray, width: int, height: int | None = None) -> float:
    """Largest cumulative camera drift between any two frames, as a fraction of the frame size.

    ``shifts`` is (N, 2) per-frame (dx, dy) in full-resolution pixels. Vertical drift matters as
    much as horizontal: the pipeline assumes one horizontal ground line. Returns the larger of
    the horizontal (over width) and vertical (over height) drift.
    """
    sh = np.asarray(shifts, float).reshape(-1, 2)
    if len(sh) == 0:
        return 0.0
    c = np.cumsum(sh, axis=0)
    span = c.max(axis=0) - c.min(axis=0)
    return float(max(span[0] / max(width, 1), span[1] / max(height or width, 1)))


def _median_flow(cv2, a: np.ndarray, b: np.ndarray, min_points: int = 25):
    """Camera motion (dx, dy) between two frames: the MEDIAN motion of tracked corners.

    The median ignores the athlete (a minority of the points); phase correlation does not,
    and was measured to read a static camera as moving when a bright athlete crossed it.
    """
    pts = cv2.goodFeaturesToTrack(a, maxCorners=300, qualityLevel=0.01, minDistance=6)
    if pts is None or len(pts) < min_points:
        return 0.0, 0.0
    nxt, st, _err = cv2.calcOpticalFlowPyrLK(a, b, pts, None, winSize=(21, 21), maxLevel=3)
    good = st.ravel() == 1
    if good.sum() < min_points:
        return 0.0, 0.0
    flow = (nxt - pts)[good][:, 0, :]
    return float(np.median(flow[:, 0])), float(np.median(flow[:, 1]))


def _scan(path: str):
    """One pass over the video: timestamps, frame differences, background shifts."""
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    nominal = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    times, diffs, shifts = [], [], []
    prev = None
    small_w = 320
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        times.append(cap.get(cv2.CAP_PROP_POS_MSEC))
        scale = small_w / frame.shape[1]
        g = cv2.cvtColor(cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY)
        if prev is not None:
            diffs.append(float(np.abs(g.astype(np.float32) - prev.astype(np.float32)).mean()))
            dx, dy = _median_flow(cv2, prev, g)
            shifts.append((dx * (w / small_w), dy * (w / small_w)))
        prev = g
    cap.release()
    return nominal, w, h, np.array(times), np.array(diffs), np.array(shifts).reshape(-1, 2)


def check_clip(path: str) -> ClipReport:
    nominal, w, h, t, diffs, shifts = _scan(path)
    r = ClipReport(nominal_fps=nominal, n_frames=len(t), width=w, height=h)
    add = lambda code, sev, msg: r.issues.append(Issue(code, sev, msg))  # noqa: E731
    if len(t) < 4:
        add("too_short", "reject", "The clip has almost no frames.")
        r.level = "reject"
        return r
    seg = timing_segments(t)
    if seg is None:
        add("bad_timestamps", "reject", "The file's frame timestamps are unreadable.")
        r.level = "reject"
        return r
    r.measured_fps = seg["fps"]
    r.timing_jitter = seg["jitter"]
    r.usable_start, r.usable_end = seg["start"], seg["end"]
    r.duration_s = float(t[-1] - t[0]) / 1000.0
    r.timing_resolution_ms = 1000.0 / seg["fps"]
    r.duplicate_fraction = duplicate_fraction(diffs)
    r.camera_drift = camera_drift(shifts, w, h)

    if r.measured_fps < MIN_ANY_FPS:
        add("fps_too_low", "reject", f"{r.measured_fps:.0f} fps is too slow to measure anything.")
    elif r.measured_fps < MIN_FULL_FPS:
        add("fps_low", "limit", f"{r.measured_fps:.0f} fps: one frame is {r.timing_resolution_ms:.0f} ms, "
            "too coarse for contact time, flight time or touchdown angles. Run summary only; "
            "film in Slo-mo at 120 fps or higher for the rest.")
    if seg["jitter"] > MAX_JITTER:
        add("uneven_timing", "reject", f"{seg['jitter'] * 100:.0f}% of frames arrive off-rate. This is "
            "typical of a screen recording or a re-encoded copy, where frame times are not real.")
    if r.duplicate_fraction > MAX_DUP_FRACTION:
        add("repeated_frames", "reject", f"{r.duplicate_fraction * 100:.0f}% of frames repeat the one before. "
            "The video was slowed down or converted from a lower frame rate, so the true time "
            "between pictures is unknown. Use the original recording.")
    if (seg["end"] - seg["start"]) / seg["fps"] < MIN_SEGMENT_S:
        add("segment_short", "reject", "No steady stretch of at least one second at one frame rate.")
    elif seg["coverage"] < 0.6:
        add("partial_rate", "warn", f"Only frames {seg['start']} to {seg['end']} are at a steady "
            f"{seg['fps']:.0f} fps; the rest is at another rate and will be skipped.")
    if r.camera_drift > MAX_PAN_REJECT:
        add("camera_pan", "reject", f"The camera moved (drift {r.camera_drift * 100:.0f}% of the frame width). "
            "Use a tripod; a panning camera breaks scale and the ground line.")
    elif r.camera_drift > MAX_PAN_WARN:
        add("camera_shake", "warn", f"The camera drifted {r.camera_drift * 100:.0f}% of the frame width; "
            "results may be less accurate. Use a tripod.")
    short = min(w, h)
    if short < REJECT_SHORT_SIDE:
        add("resolution_low", "reject", f"{w}x{h} is too small to see the feet.")
    elif short < MIN_SHORT_SIDE:
        add("resolution_warn", "warn", f"{w}x{h} is low; feet may be tracked poorly. Film at 1080p.")

    sev = {i.severity for i in r.issues}
    r.level = "reject" if "reject" in sev else "summary" if "limit" in sev else "full"
    return r


def main(argv=None):
    p = argparse.ArgumentParser(description="Check a clip before analysing it")
    p.add_argument("video")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    r = check_clip(a.video)
    if a.json:
        print(json.dumps(r.to_dict(), indent=1))
    else:
        print(f"{a.video}: {r.level.upper()}  measured {r.measured_fps:.1f} fps (file says {r.nominal_fps:.1f}), "
              f"{r.width}x{r.height}, {r.duration_s:.1f} s")
        for i in r.issues:
            print(f"  [{i.severity}] {i.code}: {i.message}")
    return 0 if r.level != "reject" else 2


if __name__ == "__main__":
    raise SystemExit(main())
