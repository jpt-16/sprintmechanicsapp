"""Pose estimation backend and keypoint file I/O.

Default backend: RTMPose 'body with feet' (Halpe-26) through the ``rtmlib`` package on
onnxruntime. This is NOT yet tested on real footage by the author of this file: it was written
against rtmlib's documented API. Treat the first run as a smoke test.

To move onto NVIDIA's stack later, export the same RTMPose model to TensorRT and swap
``run_rtmpose`` for a function with the same signature. Everything downstream only needs
``kp (T, 26, 2)`` pixel coordinates and ``conf (T, 26)``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict

import numpy as np

from .keypoints import L_HIP, NUM_KEYPOINTS, R_HIP


@dataclass
class VideoInfo:
    fps: float
    n_frames: int
    width: int
    height: int
    start_frame: int = 0  # first frame included in the keypoint arrays


def probe_video(path: str, fps_override: float | None = None) -> VideoInfo:
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    info = VideoInfo(
        fps=float(fps_override or cap.get(cv2.CAP_PROP_FPS) or 0.0),
        n_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    cap.release()
    if info.fps <= 0:
        raise ValueError("could not read fps from the video; pass --fps")
    return info


def read_frames(path: str, start_frame: int = 0, end_frame: int | None = None):
    import cv2

    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    i = start_frame
    while True:
        if end_frame is not None and i >= end_frame:
            break
        ok, frame = cap.read()
        if not ok:
            break
        yield i, frame
        i += 1
    cap.release()


def _pelvis_xy(person_kpts: np.ndarray) -> np.ndarray:
    return (person_kpts[L_HIP] + person_kpts[R_HIP]) / 2.0


def select_athlete(per_frame, max_gap: int = 10, jump_heights: float = 1.5):
    """Pick the athlete out of everyone detected, as one track through the clip.

    per_frame: list of (kp (P,26,2), conf (P,26)), P varying by frame. People are linked
    frame to frame by nearest pelvis (a jump bigger than ``jump_heights`` body heights, or a
    gap longer than ``max_gap`` frames, starts a new track). The athlete is the track whose
    pelvis travels furthest across the image, weighted by how much of the clip it covers: a
    sprinter crosses the frame, a coach or teammate standing nearby does not. This replaces
    "most confident person in the first frame", which picked bystanders.

    Returns kp (T,26,2) and conf (T,26); frames without the athlete are NaN / zero confidence.
    """
    T = len(per_frame)
    tracks = []  # each: {"t": [...], "p": [...], "pel": [...]}
    for t, (k, s) in enumerate(per_frame):
        if len(k) == 0:
            continue
        pel = np.array([_pelvis_xy(p) for p in k])
        height = np.array([np.ptp(p[:, 1]) for p in k])
        cand = []
        for ti, tr in enumerate(tracks):
            if t - tr["t"][-1] > max_gap:
                continue
            d = np.linalg.norm(pel - tr["pel"][-1], axis=1)
            for pi in range(len(k)):
                if d[pi] <= jump_heights * max(height[pi], 20.0):  # 20 px floor for degenerate detections
                    cand.append((d[pi], ti, pi))
        used_t, used_p = set(), set()
        for _d, ti, pi in sorted(cand):
            if ti in used_t or pi in used_p:
                continue
            tr = tracks[ti]
            tr["t"].append(t); tr["p"].append(pi); tr["pel"].append(pel[pi])
            used_t.add(ti); used_p.add(pi)
        for pi in range(len(k)):
            if pi not in used_p:
                tracks.append({"t": [t], "p": [pi], "pel": [pel[pi]]})
    kp = np.full((T, NUM_KEYPOINTS, 2), np.nan)
    conf = np.zeros((T, NUM_KEYPOINTS))
    if not tracks:
        return kp, conf

    def score(tr):
        xs = np.array([q[0] for q in tr["pel"]])
        mean_conf = np.mean([per_frame[t][1][p].mean() for t, p in zip(tr["t"], tr["p"])])
        return (float(np.ptp(xs)) * len(tr["t"]) / T, mean_conf)

    best = max(tracks, key=score)
    for t, p in zip(best["t"], best["p"]):
        kp[t], conf[t] = per_frame[t][0][p], per_frame[t][1][p]
    return kp, conf


def run_rtmpose(video_path: str, info: VideoInfo, start_s: float = 0.0, end_s: float | None = None,
                mode: str = "balanced", device: str = "cpu", backend: str = "onnxruntime",
                start_frame: int | None = None, end_frame: int | None = None):
    """Run pose estimation on a video segment. Returns (kp (T,26,2), conf (T,26), info).

    The window is given in seconds (converted with info.fps) or, preferably for variable-rate
    files, as frame indices (start_frame inclusive, end_frame exclusive), which win if given.
    """
    try:
        from rtmlib import BodyWithFeet
    except ImportError as e:  # pragma: no cover
        raise SystemExit("rtmlib is not installed. Run: pip install rtmlib onnxruntime "
                         "(or onnxruntime-gpu for an NVIDIA GPU)") from e

    model = BodyWithFeet(mode=mode, to_openpose=False, backend=backend, device=device)
    start = start_frame if start_frame is not None else int(round(start_s * info.fps))
    end = end_frame if end_frame is not None else (None if end_s is None else int(round(end_s * info.fps)))
    per_frame = []
    for _i, frame in read_frames(video_path, start, end):
        k, s = model(frame)  # k: (P, 26, 2), s: (P, 26)
        per_frame.append((np.asarray(k, float).reshape(-1, NUM_KEYPOINTS, 2),
                          np.asarray(s, float).reshape(-1, NUM_KEYPOINTS)))
    kp, conf = select_athlete(per_frame)
    info.start_frame = start
    return kp, conf, info


def save_keypoints(path: str, kp: np.ndarray, conf: np.ndarray, info: VideoInfo) -> None:
    np.savez_compressed(path, kp=kp, conf=conf, info=json.dumps(asdict(info)))


def load_keypoints(path: str):
    z = np.load(path, allow_pickle=False)
    info = VideoInfo(**json.loads(str(z["info"])))
    return z["kp"], z["conf"], info
