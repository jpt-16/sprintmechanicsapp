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
    kps, confs = [], []
    last_pelvis = None
    for _i, frame in read_frames(video_path, start, end):
        k, s = model(frame)  # k: (P, 26, 2), s: (P, 26)
        if len(k) == 0:
            kps.append(np.full((NUM_KEYPOINTS, 2), np.nan))
            confs.append(np.zeros(NUM_KEYPOINTS))
            continue
        if last_pelvis is None:
            pick = int(np.argmax(s.mean(axis=1)))
        else:  # keep following the same athlete: nearest pelvis to the previous frame
            d = [np.linalg.norm(_pelvis_xy(p) - last_pelvis) for p in k]
            pick = int(np.argmin(d))
        last_pelvis = _pelvis_xy(k[pick])
        kps.append(k[pick])
        confs.append(s[pick])
    info.start_frame = start
    return np.asarray(kps, dtype=np.float64), np.asarray(confs, dtype=np.float64), info


def save_keypoints(path: str, kp: np.ndarray, conf: np.ndarray, info: VideoInfo) -> None:
    np.savez_compressed(path, kp=kp, conf=conf, info=json.dumps(asdict(info)))


def load_keypoints(path: str):
    z = np.load(path, allow_pickle=False)
    info = VideoInfo(**json.loads(str(z["info"])))
    return z["kp"], z["conf"], info
