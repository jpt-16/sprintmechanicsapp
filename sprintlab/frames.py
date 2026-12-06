"""Random-access frame reader, used by the labelling tool.

Frame numbers are 0-based indices in decode order, the same indexing ``pose.read_frames``
uses, so a label at frame N refers to the same image the pose model saw as frame N.

OpenCV seeks by keyframe and decodes forward, which is exact for most files but is not
guaranteed for every container (variable frame rate, edit lists). ``tests/test_frames.py``
checks exactness on a synthetic clip; for a new camera/export path, spot-check with
``python -m sprintlab.frames clip.mp4`` (prints the frame count and re-reads a few random
frames both ways).
"""

from __future__ import annotations

import threading
from collections import OrderedDict

import numpy as np


class FrameReader:
    def __init__(self, path: str, fps_override: float | None = None, max_width: int | None = None,
                 cache_size: int = 256):
        import cv2

        self._cv2 = cv2
        self.path = path
        self._cap = cv2.VideoCapture(path)
        if not self._cap.isOpened():
            raise FileNotFoundError(f"cannot open video: {path}")
        self.fps = float(fps_override or self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if self.fps <= 0:
            raise ValueError("could not read fps from the video; pass fps_override")
        self.n_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.max_width = max_width
        self._next = 0  # index of the frame the next cap.read() returns
        self._lock = threading.Lock()
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self._cache_size = cache_size

    def close(self) -> None:
        self._cap.release()

    def _seek(self, idx: int) -> None:
        self._cap.set(self._cv2.CAP_PROP_POS_FRAMES, idx)
        self._next = idx

    def _read_at(self, idx: int) -> np.ndarray:
        """Decode frame ``idx``. Caller holds the lock."""
        if idx < 0:
            raise IndexError(idx)
        if not (self._next <= idx <= self._next + 30):  # cheaper to decode forward than seek
            self._seek(idx)
        while True:
            ok, frame = self._cap.read()
            if not ok:
                self._next = -1000  # force a seek next time; the cursor is unknown
                raise IndexError(f"frame {idx} is past the end of {self.path}")
            self._next += 1
            if self._next - 1 == idx:
                return frame

    def get(self, idx: int) -> np.ndarray:
        """Frame ``idx`` as a BGR image at full resolution."""
        with self._lock:
            return self._read_at(idx)

    def jpeg(self, idx: int, quality: int = 92) -> bytes:
        """Frame ``idx`` as JPEG bytes (downscaled to ``max_width`` if set), LRU-cached."""
        with self._lock:
            if idx in self._cache:
                self._cache.move_to_end(idx)
                return self._cache[idx]
            frame = self._read_at(idx)
            if self.max_width and frame.shape[1] > self.max_width:
                scale = self.max_width / frame.shape[1]
                frame = self._cv2.resize(frame, None, fx=scale, fy=scale,
                                         interpolation=self._cv2.INTER_AREA)
            ok, buf = self._cv2.imencode(".jpg", frame, [self._cv2.IMWRITE_JPEG_QUALITY, quality])
            if not ok:
                raise RuntimeError("JPEG encode failed")
            data = buf.tobytes()
            self._cache[idx] = data
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
            return data


def _main() -> None:  # pragma: no cover - manual spot check
    import argparse

    import cv2

    p = argparse.ArgumentParser(description="Check random-access frame reading on a video")
    p.add_argument("video")
    p.add_argument("--samples", type=int, default=8)
    a = p.parse_args()
    r = FrameReader(a.video)
    print(f"{a.video}: reported {r.n_frames} frames, {r.fps:.2f} fps, {r.width}x{r.height}")
    cap = cv2.VideoCapture(a.video)
    seq = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        seq.append(f)
    print(f"sequential decode found {len(seq)} frames"
          + ("" if len(seq) == r.n_frames else "  <-- DIFFERS from the reported count"))
    rng = np.random.default_rng(0)
    bad = 0
    for i in rng.integers(0, len(seq), a.samples):
        same = np.array_equal(r.get(int(i)), seq[int(i)])
        bad += not same
        print(f"  frame {int(i):5d}: {'ok' if same else 'MISMATCH'}")
    print("random access is exact" if not bad else "random access is NOT exact on this file")


if __name__ == "__main__":  # pragma: no cover
    _main()
