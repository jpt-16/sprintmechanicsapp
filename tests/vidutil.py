"""Tiny video helpers for tests: a clip whose every frame encodes its own index."""

import numpy as np

BITS = 12
BLOCK = 24


def frame_with_index(i: int, w: int = 320, h: int = 240) -> np.ndarray:
    img = np.full((h, w, 3), 128, np.uint8)
    for b in range(BITS):
        v = 255 if (i >> b) & 1 else 0
        img[10:10 + BLOCK, 10 + b * BLOCK:10 + (b + 1) * BLOCK] = v
    return img


def decode_index(img: np.ndarray) -> int:
    i = 0
    for b in range(BITS):
        patch = img[10 + 6:10 + BLOCK - 6, 10 + b * BLOCK + 6:10 + (b + 1) * BLOCK - 6]
        if patch.mean() > 127:
            i |= 1 << b
    return i


def write_index_video(path: str, n: int = 150, fps: float = 120.0) -> str:
    import cv2

    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    for i in range(n):
        w.write(frame_with_index(i))
    w.release()
    return path
