"""Cleaning and smoothing of raw pose keypoints.

Two smoothers are provided:

* ``butter_zero_phase``: offline zero-phase Butterworth. No lag, so it does not shift
  touchdown/toe-off timing. This is the default for analysis.
* ``one_euro``: the One-Euro filter (Casiez et al., 2012). Good for live preview, but any
  causal filter lags the signal, which biases event timing by a few frames. Use it only
  where lag does not matter.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt


def interpolate_low_confidence(kp: np.ndarray, conf: np.ndarray, min_conf: float = 0.3):
    """Replace low-confidence points by linear interpolation over time.

    kp: (T, K, 2) pixel coordinates; conf: (T, K). Returns (kp_clean, bad_fraction) where
    bad_fraction is (K,) the share of frames that were replaced, so callers can warn about
    keypoints the model never saw well.
    """
    T, K, _ = kp.shape
    out = kp.astype(np.float64).copy()
    bad = (conf < min_conf) | ~np.isfinite(out).all(axis=2)
    t = np.arange(T)
    for k in range(K):
        good = ~bad[:, k]
        if good.all():
            continue
        if good.sum() < 2:
            # Never seen: leave at the frame-0 value (or 0) and let the caller warn.
            fill = out[good][0, k] if good.any() else np.zeros(2)
            out[:, k, :] = fill
            continue
        for c in range(2):
            out[:, k, c] = np.interp(t, t[good], out[good, k, c])
    return out, bad.mean(axis=0)


def butter_zero_phase(series: np.ndarray, fps: float, cutoff_hz: float = 15.0, order: int = 2):
    """Zero-phase low-pass along axis 0. ``order`` is the one-pass order; filtfilt doubles it."""
    if series.shape[0] < 12:
        return series.copy()
    nyq = fps / 2.0
    wn = min(cutoff_hz / nyq, 0.95)
    b, a = butter(order, wn)
    return filtfilt(b, a, series, axis=0)


class OneEuroFilter:
    """Streaming One-Euro filter for array-valued samples."""

    def __init__(self, freq: float, min_cutoff: float = 1.5, beta: float = 0.05, d_cutoff: float = 1.0):
        self.freq, self.min_cutoff, self.beta, self.d_cutoff = freq, min_cutoff, beta, d_cutoff
        self._x = None
        self._dx = None

    @staticmethod
    def _alpha(cutoff: float, freq: float) -> float:
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau * freq)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self._x is None:
            self._x, self._dx = x.copy(), np.zeros_like(x)
            return x
        dx = (x - self._x) * self.freq
        a_d = self._alpha(self.d_cutoff, self.freq)
        self._dx = a_d * dx + (1 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * np.abs(self._dx)
        a = 1.0 / (1.0 + (1.0 / (2.0 * np.pi * cutoff)) * self.freq)
        self._x = a * x + (1 - a) * self._x
        return self._x


def one_euro_series(series: np.ndarray, fps: float, min_cutoff: float = 1.5, beta: float = 0.05):
    f = OneEuroFilter(fps, min_cutoff=min_cutoff, beta=beta)
    return np.stack([f(s) for s in series])


def smooth_keypoints(kp: np.ndarray, conf: np.ndarray, fps: float, method: str = "butter",
                     cutoff_hz: float = 15.0, min_conf: float = 0.3):
    """Interpolate gaps then smooth. Returns (smoothed (T,K,2), bad_fraction (K,))."""
    clean, bad = interpolate_low_confidence(kp, conf, min_conf)
    if method == "none":
        return clean, bad
    if method == "butter":
        T, K, _ = clean.shape
        flat = clean.reshape(T, K * 2)
        return butter_zero_phase(flat, fps, cutoff_hz).reshape(T, K, 2), bad
    if method == "oneeuro":
        return one_euro_series(clean, fps), bad
    raise ValueError(f"unknown filter method: {method}")
