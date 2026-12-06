"""Synthetic sprint generator with known ground truth, for testing the math.

A kinematic toy model, not a physics simulation: the athlete moves at constant speed, each
foot is planted (world-stationary) during stance and swings between placements otherwise.
It is good enough to check geometry, events and metric definitions. It says nothing about
how a real pose model behaves on real video.
"""

from __future__ import annotations

import numpy as np

from sprintlab.keypoints import (HEAD, L_ANKLE, L_BIG_TOE, L_HEEL, L_HIP, L_KNEE, NECK,
                                 NUM_KEYPOINTS, PELVIS, R_ANKLE, R_BIG_TOE, R_HEEL, R_HIP,
                                 R_KNEE)

SHANK = 0.45


def _hermite(x0, x1, v0, v1, T, s):
    h00 = 2 * s**3 - 3 * s**2 + 1
    h10 = s**3 - 2 * s**2 + s
    h01 = -2 * s**3 + 3 * s**2
    h11 = s**3 - s**2
    return h00 * x0 + h10 * T * v0 + h01 * x1 + h11 * T * v1


def make_sprint(fps=240, duration=2.0, v=8.0, step_time=0.22, gct=0.10, overstride=0.10,
                shin_td_deg=80.0, mpp=0.004, noise_px=0.8, direction=1, seed=0,
                first_td=0.15, lift=0.25, touchdown_foot_speed=-1.5):
    rng = np.random.default_rng(seed)
    T = int(duration * fps)
    t = np.arange(T) / fps

    n_total = int((duration - first_td) / step_time) + 2
    ks = np.arange(-2, n_total + 2)                    # include virtual steps at both ends
    td_times = first_td + step_time * ks
    to_times = td_times + gct
    sides = np.where(ks % 2 == 0, 0, 1)                # 0 = L, 1 = R
    foot_x = v * td_times + overstride                 # world x of each placement

    ankle = np.zeros((2, T, 2))                        # [side, frame, (x, y)]
    theta = np.full((2, T), np.radians(shin_td_deg))
    for side in (0, 1):
        idx = np.where(sides == side)[0]
        for a, b in zip(idx[:-1], idx[1:]):
            td_a, to_a, td_b = td_times[a], to_times[a], td_times[b]
            stance = (t >= td_a) & (t < to_a)
            ankle[side, stance, 0] = foot_x[a]
            ankle[side, stance, 1] = 0.08
            sw = (t >= to_a) & (t < td_b)
            if sw.any():
                T_sw = td_b - to_a
                s = (t[sw] - to_a) / T_sw
                ankle[side, sw, 0] = _hermite(foot_x[a], foot_x[b], 0.0, touchdown_foot_speed,
                                              T_sw, s)
                ankle[side, sw, 1] = 0.08 + lift * np.sin(np.pi * s)
                theta[side, sw] = np.radians(shin_td_deg) + np.radians(30) * np.sin(np.pi * s)

    pelvis = np.stack([v * t, 0.95 + 0.02 * np.sin(2 * np.pi * t / step_time)], axis=1)
    kpw = np.zeros((T, NUM_KEYPOINTS, 2))
    for side, (A, K, H, B, HIP) in enumerate([(L_ANKLE, L_KNEE, L_HEEL, L_BIG_TOE, L_HIP),
                                              (R_ANKLE, R_KNEE, R_HEEL, R_BIG_TOE, R_HIP)]):
        a = ankle[side]
        kpw[:, A] = a
        kpw[:, K] = a + SHANK * np.stack([np.cos(theta[side]), np.sin(theta[side])], axis=1)
        kpw[:, H] = a + np.array([-0.06, -0.06])
        kpw[:, B] = a + np.array([0.15, -0.08])
        kpw[:, HIP] = pelvis
    kpw[:, PELVIS] = pelvis
    kpw[:, NECK] = pelvis + np.array([0.10, 0.55])
    kpw[:, HEAD] = kpw[:, NECK] + np.array([0.05, 0.20])
    for k in range(NUM_KEYPOINTS):  # park all unused points at the neck
        if not kpw[:, k].any():
            kpw[:, k] = kpw[:, NECK]

    ground_px, x0 = 900.0, 4000.0
    px = np.empty_like(kpw)
    px[..., 0] = x0 + direction * kpw[..., 0] / mpp
    px[..., 1] = ground_px - kpw[..., 1] / mpp
    px += rng.normal(0, noise_px, px.shape)
    conf = np.ones((T, NUM_KEYPOINTS))

    truth_contacts = []
    for k, side, tdt, tot in zip(ks, sides, td_times, to_times):
        td_f, to_f = int(np.ceil(tdt * fps)), int(np.ceil(tot * fps))
        if k >= 0 and td_f >= 0 and to_f < T and tdt >= 0:
            truth_contacts.append(("L" if side == 0 else "R", td_f, to_f))
    truth = dict(contacts=truth_contacts, step_length=v * step_time, stride_length=2 * v * step_time,
                 gct=gct, flight=step_time - gct, step_freq=1 / step_time, shin_td=shin_td_deg,
                 overstride=overstride, trunk=float(np.degrees(np.arctan2(0.10, 0.55))), v=v)
    return px, conf, truth
