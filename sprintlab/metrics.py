"""Biomechanical metrics from contacts + smoothed keypoints.

Conventions (world frame: x = direction of travel, y = up, meters):
  shin_angle   angle of the shank (ankle -> knee) above the horizontal, measured on the
               front side. 90 = vertical. Below 90 the knee is ahead of the ankle (shin
               leaning forward, typical of acceleration). Above 90 the foot is ahead of the
               knee (a braking posture).
  overstride   horizontal distance the ankle is AHEAD of the pelvis at touchdown. Positive
               means the foot lands in front of the body. The pelvis is only a stand-in for
               the center of mass.
  trunk_lean   trunk angle from vertical (pelvis -> neck), positive = leaning forward.
  step_length  distance between the contact points of consecutive (alternating) feet.
  stride_len   distance between consecutive contacts of the same foot.
"""

from __future__ import annotations

import numpy as np

from .events import Contact, leg_length_px
from .keypoints import NECK, PELVIS, SIDES


def calibration_from_reference(ref_pixels: float, ref_meters: float) -> float:
    """Meters per pixel from a known distance in the running plane (e.g. two cones)."""
    if ref_pixels <= 0 or ref_meters <= 0:
        raise ValueError("reference distances must be positive")
    return ref_meters / ref_pixels


def to_world(kp: np.ndarray, mpp: float) -> np.ndarray:
    """Pixels (y down) to meters (y up). Only relative geometry matters."""
    out = kp * mpp
    out[..., 1] *= -1.0
    return out


def shin_angle_deg(knee: np.ndarray, ankle: np.ndarray) -> float:
    d = knee - ankle
    return float(np.degrees(np.arctan2(d[1], d[0])))


def trunk_lean_deg(pelvis: np.ndarray, neck: np.ndarray) -> float:
    d = neck - pelvis
    return float(np.degrees(np.arctan2(d[0], d[1])))


def compute_step_metrics(kp: np.ndarray, contacts: list[Contact], fps: float, mpp: float):
    """Per-contact metrics (a list of dicts, one per contact, in time order)."""
    W = to_world(kp, mpp)
    T = kp.shape[0]
    leg_m = leg_length_px(kp) * mpp
    rows = []
    for i, c in enumerate(contacts):
        s = SIDES[c.side]
        td, to = c.touchdown, min(c.toe_off, T - 1)
        ankle_x = float(np.median(W[c.touchdown:c.toe_off, s["ankle"], 0]))
        row = {
            "step": i + 1,
            "side": c.side,
            "touchdown_frame": c.touchdown,
            "toe_off_frame": c.toe_off,
            "touchdown_s": c.touchdown / fps,
            "gct_s": (c.toe_off - c.touchdown) / fps,
            "shin_angle_td_deg": shin_angle_deg(W[td, s["knee"]], W[td, s["ankle"]]),
            "shin_angle_to_deg": shin_angle_deg(W[to, s["knee"]], W[to, s["ankle"]]),
            "overstride_m": float(W[td, s["ankle"], 0] - W[td, PELVIS, 0]),
            "trunk_lean_td_deg": trunk_lean_deg(W[td, PELVIS], W[td, NECK]),
            "foot_x_m": ankle_x,
            "flight_before_s": None,
            "step_time_s": None,
            "step_freq_hz": None,
            "step_length_m": None,
            "stride_length_m": None,
        }
        row["overstride_pct_leg"] = 100.0 * row["overstride_m"] / leg_m if leg_m > 0 else None
        if i >= 1:
            prev = contacts[i - 1]
            if prev.side != c.side:
                flight = (c.touchdown - prev.toe_off) / fps
                row["flight_before_s"] = flight if flight >= 0 else None
                step_t = (c.touchdown - prev.touchdown) / fps
                row["step_time_s"] = step_t
                row["step_freq_hz"] = 1.0 / step_t if step_t > 0 else None
                row["step_length_m"] = ankle_x - rows[i - 1]["foot_x_m"]
        if i >= 2 and contacts[i - 2].side == c.side:
            row["stride_length_m"] = ankle_x - rows[i - 2]["foot_x_m"]
        rows.append(row)
    return rows


def summarize(rows: list[dict]) -> dict:
    """Mean and standard deviation of each numeric metric over all steps with a value."""
    keys = ["gct_s", "flight_before_s", "step_freq_hz", "step_length_m", "stride_length_m",
            "shin_angle_td_deg", "shin_angle_to_deg", "overstride_m", "overstride_pct_leg",
            "trunk_lean_td_deg"]
    out = {"n_contacts": len(rows)}
    for k in keys:
        vals = np.array([r[k] for r in rows if r.get(k) is not None], dtype=float)
        out[k] = ({"mean": float(vals.mean()), "sd": float(vals.std()), "n": int(len(vals))}
                  if len(vals) else None)
    # Left/right asymmetry of ground contact time, a coaching-relevant flag.
    by_side = {s: [r["gct_s"] for r in rows if r["side"] == s] for s in SIDES}
    if all(len(v) >= 2 for v in by_side.values()):
        l, r = np.mean(by_side["L"]), np.mean(by_side["R"])
        out["gct_asymmetry_pct"] = float(100.0 * abs(l - r) / ((l + r) / 2))
    return out


# Metrics that depend on WHICH frame touchdown / toe-off falls on. One frame of error moves
# them directly, so they are withheld when frames are too coarse. The rest are averages over
# many steps (step frequency, step length, trunk lean) where per-step frame error averages out.
# Which side of this line each metric belongs on is a design judgement, not yet measured.
TIMING_SENSITIVE_ROW_KEYS = ("gct_s", "flight_before_s", "shin_angle_td_deg", "shin_angle_to_deg",
                             "overstride_m", "overstride_pct_leg")
TIMING_SENSITIVE_SUMMARY_KEYS = TIMING_SENSITIVE_ROW_KEYS + ("gct_asymmetry_pct",)
MIN_FPS_FOR_CONTACT_METRICS = 120.0


def gate_by_fps(rows: list[dict], summary: dict, fps: float, min_fps: float = MIN_FPS_FOR_CONTACT_METRICS):
    """Withhold contact-timing metrics at low frame rates. Returns (rows, summary), new objects.

    Adds summary["mode"] ("full" or "summary"), summary["timing_resolution_ms"] and, in
    summary mode, summary["withheld"] listing what was removed, so a client can say why.
    """
    full = fps >= min_fps
    new_rows = [dict(r) for r in rows]
    new_sum = dict(summary)
    new_sum["mode"] = "full" if full else "summary"
    new_sum["timing_resolution_ms"] = 1000.0 / fps
    if not full:
        for r in new_rows:
            for k in TIMING_SENSITIVE_ROW_KEYS:
                if k in r:
                    r[k] = None
        for k in TIMING_SENSITIVE_SUMMARY_KEYS:
            if k in new_sum:
                new_sum[k] = None
        new_sum["withheld"] = list(TIMING_SENSITIVE_SUMMARY_KEYS)
    return new_rows, new_sum
