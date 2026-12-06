"""Command line entry point.

Examples:
  # Full run on a video (needs rtmlib + onnxruntime):
  python -m sprintlab.cli sprint.mp4 --ref-pixels 820 --ref-meters 4.572 --out-dir out

  # Skip pose estimation by reusing saved keypoints:
  python -m sprintlab.cli sprint.mp4 --keypoints-in out/keypoints.npz --meters-per-pixel 0.0042
"""

from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

from .events import detect_contacts, normalize_direction
from .filters import smooth_keypoints
from .metrics import calibration_from_reference, compute_step_metrics, summarize
from .pose import load_keypoints, probe_video, run_rtmpose, save_keypoints


def analyze_keypoints(kp, conf, fps, mpp, filter_method="butter", cutoff_hz=15.0,
                      direction="auto", event_cutoff_hz=30.0, det_params=None):
    """Pure-numpy core: raw keypoints in, contacts + per-step rows + summary out.

    Two smoothing levels: a gentler one (event_cutoff_hz) for finding touchdown and toe-off,
    because heavy smoothing blurs the sharp stop at touchdown and makes it look earlier; and
    the normal one (cutoff_hz) for angles and positions.

    det_params: optional dict of keyword overrides for events.detect_contacts (used by tune.py).
    """
    smooth, bad = smooth_keypoints(kp, conf, fps, method=filter_method, cutoff_hz=cutoff_hz)
    norm, sign = normalize_direction(smooth, direction)
    if filter_method == "butter":
        ev_smooth, _ = smooth_keypoints(kp, conf, fps, method="butter", cutoff_hz=event_cutoff_hz)
        ev_norm, _ = normalize_direction(ev_smooth, "ltr" if sign == 1 else "rtl")
    else:
        ev_norm = norm
    contacts, debug = detect_contacts(ev_norm, fps, **(det_params or {}))
    rows = compute_step_metrics(norm, contacts, fps, mpp)
    summary = summarize(rows)
    warnings = []
    if fps < 100:
        warnings.append(f"fps={fps:.0f}: timing resolution is {1000 / fps:.0f} ms per frame, too "
                        "coarse for ground contact time. Film at 120 fps or higher.")
    if len(contacts) < 4:
        warnings.append("fewer than 4 ground contacts found; check camera angle, calibration "
                        "and that the athlete is fully in frame.")
    names = {15: "L ankle", 16: "R ankle", 20: "L toe", 21: "R toe", 24: "L heel", 25: "R heel"}
    for idx, name in names.items():
        if bad[idx] > 0.25:
            warnings.append(f"{name} had low confidence in {bad[idx] * 100:.0f}% of frames; "
                            "foot metrics may be unreliable.")
    return dict(smooth=smooth, norm=norm, sign=sign, contacts=contacts, rows=rows, summary=summary,
                warnings=warnings, debug=debug)


def write_outputs(out_dir, result, fps, mpp):
    os.makedirs(out_dir, exist_ok=True)
    rows = result["rows"]
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump({"fps": fps, "meters_per_pixel": mpp, "summary": result["summary"],
                   "warnings": result["warnings"], "steps": rows}, f, indent=2)
    if rows:
        with open(os.path.join(out_dir, "steps.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description="Sprint mechanics from side-on video")
    p.add_argument("video")
    cal = p.add_mutually_exclusive_group(required=True)
    cal.add_argument("--meters-per-pixel", type=float)
    cal.add_argument("--ref-pixels", type=float, help="pixel distance between two reference marks")
    p.add_argument("--ref-meters", type=float, help="real distance of the reference marks")
    p.add_argument("--fps", type=float, help="override fps read from the file")
    p.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    p.add_argument("--end", type=float, default=None, help="end time in seconds")
    p.add_argument("--filter", choices=["butter", "oneeuro", "none"], default="butter")
    p.add_argument("--cutoff", type=float, default=15.0, help="Butterworth cutoff in Hz")
    p.add_argument("--direction", choices=["auto", "ltr", "rtl"], default="auto")
    p.add_argument("--device", default="cpu", help="cpu or cuda")
    p.add_argument("--mode", default="balanced", help="rtmlib mode: performance, balanced, lightweight")
    p.add_argument("--keypoints-in", help="reuse keypoints saved by an earlier run (skips pose)")
    p.add_argument("--out-dir", default="out")
    p.add_argument("--no-render", action="store_true")
    a = p.parse_args(argv)

    if a.meters_per_pixel:
        mpp = a.meters_per_pixel
    else:
        if not a.ref_meters:
            p.error("--ref-pixels needs --ref-meters")
        mpp = calibration_from_reference(a.ref_pixels, a.ref_meters)

    info = probe_video(a.video, a.fps)
    if a.keypoints_in:
        kp, conf, saved = load_keypoints(a.keypoints_in)
        info.start_frame = saved.start_frame
    else:
        kp, conf, info = run_rtmpose(a.video, info, a.start, a.end, a.mode, a.device)
        os.makedirs(a.out_dir, exist_ok=True)
        save_keypoints(os.path.join(a.out_dir, "keypoints.npz"), kp, conf, info)

    result = analyze_keypoints(kp, conf, info.fps, mpp, a.filter, a.cutoff, a.direction)
    write_outputs(a.out_dir, result, info.fps, mpp)

    if not a.no_render:
        from .render import render_overlay
        kp_orig = result["smooth"]  # smooth is in original orientation
        render_overlay(a.video, os.path.join(a.out_dir, "annotated.mp4"), kp_orig,
                       result["contacts"], result["rows"], info)

    s = result["summary"]
    print(f"contacts found: {s['n_contacts']}")
    for k in ("gct_s", "flight_before_s", "step_freq_hz", "step_length_m",
              "shin_angle_td_deg", "overstride_m", "trunk_lean_td_deg"):
        if s.get(k):
            print(f"  {k:22s} mean {s[k]['mean']:.3f}  sd {s[k]['sd']:.3f}  (n={s[k]['n']})")
    for w in result["warnings"]:
        print("WARNING:", w)


if __name__ == "__main__":
    main()
