"""Validation harness: run the pipeline on real clips and compare with hand-labelled contacts.

  python -m tools.validate clips/ clips/labels.csv --md report.md

labels.csv columns: clip, side, touchdown_frame, toe_off_frame
  clip             file name in the folder, with or without extension
  side             L or R
  touchdown_frame  first video frame with the foot on the ground  (frame index in the ORIGINAL video, from 0)
  toe_off_frame    first video frame with the foot off the ground (contact = [touchdown, toe_off))
These are the same definitions the label tool uses (LABELLING.md).

Error = detected minus hand label. Positive touchdown/toe-off error = detector late. Positive GCT error = too long.
Milliseconds use the clip's MEASURED frame rate (from file timestamps), not the nominal one.

What this measures: event-detection error of the whole pipeline on the clips you labelled (pose model + detector).
What it does not: calibration error, label error (see sprintlab.evaluate repeat), or anything about clips you did not label.

Re-running after changing detector parameters is cheap: pose keypoints are cached in --cache, keyed on the video file
and pose mode, so only the detector reruns.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import subprocess
import sys
from dataclasses import dataclass

import numpy as np

from sprintlab.cli import analyze_keypoints
from sprintlab.evaluate import evaluate_contacts
from sprintlab.events import Contact
from sprintlab.pose import load_keypoints, probe_video, save_keypoints

VIDEO_EXT = (".mov", ".mp4", ".m4v")
COLUMNS = ("clip", "side", "touchdown_frame", "toe_off_frame")


class LabelsError(ValueError):
    pass


# ------------------------------------------------------------------ labels.csv

def read_labels_csv(path: str) -> dict[str, list[Contact]]:
    """{clip name: contacts sorted by touchdown}. Refuses anything ambiguous instead of guessing."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        missing = [c for c in COLUMNS if c not in (rd.fieldnames or [])]
        if missing:
            raise LabelsError(f"{path}: missing column(s) {missing}; expected {list(COLUMNS)}")
        out: dict[str, list[Contact]] = {}
        for n, row in enumerate(rd, start=2):
            where = f"{path} line {n}"
            clip, side = (row["clip"] or "").strip(), (row["side"] or "").strip().upper()
            if not clip:
                raise LabelsError(f"{where}: empty clip name")
            if side not in ("L", "R"):
                raise LabelsError(f"{where}: side must be L or R, got {row['side']!r}")
            try:
                td, to = int(row["touchdown_frame"]), int(row["toe_off_frame"])
            except (TypeError, ValueError):
                raise LabelsError(f"{where}: frame numbers must be whole numbers") from None
            if td < 0 or to <= td:
                raise LabelsError(f"{where}: need 0 <= touchdown_frame < toe_off_frame, got {td}, {to}")
            out.setdefault(os.path.splitext(clip)[0], []).append(Contact(side, td, to))
    for clip, cs in out.items():
        cs.sort(key=lambda c: c.touchdown)
        for side in ("L", "R"):
            same = [c for c in cs if c.side == side]
            for a, b in zip(same, same[1:]):
                if b.touchdown < a.toe_off:
                    raise LabelsError(f"{clip}: {side} contacts overlap at frames {a.touchdown}-{a.toe_off} and "
                                      f"{b.touchdown}-{b.toe_off}")
    return out


def find_video(folder: str, clip: str) -> str:
    for ext in VIDEO_EXT:
        for e in (ext, ext.upper()):
            p = os.path.join(folder, clip + e)
            if os.path.exists(p):
                return p
    raise FileNotFoundError(f"no video for clip '{clip}' in {folder} (looked for {', '.join(VIDEO_EXT)})")


# ------------------------------------------------------------------ pose with cache

def _key(video: str, mode: str) -> dict:
    st = os.stat(video)
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "mode": mode}


def get_keypoints(video: str, cache_dir: str, mode: str, device: str, pose_fn=None, check=True):
    """-> (kp, conf, info, clip_report|None, from_cache). info.fps is the measured fps when the check ran."""
    os.makedirs(cache_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(video))[0]
    npz, meta_p = os.path.join(cache_dir, f"{stem}.{mode}.npz"), os.path.join(cache_dir, f"{stem}.{mode}.json")
    key = _key(video, mode)
    if os.path.exists(npz) and os.path.exists(meta_p):
        with open(meta_p) as f:
            meta = json.load(f)
        if meta.get("key") == key:
            kp, conf, info = load_keypoints(npz)
            return kp, conf, info, meta.get("report"), True
    report, window = None, {}
    info = probe_video(video)
    if check:
        from sprintlab.clipcheck import check_clip
        rep = check_clip(video)
        report = rep.to_dict()
        if rep.measured_fps and rep.measured_fps > 0:
            info.fps = rep.measured_fps
        if any(i.code == "partial_rate" for i in rep.issues):
            window = {"start_frame": rep.usable_start, "end_frame": rep.usable_end + 1}
    if pose_fn is None:
        from sprintlab.pose import run_rtmpose
        kp, conf, info = run_rtmpose(video, info, mode=mode, device=device, **window)
    else:
        kp, conf, info = pose_fn(video, info, window)
    save_keypoints(npz, kp, conf, info)
    with open(meta_p, "w") as f:
        json.dump({"key": key, "report": report}, f)
    return kp, conf, info, report, False


# ------------------------------------------------------------------ scoring

@dataclass
class ClipScore:
    name: str
    fps: float
    labelled: int
    outside_window: int
    detected: int
    missed: int
    extra: int
    td_fr: list
    to_fr: list
    gct_fr: list
    level: str | None = None
    from_cache: bool = False


def score_clip(name, truth_video_frames, kp, conf, info, det_params=None, event_cutoff_hz=30.0, tol_ms=25.0,
               mpp=1.0) -> ClipScore:
    """mpp only scales distances; event-timing errors do not depend on it."""
    off = info.start_frame
    truth = [Contact(c.side, c.touchdown - off, c.toe_off - off) for c in truth_video_frames
             if c.touchdown - off >= 0 and c.toe_off - off < kp.shape[0]]
    a = analyze_keypoints(kp, conf, info.fps, mpp, event_cutoff_hz=event_cutoff_hz, det_params=det_params)
    r = evaluate_contacts(truth, a["contacts"], info.fps, name, tol_ms)
    return ClipScore(name, info.fps, len(truth_video_frames), len(truth_video_frames) - len(truth), r.n_found,
                     r.missed, r.extra, [e["td_fr"] for e in r.events], [e["to_fr"] for e in r.events],
                     [e["gct_fr"] for e in r.events])


def _stats(frames, fps_each):
    """frames: list of arrays; fps_each: matching fps. -> dict in frames and ms, or None."""
    if not any(len(f) for f in frames):
        return None
    fr = np.concatenate([np.asarray(f, float) for f in frames if len(f)])
    ms = np.concatenate([np.asarray(f, float) / fps * 1000 for f, fps in zip(frames, fps_each) if len(f)])
    return {"n": int(fr.size),
            "mean_fr": float(fr.mean()), "mean_abs_fr": float(np.abs(fr).mean()), "max_abs_fr": float(np.abs(fr).max()),
            "mean_ms": float(ms.mean()), "mean_abs_ms": float(np.abs(ms).mean()), "max_abs_ms": float(np.abs(ms).max())}


def summarise(scores: list[ClipScore]) -> dict:
    ev = {"touchdown": "td_fr", "toe-off": "to_fr", "ground contact time": "gct_fr"}
    out = {"n_clips": len(scores), "fps": sorted({round(s.fps, 1) for s in scores}),
           "labelled": sum(s.labelled for s in scores), "outside_window": sum(s.outside_window for s in scores),
           "detected": sum(s.detected for s in scores), "missed": sum(s.missed for s in scores),
           "extra": sum(s.extra for s in scores), "matched": sum(len(s.td_fr) for s in scores),
           "overall": {}, "per_clip": []}
    for label, attr in ev.items():
        out["overall"][label] = _stats([getattr(s, attr) for s in scores], [s.fps for s in scores])
    for s in scores:
        out["per_clip"].append({"name": s.name, "fps": s.fps, "level": s.level, "labelled": s.labelled,
                                "outside_window": s.outside_window, "detected": s.detected, "missed": s.missed,
                                "extra": s.extra, "count_mismatch": s.detected - (s.labelled - s.outside_window),
                                **{label: _stats([getattr(s, attr)], [s.fps]) for label, attr in ev.items()}})
    return out


# ------------------------------------------------------------------ report

def _git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL,
                                       text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def render_markdown(summary: dict, settings: dict) -> str:
    L = ["# Validation report", "",
         f"Generated {datetime.date.today().isoformat()}, code revision `{_git_rev()}`.", "",
         "## Settings", ""]
    L += [f"- {k}: `{json.dumps(v) if isinstance(v, (dict, list)) else v}`" for k, v in settings.items()]
    L += ["", "Error = detected minus hand label (positive = detector late; positive GCT error = GCT too long). "
          "Milliseconds use each clip's measured frame rate. This covers pose-model plus detector error on the clips "
          "labelled, and nothing else: not calibration error, not label error, not any clip that was not labelled.", ""]
    s = summary
    if s["n_clips"] < 10 or s["matched"] < 40:
        L += [f"**Small sample: {s['n_clips']} clip(s), {s['matched']} matched contacts.** Do not quote these as the "
              "accuracy of SpeedLens. Label 10 or more clips, and keep 3 out of any parameter tuning.", ""]
    L += [f"Clips: {s['n_clips']} at {', '.join(f'{x:g}' for x in s['fps']) or 'n/a'} fps. Hand-labelled contacts: "
          f"{s['labelled']} ({s['outside_window']} outside the analysed window, not scored). Matched: {s['matched']}. "
          f"Missed: {s['missed']}. Extra detections: {s['extra']}.", ""]
    L += ["## Overall", "", "| event | n | mean error (fr) | mean abs (fr) | max abs (fr) | mean error (ms) | mean abs (ms) | max abs (ms) |",
          "|---|---|---|---|---|---|---|---|"]
    for ev, d in s["overall"].items():
        L.append(f"| {ev} | {d['n']} | {d['mean_fr']:+.2f} | {d['mean_abs_fr']:.2f} | {d['max_abs_fr']:.0f} | "
                 f"{d['mean_ms']:+.1f} | {d['mean_abs_ms']:.1f} | {d['max_abs_ms']:.1f} |" if d else f"| {ev} | 0 | n/a | | | | | |")
    L += ["", "## Step count", "", "| clip | fps | labelled | outside window | detected in labelled span | missed | extra | detected minus labelled |",
          "|---|---|---|---|---|---|---|---|"]
    for c in s["per_clip"]:
        L.append(f"| {c['name']} | {c['fps']:.1f} | {c['labelled']} | {c['outside_window']} | {c['detected']} | "
                 f"{c['missed']} | {c['extra']} | {c['count_mismatch']:+d} |")
    clips_with_mismatch = sum(1 for c in s["per_clip"] if c["count_mismatch"] != 0)
    L += ["", f"Step-count mismatches: {clips_with_mismatch} of {s['n_clips']} clip(s).", "",
          "## Per clip", "", "| clip | event | n | mean error (fr) | max abs (fr) | mean error (ms) | max abs (ms) |", "|---|---|---|---|---|---|---|"]
    for c in s["per_clip"]:
        for ev in ("touchdown", "toe-off", "ground contact time"):
            d = c[ev]
            L.append(f"| {c['name']} | {ev} | {d['n']} | {d['mean_fr']:+.2f} | {d['max_abs_fr']:.0f} | {d['mean_ms']:+.1f} | "
                     f"{d['max_abs_ms']:.1f} |" if d else f"| {c['name']} | {ev} | 0 | n/a | | | |")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ run

def run(folder, labels_csv, cache_dir, mode="performance", device="cpu", det_params=None, event_cutoff_hz=30.0,
        tol_ms=25.0, mpp=1.0, pose_fn=None, check=True):
    labels = read_labels_csv(labels_csv)
    scores = []
    for name, truth in sorted(labels.items()):
        video = find_video(folder, name)
        kp, conf, info, rep, cached = get_keypoints(video, cache_dir, mode, device, pose_fn, check)
        sc = score_clip(name, truth, kp, conf, info, det_params, event_cutoff_hz, tol_ms, mpp)
        sc.level, sc.from_cache = (rep or {}).get("level"), cached
        scores.append(sc)
    settings = {"clips folder": folder, "labels": labels_csv, "pose mode": mode, "detector parameters": det_params or "defaults",
                "event cutoff (Hz)": event_cutoff_hz, "match tolerance (ms)": tol_ms,
                "keypoints from cache": [s.name for s in scores if s.from_cache] or "none"}
    summary = summarise(scores)
    return summary, render_markdown(summary, settings)


def main(argv=None):
    p = argparse.ArgumentParser(description="Compare pipeline contacts with hand labels (labels.csv).")
    p.add_argument("folder", help="folder with the clips")
    p.add_argument("labels", help="labels.csv: clip, side, touchdown_frame, toe_off_frame")
    p.add_argument("--cache", default="runs/validate_cache", help="where pose keypoints are cached")
    p.add_argument("--mode", default="performance", help="rtmlib pose mode")
    p.add_argument("--device", default="cpu")
    p.add_argument("--det-params", default=None, help='JSON of events.detect_contacts overrides, e.g. \'{"rel_speed_thr":0.2}\'')
    p.add_argument("--event-cutoff-hz", type=float, default=30.0)
    p.add_argument("--match-tol-ms", type=float, default=25.0)
    p.add_argument("--skip-check", action="store_true", help="skip the clip-quality gate (uses the file's nominal fps)")
    p.add_argument("--md", help="write the markdown report here (default: print)")
    p.add_argument("--json", help="also write the numbers as JSON")
    a = p.parse_args(argv)
    try:
        summary, md = run(a.folder, a.labels, a.cache, a.mode, a.device, json.loads(a.det_params) if a.det_params else None,
                          a.event_cutoff_hz, a.match_tol_ms, check=not a.skip_check)
    except (LabelsError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if a.md:
        os.makedirs(os.path.dirname(os.path.abspath(a.md)), exist_ok=True)
        with open(a.md, "w") as f:
            f.write(md)
        print(f"wrote {a.md}")
    else:
        print(md)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(summary, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
