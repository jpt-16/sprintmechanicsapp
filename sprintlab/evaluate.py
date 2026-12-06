"""Compare detected ground contacts against hand labels and report the error.

What this measures: given the keypoints the pose model produced, how far off are the detector's
touchdown / toe-off frames from the hand-labelled ones, and how much does that move each
metric? Metrics are recomputed from the hand-labelled events on the SAME keypoints, so the
difference is purely event-detection error.

What it does NOT measure: pose-model error (keypoints in the wrong place), calibration error
(wrong cone distance, camera not perpendicular), or the labeller's own error. Use
``repeat`` to measure the last one: label a clip twice, days apart, and compare.

  python -m sprintlab.evaluate run clips.json            # detector vs labels
  python -m sprintlab.evaluate repeat a.json b.json      # label vs label (human noise floor)

clips.json (paths relative to the manifest file):
  {"clips": [{"name": "s1", "labels": "labels/s1.json", "keypoints": "runs/s1/keypoints.npz",
              "meters_per_pixel": 0.0042}, ...]}

Sign convention: error = detected minus hand label. Positive touchdown error = detector fires
late; negative = early. Positive toe-off error = late. Positive GCT error = GCT too long.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .cli import analyze_keypoints
from .events import Contact
from .labels import contacts_from_marks, load_labels, marks_of, validate_marks
from .metrics import compute_step_metrics
from .pose import load_keypoints

# metric key -> (label, unit, scale to display unit, predecessors needed)
METRICS = {
    "gct_s": ("ground contact time", "ms", 1000.0, 0),
    "flight_before_s": ("flight time", "ms", 1000.0, 1),
    "step_time_s": ("step time", "ms", 1000.0, 1),
    "step_freq_hz": ("step frequency", "Hz", 1.0, 1),
    "step_length_m": ("step length", "cm", 100.0, 1),
    "stride_length_m": ("stride length", "cm", 100.0, 2),
    "shin_angle_td_deg": ("shin angle at touchdown", "deg", 1.0, 0),
    "shin_angle_to_deg": ("shin angle at toe-off", "deg", 1.0, 0),
    "overstride_m": ("overstride", "cm", 100.0, 0),
    "trunk_lean_td_deg": ("trunk lean at touchdown", "deg", 1.0, 0),
}


# ---------------------------------------------------------------- matching

def match_contacts(truth: list[Contact], found: list[Contact], tol_frames: int):
    """One-to-one matching on touchdown time within a side.

    Returns (pairs [(truth_idx, found_idx)], missed [truth_idx], extra [found_idx]).
    """
    pairs = []
    for side in ("L", "R"):
        ti = [i for i, c in enumerate(truth) if c.side == side]
        fi = [j for j, c in enumerate(found) if c.side == side]
        if not ti or not fi:
            continue
        cost = np.array([[abs(truth[i].touchdown - found[j].touchdown) for j in fi] for i in ti], float)
        gated = np.where(cost <= tol_frames, cost, 1e6)
        for a, b in zip(*linear_sum_assignment(gated)):
            if gated[a, b] < 1e6:
                pairs.append((ti[a], fi[b]))
    pairs.sort()
    matched_t = {p[0] for p in pairs}
    matched_f = {p[1] for p in pairs}
    return (pairs, [i for i in range(len(truth)) if i not in matched_t],
            [j for j in range(len(found)) if j not in matched_f])


# ---------------------------------------------------------------- one clip

@dataclass
class ClipResult:
    name: str
    fps: float
    n_truth: int = 0
    n_found: int = 0
    missed: int = 0
    extra: int = 0
    events: list = field(default_factory=list)    # dicts: side, td_fr, to_fr, gct_fr
    metrics: dict = field(default_factory=dict)   # key -> list of (truth, found) in native units


def evaluate_contacts(truth: list[Contact], found: list[Contact], fps: float, name: str = "",
                      tol_ms: float = 25.0, truth_rows=None, found_rows=None) -> ClipResult:
    """Score ``found`` against ``truth``. Rows (from compute_step_metrics) are optional."""
    tol = max(1, int(round(tol_ms / 1000.0 * fps)))
    if truth:  # detections outside the labelled span are not penalised: the labeller may have
        lo = min(c.touchdown for c in truth) - tol          # only labelled part of the clip
        hi = max(c.toe_off for c in truth) + tol
        found_idx = [j for j, c in enumerate(found) if lo <= c.touchdown <= hi]
        found_scoped = [found[j] for j in found_idx]
    else:
        found_idx, found_scoped = [], []
    pairs, missed, extra = match_contacts(truth, found_scoped, tol)
    res = ClipResult(name, fps, len(truth), len(found_scoped), len(missed), len(extra))
    for ti, fj in pairs:
        t, f = truth[ti], found_scoped[fj]
        res.events.append({"side": t.side, "td_fr": f.touchdown - t.touchdown,
                           "to_fr": f.toe_off - t.toe_off,
                           "gct_fr": f.n_frames() - t.n_frames()})
    if truth_rows is not None and found_rows is not None:
        m = dict(pairs)
        for ti, fj in pairs:
            f_row = found_rows[found_idx[fj]]
            for key, (_l, _u, _s, need) in METRICS.items():
                if need and m.get(ti - need) != fj - need:
                    continue  # the previous contact(s) the metric depends on were not matched
                tv, fv = truth_rows[ti][key], f_row[key]
                if tv is not None and fv is not None:
                    res.metrics.setdefault(key, []).append((float(tv), float(fv)))
    return res


def truth_in_keypoint_frames(doc: dict, start_frame: int, n_kp_frames: int) -> list[Contact]:
    """Hand-labelled contacts, shifted into keypoint indices; those outside the run are dropped."""
    out = []
    for c in contacts_from_marks(marks_of(doc)):
        td, to = c.touchdown - start_frame, c.toe_off - start_frame
        if td >= 0 and to < n_kp_frames:
            out.append(Contact(c.side, td, to))
    return out


def evaluate_clip(name: str, labels_path: str, keypoints_path: str, mpp: float,
                  det_params: dict | None = None, event_cutoff_hz: float = 30.0,
                  tol_ms: float = 25.0, analysis: dict | None = None) -> ClipResult:
    doc = load_labels(labels_path)
    problems = validate_marks(marks_of(doc), doc.get("n_frames"))
    if problems:
        raise ValueError(f"{labels_path} has label problems: " + "; ".join(problems[:3]))
    kp, conf, info = load_keypoints(keypoints_path)
    if abs(info.fps - doc["fps"]) > 1e-6:
        raise ValueError(f"{name}: labels are at {doc['fps']} fps but keypoints at {info.fps} fps")
    truth = truth_in_keypoint_frames(doc, info.start_frame, kp.shape[0])
    if analysis is None:
        analysis = analyze_keypoints(kp, conf, info.fps, mpp, event_cutoff_hz=event_cutoff_hz,
                                     det_params=det_params)
    norm = analysis["norm"]
    t_rows = compute_step_metrics(norm, truth, info.fps, mpp)
    f_rows = compute_step_metrics(norm, analysis["contacts"], info.fps, mpp)
    return evaluate_contacts(truth, analysis["contacts"], info.fps, name, tol_ms, t_rows, f_rows)


# ---------------------------------------------------------------- statistics

def stats(errs) -> dict | None:
    e = np.asarray(errs, float)
    if e.size == 0:
        return None
    a = np.abs(e)
    return {"n": int(e.size), "bias": float(e.mean()), "sd": float(e.std(ddof=1)) if e.size > 1 else 0.0,
            "mae": float(a.mean()), "rmse": float(np.sqrt((e ** 2).mean())),
            "p95_abs": float(np.percentile(a, 95)), "max_abs": float(a.max())}


def clip_bootstrap_ci(by_clip: list[np.ndarray], fn, n_boot: int = 2000, seed: int = 0):
    """95% interval of fn(pooled errors) resampling whole clips (steps in one clip are not
    independent). None with fewer than 3 clips: not enough to say anything."""
    by_clip = [np.asarray(x, float) for x in by_clip if len(x)]
    if len(by_clip) < 3:
        return None
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(by_clip), len(by_clip))
        vals.append(fn(np.concatenate([by_clip[i] for i in pick])))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _row(errs_by_clip: list[np.ndarray]) -> dict | None:
    pooled = np.concatenate([e for e in errs_by_clip if len(e)]) if any(len(e) for e in errs_by_clip) else []
    s = stats(pooled)
    if s:
        s["bias_ci95"] = clip_bootstrap_ci(errs_by_clip, np.mean)
        s["mae_ci95"] = clip_bootstrap_ci(errs_by_clip, lambda x: np.mean(np.abs(x)))
    return s


def aggregate(results: list[ClipResult]) -> dict:
    """Pool clips into the report: event timing in frames and ms, and error per metric."""
    out = {"n_clips": len(results), "fps": sorted({r.fps for r in results}),
           "n_truth": sum(r.n_truth for r in results), "missed": sum(r.missed for r in results),
           "extra": sum(r.extra for r in results), "events": {}, "metrics": {}, "per_clip": []}
    out["n_matched"] = sum(len(r.events) for r in results)
    for key, label in (("td_fr", "touchdown"), ("to_fr", "toe-off"), ("gct_fr", "GCT")):
        fr = [np.array([e[key] for e in r.events], float) for r in results]
        ms = [a / r.fps * 1000.0 for a, r in zip(fr, results)]
        out["events"][label] = {"frames": _row(fr), "ms": _row(ms)}
    for key, (label, unit, scale, _need) in METRICS.items():
        errs = [np.array([(f - t) * scale for t, f in r.metrics.get(key, [])], float) for r in results]
        truth_vals = np.concatenate([[t * scale for t, _f in r.metrics.get(key, [])] for r in results]
                                    ) if any(r.metrics.get(key) for r in results) else np.array([])
        row = _row(errs)
        if row:
            row["truth_mean"] = float(truth_vals.mean())
        out["metrics"][key] = {"label": label, "unit": unit, "stats": row}
    for r in results:
        td = np.array([e["td_fr"] for e in r.events], float)
        to = np.array([e["to_fr"] for e in r.events], float)
        out["per_clip"].append({"name": r.name, "fps": r.fps, "n_truth": r.n_truth, "missed": r.missed,
                                "extra": r.extra, "td_bias_fr": float(td.mean()) if len(td) else None,
                                "to_bias_fr": float(to.mean()) if len(to) else None})
    return out


# ---------------------------------------------------------------- report

def _signed(x):
    return "—" if x is None else "%+.2f" % x


def _ci(ci, nd=2):
    return "" if ci is None else f" [{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"


def render_markdown(agg: dict, title: str = "Event-detection error vs hand labels") -> str:
    L = [f"# {title}", ""]
    L.append(f"{agg['n_clips']} clip(s), fps {', '.join(f'{x:g}' for x in agg['fps'])}; "
             f"{agg['n_truth']} hand-labelled contacts, {agg['n_matched']} matched, "
             f"{agg['missed']} missed, {agg['extra']} extra detections.")
    L.append("")
    L.append("Error = detected − hand label. Positive touchdown/toe-off error = detector late; "
             "positive GCT error = GCT too long. Intervals are 95% bootstrap over whole clips "
             "(blank with fewer than 3 clips).")
    L.append("This measures event-detection error on the pose model's keypoints only. It does not "
             "include pose error, calibration error or the labeller's own error.")
    if agg["n_clips"] < 10 or agg["n_matched"] < 40:
        L += ["", f"**Small sample ({agg['n_clips']} clips, {agg['n_matched']} contacts).** Treat every "
              "number below as provisional."]
    L += ["", "## Event timing", "",
          "| event | unit | n | bias | SD | MAE | RMSE | 95th pct abs | max abs |", "|---|---|---|---|---|---|---|---|---|"]
    for ev, d in agg["events"].items():
        for unit in ("frames", "ms"):
            s = d[unit]
            if s:
                nd = 2 if unit == "frames" else 1
                L.append(f"| {ev} | {unit} | {s['n']} | {s['bias']:.{nd}f}{_ci(s['bias_ci95'], nd)} | {s['sd']:.{nd}f} | "
                         f"{s['mae']:.{nd}f}{_ci(s['mae_ci95'], nd)} | {s['rmse']:.{nd}f} | {s['p95_abs']:.{nd}f} | {s['max_abs']:.{nd}f} |")
    with_metrics = {k: d for k, d in agg["metrics"].items() if d["stats"]}
    if with_metrics:
        L += ["", "## Effect on each metric (detected − hand-labelled events, same keypoints)", "",
              "| metric | unit | n | mean (hand) | bias | SD | MAE | 95th pct abs | max abs | bias % of mean |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for key, d in with_metrics.items():
        s = d["stats"]
        pct = f"{100 * s['bias'] / s['truth_mean']:+.1f}%" if abs(s["truth_mean"]) > 1e-9 else ""
        L.append(f"| {d['label']} | {d['unit']} | {s['n']} | {s['truth_mean']:.1f} | {s['bias']:+.2f}{_ci(s['bias_ci95'])} | "
                 f"{s['sd']:.2f} | {s['mae']:.2f}{_ci(s['mae_ci95'])} | {s['p95_abs']:.2f} | {s['max_abs']:.2f} | {pct} |")
    L += ["", "## Per clip", "", "| clip | fps | labelled | missed | extra | touchdown bias (fr) | toe-off bias (fr) |",
          "|---|---|---|---|---|---|---|"]
    for c in agg["per_clip"]:
        L.append(f"| {c['name']} | {c['fps']:g} | {c['n_truth']} | {c['missed']} | {c['extra']} | "
                 f"{_signed(c['td_bias_fr'])} | {_signed(c['to_bias_fr'])} |")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- CLI

def load_manifest(path: str) -> list[dict]:
    base = os.path.dirname(os.path.abspath(path))
    with open(path) as f:
        clips = json.load(f)["clips"]
    for c in clips:
        for k in ("labels", "keypoints"):
            c[k] = os.path.join(base, c[k])
        if "meters_per_pixel" not in c:
            raise ValueError(f"clip {c.get('name')}: meters_per_pixel is required")
    return clips


def repeatability(doc_a: dict, doc_b: dict, tol_ms: float = 25.0) -> dict:
    """Label-vs-label error (B minus A): the floor under any detector-vs-label number."""
    if abs(doc_a["fps"] - doc_b["fps"]) > 1e-6:
        raise ValueError("label files have different fps")
    a = contacts_from_marks(marks_of(doc_a))
    b = contacts_from_marks(marks_of(doc_b))
    res = evaluate_contacts(a, b, doc_a["fps"], "repeat", tol_ms)
    return aggregate([res])


def main(argv=None):
    p = argparse.ArgumentParser(description="Detector vs hand-label error report")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="detector vs hand labels for every clip in a manifest")
    r.add_argument("manifest")
    r.add_argument("--match-tol-ms", type=float, default=25.0,
                   help="a detection within this touchdown distance of a label counts as that contact")
    r.add_argument("--event-cutoff-hz", type=float, default=30.0)
    r.add_argument("--det-params", type=json.loads, default=None,
                   help='detect_contacts overrides as JSON, e.g. \'{"rel_speed_thr": 0.2}\'')
    r.add_argument("--json", help="write the numbers here")
    r.add_argument("--md", help="write the markdown report here")
    q = sub.add_parser("repeat", help="two label files for the same clip: human repeatability")
    q.add_argument("labels_a")
    q.add_argument("labels_b")
    a = p.parse_args(argv)

    if a.cmd == "run":
        results = [evaluate_clip(c["name"], c["labels"], c["keypoints"], c["meters_per_pixel"],
                                 det_params=a.det_params, event_cutoff_hz=a.event_cutoff_hz,
                                 tol_ms=a.match_tol_ms)
                   for c in load_manifest(a.manifest)]
        agg = aggregate(results)
        title = "Event-detection error vs hand labels"
    else:
        agg = repeatability(load_labels(a.labels_a), load_labels(a.labels_b))
        title = "Label repeatability (B − A)"
    md = render_markdown(agg, title)
    print(md)
    if getattr(a, "json", None):
        with open(a.json, "w") as f:
            json.dump(agg, f, indent=1)
    if getattr(a, "md", None):
        with open(a.md, "w") as f:
            f.write(md)


if __name__ == "__main__":
    main()
