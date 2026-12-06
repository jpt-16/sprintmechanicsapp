"""Tune detector parameters against hand labels, with leave-one-clip-out validation.

  python -m sprintlab.tune clips.json [--json tuned.json]

Why leave-one-clip-out: with ~10 clips a parameter grid can fit the quirks of those clips.
For each clip, the parameters are chosen using only the OTHER clips and then scored on the
held-out one; the pooled held-out cost is the honest estimate of how the tuned detector does
on a clip it has not seen. The in-sample cost is printed too, but do not quote it.

Cost (ms, lower is better): mean over hand-labelled contacts of |touchdown error| + |toe-off
error| in ms, plus MISS_PENALTY_MS for every missed or extra contact.

The tuner only changes the existing detect_contacts / event-filter parameters. If the best
parameters sit on the edge of the grid, widen the grid before trusting the result.
"""

from __future__ import annotations

import argparse
import itertools
import json

import numpy as np

from .cli import analyze_keypoints
from .evaluate import evaluate_contacts, load_manifest, truth_in_keypoint_frames
from .labels import load_labels
from .pose import load_keypoints

MISS_PENALTY_MS = 50.0

DEFAULTS = {"rel_speed_thr": 0.25, "ground_tol_frac": 0.03, "event_cutoff_hz": 30.0}
GRID = {
    "rel_speed_thr": [0.10, 0.15, 0.20, 0.25, 0.35, 0.50],
    "ground_tol_frac": [0.01, 0.02, 0.03, 0.05, 0.08],
    "event_cutoff_hz": [20.0, 30.0, 45.0, 60.0],
}


def combos(grid: dict) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


def clip_cost(kp, conf, fps, truth, params: dict, mpp: float = 0.004, tol_ms: float = 25.0):
    """(sum of ms cost, number of labelled contacts) for one clip under one parameter set."""
    p = dict(params)
    cutoff = p.pop("event_cutoff_hz", DEFAULTS["event_cutoff_hz"])
    res = analyze_keypoints(kp, conf, fps, mpp, event_cutoff_hz=cutoff, det_params=p)
    r = evaluate_contacts(truth, res["contacts"], fps, tol_ms=tol_ms)
    total = sum(abs(e["td_fr"]) + abs(e["to_fr"]) for e in r.events) / fps * 1000.0
    total += MISS_PENALTY_MS * (r.missed + r.extra)
    return total, r.n_truth


def tune(clips: list[dict], grid: dict | None = None, defaults: dict | None = None) -> dict:
    """clips: dicts with kp, conf, fps, truth (and optional mpp, name)."""
    grid = grid or GRID
    defaults = defaults or DEFAULTS
    cs = combos(grid)
    # cost[c, k] = (sum, n) for combo c on clip k
    num = np.zeros((len(cs), len(clips)))
    den = np.zeros(len(clips))
    for k, c in enumerate(clips):
        for i, params in enumerate(cs):
            num[i, k], den[k] = clip_cost(c["kp"], c["conf"], c["fps"], c["truth"], params, c.get("mpp", 0.004))
    pooled = lambda idx, cols: num[idx, cols].sum() / max(den[cols].sum(), 1)  # noqa: E731
    all_cols = np.arange(len(clips))
    best_in = int(np.argmin([pooled(i, all_cols) for i in range(len(cs))]))
    d_idx = next((i for i, p in enumerate(cs) if all(abs(p[k] - defaults[k]) < 1e-9 for k in defaults)), None)

    loco_num, loco_choice = 0.0, []
    for k in range(len(clips)):
        train = np.array([j for j in range(len(clips)) if j != k])
        pick = int(np.argmin([pooled(i, train) for i in range(len(cs))])) if len(train) else best_in
        loco_num += num[pick, k]
        loco_choice.append(cs[pick])
    n_total = max(den.sum(), 1)
    out = {
        "n_clips": len(clips), "n_contacts": int(den.sum()), "miss_penalty_ms": MISS_PENALTY_MS,
        "best_in_sample": cs[best_in], "in_sample_cost_ms": float(pooled(best_in, all_cols)),
        "leave_one_out_cost_ms": float(loco_num / n_total),
        "default_params": defaults,
        "default_cost_ms": None if d_idx is None else float(pooled(d_idx, all_cols)),
        "fold_choices": loco_choice,
        "edge_of_grid": [k for k in grid if cs[best_in][k] in (min(grid[k]), max(grid[k])) and len(grid[k]) > 1],
    }
    return out


def load_clips(manifest: str) -> list[dict]:
    clips = []
    for c in load_manifest(manifest):
        kp, conf, info = load_keypoints(c["keypoints"])
        truth = truth_in_keypoint_frames(load_labels(c["labels"]), info.start_frame, kp.shape[0])
        clips.append({"name": c["name"], "kp": kp, "conf": conf, "fps": info.fps, "truth": truth,
                      "mpp": c["meters_per_pixel"]})
    return clips


def render(out: dict) -> str:
    L = [f"Tuned on {out['n_clips']} clips / {out['n_contacts']} labelled contacts "
         f"(miss/extra penalty {out['miss_penalty_ms']:.0f} ms).", ""]
    L.append(f"  current defaults        cost {out['default_cost_ms']:.1f} ms   {out['default_params']}"
             if out["default_cost_ms"] is not None else "  (defaults are not on the grid)")
    L.append(f"  best on these clips     cost {out['in_sample_cost_ms']:.1f} ms   {out['best_in_sample']}"
             "   <- in-sample, optimistic")
    L.append(f"  leave-one-clip-out      cost {out['leave_one_out_cost_ms']:.1f} ms   "
             "<- expected cost on a new clip if you tune this way")
    if out["default_cost_ms"] is not None:
        better = out["leave_one_out_cost_ms"] < out["default_cost_ms"]
        L.append("")
        L.append("Tuning " + ("beats" if better else "does NOT beat") + " the defaults on held-out clips"
                 f" ({out['leave_one_out_cost_ms']:.1f} vs {out['default_cost_ms']:.1f} ms; the defaults were "
                 "not fitted to these clips).")
    distinct = {json.dumps(c, sort_keys=True) for c in out["fold_choices"]}
    L.append(f"  fold choices: {len(distinct)} distinct parameter set(s) across {out['n_clips']} folds"
             + (" (unstable: the data do not pin the parameters down)" if len(distinct) > max(2, out["n_clips"] // 3) else ""))
    if out["edge_of_grid"]:
        L.append(f"  WARNING: best value of {', '.join(out['edge_of_grid'])} is at the edge of the grid; widen it.")
    return "\n".join(L)


def main(argv=None):
    p = argparse.ArgumentParser(description="Tune detector parameters against hand labels")
    p.add_argument("manifest")
    p.add_argument("--json", help="write the result here")
    a = p.parse_args(argv)
    out = tune(load_clips(a.manifest))
    print(render(out))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
