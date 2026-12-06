import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from synth import make_sprint  # noqa: E402

from sprintlab import tune  # noqa: E402
from sprintlab.events import Contact  # noqa: E402

SMALL_GRID = {"rel_speed_thr": [0.15, 0.25, 0.35], "ground_tol_frac": [0.01, 0.03], "event_cutoff_hz": [20.0, 30.0]}


def make_clips(n=4):
    clips = []
    for i in range(n):
        kp, conf, tr = make_sprint(fps=240, v=7.5 + 0.5 * i, seed=i)
        clips.append(dict(name=f"s{i}", kp=kp, conf=conf, fps=240.0, truth=[Contact(*c) for c in tr["contacts"]]))
    return clips


def test_tune_reports_held_out_cost_and_defaults():
    out = tune.tune(make_clips(), SMALL_GRID)
    assert out["n_clips"] == 4 and out["n_contacts"] > 20
    assert out["default_cost_ms"] is not None            # defaults are on this grid
    assert out["leave_one_out_cost_ms"] >= out["in_sample_cost_ms"] - 1e-9   # held-out is never rosier
    assert len(out["fold_choices"]) == 4
    text = tune.render(out)
    assert "leave-one-clip-out" in text and "in-sample" in text


def test_misses_are_penalised():
    clips = make_clips(1)
    c = clips[0]
    cost_ok, n = tune.clip_cost(c["kp"], c["conf"], c["fps"], c["truth"], tune.DEFAULTS)
    # an impossible speed threshold finds no contacts: every labelled contact is a miss
    cost_bad, n2 = tune.clip_cost(c["kp"], c["conf"], c["fps"], c["truth"],
                                  {"rel_speed_thr": 1e-9, "ground_tol_frac": 0.0001, "event_cutoff_hz": 30.0})
    assert n == n2 and cost_bad >= tune.MISS_PENALTY_MS * n * 0.9 and cost_bad > cost_ok * 3
