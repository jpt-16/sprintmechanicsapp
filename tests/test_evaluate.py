import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from synth import make_sprint  # noqa: E402

from sprintlab import evaluate as ev  # noqa: E402
from sprintlab.events import Contact  # noqa: E402
from sprintlab.labels import new_label_doc, save_labels  # noqa: E402
from sprintlab.pose import VideoInfo, save_keypoints  # noqa: E402

MPP = 0.004


def write_clip(root, name, fps=240, seed=0, shift_labels=0, **kw):
    """Synthetic clip + label file made from the generator's ground truth."""
    kp, conf, truth = make_sprint(fps=fps, seed=seed, **kw)
    T = kp.shape[0]
    kfile = os.path.join(root, f"{name}.npz")
    save_keypoints(kfile, kp, conf, VideoInfo(float(fps), T, 640, 480, 0))
    doc = new_label_doc(name + ".mp4", float(fps), T)
    for side, td, to in truth["contacts"]:
        doc["marks"] += [{"side": side, "kind": "touchdown", "frame": td + shift_labels},
                         {"side": side, "kind": "toe_off", "frame": to + shift_labels}]
    lfile = os.path.join(root, f"{name}.json")
    save_labels(lfile, doc)
    return lfile, kfile, truth


def C(side, td, to):
    return Contact(side, td, to)


def test_matching_is_one_to_one_and_gated():
    truth = [C("L", 10, 30), C("R", 50, 70), C("L", 90, 110)]
    found = [C("L", 12, 33), C("R", 48, 69), C("L", 200, 220), C("R", 51, 71)]
    pairs, missed, extra = ev.match_contacts(truth, found, tol_frames=6)
    assert pairs == [(0, 0), (1, 3)]          # R(50) takes the closer R(51), not R(48)
    assert missed == [2]                      # nothing within tolerance of L(90)
    assert sorted(extra) == [1, 2]


def test_perfect_detector_scores_zero():
    truth = [C("L", 10, 30), C("R", 50, 70)]
    res = ev.evaluate_contacts(truth, list(truth), 240.0)
    agg = ev.aggregate([res])
    assert agg["missed"] == 0 and agg["extra"] == 0
    assert agg["events"]["touchdown"]["frames"]["mae"] == 0
    assert agg["events"]["GCT"]["ms"]["max_abs"] == 0


def test_sign_and_ms_conversion():
    truth = [C("L", 100, 124), C("R", 150, 174)]
    found = [C("L", 98, 127), C("R", 148, 177)]      # early touchdown, late toe-off
    agg = ev.aggregate([ev.evaluate_contacts(truth, found, 240.0)])
    assert agg["events"]["touchdown"]["frames"]["bias"] == -2
    assert agg["events"]["toe-off"]["frames"]["bias"] == 3
    assert agg["events"]["GCT"]["frames"]["bias"] == 5
    assert agg["events"]["GCT"]["ms"]["bias"] == pytest.approx(5 / 240 * 1000)


def test_detections_outside_labelled_span_are_not_false_positives():
    truth = [C("L", 100, 124), C("R", 150, 174)]
    found = truth + [C("L", 400, 424)]                # athlete kept running; labeller stopped
    res = ev.evaluate_contacts(truth, found, 240.0)
    assert res.extra == 0


def test_synthetic_pipeline_reproduces_documented_bias(tmp_path):
    lfile, kfile, _ = write_clip(str(tmp_path), "s240")
    res = ev.evaluate_clip("s240", lfile, kfile, MPP)
    agg = ev.aggregate([res])
    td = agg["events"]["touchdown"]["frames"]["bias"]
    to = agg["events"]["toe-off"]["frames"]["bias"]
    gct = agg["events"]["GCT"]["ms"]["bias"]
    print(f"\nsynthetic 240 fps: touchdown {td:+.2f} fr, toe-off {to:+.2f} fr, GCT {gct:+.1f} ms")
    assert agg["missed"] == 0 and agg["extra"] == 0
    assert -2.5 < td < -0.5            # README: ~1.5 frames early
    assert 0.5 < to < 2.5              # README: ~1.4 frames late
    assert 8 < gct < 16                # README: ~12 ms long
    g = agg["metrics"]["gct_s"]["stats"]
    assert g["bias"] == pytest.approx(gct, abs=0.5)     # metric table agrees with the event table
    assert agg["metrics"]["overstride_m"]["stats"]["bias"] > 0   # README: overstride reads long


def test_label_offset_is_recovered_as_bias(tmp_path):
    a = write_clip(str(tmp_path), "a")
    b = write_clip(str(tmp_path), "b", shift_labels=2)   # labeller consistently 2 frames late
    ra = ev.aggregate([ev.evaluate_clip("a", a[0], a[1], MPP)])["events"]["touchdown"]["frames"]["bias"]
    rb = ev.aggregate([ev.evaluate_clip("b", b[0], b[1], MPP)])["events"]["touchdown"]["frames"]["bias"]
    assert rb == pytest.approx(ra - 2, abs=0.01)


def test_start_frame_offset_is_applied(tmp_path):
    lfile, kfile, truth = write_clip(str(tmp_path), "o")
    kp, conf, info = __import__("sprintlab.pose", fromlist=["x"]).load_keypoints(kfile)
    cut = 100                                       # pretend the run began at video frame 100
    save_keypoints(kfile, kp[cut:], conf[cut:], VideoInfo(info.fps, kp.shape[0] - cut, 640, 480, cut))
    agg = ev.aggregate([ev.evaluate_clip("o", lfile, kfile, MPP)])
    assert agg["n_truth"] < len(truth["contacts"])    # early contacts fall outside the run
    assert agg["missed"] == 0 and -2.5 < agg["events"]["touchdown"]["frames"]["bias"] < -0.5


def test_fps_mismatch_is_an_error(tmp_path):
    lfile, kfile, _ = write_clip(str(tmp_path), "m")
    doc = json.load(open(lfile))
    doc["fps"] = 120.0
    json.dump(doc, open(lfile, "w"))
    with pytest.raises(ValueError, match="fps"):
        ev.evaluate_clip("m", lfile, kfile, MPP)


def test_cli_manifest_report_and_repeat(tmp_path, capsys):
    clips = []
    for i, name in enumerate(["c1", "c2", "c3"]):
        lfile, kfile, _ = write_clip(str(tmp_path), name, seed=i, v=7.0 + i * 0.5)
        clips.append({"name": name, "labels": os.path.basename(lfile),
                      "keypoints": os.path.basename(kfile), "meters_per_pixel": MPP})
    man = str(tmp_path / "clips.json")
    json.dump({"clips": clips}, open(man, "w"))
    out_json, out_md = str(tmp_path / "r.json"), str(tmp_path / "r.md")
    ev.main(["run", man, "--json", out_json, "--md", out_md])
    md = open(out_md).read()
    assert "Small sample" in md and "touchdown" in md and "ground contact time" in md
    data = json.load(open(out_json))
    assert data["n_clips"] == 3 and data["events"]["touchdown"]["frames"]["bias_ci95"] is not None

    a = write_clip(str(tmp_path), "ra")
    b = write_clip(str(tmp_path), "rb", shift_labels=1)
    ev.main(["repeat", a[0], b[0]])
    assert "Label repeatability" in capsys.readouterr().out
