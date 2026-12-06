import csv
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from synth import make_sprint  # noqa: E402
from test_clipcheck import make_clip  # noqa: E402

from sprintlab.cli import analyze_keypoints  # noqa: E402
from tools import validate as V  # noqa: E402

FPS = 120


def synth_pose(path, info, window):
    kp, conf, _ = make_sprint(fps=FPS, duration=2.0)
    return kp, conf, info


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    d = tmp_path_factory.mktemp("clips")
    make_clip(str(d / "a.mp4"), FPS)
    make_clip(str(d / "b.mp4"), FPS, seed=2)
    return str(d)


def detected(shift_td=0, shift_to=0, drop=()):
    kp, conf, _ = make_sprint(fps=FPS, duration=2.0)
    cs = analyze_keypoints(kp, conf, FPS, 1.0)["contacts"]
    return [(c.side, c.touchdown + shift_td, c.toe_off + shift_to) for i, c in enumerate(cs) if i not in drop]


def write_csv(path, rows_by_clip):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(V.COLUMNS)
        for clip, rows in rows_by_clip.items():
            for side, td, to in rows:
                w.writerow([clip, side, td, to])


def run(folder, tmp_path, rows, **kw):
    csvp = str(tmp_path / "labels.csv"); write_csv(csvp, rows)
    return V.run(folder, csvp, str(tmp_path / "cache"), pose_fn=synth_pose, check=False, **kw)


def test_known_label_offsets_give_known_errors(folder, tmp_path):
    # labels = detector output moved by known amounts, so the errors must come back as the opposite amounts
    rows = detected(shift_td=2, shift_to=-1)           # label touchdown 2 frames late, toe-off 1 frame early
    s, md = run(folder, tmp_path, {"a": rows})
    o = s["overall"]
    assert o["touchdown"]["mean_fr"] == pytest.approx(-2.0) and o["touchdown"]["max_abs_fr"] == 2
    assert o["toe-off"]["mean_fr"] == pytest.approx(+1.0)
    assert o["ground contact time"]["mean_fr"] == pytest.approx(+3.0)
    assert o["touchdown"]["mean_ms"] == pytest.approx(-2000 / FPS)
    assert s["missed"] == 0 and s["extra"] == 0 and s["per_clip"][0]["count_mismatch"] == 0
    assert "Small sample" in md and "Step count" in md and "| a | touchdown |" in md


def test_step_count_mismatch_is_reported(folder, tmp_path):
    rows = detected(drop=(2,))                          # coach labelled one fewer contact than detected
    s, _ = run(folder, tmp_path, {"a": rows})
    assert s["per_clip"][0]["count_mismatch"] == 1 and s["extra"] == 1


def test_overall_pools_clips_and_per_clip_is_separate(folder, tmp_path):
    s, _ = run(folder, tmp_path, {"a": detected(shift_td=1), "b": detected(shift_td=3)})
    assert s["n_clips"] == 2 and s["overall"]["touchdown"]["mean_fr"] == pytest.approx(-2.0)
    by = {c["name"]: c for c in s["per_clip"]}
    assert by["a"]["touchdown"]["mean_fr"] == pytest.approx(-1.0) and by["b"]["touchdown"]["max_abs_fr"] == 3


def test_cache_is_used_on_rerun_and_params_change_results(folder, tmp_path):
    rows = detected()
    csvp = str(tmp_path / "labels.csv"); write_csv(csvp, {"a": rows})
    calls = []
    def counting(path, info, window): calls.append(1); return synth_pose(path, info, window)
    V.run(folder, csvp, str(tmp_path / "c"), pose_fn=counting, check=False)
    s2, md2 = V.run(folder, csvp, str(tmp_path / "c"), pose_fn=counting, check=False)
    assert len(calls) == 1 and "keypoints from cache: ['a']" in md2.replace("`", "").replace('"', "'")
    s3, _ = V.run(folder, csvp, str(tmp_path / "c"), pose_fn=counting, check=False, det_params={"rel_speed_thr": 0.6})
    assert len(calls) == 1 and s3["overall"]["touchdown"] != s2["overall"]["touchdown"]


def test_cache_invalidated_when_video_changes(folder, tmp_path):
    csvp = str(tmp_path / "labels.csv"); write_csv(csvp, {"a": detected()})
    calls = []
    def counting(path, info, window): calls.append(1); return synth_pose(path, info, window)
    V.run(folder, csvp, str(tmp_path / "c"), pose_fn=counting, check=False)
    p = os.path.join(folder, "a.mp4"); st = os.stat(p); os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    V.run(folder, csvp, str(tmp_path / "c"), pose_fn=counting, check=False)
    assert len(calls) == 2


@pytest.mark.parametrize("text, msg", [
    ("clip,side\na,L\n", "missing column"),
    ("clip,side,touchdown_frame,toe_off_frame\na,X,10,20\n", "side must be"),
    ("clip,side,touchdown_frame,toe_off_frame\na,L,10,10\n", "touchdown_frame < toe_off_frame"),
    ("clip,side,touchdown_frame,toe_off_frame\na,L,ten,20\n", "whole numbers"),
    ("clip,side,touchdown_frame,toe_off_frame\na,L,10,30\na,L,20,40\n", "overlap"),
])
def test_bad_csv_is_refused_with_a_reason(tmp_path, text, msg):
    p = tmp_path / "l.csv"; p.write_text(text)
    with pytest.raises(V.LabelsError, match=msg):
        V.read_labels_csv(str(p))


def test_missing_video_names_the_clip(folder, tmp_path):
    with pytest.raises(FileNotFoundError, match="nope"):
        run(folder, tmp_path, {"nope": [("L", 10, 20)]})


def test_labels_before_the_analysed_window_are_counted_not_scored(folder, tmp_path):
    def shifted(path, info, window):
        kp, conf, info = synth_pose(path, info, window); info.start_frame = 30; return kp, conf, info
    n_kp = int(2.0 * FPS)
    rows = [(s, td + 30, to + 30) for s, td, to in detected() if to + 30 - 30 < n_kp] + [("L", 5, 15)]   # one label before the window
    csvp = str(tmp_path / "labels.csv"); write_csv(csvp, {"a": rows})
    s, _ = V.run(folder, csvp, str(tmp_path / "c"), pose_fn=shifted, check=False)
    assert s["outside_window"] == 1 and s["labelled"] == len(rows) and s["overall"]["touchdown"]["mean_fr"] == pytest.approx(0.0)


def test_cli_writes_markdown_and_json(folder, tmp_path, monkeypatch):
    csvp = str(tmp_path / "labels.csv"); write_csv(csvp, {"a": detected()})
    monkeypatch.setattr(V, "get_keypoints", lambda video, cache, mode, dev, pose_fn=None, check=True: (*synth_pose(video, V.probe_video(video), {}), None, False))
    rc = V.main([folder, csvp, "--md", str(tmp_path / "r.md"), "--json", str(tmp_path / "r.json"), "--det-params", '{"rel_speed_thr": 0.3}'])
    assert rc == 0 and "Validation report" in (tmp_path / "r.md").read_text()
    assert json.loads((tmp_path / "r.json").read_text())["n_clips"] == 1
    assert V.main([folder, str(tmp_path / "missing.csv")]) == 2
