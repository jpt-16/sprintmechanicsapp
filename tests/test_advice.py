import json

import pytest

from sprintlab.advice import LibraryError, evaluate, load_library


def item(**kw):
    base = {"id": "a", "title": "T", "status": "approved", "reviewed_by": "Coach", "reviewed_on": "2026-01-01",
            "cause": "c", "cue": "q", "drills": [{"name": "d", "how": "h"}],
            "when": {"scope": "run_mean", "metric": "overstride_m", "op": ">", "value": 0.1}}
    base.update(kw)
    return base


def lib(tmp_path, *items):
    p = tmp_path / "a.json"
    p.write_text(json.dumps({"version": 1, "items": list(items)}))
    return load_library(str(p))


SUMMARY = {"overstride_m": {"mean": 0.12, "sd": 0.02, "n": 6}, "gct_s": None}
STEPS = [{"step": i + 1, "side": "L" if i % 2 == 0 else "R", "touchdown_frame": 100 * i, "touchdown_s": i * 0.4,
          "overstride_m": v, "gct_s": None} for i, v in enumerate([0.10, 0.12, 0.20, 0.11])]


def test_missing_file_is_empty_not_an_error():
    assert load_library("/nope.json").items == [] and load_library(None).items == []


def test_run_mean_rule_fires_and_carries_the_coach_text(tmp_path):
    r = evaluate(lib(tmp_path, item()), SUMMARY, STEPS)
    assert r["run"] == [{"id": "a", "metric": "overstride_m", "value": 0.12}]
    assert r["items"]["a"]["cue"] == "q" and r["items"]["a"]["reviewed_by"] == "Coach"


def test_drafts_are_never_used(tmp_path):
    l = lib(tmp_path, item(status="draft", reviewed_by="", reviewed_on=""))
    assert l.items == [] and evaluate(l, SUMMARY, STEPS)["run"] == []


def test_approved_item_without_reviewer_is_refused(tmp_path):
    with pytest.raises(LibraryError, match="reviewed_by"):
        lib(tmp_path, item(reviewed_by=""))


@pytest.mark.parametrize("bad", [{"scope": "x"}, {"metric": "nope"}, {"op": "=="}, {"value": "high"}])
def test_bad_rules_are_refused(tmp_path, bad):
    w = {"scope": "run_mean", "metric": "overstride_m", "op": ">", "value": 0.1}; w.update(bad)
    with pytest.raises(LibraryError):
        lib(tmp_path, item(when=w))


def test_duplicate_ids_refused(tmp_path):
    with pytest.raises(LibraryError, match="duplicate"):
        lib(tmp_path, item(), item())


def test_step_rule_marks_only_the_steps_that_trip_it(tmp_path):
    l = lib(tmp_path, item(id="s", when={"scope": "step", "metric": "overstride_m", "op": ">", "value": 0.15}))
    r = evaluate(l, SUMMARY, STEPS)
    assert [m["step"] for m in r["moments"]] == [3] and r["moments"][0]["frame"] == 200 and r["moments"][0]["side"] == "L"


def test_step_vs_mean_signed_and_abs(tmp_path):
    w = {"scope": "step_vs_mean", "metric": "overstride_m", "op": ">", "value": 0.05}
    assert [m["step"] for m in evaluate(lib(tmp_path, item(when=w)), SUMMARY, STEPS)["moments"]] == [3]
    w2 = {**w, "abs": True, "value": 0.015}
    assert [m["step"] for m in evaluate(lib(tmp_path, item(when=w2)), SUMMARY, STEPS)["moments"]] == [1, 3]


def test_withheld_metric_never_fires(tmp_path):
    l = lib(tmp_path, item(id="g", when={"scope": "run_mean", "metric": "gct_s", "op": ">", "value": 0.0}),
            item(id="h", when={"scope": "step", "metric": "gct_s", "op": ">", "value": 0.0}))
    r = evaluate(l, SUMMARY, STEPS)
    assert r["run"] == [] and r["moments"] == [] and r["items"] == {}
