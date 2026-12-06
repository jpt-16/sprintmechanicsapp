"""Match measured data to coach-written advice. This module writes no advice of its own.

The library is a JSON file the coach authors (advice/advice.json, schema in advice/README.md).
Only items with status "approved" and a reviewer name are ever used. A rule that needs a metric
the run does not have (for example contact time on a 30 fps clip) never fires.

Rule scopes, all in the units the pipeline stores (seconds, metres, degrees):
  run_mean      the run's mean of `metric`                    compared with `value`
  step          each step's value of `metric`                 compared with `value`
  step_vs_mean  each step's value minus the run mean          compared with `value` (signed, or abs if "abs": true)
"""
from __future__ import annotations

import json
import operator
import os
from dataclasses import dataclass

OPS = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le}
SCOPES = ("run_mean", "step", "step_vs_mean")
STEP_KEYS = ("gct_s", "flight_before_s", "step_freq_hz", "step_length_m", "stride_length_m",
             "shin_angle_td_deg", "shin_angle_to_deg", "overstride_m", "overstride_pct_leg", "trunk_lean_td_deg")


class LibraryError(ValueError):
    pass


@dataclass
class Library:
    version: int
    items: list[dict]          # approved items only


def _check_item(it: dict, i: int) -> None:
    where = f"item {i} ({it.get('id', '?')})"
    for k in ("id", "title", "status", "when"):
        if k not in it:
            raise LibraryError(f"{where}: missing '{k}'")
    w = it["when"]
    if w.get("scope") not in SCOPES:
        raise LibraryError(f"{where}: when.scope must be one of {SCOPES}")
    if w.get("metric") not in STEP_KEYS:
        raise LibraryError(f"{where}: when.metric must be one of {STEP_KEYS}")
    if w.get("op") not in OPS:
        raise LibraryError(f"{where}: when.op must be one of {tuple(OPS)}")
    if not isinstance(w.get("value"), (int, float)):
        raise LibraryError(f"{where}: when.value must be a number")
    if it["status"] == "approved" and not (it.get("reviewed_by") and it.get("reviewed_on")):
        raise LibraryError(f"{where}: an approved item needs reviewed_by and reviewed_on")


def load_library(path: str | None) -> Library:
    """Missing file -> empty library (the app then shows no advice). A malformed file raises."""
    if not path or not os.path.exists(path):
        return Library(1, [])
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    items = doc.get("items", [])
    ids = set()
    for i, it in enumerate(items):
        _check_item(it, i)
        if it["id"] in ids:
            raise LibraryError(f"duplicate id {it['id']}")
        ids.add(it["id"])
    return Library(int(doc.get("version", 1)), [it for it in items if it["status"] == "approved"])


def _fires(when: dict, value: float) -> bool:
    return OPS[when["op"]](value, when["value"])


def evaluate(lib: Library, summary: dict, steps: list[dict]) -> dict:
    """-> {library_version, items{id: text}, run[...], moments[...]}. Only measured, non-withheld values count."""
    out_items, run_hits, moments = {}, [], {}
    for it in lib.items:
        w = it["when"]
        m, scope = w["metric"], w["scope"]
        stat = summary.get(m)
        mean = stat["mean"] if isinstance(stat, dict) and stat.get("n", 0) >= 1 else None
        hit = False
        if scope == "run_mean" and mean is not None and _fires(w, mean):
            run_hits.append({"id": it["id"], "metric": m, "value": mean}); hit = True
        elif scope in ("step", "step_vs_mean"):
            for r in steps:
                v = r.get(m)
                if v is None:
                    continue
                if scope == "step_vs_mean":
                    if mean is None:
                        continue
                    v = v - mean
                    if w.get("abs"):
                        v = abs(v)
                if _fires(w, v):
                    mo = moments.setdefault(r["step"], {"step": r["step"], "side": r["side"], "frame": r["touchdown_frame"],
                                                         "time_s": r["touchdown_s"], "hits": []})
                    mo["hits"].append({"id": it["id"], "metric": m, "value": r.get(m), "run_mean": mean}); hit = True
        if hit:
            out_items[it["id"]] = {k: it.get(k) for k in ("title", "cause", "cue", "drills", "reviewed_by", "reviewed_on")}
    return {"items": out_items, "run": run_hits, "moments": sorted(moments.values(), key=lambda m: m["step"])}
