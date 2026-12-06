"""Optional plain-language summary of a run, written by an LLM from measured numbers only.

What the model sees: formatted measurements, frame rate, step count and the TITLES of coach-written
items that matched. No video, no names, no clip id. What it must not do: advise, diagnose, or judge.
All advice text shown to people is the coach's, rendered by the UI verbatim; the model never writes it.
Any reply containing a number it was not given, or advice-like wording, is discarded.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request

SYSTEM = (
    "You summarise sprint measurements for a coach. Use ONLY the numbers in the data, copied exactly as written, "
    "with their units. Describe what was measured and how much it varied between steps. Do not give advice, cues, "
    "drills or training suggestions. Do not say anything is good, bad, correct, wrong, too much or too little. Do not "
    "mention injury or health. If a value is marked unavailable, say it was not measured. Write 3 to 5 short sentences."
)
BANNED = re.compile(r"\b(should|must|try|avoid|improve|fix|drill|exercise|injur\w*|pain|good|bad|great|poor|"
                    r"correct|wrong|too (much|little|long|short)|better|worse|recommend\w*)\b", re.I)
NUM = re.compile(r"\d+(?:\.\d+)?")


def _fmt(stat, scale, d, unit):
    return "unavailable" if not stat else f"{stat['mean'] * scale:.{d}f} {unit} (spread {stat['sd'] * scale:.{d}f}, {stat['n']} steps)"


def build_payload(public: dict) -> dict:
    s, adv = public["summary"], public.get("advice", {})
    data = {
        "frame_rate_fps": f"{public['fps']:.0f}", "steps_found": str(len(public["steps"])),
        "step_frequency": _fmt(s.get("step_freq_hz"), 1, 2, "steps/s"),
        "step_length": _fmt(s.get("step_length_m"), 1, 2, "m"),
        "trunk_lean_at_touchdown": _fmt(s.get("trunk_lean_td_deg"), 1, 0, "deg"),
        "ground_contact_time": _fmt(s.get("gct_s"), 1000, 0, "ms"),
        "flight_time": _fmt(s.get("flight_before_s"), 1000, 0, "ms"),
        "foot_ahead_of_hips_at_touchdown": _fmt(s.get("overstride_m"), 100, 0, "cm"),
        "shin_angle_at_touchdown": _fmt(s.get("shin_angle_td_deg"), 1, 0, "deg"),
        "matched_coach_items": [adv["items"][i["id"]]["title"] for i in adv.get("run", []) if i["id"] in adv.get("items", {})],
        "steps_flagged_by_coach_rules": str(len(adv.get("moments", []))),
    }
    return data


def allowed_numbers(payload: dict) -> set[str]:
    return set(NUM.findall(json.dumps(payload)))


def guard(text: str, payload: dict) -> str | None:
    """The text, or None if it quotes a number it was not given or reads like advice or judgement."""
    if not text or BANNED.search(text):
        return None
    ok = allowed_numbers(payload)
    return text.strip() if all(n in ok for n in NUM.findall(text)) else None


def explain(public: dict, call) -> str | None:
    """call(system, user) -> str. Returns a guarded summary, or None (the UI then shows measurements only)."""
    payload = build_payload(public)
    try:
        return guard(call(SYSTEM, "Data:\n" + json.dumps(payload, indent=1)), payload)
    except Exception:   # noqa: BLE001 - an unavailable model must never break a result
        return None


def http_call_from_env():
    """OpenAI-compatible chat endpoint from SPEEDLENS_LLM_URL / _KEY / _MODEL, or None if unset."""
    url, key, model = (os.environ.get(k) for k in ("SPEEDLENS_LLM_URL", "SPEEDLENS_LLM_KEY", "SPEEDLENS_LLM_MODEL"))
    if not (url and key and model):
        return None

    def call(system: str, user: str) -> str:
        body = json.dumps({"model": model, "temperature": 0, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}).encode()
        req = urllib.request.Request(url, body, {"content-type": "application/json", "authorization": f"Bearer {key}"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)["choices"][0]["message"]["content"]
    return call
