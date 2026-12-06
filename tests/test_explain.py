from sprintlab.explain import build_payload, explain, guard, http_call_from_env

S = lambda m, sd=1.0, n=6: {"mean": m, "sd": sd, "n": n}
PUB = {"fps": 240.0, "steps": [{}] * 8, "summary": {"step_freq_hz": S(4.5, .1), "step_length_m": S(1.78, .05), "trunk_lean_td_deg": S(12, 2),
       "gct_s": S(.098, .004), "flight_before_s": None, "overstride_m": S(.09, .01), "shin_angle_td_deg": S(80, 3)},
       "advice": {"items": {"x": {"title": "Foot lands ahead of the hips"}}, "run": [{"id": "x"}], "moments": [{"step": 2}]}}


def test_payload_has_numbers_and_titles_but_no_advice_text_or_ids():
    p = build_payload(PUB)
    assert p["ground_contact_time"].startswith("98 ms") and p["flight_time"] == "unavailable"
    assert p["matched_coach_items"] == ["Foot lands ahead of the hips"]
    assert "cue" not in str(p) and "clip" not in str(p)


def test_guard_accepts_only_given_numbers():
    p = build_payload(PUB)
    assert guard("Contact time averaged 98 ms across 8 steps at 240 fps.", p)
    assert guard("Contact time averaged 101 ms.", p) is None          # invented number
    assert guard("Step length was 1.78 m.", p) and guard("Step length was 1.8 m.", p) is None


def test_guard_rejects_advice_and_judgement():
    p = build_payload(PUB)
    for t in ["You should shorten your stride, 98 ms.", "Trunk lean of 12 deg is good.", "Try a wall drill.", "Risk of injury at 12 deg."]:
        assert guard(t, p) is None


def test_explain_survives_model_failure_and_bad_output():
    assert explain(PUB, lambda s, u: (_ for _ in ()).throw(RuntimeError("down"))) is None
    assert explain(PUB, lambda s, u: "Run it at 999 ms.") is None
    out = explain(PUB, lambda s, u: "Ground contact averaged 98 ms.")
    assert out == "Ground contact averaged 98 ms."


def test_model_gets_no_advice_instructions_to_repeat():
    seen = {}
    explain(PUB, lambda s, u: seen.update(s=s, u=u) or "x")
    assert "Do not give advice" in seen["s"] and "Data:" in seen["u"]


def test_http_call_is_off_without_config(monkeypatch):
    for k in ("SPEEDLENS_LLM_URL", "SPEEDLENS_LLM_KEY", "SPEEDLENS_LLM_MODEL"):
        monkeypatch.delenv(k, raising=False)
    assert http_call_from_env() is None
