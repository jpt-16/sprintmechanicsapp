# Advice library

`advice.json` is written by the coach. SpeedLens shows only items with `"status": "approved"` and both
`reviewed_by` and `reviewed_on` filled in. Nothing here is generated. `advice.example.json` shows the shape with
placeholder text; it is not coaching advice and is never loaded by default.

```json
{ "version": 1, "items": [{
  "id": "short-unique-id",
  "status": "draft | approved",
  "title": "What the athlete sees as the heading",
  "when": { "scope": "run_mean | step | step_vs_mean", "metric": "overstride_m", "op": ">", "value": 0.10, "abs": false },
  "cause": "Your explanation",
  "cue": "Your one-line cue",
  "drills": [{ "name": "Drill name", "how": "How to do it" }],
  "reviewed_by": "Your name", "reviewed_on": "2026-12-06"
}]}
```

Metrics (units as stored): gct_s, flight_before_s (seconds); step_freq_hz; step_length_m, stride_length_m,
overstride_m (metres); shin_angle_td_deg, shin_angle_to_deg, trunk_lean_td_deg (degrees); overstride_pct_leg (percent).
Scopes: `run_mean` compares the run average, `step` compares each step, `step_vs_mean` compares each step minus the run
average (set `"abs": true` for either direction). Timing metrics never fire on clips under 120 fps.
Set the thresholds yourself: SpeedLens has no validated norms.
