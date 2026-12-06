# sprintlab: sprint mechanics from side-on video (CLI prototype)

Video in, per-step metrics plus an annotated video out. Python CLI plus a FastAPI backend; web app not built yet.

## Run it

```bash
pip install -r requirements.txt          # use onnxruntime-gpu on an NVIDIA GPU
python -m pytest -q tests                # math + event detection on synthetic sprints

python -m sprintlab.cli sprint.mp4 --ref-pixels 820 --ref-meters 4.572 --out-dir out
# or, if you already know the scale:
python -m sprintlab.cli sprint.mp4 --meters-per-pixel 0.0042 --device cuda
# reuse saved keypoints (skips pose, fast to iterate on the math):
python -m sprintlab.cli sprint.mp4 --keypoints-in out/keypoints.npz --meters-per-pixel 0.0042
```

Outputs in `out/` (add `--no-render` to skip the video): `metrics.json` (summary + every step), `steps.csv`, `keypoints.npz`,
`annotated.mp4`.

## Validate against hand labels (do this before trusting any number)

Nothing here has been measured on real footage yet. The only numbers so far come from synthetic
sprints, which have no blur, no occlusion and a perfect pose model.

```bash
# 1. pose for each clip (once; reused below). Use the TRUE capture fps if the file lies.
python -m sprintlab.cli clips/a1.mp4 --ref-pixels 820 --ref-meters 4.572 --out-dir runs/a1 --no-render
# 2. hand-label it in the browser (read LABELLING.md first); autosaves to labels/a1.json
python -m sprintlab.label_tool clips/a1.mp4
# 3. list the clips (copy clips.example.json): labels, keypoints, meters_per_pixel
# 4. error report: event timing in frames and ms, and the effect on every metric
python -m sprintlab.evaluate run clips.json --md report.md
# 5. the human noise floor: label a clip twice, days apart, then compare
python -m sprintlab.evaluate repeat labels/a1.json labels_repeat/a1.json
# 6. tune detector parameters, scored on held-out clips (leave-one-clip-out)
python -m sprintlab.tune clips.json
```

`evaluate` isolates event-detection error: it recomputes metrics from your hand-labelled events on
the same keypoints. It does not include pose error, calibration error or label error. Keep at
least 3 clips out of tuning and report final numbers on those only.
`python -m sprintlab.frames clip.mp4` checks that frame numbers in the labelling tool match what
the pose step reads for a given file format.

## Validation harness (tools/validate)

```bash
python -m tools.validate clips/ clips/labels.csv --md report.md          # pose runs once, then is cached
python -m tools.validate clips/ clips/labels.csv --md report.md --det-params '{"rel_speed_thr": 0.3}'   # re-run in seconds
```

`labels.csv` columns: `clip, side, touchdown_frame, toe_off_frame` (see `tools/labels.example.csv`). Frames are
indices in the original video, touchdown = first frame on the ground, toe-off = first frame off it. The report gives
mean, mean-absolute and max error in frames and ms for touchdown, toe-off and ground contact time (overall and per clip),
and step-count mismatches. Errors are detected minus label. Keypoints are cached in `runs/validate_cache`, keyed on the
video file and pose mode. Reports with fewer than 10 clips or 40 matched contacts are marked as a small sample.

## Quality gates and API

Every clip is checked before analysis (`python -m sprintlab.clipcheck clip.mp4`): measured fps, repeated
frames, camera drift, resolution. Below 120 fps the contact-timing metrics are withheld and only the
run summary is reported; panning or unreadable clips are rejected. After pose, `posecheck` rejects
clips that are not side-on or where the athlete is too small. All thresholds are provisional (tuned on
a handful of clips) and not validated.

```bash
pip install -r requirements-api.txt
uvicorn speedlens_api.app:create_app --factory   # set SPEEDLENS_API_KEY; no user auth yet, do not expose publicly
```

Endpoints: `POST /api/clips` (upload + check), `GET /api/clips/{id}/frame?index=`, `POST /api/clips/{id}/analyze`
(cone marks + distance), `GET /api/clips/{id}/result`, `DELETE /api/clips/{id}`.

## Web app (phone-first)

```bash
cd web && cp .env.example .env.local && npm install
npm run dev            # http://localhost:3000, proxies /api/* to the Python API (SPEEDLENS_API_URL)
npm test && npm run typecheck
```

Flow: film guide, upload and clip check, mark two cones on a frame, analysis, results. Athletes and Library
are previews only: no accounts, storage or coach-reviewed flags exist yet, and the results screen shows no
flags or coaching advice. The clip is deleted from the server when the user finishes. Checked end to end in a
mobile browser against synthetic clips and a fake pose model only, not on real footage.

## Advice and AI summary

All cues, causes and drills come from `advice/advice.json`, written and approved by the coach (see `advice/README.md`).
Matching rules run on the measured data and mark steps on a timeline; nothing is generated. An optional LLM summary
(`SPEEDLENS_LLM_URL`, `_KEY`, `_MODEL`, any OpenAI-compatible endpoint) restates the measurements only: it receives numbers
and item titles, no video or names, and any reply with an unseen number or advice-like wording is discarded. Off by default.
Check the provider's data terms before enabling it for clips of minors.

## Filming rules (the math assumes all of these)

- Phone on a tripod, level, perpendicular to the running lane. Not panning.
- One athlete, full body in frame the whole run, plain background, good light.
- 120 fps or more (240 preferred). 60 fps is too coarse for ground contact time.
- Two reference marks (cones) a known distance apart IN THE RUNNING LANE, for calibration.
- Slow-mo iPhone clips can be variable frame rate: check the real fps and pass `--fps`.

## Pipeline

1. `pose.py`: RTMPose body-with-feet (Halpe-26) through `rtmlib`. Smoke-tested on real footage; not validated.
   Heel/toe points are required; 17-point COCO models will not work.
2. `filters.py`: low-confidence points interpolated, then zero-phase Butterworth (15 Hz for
   angles, 30 Hz for event timing). One-Euro is included but lags, so it biases timing.
3. `events.py`: touchdown/toe-off from foot speed + proximity to the ground line.
4. `metrics.py`: GCT, flight time, step frequency/length, stride length, shin angle at
   touchdown and toe-off, overstride (ankle ahead of pelvis), trunk lean, GCT asymmetry.
5. `render.py`: skeleton, planted-foot markers, live readout.

Angle conventions are in the `metrics.py` docstring (shin 90 = vertical, below 90 = knee
ahead of ankle).

## Known limits (read before trusting numbers)

- On synthetic data the detector fires ~1.5 frames early at touchdown and ~1.4 frames late at
  toe-off, so GCT reads about 12 ms (about 10%) long at 240 fps and overstride about 4 cm
  long. That bias comes from the speed-threshold design; real footage will differ. **Label
  touchdown/toe-off by hand on 10+ real clips and calibrate against them before using any
  GCT or overstride number.**
- `pose.py` follows whichever person has the highest keypoint confidence in the first frame. A
  bystander in frame 1 can get followed instead of the athlete (pinned by a test).
- The ground is assumed to be one horizontal line; a tilted camera breaks this.
- Pelvis stands in for the center of mass. Stride/step length depend on the calibration plane.
- Ankle/arch collapse and upper-body tension are not implemented. Standard pose models track
  the foot coarsely, and tension can only be inferred from visible proxies (shoulder
  elevation, arm-swing range and symmetry).
- Not medical or injury-diagnosis software.

## Next steps

1. Run on 10+ real clips; compare events with hand-labelled frames (tooling above is built; the
   clips and the numbers are not).
2. Add a flag table: metric -> likely cause -> cue -> coach-reviewed drills.
3. Add upper-body proxies (shoulder height relative to neck, elbow range, arm symmetry).
4. Swap the pose call for a TensorRT export of the same model.
5. Wrap in an API, then a web or mobile front end.
