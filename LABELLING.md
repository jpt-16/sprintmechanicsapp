# Hand-labelling guide

The detector's accuracy can only be as well-defined as the labels it is compared against, so
every clip is labelled with the same two definitions. These are the same definitions
`events.Contact` uses (the contact lasts frames `[touchdown, toe_off)`).

| mark | definition |
|---|---|
| **touchdown** (`T`) | the **first frame** in which any part of the shoe is visibly in contact with the ground |
| **toe-off** (`O`) | the **first frame** in which the shoe is visibly **off** the ground again (the last frame in contact is the one before) |

`GCT = (toe_off − touchdown) / fps`.

## Rules of thumb

- Zoom in on the foot (mouse wheel) and step with the arrow keys. Decide on the pixels, not the
  motion: scrub back and forth past the event until you are sure which frame is first.
- If a call is genuinely ambiguous between two frames (blur, shadow, dust), make your best honest
  call and stay consistent across clips; do not lean toward what the detector would say. Note
  the clip as hard in the Notes box (blur, partly out of frame). Hard clips are where the
  detector matters most.
- Label **every contact** in a contiguous stretch of the run, start to end. Detections outside the
  stretch you labelled are ignored when scoring; detections inside it that you did not label count
  as false positives.
- Label with the real capture fps. Slow-mo exports often report 30 fps; pass `--fps 240` so
  times are right. The tool refuses to reopen a label file at a different fps.
- The detector's output is not shown in the tool on purpose. Do not run the detector first and
  "correct" it: that anchors the labels to its errors.

## How many, and which

- **At least 10 clips** to tune, plus **3 or more kept aside** that are never used to tune
  (the final accuracy numbers come from those). Without a locked-aside set the figure you quote
  is optimistic.
- Vary: athlete, speed (acceleration vs top speed), lighting, background, shoes, camera distance,
  fps. A detector tuned on one athlete in one light is a detector for that athlete in that light.
- Re-label 2 or 3 clips a few days later without looking at the first labels
  (`--labels-dir labels_repeat`) and run `python -m sprintlab.evaluate repeat`. That is the human
  noise floor: the detector cannot be meaningfully "more accurate" than you are repeatable.
