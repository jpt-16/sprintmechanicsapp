# SpeedLens design

`speedlens/Main.dc.html` is the interactive phone prototype (source of the published design
canvas; it needs that canvas runtime to render, so view it through the published link).

Decisions encoded in the design:
- Left foot is lane blue, right foot is cone orange, everywhere.
- Contact-timing metrics are gated by the clip's frame rate (120 fps or higher). 30 fps clips
  get a run summary only. The gate is a proposal until validated against hand labels.
- The frame strip on Results draws one tick per video frame and a pale ±1 frame edge on each
  contact, so coarse clips visibly look coarse.
- Cues and drills come only from the coach-reviewed Library; nothing is shown before review.
- Athletes under 18 need guardian consent; footage-privacy and retention copy is a proposal.
- "Phones that work" lists candidate phones as "Not tested yet" until a real clip from each
  has been run and compared with hand labels. No device specs are asserted.
- All numbers and athlete names in the prototype are sample data.
