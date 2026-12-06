"""Hand-label file format for ground-contact events.

Definitions (the detector's ``Contact`` uses the same ones; see LABELLING.md):
  touchdown  first frame in which the foot is visibly in contact with the ground
  toe_off    first frame in which the foot is visibly off the ground again
             (so the contact lasts frames [touchdown, toe_off) and GCT = (toe_off - touchdown) / fps)

Frames are 0-based decode-order indices into the original video, not into a trimmed segment.

A label file stores the raw *marks* (so a labeller can mark touchdown now and toe-off later)
and derives contacts from them by pairing each touchdown with the next toe-off of the same side.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

from .events import Contact

SIDES = ("L", "R")
KINDS = ("touchdown", "toe_off")
VERSION = 1


@dataclass(frozen=True)
class Mark:
    side: str
    kind: str
    frame: int


def new_label_doc(video: str, fps: float, n_frames: int) -> dict:
    return {"version": VERSION, "video": os.path.basename(video), "fps": fps,
            "n_frames": n_frames, "marks": [], "notes": ""}


def marks_of(doc: dict) -> list[Mark]:
    return [Mark(m["side"], m["kind"], int(m["frame"])) for m in doc.get("marks", [])]


def validate_marks(marks: list[Mark], n_frames: int | None = None) -> list[str]:
    """Human-readable problems with a set of marks. Empty list = fine."""
    problems = []
    seen = set()
    for m in marks:
        if m.side not in SIDES:
            problems.append(f"unknown side {m.side!r}")
        if m.kind not in KINDS:
            problems.append(f"unknown kind {m.kind!r}")
        if m.frame < 0 or (n_frames is not None and m.frame >= n_frames):
            problems.append(f"{m.side} {m.kind} at frame {m.frame} is outside the video")
        if (m.side, m.kind, m.frame) in seen:
            problems.append(f"duplicate mark {m.side} {m.kind} at frame {m.frame}")
        seen.add((m.side, m.kind, m.frame))
    for side in SIDES:
        seq = sorted((m for m in marks if m.side == side), key=lambda m: (m.frame, m.kind != "touchdown"))
        expect = "touchdown"
        last = None
        for m in seq:
            if m.kind != expect:
                problems.append(f"{side}: expected {expect} but found {m.kind} at frame {m.frame}"
                                " (touchdown and toe-off must alternate)")
            if last is not None and m.frame <= last:
                problems.append(f"{side}: {m.kind} at frame {m.frame} is not after frame {last}")
            expect = "toe_off" if m.kind == "touchdown" else "touchdown"  # resync after a slip
            last = m.frame
    return problems


def contacts_from_marks(marks: list[Mark]) -> list[Contact]:
    """Pair touchdown -> next toe-off of the same side. An unpaired touchdown is dropped."""
    out: list[Contact] = []
    for side in SIDES:
        seq = sorted((m for m in marks if m.side == side), key=lambda m: (m.frame, m.kind != "touchdown"))
        pending = None
        for m in seq:
            if m.kind == "touchdown":
                pending = m.frame
            elif pending is not None and m.frame > pending:
                out.append(Contact(side, pending, m.frame))
                pending = None
    out.sort(key=lambda c: c.touchdown)
    return out


def load_labels(path: str) -> dict:
    with open(path) as f:
        doc = json.load(f)
    if doc.get("version") != VERSION:
        raise ValueError(f"{path}: unsupported label file version {doc.get('version')!r}")
    return doc


def save_labels(path: str, doc: dict) -> None:
    """Write atomically so a crash mid-save cannot corrupt hours of labelling."""
    doc = dict(doc)
    doc["marks"] = sorted(({"side": m.side, "kind": m.kind, "frame": m.frame} for m in marks_of(doc)),
                          key=lambda m: (m["frame"], m["side"], m["kind"]))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(doc, f, indent=1)
    os.replace(tmp, path)
