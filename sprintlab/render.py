"""Annotated video overlay: skeleton, planted-foot markers and live metric readout."""

from __future__ import annotations

import numpy as np

from .keypoints import SIDES, SKELETON
from .pose import VideoInfo, read_frames


def render_overlay(video_path: str, out_path: str, kp_orig: np.ndarray, contacts, rows,
                   info: VideoInfo) -> None:
    """kp_orig: smoothed keypoints in ORIGINAL image orientation (not mirrored)."""
    import cv2

    T = kp_orig.shape[0]
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), info.fps,
                             (info.width, info.height))
    # Latest completed-touchdown row at each frame, for the readout.
    last_row_idx = np.full(T, -1)
    for i, c in enumerate(contacts):
        last_row_idx[c.touchdown:] = i

    for fi, frame in read_frames(video_path, info.start_frame, info.start_frame + T):
        t = fi - info.start_frame
        pts = kp_orig[t]
        for a, b in SKELETON:
            cv2.line(frame, tuple(map(int, pts[a])), tuple(map(int, pts[b])), (255, 200, 0), 2)
        for c in contacts:
            if c.touchdown <= t < c.toe_off:
                s = SIDES[c.side]
                for key in ("heel", "toe"):
                    cv2.circle(frame, tuple(map(int, pts[s[key]])), 7, (0, 255, 0), -1)
        r = last_row_idx[t]
        if r >= 0:
            row = rows[r]
            lines = [
                f"Step {row['step']} ({row['side']})",
                f"GCT {row['gct_s'] * 1000:.0f} ms",
                f"Shin @TD {row['shin_angle_td_deg']:.0f} deg",
                f"Overstride {row['overstride_m'] * 100:.0f} cm",
            ]
            if row["step_freq_hz"]:
                lines.append(f"Step freq {row['step_freq_hz']:.2f} Hz")
            for k, text in enumerate(lines):
                cv2.putText(frame, text, (20, 40 + 32 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                            (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(frame, text, (20, 40 + 32 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                            (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(frame)
    writer.release()
