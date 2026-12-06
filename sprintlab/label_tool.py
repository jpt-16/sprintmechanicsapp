"""Hand-labelling tool: step through a clip frame by frame and mark touchdown / toe-off.

  python -m sprintlab.label_tool clips/sprint1.mp4 [--fps 240] [--labels-dir labels]

Opens a page on http://127.0.0.1:8765 (local only). Labels autosave to
``labels/<clip name>.json`` on every change. Read LABELLING.md for the definitions first.

The detector's output is deliberately NOT shown here, so the labels stay independent of it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .frames import FrameReader
from .labels import (contacts_from_marks, load_labels, marks_of, new_label_doc, save_labels,
                     validate_marks)

PAGE = os.path.join(os.path.dirname(__file__), "static", "label_tool.html")


class LabelApp:
    """State shared by the HTTP handlers: the reader and the label file."""

    def __init__(self, video: str, labels_dir: str, fps: float | None, max_width: int | None):
        self.reader = FrameReader(video, fps_override=fps, max_width=max_width)
        stem = os.path.splitext(os.path.basename(video))[0]
        self.path = os.path.join(labels_dir, stem + ".json")
        self.lock = threading.Lock()
        if os.path.exists(self.path):
            self.doc = load_labels(self.path)
            if abs(self.doc["fps"] - self.reader.fps) > 1e-6:
                raise SystemExit(f"{self.path} was labelled at {self.doc['fps']} fps but the video is "
                                 f"read as {self.reader.fps} fps; pass --fps to match or use a new "
                                 "--labels-dir")
        else:
            self.doc = new_label_doc(video, self.reader.fps, self.reader.n_frames)

    def info(self) -> dict:
        r = self.reader
        return {"name": self.doc["video"], "fps": r.fps, "n_frames": r.n_frames,
                "width": r.width, "height": r.height, "marks": self.doc["marks"],
                "notes": self.doc.get("notes", ""), "problems": self.problems()}

    def problems(self) -> list[str]:
        return validate_marks(marks_of(self.doc), self.reader.n_frames)

    def update(self, payload: dict) -> dict:
        """Replace the marks/notes with what the page sends, validate shape, save."""
        marks = [{"side": str(m["side"]), "kind": str(m["kind"]), "frame": int(m["frame"])}
                 for m in payload.get("marks", [])]
        with self.lock:
            self.doc["marks"] = marks
            self.doc["notes"] = str(payload.get("notes", ""))
            save_labels(self.path, self.doc)
            self.doc = load_labels(self.path)
        return {"saved": self.path, "contacts": len(contacts_from_marks(marks_of(self.doc))),
                "problems": self.problems()}


def make_handler(app: LabelApp):
    frame_re = re.compile(r"^/frame/(\d+)\.jpg$")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep the terminal quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str, cache: bool = False):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                with open(PAGE, "rb") as f:
                    return self._send(200, f.read(), "text/html; charset=utf-8")
            if self.path == "/api/info":
                return self._send(200, json.dumps(app.info()).encode(), "application/json")
            m = frame_re.match(self.path)
            if m:
                try:
                    return self._send(200, app.reader.jpeg(int(m.group(1))), "image/jpeg", cache=True)
                except IndexError:
                    return self._send(404, b"no such frame", "text/plain")
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/api/labels":
                return self._send(404, b"not found", "text/plain")
            try:
                n = int(self.headers.get("Content-Length", 0))
                out = app.update(json.loads(self.rfile.read(n)))
            except (ValueError, KeyError, TypeError) as e:
                return self._send(400, f"bad request: {e}".encode(), "text/plain")
            self._send(200, json.dumps(out).encode(), "application/json")

    return Handler


def serve(app: LabelApp, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(app))


def main(argv=None):
    p = argparse.ArgumentParser(description="Frame-stepping tool for hand-labelling sprint contacts")
    p.add_argument("video")
    p.add_argument("--labels-dir", default="labels")
    p.add_argument("--fps", type=float, help="override fps read from the file (use the TRUE capture "
                                             "fps; slow-mo exports often report 30)")
    p.add_argument("--max-width", type=int, default=None, help="downscale served frames (faster on 4K)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args(argv)

    app = LabelApp(a.video, a.labels_dir, a.fps, a.max_width)
    srv = serve(app, port=a.port)
    url = f"http://127.0.0.1:{a.port}/"
    print(f"{app.doc['video']}: {app.reader.n_frames} frames at {app.reader.fps:g} fps")
    print(f"labelling at {url}   (labels -> {app.path})   Ctrl-C to stop")
    if not a.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
