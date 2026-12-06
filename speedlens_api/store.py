"""File-backed storage for clips, jobs and results. One folder per clip under ``root``.

A deliberately small seam: the API only talks to this class, so Supabase storage and a
database can replace it later without touching the endpoints.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import uuid

_ID = re.compile(r"^[0-9a-f]{32}$")


def valid_id(s: str) -> bool:
    return bool(_ID.match(s or ""))


class Store:
    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        os.makedirs(os.path.join(self.root, "clips"), exist_ok=True)
        self._lock = threading.Lock()

    def new_id(self) -> str:
        return uuid.uuid4().hex

    def clip_dir(self, clip_id: str) -> str:
        if not valid_id(clip_id):
            raise KeyError(clip_id)
        return os.path.join(self.root, "clips", clip_id)

    def exists(self, clip_id: str) -> bool:
        return valid_id(clip_id) and os.path.isdir(self.clip_dir(clip_id))

    def create_clip(self) -> tuple[str, str]:
        cid = self.new_id()
        d = self.clip_dir(cid)
        os.makedirs(d)
        return cid, d

    def video_path(self, clip_id: str) -> str | None:
        d = self.clip_dir(clip_id)
        for name in os.listdir(d):
            if name.startswith("video."):
                return os.path.join(d, name)
        return None

    def write_json(self, clip_id: str, name: str, doc: dict) -> None:
        path = os.path.join(self.clip_dir(clip_id), name)
        tmp = path + f".{threading.get_ident()}.tmp"
        with self._lock:
            with open(tmp, "w") as f:
                json.dump(doc, f)
            os.replace(tmp, path)

    def read_json(self, clip_id: str, name: str) -> dict | None:
        path = os.path.join(self.clip_dir(clip_id), name)
        if not os.path.exists(path):
            return None
        with open(path) as f:
            return json.load(f)

    def delete_clip(self, clip_id: str) -> None:
        shutil.rmtree(self.clip_dir(clip_id), ignore_errors=True)

    def touch_created(self) -> float:
        return time.time()
