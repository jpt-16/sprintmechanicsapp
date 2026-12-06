import json
import os
import sys
import threading
import urllib.request

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from vidutil import decode_index, write_index_video  # noqa: E402

from sprintlab.labels import (Mark, contacts_from_marks, load_labels, marks_of,  # noqa: E402
                              new_label_doc, save_labels, validate_marks)

cv2 = pytest.importorskip("cv2")


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    return write_index_video(str(tmp_path_factory.mktemp("v") / "idx.mp4"), n=150, fps=120.0)


def test_frame_reader_is_exact_for_random_and_backward_access(clip):
    from sprintlab.frames import FrameReader

    r = FrameReader(clip)
    assert (r.n_frames, r.fps, r.width, r.height) == (150, 120.0, 320, 240)
    order = [0, 1, 2, 40, 39, 38, 149, 3, 75, 76, 120, 5, 5, 100]
    rng = np.random.default_rng(0)
    order += [int(x) for x in rng.integers(0, 150, 40)]
    for i in order:
        assert decode_index(r.get(i)) == i, f"asked for frame {i}"
    with pytest.raises(IndexError):
        r.get(150)
    assert decode_index(r.get(7)) == 7  # still usable after running off the end


def test_jpeg_cache_and_downscale(clip):
    from sprintlab.frames import FrameReader

    r = FrameReader(clip, max_width=160)
    data = r.jpeg(10)
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[1] == 160
    assert r.jpeg(10) is data  # served from cache


def test_marks_pair_into_contacts_and_validate():
    marks = [Mark("L", "touchdown", 10), Mark("L", "toe_off", 34), Mark("R", "touchdown", 60),
             Mark("R", "toe_off", 84), Mark("L", "touchdown", 110)]  # last one unpaired
    cs = contacts_from_marks(marks)
    assert [(c.side, c.touchdown, c.toe_off) for c in cs] == [("L", 10, 34), ("R", 60, 84)]
    assert validate_marks(marks, 200) == []


def test_validation_catches_mistakes():
    assert validate_marks([Mark("L", "toe_off", 5)])                       # toe-off first
    assert validate_marks([Mark("L", "touchdown", 5), Mark("L", "touchdown", 9)])  # two TDs
    assert validate_marks([Mark("L", "touchdown", 5), Mark("L", "toe_off", 5)])    # zero-length
    assert validate_marks([Mark("L", "touchdown", 500)], n_frames=100)     # outside video
    assert validate_marks([Mark("X", "touchdown", 5)])                     # bad side


def test_save_is_sorted_and_roundtrips(tmp_path):
    doc = new_label_doc("a.mp4", 240.0, 100)
    doc["marks"] = [{"side": "R", "kind": "toe_off", "frame": 50}, {"side": "L", "kind": "touchdown", "frame": 3}]
    p = str(tmp_path / "sub" / "a.json")
    save_labels(p, doc)
    back = load_labels(p)
    assert [m.frame for m in marks_of(back)] == [3, 50]
    assert not os.path.exists(p + ".tmp")


def test_label_tool_http_roundtrip(clip, tmp_path):
    from sprintlab.label_tool import LabelApp, serve

    app = LabelApp(clip, str(tmp_path / "labels"), None, None)
    srv = serve(app, port=0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        info = json.load(urllib.request.urlopen(base + "/api/info"))
        assert info["n_frames"] == 150 and info["fps"] == 120.0 and info["marks"] == []
        jpg = urllib.request.urlopen(base + "/frame/42.jpg").read()
        assert decode_index(cv2.imdecode(np.frombuffer(jpg, np.uint8), 1)) == 42
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + "/frame/9999.jpg")
        assert e.value.code == 404
        body = json.dumps({"marks": [{"side": "L", "kind": "touchdown", "frame": 10},
                                     {"side": "L", "kind": "toe_off", "frame": 22}], "notes": "x"}).encode()
        out = json.load(urllib.request.urlopen(urllib.request.Request(base + "/api/labels", body)))
        assert out["contacts"] == 1 and out["problems"] == []
        bad = urllib.request.Request(base + "/api/labels", b'{"marks":[{"side":"L"}]}')
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(bad)
        assert e.value.code == 400
    finally:
        srv.shutdown()
    saved = load_labels(app.path)           # persisted, and a restart sees it
    assert [m.frame for m in marks_of(saved)] == [10, 22] and saved["notes"] == "x"
    assert len(LabelApp(clip, str(tmp_path / "labels"), None, None).info()["marks"]) == 2
