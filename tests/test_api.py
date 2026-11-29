import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import api.main as m


class FakePipeline:
    """Only OCR is faked; grading runs for real through the API's grading executor."""

    def __init__(self, recognizer=None):
        self.recognizer = recognizer

    def recognize(self, img):
        h, w = img.shape[:2]
        bboxes = [[0, 0, 10, 5], [0, 6, 10, 5], [0, 12, 10, 5]]
        return bboxes, [[("2x+3=7", 0.9)], [("2x=4", 0.9)], [("x=2", 0.9)]], (w, h)


@pytest.fixture
def client(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setattr(m, "_load_recognizer", lambda: (None, None))
    monkeypatch.setattr(m, "_build_pipeline", lambda rec: FakePipeline(rec))
    monkeypatch.setattr(m, "_make_executor", lambda: ThreadPoolExecutor(2))  # fast; see below
    with TestClient(m.app) as c:
        yield c


def png_bytes(w=300, h=200):
    img = np.full((h, w, 3), 255, np.uint8)
    cv2.putText(img, "x+1=2", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is False
    assert body["checkpoint"] is None


def test_grade_image(client):
    r = client.post("/api/grade", files={"file": ("a.png", png_bytes(), "image/png")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["num_lines"] == 3
    assert body["image_id"]
    assert body["timing_ms"] >= 0
    assert body["image_size"] == [300, 200]


def test_grade_downscales(client):
    r = client.post("/api/grade", files={"file": ("a.png", png_bytes(4000, 1000), "image/png")})
    assert r.status_code == 200
    assert r.json()["image_size"] == [2000, 500]


def test_grade_invalid_type(client):
    r = client.post("/api/grade", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code in (400, 415)
    assert "detail" in r.json()


def test_grade_corrupt_image(client):
    r = client.post("/api/grade", files={"file": ("a.png", b"notanimage", "image/png")})
    assert r.status_code == 400


def test_regrade_preserves_bboxes(client):
    g = client.post("/api/grade", files={"file": ("a.png", png_bytes(), "image/png")}).json()
    r = client.post("/api/regrade", json={"lines": ["a", "b2", "c"], "image_id": g["image_id"]})
    assert r.status_code == 200
    lines = r.json()["lines"]
    assert [ln["bbox"] for ln in lines] == [ln["bbox"] for ln in g["lines"]]
    assert lines[1]["latex"] == "b2"


def test_regrade_without_image(client):
    r = client.post("/api/regrade", json={"lines": ["a", "b"]})
    assert r.status_code == 200
    assert r.json()["lines"][0]["bbox"] is None


def test_regrade_unknown_image_id(client):
    r = client.post("/api/regrade", json={"lines": ["a"], "image_id": "nope"})
    assert r.status_code == 404


def test_samples(client, tmp_path):
    assert client.get("/api/samples/count").json() == {"count": 0}
    g = client.post("/api/grade", files={"file": ("a.png", png_bytes(), "image/png")}).json()
    payload = {
        "image_id": g["image_id"],
        "lines": [{"bbox": [0, 0, 10, 5], "latex": "a"}],
        "first_error_line": 0,
        "notes": "tes",
    }
    r = client.post("/api/samples", json=payload)
    assert r.status_code == 200, r.text
    assert r.json()["count"] == 1
    assert (tmp_path / "custom" / "images" / f"{g['image_id']}.jpg").exists()
    rows = (tmp_path / "custom" / "labels.jsonl").read_text().strip().splitlines()
    assert json.loads(rows[0])["first_error_line"] == 0
    assert client.get("/api/samples/count").json() == {"count": 1}


def test_samples_unknown_image(client):
    r = client.post(
        "/api/samples",
        json={"image_id": "missing", "lines": [], "first_error_line": None, "notes": ""},
    )
    assert r.status_code == 404


def _lines(r):
    return r.json()["lines"]


def test_regrade_hangs_are_rejected_fast(client):
    r = client.post("/api/regrade", json={"lines": ["2^{2^{40}}", "9^{9^{9^{9}}}"]})
    assert r.status_code == 200
    assert [ln["status"] for ln in _lines(r)] == ["unparseable", "unparseable"]
    assert "terlalu besar" in _lines(r)[0]["message"]


def test_regrade_rearrangement_ok(client):
    r = client.post("/api/regrade", json={"lines": ["F = ma", r"a = \frac{F}{m}"]})
    assert [ln["status"] for ln in _lines(r)] == ["given", "ok"]


def test_regrade_limits(client):
    assert client.post("/api/regrade", json={"lines": ["x"] * 51}).status_code == 422
    assert client.post("/api/regrade", json={"lines": ["x" * 501]}).status_code == 422
    assert client.post("/api/regrade", json={"lines": ["x"] * 50}).status_code == 200
    assert client.post("/api/regrade", json={"lines": ["", " "]}).status_code == 422


def test_regrade_keeps_empty_lines_and_bbox_alignment(client):
    g = client.post("/api/grade", files={"file": ("a.png", png_bytes(), "image/png")}).json()
    r = client.post("/api/regrade", json={"lines": ["a=1", "", "a=2"], "image_id": g["image_id"]})
    lines = _lines(r)
    assert [ln["index"] for ln in lines] == [0, 1, 2]
    assert [ln["bbox"] for ln in lines] == [ln["bbox"] for ln in g["lines"]]
    assert lines[1]["status"] == "unparseable" and lines[2]["status"] == "error"
    # a different number of lines can no longer be silently re-attached to the wrong boxes
    r = client.post("/api/regrade", json={"lines": ["a=1", "a=2"], "image_id": g["image_id"]})
    assert r.status_code == 422


def test_sample_validation(client):
    g = client.post("/api/grade", files={"file": ("a.png", png_bytes(), "image/png")}).json()
    base = {"image_id": g["image_id"], "lines": [{"bbox": None, "latex": "a"}] * 2, "notes": ""}
    assert client.post("/api/samples", json={**base, "first_error_line": 2}).status_code == 422
    assert client.post("/api/samples", json={**base, "first_error_line": -1}).status_code == 422
    assert client.post("/api/samples", json={**base, "notes": "n" * 2001}).status_code == 422
    big = {**base, "lines": [{"bbox": None, "latex": "a"}] * 51}
    assert client.post("/api/samples", json=big).status_code == 422
    assert client.post("/api/samples", json={**base, "first_error_line": 1}).status_code == 200
    assert client.post("/api/samples", json={**base, "first_error_line": None}).status_code == 200


def test_upload_too_large_rejected_by_content_length(client):
    big = b"\0" * (m.MAX_UPLOAD_BYTES + 10_000)
    r = client.post("/api/grade", files={"file": ("a.png", big, "image/png")})
    assert r.status_code == 413
    r = client.post("/api/grade", files={"file": ("a.png", b"x", "image/png")},
                    headers={"content-length": str(m.MAX_UPLOAD_BYTES + 10_000)})
    assert r.status_code == 413


def test_decode_image_pixel_cap_and_no_cv2_fallback(monkeypatch):
    from fastapi import HTTPException

    monkeypatch.setattr(m, "MAX_PIXELS", 100)  # 300x200 png is now "too big"
    with pytest.raises(HTTPException) as e:
        m.decode_image(png_bytes())
    assert e.value.status_code == 413

    monkeypatch.undo()

    def bomb(*_a, **_k):
        raise m.Image.DecompressionBombError("bomb")

    monkeypatch.setattr(m.Image, "open", bomb)
    monkeypatch.setattr(m.cv2, "imdecode", lambda *a, **k: pytest.fail("cv2 fallback used"))
    with pytest.raises(HTTPException) as e:
        m.decode_image(png_bytes())
    assert e.value.status_code == 413


def test_grading_timeout_kills_worker_and_returns_504(tmp_path, monkeypatch):
    import time

    import slow_helper

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("GRADE_TIMEOUT", "60")  # first spawn imports SymPy: slow
    monkeypatch.setattr(m, "_load_recognizer", lambda: (None, None))
    monkeypatch.setattr(m, "_build_pipeline", lambda rec: FakePipeline(rec))
    with TestClient(m.app) as c:  # real spawn-based process pool
        warm = c.post("/api/regrade", json={"lines": ["x=1"]})
        assert warm.status_code == 200  # also proves the real pool grades correctly
        monkeypatch.setattr(m, "grade_candidates", slow_helper.hang)
        monkeypatch.setenv("GRADE_TIMEOUT", "1.5")
        t0 = time.perf_counter()
        r = c.post("/api/regrade", json={"lines": ["x=1"]})
        assert r.status_code == 504 and "batas waktu" in r.json()["detail"]
        assert time.perf_counter() - t0 < 10
        assert c.get("/health").status_code == 200
        monkeypatch.undo()
        monkeypatch.setenv("DATA_DIR", str(tmp_path))
        monkeypatch.setenv("GRADE_TIMEOUT", "60")
        # the pool is recycled: the next request works again
        assert c.post("/api/regrade", json={"lines": ["x=1", "x=1"]}).status_code == 200
