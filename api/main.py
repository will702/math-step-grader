"""FastAPI backend untuk Math Step Grader."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import multiprocessing
import os
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import Executor, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image, ImageOps
from pydantic import BaseModel, Field, StringConstraints, field_validator, model_validator

from mathgrader.pipeline import MAX_LINE_CHARS, MAX_LINES, TooManyLines, grade_candidates

logger = logging.getLogger("mathgrader.api")

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_LONG_SIDE = 2000
MAX_PIXELS = 40_000_000
MAX_JSON_BYTES = 1024 * 1024
MAX_NOTES = 2000
CACHE_SIZE = 100
DEFAULT_CKPTS = ("checkpoints/best.pt", "checkpoints/smoke_im2latex.pt")


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
LatexLine = Annotated[str, StringConstraints(max_length=MAX_LINE_CHARS)]


class RegradeRequest(BaseModel):
    lines: list[LatexLine] = Field(..., min_length=1, max_length=MAX_LINES)
    image_id: str | None = None


class SampleLine(BaseModel):
    bbox: list[float] | None = Field(default=None, max_length=4)
    latex: LatexLine = ""


class SampleRequest(BaseModel):
    image_id: str
    lines: list[SampleLine] = Field(..., max_length=MAX_LINES)
    first_error_line: int | None = None
    notes: str = Field(default="", max_length=MAX_NOTES)

    @field_validator("first_error_line")
    @classmethod
    def _non_negative(cls, v: int | None) -> int | None:
        if v is not None and v < 0:
            raise ValueError("first_error_line harus >= 0")
        return v

    @model_validator(mode="after")
    def _in_range(self) -> SampleRequest:
        n = len(self.lines)
        if self.first_error_line is not None and self.first_error_line >= max(n, 1):
            raise ValueError("first_error_line di luar jumlah baris")
        return self


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    checkpoint: str | None = None


# ----------------------------------------------------------------------------
# State helpers
# ----------------------------------------------------------------------------
class ResultCache:
    """LRU sederhana: image_id -> (result, jpeg bytes)."""

    def __init__(self, size: int = CACHE_SIZE) -> None:
        self.size = size
        self._d: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def put(self, key: str, value: dict[str, Any]) -> None:
        with self._lock:
            self._d[key] = value
            self._d.move_to_end(key)
            while len(self._d) > self.size:
                self._d.popitem(last=False)

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            v = self._d.get(key)
            if v is not None:
                self._d.move_to_end(key)
            return v


def data_dir() -> Path:
    return Path(os.environ.get("DATA_DIR", "data"))


def _load_recognizer() -> tuple[Any, str | None]:
    candidates = [os.environ["MODEL_CKPT"]] if os.environ.get("MODEL_CKPT") else list(DEFAULT_CKPTS)
    for ckpt in candidates:
        if not Path(ckpt).exists():
            continue
        try:
            from mathgrader.models.recognizer import Recognizer

            rec = Recognizer.from_checkpoint(ckpt, device=os.environ.get("DEVICE") or None)
            return rec, ckpt
        except Exception as e:  # noqa: BLE001
            logger.warning("Gagal memuat checkpoint %s: %s", ckpt, e)
    logger.warning("Tidak ada checkpoint model yang dimuat; OCR dinonaktifkan.")
    return None, None


def grade_timeout() -> float:
    try:
        return float(os.environ.get("GRADE_TIMEOUT", "20"))
    except ValueError:
        return 20.0


class GradeTimeout(Exception):
    """Grading exceeded its hard time budget (worker killed)."""


def _make_executor() -> Executor:
    return ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn"))


class GradePool:
    """Runs grading in killable worker processes: SymPy/bigint work holds the GIL in C code, so
    neither signals nor threads can interrupt it; on timeout the workers are terminated."""

    def __init__(self) -> None:
        self._ex: Executor | None = None
        self._lock = threading.Lock()

    def _get(self) -> Executor:
        with self._lock:
            if self._ex is None:
                self._ex = _make_executor()
            return self._ex

    def recycle(self, ex: Executor | None = None) -> None:
        with self._lock:
            if ex is not None and ex is not self._ex:
                return
            old, self._ex = self._ex, None
        if old is None:
            return
        for proc in list(getattr(old, "_processes", None) or {}):
            try:
                old._processes[proc].terminate()  # type: ignore[attr-defined]
            except Exception:  # noqa: BLE001, S110
                pass
        old.shutdown(wait=False, cancel_futures=True)

    async def run(self, fn: Any, *args: Any, timeout: float | None = None) -> Any:
        timeout = grade_timeout() if timeout is None else timeout
        loop = asyncio.get_running_loop()
        for attempt in range(2):
            ex = self._get()
            try:
                return await asyncio.wait_for(loop.run_in_executor(ex, fn, *args), timeout)
            except TimeoutError as e:
                self.recycle(ex)
                raise GradeTimeout from e
            except BrokenProcessPool as e:  # killed by another request's timeout
                self.recycle(ex)
                if attempt:
                    raise GradeTimeout from e
        raise GradeTimeout


async def _warm_up(pool: GradePool) -> None:
    try:
        await pool.run(grade_candidates, ["1"], None, None, timeout=120)
    except Exception:
        logger.warning("Pemanasan worker penilaian gagal", exc_info=True)


def _timeout_err() -> HTTPException:
    return _err(504, "Pemeriksaan melebihi batas waktu dan dihentikan. Sederhanakan ekspresi.")


async def _grade(items: Any, bboxes: Any = None, size: Any = None) -> dict[str, Any]:
    try:
        return await app.state.grader.run(grade_candidates, items, bboxes, size)
    except GradeTimeout as e:
        raise _timeout_err() from e


def _build_pipeline(recognizer: Any) -> Any:
    from mathgrader.pipeline import GradingPipeline

    return GradingPipeline(recognizer=recognizer)


@asynccontextmanager
async def lifespan(app: FastAPI):
    recognizer, ckpt = None, None
    try:
        recognizer, ckpt = _load_recognizer()
    except Exception as e:  # noqa: BLE001
        logger.warning("Pemuatan model gagal: %s", e)
    app.state.recognizer = recognizer
    app.state.checkpoint = ckpt
    app.state.pipeline = None
    try:
        app.state.pipeline = _build_pipeline(recognizer)
    except Exception as e:  # noqa: BLE001
        logger.warning("Pipeline tidak dapat dibuat: %s", e)
    app.state.cache = ResultCache()
    app.state.grader = GradePool()
    warm = None
    if os.environ.get("GRADE_WARMUP", "1") != "0":  # import SymPy etc. in the worker up front
        warm = asyncio.create_task(_warm_up(app.state.grader))
    yield
    if warm is not None:
        warm.cancel()
    app.state.grader.recycle()


app = FastAPI(title="Math Step Grader API", lifespan=lifespan)

@app.middleware("http")
async def _limit_body(request: Request, call_next):
    if request.method in ("POST", "PUT", "PATCH"):
        limit = MAX_UPLOAD_BYTES + 4096 if request.url.path == "/api/grade" else MAX_JSON_BYTES
        try:
            size = int(request.headers.get("content-length", "0"))
        except ValueError:
            size = 0
        if size > limit:
            return JSONResponse(
                status_code=413, content={"detail": "Ukuran permintaan terlalu besar."}
            )
    return await call_next(request)


_origins = ["http://localhost:3000", "http://127.0.0.1:3000"]
_origins += [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _err(status: int, msg: str) -> HTTPException:
    return HTTPException(status_code=status, detail=msg)


@app.exception_handler(HTTPException)
async def _http_exc(_, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


def _pipeline() -> Any:
    p = getattr(app.state, "pipeline", None)
    if p is None:
        raise _err(503, "Pipeline penilaian belum tersedia di server.")
    return p


def _cache() -> ResultCache:
    c = getattr(app.state, "cache", None)
    if c is None:
        c = app.state.cache = ResultCache()
    return c


# ----------------------------------------------------------------------------
# Image decoding
# ----------------------------------------------------------------------------
def decode_image(data: bytes) -> np.ndarray:
    """Decode bytes -> BGR ndarray, koreksi EXIF, downscale sisi panjang <= 2000 px."""
    img = None
    try:
        pil = Image.open(io.BytesIO(data))
        if pil.size[0] * pil.size[1] > MAX_PIXELS:
            raise _err(413, "Resolusi gambar terlalu besar (maks 40 megapiksel).")
        pil = ImageOps.exif_transpose(pil)
        pil = pil.convert("RGB")
        img = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    except HTTPException:
        raise
    except Image.DecompressionBombError as e:
        raise _err(413, "Resolusi gambar terlalu besar (maks 40 megapiksel).") from e
    except Exception:  # noqa: BLE001
        arr = np.frombuffer(data, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise _err(400, "Gambar tidak dapat dibaca. Pastikan file adalah foto yang valid.")
    h, w = img.shape[:2]
    long_side = max(h, w)
    if long_side > MAX_LONG_SIDE:
        s = MAX_LONG_SIDE / long_side
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return img


# ----------------------------------------------------------------------------
# Endpoints
# ----------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    rec = getattr(app.state, "recognizer", None)
    return HealthResponse(
        status="ok",
        model_loaded=rec is not None,
        checkpoint=getattr(app.state, "checkpoint", None),
    )


@app.post("/api/grade")
async def grade(file: Annotated[UploadFile, File()]) -> dict[str, Any]:
    if not (file.content_type or "").startswith("image/"):
        raise _err(415, "Jenis file tidak didukung. Unggah gambar (JPG/PNG/WebP).")
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise _err(413, "Ukuran file melebihi 10 MB.")
    if not data:
        raise _err(400, "File kosong.")
    pipeline = _pipeline()
    t0 = time.perf_counter()
    img = await run_in_threadpool(decode_image, data)
    try:
        bboxes, cands, size = await run_in_threadpool(pipeline.recognize, img)
        result = await _grade(cands, bboxes, size)
    except HTTPException:
        raise
    except TooManyLines as e:
        raise _err(422, str(e)) from e
    except Exception as e:
        logger.exception("grade_image gagal")
        raise _err(500, f"Terjadi kesalahan saat memproses gambar: {e}") from e
    image_id = uuid.uuid4().hex
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    _cache().put(
        image_id,
        {"result": result, "jpeg": buf.tobytes() if ok else None},
    )
    out = dict(result)
    out["image_id"] = image_id
    out["timing_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return out


@app.post("/api/regrade")
async def regrade(req: RegradeRequest) -> dict[str, Any]:
    # Empty lines are kept (graded as unreadable) so line indices stay aligned with the bboxes.
    lines = [s.strip() for s in req.lines]
    if not any(lines):
        raise _err(422, "Tidak ada baris LaTeX untuk diperiksa.")
    cached = None
    if req.image_id:
        cached = _cache().get(req.image_id)
        if cached is None:
            raise _err(404, "image_id tidak ditemukan atau sudah kedaluwarsa.")
        if len(lines) != len(cached["result"].get("lines", [])):
            raise _err(422, "Jumlah baris tidak sama dengan hasil asli gambar.")
    t0 = time.perf_counter()
    try:
        result = await _grade(lines)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("grade_latex gagal")
        raise _err(500, f"Terjadi kesalahan saat memeriksa ulang: {e}") from e
    result = dict(result)
    if cached is not None:
        orig = cached["result"]
        result["image_size"] = orig.get("image_size")
        orig_lines = orig.get("lines", [])
        new_lines = []
        for i, ln in enumerate(result.get("lines", [])):
            ln = dict(ln)
            ln["bbox"] = orig_lines[i].get("bbox")  # same index: empties are preserved
            new_lines.append(ln)
        result["lines"] = new_lines
        result["image_id"] = req.image_id
    result["timing_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return result


def _labels_path() -> Path:
    return data_dir() / "custom" / "labels.jsonl"


@app.post("/api/samples")
async def save_sample(req: SampleRequest) -> dict[str, Any]:
    if not req.image_id.isalnum():
        raise _err(422, "image_id tidak valid.")
    cached = _cache().get(req.image_id)
    root = data_dir() / "custom"
    img_path = root / "images" / f"{req.image_id}.jpg"
    if cached is None or not cached.get("jpeg"):
        if not img_path.exists():
            raise _err(404, "Gambar asli tidak ditemukan atau sudah kedaluwarsa. Unggah ulang.")
    else:
        img_path.parent.mkdir(parents=True, exist_ok=True)
        img_path.write_bytes(cached["jpeg"])
    record = {
        "image": f"images/{req.image_id}.jpg",
        "image_id": req.image_id,
        "lines": [ln.model_dump() for ln in req.lines],
        "first_error_line": req.first_error_line,
        "notes": req.notes,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    lp = _labels_path()
    lp.parent.mkdir(parents=True, exist_ok=True)
    with _label_lock, lp.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"saved": True, "count": _count_samples()}


_label_lock = threading.Lock()


def _count_samples() -> int:
    lp = _labels_path()
    if not lp.exists():
        return 0
    with lp.open(encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


@app.get("/api/samples/count")
def samples_count() -> dict[str, int]:
    return {"count": _count_samples()}
