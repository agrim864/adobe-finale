# backend/app.py
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import tempfile
import heapq
import re
import platform
from collections import defaultdict
from itertools import count
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Iterable, Literal

import aiofiles
import faiss
import fitz  # PyMuPDF
import numpy as np
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from concurrent.futures import ProcessPoolExecutor, as_completed
import sqlite3

from backend.config import get_settings
from backend.workers.embedder import get_embedder
from backend.workers.indexer import FaissStore

# --- Text repair for encoding artifacts (mojibake) ---
try:
    from ftfy import fix_text  # pip install ftfy
except Exception:
    def fix_text(s: str) -> str:  # graceful fallback if ftfy isn't installed
        return s


# -----------------------------------------------------------------------------
# Global app + settings
# -----------------------------------------------------------------------------

app = FastAPI(title="Local PDF RAG – Backend")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

settings = get_settings()

# Global FAISS store (hot + warm + sqlite)
_STORE: Optional[FaissStore] = None

# Optional config knobs with safe defaults if not defined in config.py
HEADING_ONNX_PATH: Optional[Path] = None
try:
    p = getattr(settings, "heading_onnx_path", None)
    if p:
        HEADING_ONNX_PATH = Path(str(p))
except Exception:
    HEADING_ONNX_PATH = None

HEADING_MIN_CONF: float = float(getattr(settings, "heading_min_confidence", 0.35))
TOC_SCAN_LIMIT: int = int(getattr(settings, "toc_scan_limit", 10))
TOC_MIN_DOTTED_LINES: int = int(getattr(settings, "toc_min_dotted_lines", 3))

# -----------------------------------------------------------------------------
# Step 11: llama.cpp initialization (fast CPU defaults + resilient fallbacks)
# -----------------------------------------------------------------------------

# Centralized generation defaults
LLM_GEN_DEFAULTS = {
    "temperature": 0.1,
    "top_p": 0.9,
}
MAX_TOK_QUERY = 640        # /api/query main answers (you can bump to 768 if needed)
MAX_TOK_INSIGHTS = 160     # /api/insights bullets (kept compact)

def _cpu_threads_default() -> int:
    try:
        c = os.cpu_count() or 4
        return max(1, min(8, c))  # cap at 8 by default for snappy CPU perf
    except Exception:
        return 8

LLM_MODEL_PATH = str(getattr(settings, "llama_gguf_path",
                             "backend/models/Meta-Llama-3-8B-Instruct-Q5_K_M.gguf"))
LLM_CTX        = int(getattr(settings, "llama_n_ctx", 2048))
LLM_THREADS    = int(getattr(settings, "llama_n_threads", _cpu_threads_default()))
LLM_BATCH      = int(getattr(settings, "llama_n_batch", 1024))

# On Windows, mmap/mlock can be finicky — we try with them enabled first, then fall back.
LLM_USE_MMAP_DEFAULT  = bool(getattr(settings, "llama_use_mmap",  True))
LLM_USE_MLOCK_DEFAULT = bool(getattr(settings, "llama_use_mlock", True))

# -----------------------------------------------------------------------------
# WS channel registry (per file_id)
# -----------------------------------------------------------------------------

WS_GROUPS: dict[str, Set[WebSocket]] = defaultdict(set)
WS_LOCK = asyncio.Lock()


async def ws_emit(file_id: str, payload: Dict[str, Any]) -> None:
    """Emit a JSON message to all sockets subscribed to this file_id."""
    data = json.dumps(payload, ensure_ascii=False)
    async with WS_LOCK:
        clients = list(WS_GROUPS.get(file_id, []))
    for ws in clients:
        try:
            await ws.send_text(data)
        except RuntimeError:
            pass  # best-effort

# -----------------------------------------------------------------------------
# Priority ingest queue (min-heap) — use a standalone Condition
# -----------------------------------------------------------------------------

# Priority: lower number = higher priority (0=high, 5=low)
# Item is (priority, seq, file_id)
PRIO_Q: List[Tuple[int, int, str]] = []
PRIO_Q_COND: Optional[asyncio.Condition] = None
_PRIO_COUNTER = count()


async def enqueue_ingest(file_id: str, priority: int = 0) -> None:
    assert PRIO_Q_COND is not None
    async with PRIO_Q_COND:
        heapq.heappush(PRIO_Q, (priority, next(_PRIO_COUNTER), file_id))
        PRIO_Q_COND.notify()
    await ws_emit(file_id, {"type": "queued", "priority": priority})


async def _prio_get() -> str:
    assert PRIO_Q_COND is not None
    async with PRIO_Q_COND:
        while not PRIO_Q:
            await PRIO_Q_COND.wait()
        _, _, file_id = heapq.heappop(PRIO_Q)
        return file_id

# -----------------------------------------------------------------------------
# FAISS hot index helpers (legacy single-index; kept for PNG/JSON pathing)
# -----------------------------------------------------------------------------

_HOT_INDEX: Optional[faiss.Index] = None
_META_FP: Optional[aiofiles.threadpool.binary.AsyncBufferedIOBase] = None
_HOT_INDEX_PATH = settings.indices_hot_dir / "hot.index.faiss"
_HOT_META_PATH = settings.indices_hot_dir / "hot.meta.jsonl"


def _ensure_dirs() -> None:
    settings.indices_hot_dir.mkdir(parents=True, exist_ok=True)
    settings.storage_docs_dir.mkdir(parents=True, exist_ok=True)
    settings.storage_pages_dir.mkdir(parents=True, exist_ok=True)


def _new_hot_index(dim: int) -> faiss.Index:
    # HNSW + cosine via L2-normalized vectors
    index = faiss.IndexHNSWFlat(dim, settings.hnsw_M)
    index.hnsw.efConstruction = settings.hnsw_efConstruction
    index.hnsw.efSearch = settings.hnsw_efSearch
    return index


def _load_hot_index(dim: int) -> faiss.Index:
    global _HOT_INDEX
    if _HOT_INDEX is not None:
        return _HOT_INDEX
    if _HOT_INDEX_PATH.exists():
        idx = faiss.read_index(str(_HOT_INDEX_PATH))
    else:
        idx = _new_hot_index(dim)
    _HOT_INDEX = idx
    return idx


async def _open_meta_append():
    global _META_FP
    if _META_FP is None:
        _META_FP = await aiofiles.open(_HOT_META_PATH, "a", encoding="utf-8")


async def add_to_hot_index(embs: np.ndarray, metas: List[Dict[str, Any]]) -> None:
    """(Legacy helper) Normalize, add to FAISS, append metadata, persist index."""
    if embs.size == 0:
        return
    dim = embs.shape[1]
    index = _load_hot_index(dim)

    # normalize to unit length for cosine
    faiss.normalize_L2(embs)

    index.add(embs.astype(np.float32))
    faiss.write_index(index, str(_HOT_INDEX_PATH))

    await _open_meta_append()
    assert _META_FP is not None
    lines = "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in metas)
    await _META_FP.write(lines)
    await _META_FP.flush()

# -----------------------------------------------------------------------------
# Storage helpers
# -----------------------------------------------------------------------------

def docs_pdf_path(file_id: str) -> Path:
    return settings.storage_docs_dir / f"{file_id}.pdf"


def pages_dir(file_id: str) -> Path:
    d = settings.storage_pages_dir / file_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def page_json_path(file_id: str, page_num: int) -> Path:
    return pages_dir(file_id) / f"{page_num}.json"


def page_png_path(file_id: str, page_num: int) -> Path:
    return pages_dir(file_id) / f"{page_num}.png"


async def save_page_json(
    file_id: str,
    page_num: int,
    *,
    text: str,
    width: float,
    height: float,
    headings: List[Dict[str, Any]],
) -> None:
    obj = {
        "file_id": file_id,
        "page": page_num,
        "width": width,
        "height": height,
        "headings": headings,
        "text": text,
    }
    p = page_json_path(file_id, page_num)
    async with aiofiles.open(p, "w", encoding="utf-8") as f:
        await f.write(json.dumps(obj, ensure_ascii=False, indent=2))


def save_page_png(pdf_path: Path, file_id: str, page_num: int) -> None:
    doc = fitz.open(str(pdf_path))
    try:
        page = doc[page_num - 1]
        zoom = settings.png_dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        pix.save(str(page_png_path(file_id, page_num)))
    finally:
        doc.close()

# -----------------------------------------------------------------------------
# Chunking + headings (stub/onnx)
# -----------------------------------------------------------------------------

def _chunk_spans(text: str, size: int, overlap: int) -> List[Tuple[int, int, str]]:
    """Return (start, end, chunk_text) spans."""
    if not text:
        return []
    out: List[Tuple[int, int, str]] = []
    i, n = 0, len(text)
    while i < n:
        j = min(n, i + size)
        out.append((i, j, text[i:j]))
        if j == n:
            break
        i = max(0, j - overlap)
    return out


def detect_headings_stub(text: str) -> List[Dict[str, Any]]:
    """Very naive heading detector: lines in ALL CAPS or numbered like '1.2 Title'."""
    headings: List[Dict[str, Any]] = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.isupper():
            headings.append({"level": 1, "text": s, "score": 0.5, "source": "stub"})
        elif any(s[:2].isdigit() for _ in [0]) and "." in s[:6]:
            headings.append({"level": 2, "text": s, "score": 0.45, "source": "stub"})
    return headings


class HeadingDetector:
    """
    Optional ONNX heading detector.

    Expected behavior: given page text, produce a list of {text, level, score}.
    Because real model IO varies, we wrap in try/except and fall back to stub.
    """
    def __init__(self, model_path: Optional[Path], min_conf: float = 0.35):
        self.min_conf = float(min_conf)
        self.session = None
        self.enabled = False
        if model_path and model_path.exists():
            try:
                import onnxruntime as ort  # noqa: WPS433
                self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
                self.enabled = True
            except Exception:
                self.session = None
                self.enabled = False

    def __call__(self, text: str) -> List[Dict[str, Any]]:
        if not text.strip():
            return []
        if not self.enabled or self.session is None:
            return detect_headings_stub(text)

        # Generic, defensive example; if anything fails, fall back to stub.
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            return []

        try:
            import numpy as _np
            inputs = {self.session.get_inputs()[0].name: _np.array([len(s) for s in lines], dtype=_np.int64).reshape(1, -1)}
            ort_outs = self.session.run(None, inputs)
            scores = _np.array(ort_outs[0]).ravel()
            if scores.size != len(lines):
                return detect_headings_stub(text)

            max_score = float(scores.max()) if scores.size else 1.0
            eps = 1e-6
            res: List[Dict[str, Any]] = []
            for s, ln in zip(scores, lines):
                conf = float((s + eps) / (max_score + eps))
                if conf >= self.min_conf:
                    level = 1 if conf >= 0.75 else 2
                    res.append({"level": level, "text": ln, "score": conf, "source": "onnx"})
            return res or detect_headings_stub(text)
        except Exception:
            return detect_headings_stub(text)


HEADING_DETECTOR = HeadingDetector(HEADING_ONNX_PATH, min_conf=HEADING_MIN_CONF)

# -----------------------------------------------------------------------------
# TOC detection
# -----------------------------------------------------------------------------

def looks_like_toc_page(text: str) -> bool:
    """
    Heuristic: page contains 'Table of Contents' or 'Contents' (case-insensitive),
    and at least a few dotted leader lines (e.g., '1. Intro .... 1').
    """
    if not text:
        return False
    tlow = text.lower()
    has_keyword = ("table of contents" in tlow) or ("\ncontents\n" in f"\n{tlow}\n") or ("contents" == tlow.strip())
    dotted = 0
    for ln in text.splitlines():
        s = ln.strip()
        if len(s) < 6:
            continue
        # dotted leader: a run of 3+ dots with digits somewhere near end
        if ("." * 3) in s and any(ch.isdigit() for ch in s[-6:] ):
            dotted += 1
    return has_keyword or (dotted >= TOC_MIN_DOTTED_LINES)


def detect_toc_pages(doc: fitz.Document, scan_limit: int = 10) -> Set[int]:
    """
    Scan up to 'scan_limit' pages (starting from page 1) for TOC.
    Returns 1-based page numbers to include.
    """
    out: Set[int] = set()
    total = doc.page_count
    lim = max(1, min(scan_limit, total))
    for i in range(1, lim + 1):
        try:
            page = doc[i - 1]
            text = page.get_text("text") or ""
            if looks_like_toc_page(text):
                out.add(i)
        except Exception:
            continue
    return out

# -----------------------------------------------------------------------------
# Ingest worker
# -----------------------------------------------------------------------------

def heading_path_for_offset(page_text: str, headings: List[Dict[str, Any]], start: int) -> str:
    locs = []
    for h in headings:
        t = (h.get("text") or "").strip()
        if not t:
            continue
        pos = page_text.find(t)
        if pos == -1:
            continue
        lvl = int(h.get("level") or 1)
        locs.append((pos, lvl, t))
    locs.sort(key=lambda x: x[0])
    stack: List[Tuple[int, str]] = []
    for pos, lvl, t in locs:
        if pos > start:
            break
        while stack and stack[-1][0] >= lvl:
            stack.pop()
        stack.append((lvl, t))
    return " > ".join([t for _, t in stack])


def _process_page_for_warm(
    pdf_path: str,
    file_id: str,
    page_num: int,
    chunk_size: int,
    chunk_overlap: int,
    embed_model_dir: str,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Subprocess worker: parse one page, embed chunks, return (vecs, metas)."""
    import fitz as _fitz
    from sentence_transformers import SentenceTransformer as _ST

    doc = _fitz.open(pdf_path)
    try:
        p = doc[page_num - 1]
        text = p.get_text("text") or ""
        spans = []
        i = 0
        n = len(text)
        while i < n:
            j = min(n, i + chunk_size)
            spans.append((i, j, text[i:j]))
            if j == n:
                break
            i = max(0, j - chunk_overlap)

        chunks = [ck for _, _, ck in spans if ck.strip()]
        if not chunks:
            return np.zeros((0, 384), dtype=np.float32), []

        emb = _ST(str(embed_model_dir))
        vecs = emb.encode(chunks, convert_to_numpy=True, batch_size=192).astype(np.float32)
        # normalize to unit length
        faiss.normalize_L2(vecs)

        metas = []
        for (c0, c1, ck) in spans:
            if not ck.strip():
                continue
            metas.append(
                {
                    "file_id": file_id,
                    "page": page_num,
                    "char_start": c0,
                    "char_end": c1,
                    "heading_path": "",
                    "text": ck,
                }
            )
        return vecs, metas
    finally:
        doc.close()


async def ingest_file(file_id: str) -> None:
    """Fast path: first N + TOC pages -> JSON/PNG + embed to HOT, rest -> ProcessPool -> WARM."""
    pdf_path = docs_pdf_path(file_id)
    if not pdf_path.exists():
        await ws_emit(file_id, {"type": "error", "detail": "PDF not found"})
        return

    await ws_emit(file_id, {"type": "start"})

    try:
        doc = fitz.open(str(pdf_path))
    except Exception as e:
        await ws_emit(file_id, {"type": "error", "detail": f"open failed: {e}"})
        return

    try:
        total_pages = doc.page_count
        first_n_cfg = getattr(settings, "hot_first_pages_per_pdf", 0)
        # If <= 0, ingest all pages hot; else clamp to total_pages
        first_n = total_pages if (first_n_cfg is None or int(first_n_cfg) <= 0) else min(int(first_n_cfg), total_pages)

        # Include TOC pages for hot
        toc_pages = detect_toc_pages(doc, scan_limit=TOC_SCAN_LIMIT)
        hot_pages: List[int] = sorted(set(range(1, first_n + 1)).union(toc_pages))

        emb = get_embedder(str(settings.embed_model_dir))
        total_chunks = 0
        hot_vecs: List[np.ndarray] = []
        hot_metas: List[Dict[str, Any]] = []

        # ---- HOT path
        for page_num in hot_pages:
            page = doc[page_num - 1]
            text = page.get_text("text") or ""
            width, height = page.rect.width, page.rect.height

            await ws_emit(file_id, {"type": "page_extracted", "page": page_num})

            heads = HEADING_DETECTOR(text)
            await save_page_json(file_id, page_num, text=text, width=width, height=height, headings=heads)
            try:
                save_page_png(pdf_path, file_id, page_num)
                await ws_emit(file_id, {"type": "page_preview", "page": page_num})
            except Exception as e:
                await ws_emit(file_id, {"type": "page_preview_error", "page": page_num, "detail": str(e)})

            spans = _chunk_spans(text, settings.chunk_size, settings.chunk_overlap)
            if not spans:
                continue

            chunks = [ck for _, _, ck in spans]
            vecs = emb.encode(chunks, convert_to_numpy=True, batch_size=192).astype(np.float32)
            # normalize to unit length (FaissStore.add also normalizes, but double-normalization is harmless)
            faiss.normalize_L2(vecs)

            metas = []
            for (c0, c1, ck) in spans:
                metas.append(
                    {
                        "file_id": file_id,
                        "page": page_num,
                        "char_start": c0,
                        "char_end": c1,
                        "heading_path": heading_path_for_offset(text, heads, c0),
                        "text": ck,
                    }
                )

            hot_vecs.append(vecs)
            hot_metas.extend(metas)
            total_chunks += len(chunks)

        if hot_vecs:
            V = np.vstack(hot_vecs)
            assert _STORE is not None
            _STORE.add("hot", V, hot_metas)
            await ws_emit(file_id, {"type": "embedded", "chunks": total_chunks})
        await ws_emit(file_id, {"type": "done_hot"})

        # ---- WARM path (remaining pages)
        rest = [p for p in range(1, total_pages + 1) if p not in set(hot_pages)]
        if rest:
            with ProcessPoolExecutor(max_workers=getattr(settings, "process_pool_size", 8)) as ex:
                futs = [
                    ex.submit(
                        _process_page_for_warm,
                        str(pdf_path),
                        file_id,
                        p,
                        settings.chunk_size,
                        settings.chunk_overlap,
                        str(settings.embed_model_dir),
                    )
                    for p in rest
                ]
                for fut in as_completed(futs):
                    try:
                        vecs, metas = fut.result()
                        if vecs.size:
                            assert _STORE is not None
                            _STORE.add("warm", vecs, metas)  # type: ignore[arg-type]
                    except Exception as e:
                        await ws_emit(file_id, {"type": "warm_error", "detail": str(e)})

        await ws_emit(file_id, {"type": "done"})
    except Exception as e:
        await ws_emit(file_id, {"type": "error", "detail": str(e)})
    finally:
        doc.close()


async def worker_loop():
    """Run forever, handling queued ingest tasks by priority."""
    while True:
        file_id = await _prio_get()
        try:
            await ingest_file(file_id)
        except Exception as e:
            await ws_emit(file_id, {"type": "error", "detail": str(e)})

# -----------------------------------------------------------------------------
# Schemas
# -----------------------------------------------------------------------------

class SearchIn(BaseModel):
    q: str
    top_k: Optional[int] = None
    kind: Literal["hot", "warm", "both"] = "both"
    file_ids: Optional[List[str]] = None  # optional post-filter


class RelatedIn(BaseModel):
    text: str = Field(..., description="Query text to find related passages for")
    scope: Literal["current", "all"] = "all"
    doc: Optional[str] = Field(None, description="file_id if scope=current")
    page: Optional[int] = Field(None, description="optional page filter")
    k: Optional[int] = Field(5, description="number of results to return (default 5)")


class QueryIn(BaseModel):
    query_text: str
    scope: Literal["current", "all"] = "all"
    doc: Optional[str] = None
    top_k: Optional[int] = 8
    stream: Optional[bool] = False  # SSE if true


# --- Step 10: Insights / Contradictions input schema ---
class InsightsIn(BaseModel):
    text: str
    mode: Literal["keypoints", "definitions", "claims", "actions", "contradictions"]
    scope: Literal["current", "all"] = "all"
    doc: Optional[str] = None
    page: Optional[int] = None
    top_k: Optional[int] = 12

# -----------------------------------------------------------------------------
# Step 8 helpers (read APIs)
# -----------------------------------------------------------------------------

def _pdf_outline_simple(doc: fitz.Document) -> List[Dict[str, Any]]:
    """
    Return a simple outline: [{level, title, page}], 1-based page numbers.
    Compatible with PDFs that have/omit outlines.
    """
    out: List[Dict[str, Any]] = []
    try:
        for item in doc.get_toc(simple=False) or []:
            if not item or len(item) < 3:
                continue
            level, title, page = item[0], item[1], item[2]
            if page is None or page < 1:
                continue
            out.append({"level": int(level), "title": str(title or "").strip(), "page": int(page)})
    except Exception:
        pass
    return out


def _extract_page_spans(pdf_path: Path, page_num: int) -> Dict[str, Any]:
    """
    Build the spans payload from PyMuPDF rawdict + optional heading levels.
    Output:
    { "width","height","spans":[{"text","bbox":[x0,y0,x1,y1],"size","font","heading_level"} ...] }
    """
    doc = fitz.open(str(pdf_path))
    try:
        p = doc[page_num - 1]
        raw = p.get_text("rawdict")
        text = p.get_text("text") or ""
        width, height = p.rect.width, p.rect.height

        headings = HEADING_DETECTOR(text)
        heading_texts = { (h.get("text") or "").strip(): int(h.get("level") or 0)
                          for h in headings if (h.get("text") or "").strip() }

        spans_out: List[Dict[str, Any]] = []
        for block in raw.get("blocks", []):
            for line in block.get("lines", []):
                for sp in line.get("spans", []):
                    txt = (sp.get("text") or "").strip()
                    bbox = sp.get("bbox")
                    size = sp.get("size")
                    font = sp.get("font")
                    lvl = heading_texts.get(txt) if txt else None
                    if not bbox or len(bbox) != 4:
                        continue
                    spans_out.append({
                        "text": txt,
                        "bbox": [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])],
                        "size": float(size) if size is not None else None,
                        "font": str(font) if font is not None else None,
                        "heading_level": int(lvl) if lvl else None,
                    })

        return {
            "width": float(width),
            "height": float(height),
            "spans": spans_out,
        }
    finally:
        doc.close()

def _norm_ws(s: str) -> str:
    # normalize weird spaces and collapse CR/LF mixes, then fix mojibake
    s = (
        s.replace("\u00A0", " ")   # NBSP
         .replace("\u2007", " ")
         .replace("\u202F", " ")
         .replace("\r\n", "\n")
         .replace("\r", "\n")
    )
    try:
        s = fix_text(s)  # repairs “Â©”, “â€“”, curly quotes, etc.
    except Exception:
        pass
    return s


def _span_text(sp: Dict[str, Any]) -> str:
    # prefer span["text"]; if missing/empty, rebuild from chars
    t = sp.get("text") or ""
    if t.strip():
        return _norm_ws(t)
    chars = sp.get("chars") or []
    if chars:
        # chars entries look like {"c": "A", "bbox": [...], ...}
        built = "".join(ch.get("c", "") for ch in chars)
        return _norm_ws(built)
    return ""  # truly empty (e.g., image-only content)

def _extract_spans_with_bbox(page: fitz.Page) -> Tuple[List[Dict[str, Any]], str]:
    """
    Walk PyMuPDF rawdict -> blocks -> lines -> spans.
    Builds spans with: text, bbox, font, size, char_start, char_end.
    Also returns a reconstructed flat page text used to compute offsets.
    """
    raw = page.get_text("rawdict") or {}
    spans_out: List[Dict[str, Any]] = []
    flat_parts: List[str] = []
    cursor = 0

    blocks = raw.get("blocks", []) or []
    for b in blocks:
        lines = b.get("lines", []) or []
        for ln in lines:
            spans = ln.get("spans", []) or []
            line_had_text = False

            for sp in spans:
                t = _span_text(sp)
                # even if t is empty, we still record the bbox/span (but no offset advance)
                start = cursor
                end = start + len(t)

                spans_out.append({
                    "text": t,
                    "bbox": sp.get("bbox"),
                    "size": sp.get("size"),
                    "font": sp.get("font"),
                    "char_start": start,
                    "char_end": end,
                })

                if t:
                    flat_parts.append(t)
                    cursor = end
                    line_had_text = True

            # newline after a line that had any text – keeps offsets close to page.get_text("text")
            if line_had_text:
                flat_parts.append("\n")
                cursor += 1

        # optional blank line between blocks (light separation)
        flat_parts.append("\n")
        cursor += 1

    flat_text = "".join(flat_parts)
    return spans_out, flat_text


def _build_toc_from_headings(file_id: str) -> List[Dict[str, Any]]:
    """
    Walk all saved page JSONs (written during ingest) and turn headings into a tree.
    Node: { "title","level", "page", "children":[...] }
    """
    d = pages_dir(file_id)
    if not d.exists():
        return []

    rows: List[Tuple[int, int, str]] = []
    for jp in sorted(d.glob("*.json"), key=lambda p: int(p.stem)):
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            continue
        pg = int(data.get("page") or int(jp.stem))
        for h in (data.get("headings") or []):
            title = str(h.get("text") or "").strip()
            if not title:
                continue
            lvl = int(h.get("level") or 2)
            rows.append((pg, lvl, title))

    root: Dict[str, Any] = {"title": "__root__", "level": 0, "page": 0, "children": []}
    stack: List[Dict[str, Any]] = [root]
    for pg, lvl, title in rows:
        node = {"title": title, "level": int(lvl), "page": int(pg), "children": []}
        while stack and stack[-1]["level"] >= node["level"]:
            stack.pop()
        stack[-1]["children"].append(node)
        stack.append(node)

    return root["children"]

# -----------------------------------------------------------------------------
# Routes
# -----------------------------------------------------------------------------

@app.get("/api/health")
async def health():
    return {"ok": True}


@app.post("/api/upload")
async def upload(files: List[UploadFile] = File(...)):
    """
    Accept multiple PDFs (streamed), compute SHA256, dedupe-save,
    enqueue high-priority ingest, and return ws endpoints.
    """
    _ensure_dirs()

    out: List[Dict[str, Any]] = []

    for uf in files:
        # stream to temp while hashing
        sha256 = hashlib.sha256()
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            temp_path = Path(tmp.name)
            while True:
                chunk = await uf.read(1024 * 1024)
                if not chunk:
                    break
                sha256.update(chunk)
                tmp.write(chunk)

        file_id = sha256.hexdigest()
        dest = docs_pdf_path(file_id)
        cached = dest.exists()

        if cached:
            # remove temp
            try:
                temp_path.unlink(missing_ok=True)  # type: ignore[arg-type]
            except TypeError:
                if temp_path.exists():
                    temp_path.unlink()
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(temp_path), str(dest))

        # enqueue with high priority (0)
        await enqueue_ingest(file_id, priority=0)

        out.append(
            {
                "file_id": file_id,
                "cached": cached,
                "filename": uf.filename,
                "ws": f"/api/ws/ingest?file_id={file_id}",
            }
        )

    return JSONResponse({"files": out})


def _encode_query_vec(text: str) -> np.ndarray:
    emb = get_embedder(str(settings.embed_model_dir))
    q = emb.encode([text], convert_to_numpy=True).astype(np.float32)
    faiss.normalize_L2(q)
    return q


@app.post("/api/search")
async def api_search(body: SearchIn):
    """
    Search FAISS indices.
      - kind = "hot" | "warm" | "both"
      - merges by ascending L2 distance (vectors are L2-normalized)
      - optional post-filter by file_ids
    """
    assert _STORE is not None, "Vector store not initialized"
    top_k = int(body.top_k or settings.top_k)
    qvec = _encode_query_vec(body.q)

    def _search_one(kind: Literal["hot", "warm"]) -> List[Dict[str, Any]]:
        pairs = _STORE.search(kind, qvec, top_k=top_k)  # [(vec_id, dist)]
        ids = [vid for vid, _ in pairs if vid >= 0]
        metas = _STORE.fetch_meta(kind, ids)
        meta_by_id = {m["vec_id"]: m for m in metas}
        out = []
        for vid, dist in pairs:
            if vid < 0:
                continue
            m = meta_by_id.get(vid)
            if not m:
                continue
            rec = {
                "kind": kind,
                "vec_id": int(vid),
                "score": float(dist),  # lower is better (L2 distance)
                "file_id": m["file_id"],
                "page": m["page"],
                "char_start": m["char_start"],
                "char_end": m["char_end"],
                "heading_path": m.get("heading_path") or "",
                "text": m.get("text") or "",
            }
            out.append(rec)
        return out

    if body.kind == "both":
        hits_hot = _search_one("hot")
        hits_warm = _search_one("warm")
        hits = sorted(hits_hot + hits_warm, key=lambda r: r["score"])[:top_k]
    elif body.kind == "hot":
        hits = _search_one("hot")[:top_k]
    else:
        hits = _search_one("warm")[:top_k]

    # Optional post-filter by allowed file_ids
    if body.file_ids:
        allowed = set(body.file_ids)
        hits = [h for h in hits if h.get("file_id") in allowed]

    return {"q": body.q, "kind": body.kind, "hits": hits}


@app.websocket("/api/ws/ingest")
async def ws_ingest(websocket: WebSocket):
    file_id = websocket.query_params.get("file_id")
    if not file_id:
        await websocket.close(code=1002)
        return

    await websocket.accept()
    async with WS_LOCK:
        WS_GROUPS[file_id].add(websocket)

    try:
        await websocket.send_text(json.dumps({"type": "hello", "file_id": file_id}))
        # keep the socket open; ignore incoming messages
        while True:
            try:
                await websocket.receive_text()
            except WebSocketDisconnect:
                break
            except Exception:
                # If the client doesn't send anything, just chill a bit
                await asyncio.sleep(0.5)
    finally:
        async with WS_LOCK:
            WS_GROUPS[file_id].discard(websocket)
            if not WS_GROUPS[file_id]:
                WS_GROUPS.pop(file_id, None)

# -----------------------------------------------------------------------------
# Lifespan
# -----------------------------------------------------------------------------

@app.on_event("startup")
async def on_startup():
    global PRIO_Q_COND, _STORE
    _ensure_dirs()
    PRIO_Q_COND = asyncio.Condition()
    _STORE = FaissStore(
        base_dir=settings.indices_root,  # keep hot/warm + sqlite together
        dim=384,                         # bge-small dimension; adjust if different
        M=settings.hnsw_M,
        efConstruction=settings.hnsw_efConstruction,
        efSearch=settings.hnsw_efSearch,
    )
    asyncio.create_task(worker_loop())


@app.on_event("shutdown")
async def on_shutdown():
    global _META_FP
    if _META_FP is not None:
        try:
            await _META_FP.flush()
            await _META_FP.close()
        except Exception:
            pass
        _META_FP = None

# -----------------------------------------------------------------------------
# Static file routes (existing)
# -----------------------------------------------------------------------------

@app.get("/api/doc/{file_id}/pdf")
async def get_pdf(file_id: str):
    p = docs_pdf_path(file_id)
    if not p.exists():
        return JSONResponse({"error": "file not found"}, status_code=404)
    return FileResponse(str(p), media_type="application/pdf")


@app.get("/api/doc/{file_id}/pages")
async def list_pages(file_id: str):
    d = pages_dir(file_id)
    if not d.exists():
        return JSONResponse({"pages": []})
    pages = sorted(int(p.stem) for p in d.glob("*.json"))
    return {"pages": pages}


@app.get("/api/doc/{file_id}/page/{page}/json")
async def get_page_json(file_id: str, page: int):
    p = page_json_path(file_id, page)
    if not p.exists():
        return JSONResponse({"error": "page json not found"}, status_code=404)
    async with aiofiles.open(p, "r", encoding="utf-8") as f:
        data = await f.read()
    # pass through exactly what ingest wrote (it already includes width/height/text/headings)
    return JSONResponse(json.loads(data))


@app.get("/api/doc/{file_id}/page/{page}/png")
async def get_page_png(file_id: str, page: int):
    p = page_png_path(file_id, page)
    if not p.exists():
        return JSONResponse({"error": "page image not found"}, status_code=404)
    return FileResponse(str(p), media_type="image/png")

# -----------------------------------------------------------------------------
# Step 8 read APIs (/api/pdf/...)
# -----------------------------------------------------------------------------

@app.get("/api/pdf/{file_id}/meta")
async def api_pdf_meta(file_id: str):
    """
    Return basic PDF info: title, page_count, outline (if present).
    """
    p = docs_pdf_path(file_id)
    if not p.exists():
        return JSONResponse({"error": "file not found"}, status_code=404)
    doc = fitz.open(str(p))
    try:
        meta = doc.metadata or {}
        title = (meta.get("title") or "").strip()
        page_count = doc.page_count
        outline = _pdf_outline_simple(doc)
        return {
            "file_id": file_id,
            "title": title,
            "page_count": int(page_count),
            "outline": outline,
        }
    finally:
        doc.close()


@app.get("/api/pdf/{file_id}/page/{page}/spans")
async def api_pdf_page_spans(file_id: str, page: int):
    """
    Return text spans with bbox/font/size AND char_start/char_end for that page.
    Also stamps heading_level when the span text matches a detected heading.
    """
    if page < 1:
        return JSONResponse({"error": "invalid page"}, status_code=400)
    pdfp = docs_pdf_path(file_id)
    if not pdfp.exists():
        return JSONResponse({"error": "file not found"}, status_code=404)

    doc = fitz.open(str(pdfp))
    try:
        if page < 1 or page > doc.page_count:
            return JSONResponse({"error": "page out of range"}, status_code=404)
        pg = doc[page - 1]
        width, height = pg.rect.width, pg.rect.height

        # Build spans with text + bbox + char offsets
        spans, _ = _extract_spans_with_bbox(pg)

        # Stamp heading level if exact text match
        try:
            detected = HEADING_DETECTOR(pg.get_text("text") or "")
        except Exception:
            detected = []
        if detected:
            hmap = {
                (h.get("text") or "").strip(): int(h.get("level") or 1)
                for h in detected
                if (h.get("text") or "").strip()
            }
            for sp in spans:
                t = (sp.get("text") or "").strip()
                if t and t in hmap:
                    sp["heading_level"] = hmap[t]

        return JSONResponse({
            "file_id": file_id,
            "page": int(page),
            "width": float(width),
            "height": float(height),
            "spans": spans,
        })
    finally:
        try:
            doc.close()
        except Exception:
            pass


@app.get("/api/pdf/{file_id}/page/{page}/image")
async def api_pdf_page_image(file_id: str, page: int):
    """
    Return (or lazily build) the PNG preview for a page.
    """
    pp = page_png_path(file_id, page)
    if not pp.exists():
        # try to lazily render if we have the PDF
        p = docs_pdf_path(file_id)
        if not p.exists():
            return JSONResponse({"error": "file not found"}, status_code=404)
        try:
            save_page_png(p, file_id, page)
        except Exception as e:
            return JSONResponse({"error": f"render failed: {e}"}, status_code=500)

    if not pp.exists():
        return JSONResponse({"error": "image not found"}, status_code=404)
    return FileResponse(str(pp), media_type="image/png")


@app.get("/api/pdf/{file_id}/toc")
async def api_pdf_toc(file_id: str):
    """
    Build a hierarchical TOC from the headings saved during ingest.
    If headings haven't been generated yet, this may be empty until ingest finishes.
    """
    tree = _build_toc_from_headings(file_id)
    return {"file_id": file_id, "toc": tree}

# -----------------------------------------------------------------------------
# Debug endpoint (used in your tests)
# -----------------------------------------------------------------------------

@app.get("/api/debug/index-stats")
async def api_debug_index_stats():
    assert _STORE is not None
    stats: Dict[str, Any] = {}
    for kind in ("hot", "warm"):
        p = _STORE.paths[kind]
        exists = p.exists()
        ntotal = 0
        if exists:
            try:
                idx = faiss.read_index(str(p))
                ntotal = int(getattr(idx, "ntotal", 0))
            except Exception:
                ntotal = 0
        # DB rows per kind
        db_rows = 0
        try:
            with sqlite3.connect(_STORE.db_path) as con:
                (db_rows,) = con.execute(
                    "SELECT COUNT(*) FROM vectors WHERE kind=?", (kind,)
                ).fetchone()
        except Exception:
            db_rows = 0

        stats[kind] = {
            "path": str(p),
            "exists": bool(exists),
            "ntotal": ntotal,
            "db_rows": int(db_rows),
        }
    stats["db_path"] = str(_STORE.db_path)
    return stats

# -----------------------------------------------------------------------------
# Step 9 — Retrieval endpoints
# -----------------------------------------------------------------------------

# Lazy-load a reranker (optional)
_RERANKER = None
def _get_reranker():
    global _RERANKER
    if _RERANKER is not None:
        return _RERANKER
    try:
        from sentence_transformers.cross_encoder import CrossEncoder
        model_dir = str(getattr(settings, "reranker_model_dir", ""))
        if not model_dir or not Path(model_dir).exists():
            return None
        _RERANKER = CrossEncoder(model_dir, max_length=512)  # CPU-friendly
        return _RERANKER
    except Exception:
        return None


def _search_both(qvec: np.ndarray, top_k: int) -> List[Dict[str, Any]]:
    assert _STORE is not None
    def one(kind: Literal["hot", "warm"]) -> List[Dict[str, Any]]:
        pairs = _STORE.search(kind, qvec, top_k=top_k)
        ids = [vid for vid, _ in pairs if vid >= 0]
        metas = _STORE.fetch_meta(kind, ids)
        by_id = {m["vec_id"]: m for m in metas}
        out = []
        for vid, dist in pairs:
            if vid < 0:
                continue
            m = by_id.get(vid)
            if not m:
                continue
            out.append({
                "kind": kind,
                "vec_id": int(vid),
                "score": float(dist),  # FAISS L2 distance (lower better)
                "file_id": m["file_id"],
                "page": m["page"],
                "char_start": m["char_start"],
                "char_end": m["char_end"],
                "heading_path": m.get("heading_path") or "",
                "text": m.get("text") or "",
            })
        return out

    hits = one("hot") + one("warm")
    hits.sort(key=lambda r: r["score"])
    return hits


def _l2_to_cos(d: float) -> float:
    # For L2-normalized vectors, cos = 1 - D/2   (clip to [0,1])
    return max(0.0, min(1.0, 1.0 - float(d) / 2.0))


@app.post("/api/related")
async def api_related(body: RelatedIn):
    """
    Find passages related to 'text' across hot+warm, optionally filtered by doc/page.
    - Merges by FAISS L2 (ascending).
    - Optionally reranks the top 10 via CrossEncoder if available.
    - Returns top k (default 5) with snippet + char_range.
    """
    assert _STORE is not None
    k = int(body.k or 5)
    # retrieve a slightly larger set so reranker has room
    cand = max(20, k * 4)
    qvec = _encode_query_vec(body.text)
    hits = _search_both(qvec, top_k=cand)

    # scope filter
    if body.scope == "current":
        if not body.doc:
            return JSONResponse({"error": "scope=current requires 'doc'"}, status_code=400)
        hits = [h for h in hits if h["file_id"] == body.doc]
        if body.page is not None:
            hits = [h for h in hits if int(h.get("page") or -1) == int(body.page)]

    # de-dup identical passages (same location + text)
    seen: Set[tuple] = set()
    unique: List[Dict[str, Any]] = []
    for h in hits:
        key = (
            h["file_id"],
            int(h.get("page") or -1),
            h.get("char_start"),
            h.get("char_end"),
            (h.get("text") or "").strip(),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(h)
    hits = unique

    # optional rerank top 10
    reranked = hits
    rr = _get_reranker()
    if rr and hits:
        top_rerank = min(10, len(hits))
        pairs = [(body.text, h["text"]) for h in hits[:top_rerank]]
        try:
            scores = rr.predict(pairs).tolist()
            scored = list(zip(scores, hits[:top_rerank]))
            scored.sort(key=lambda x: x[0], reverse=True)
            reranked = [{**h, "rerank": float(s)} for (s, h) in scored] + hits[top_rerank:]
        except Exception:
            pass

    out: List[Dict[str, Any]] = []
    for h in reranked[:k]:
        out.append({
            "doc": h["file_id"],
            "page": h["page"],
            "score": _l2_to_cos(h["score"]),  # cosine similarity [0..1]
            "snippet": (h.get("text") or "")[:320] + ("…" if len(h.get("text") or "") > 320 else ""),
            "char_range": None if (h.get("char_start") is None or h.get("char_end") is None)
                           else [int(h["char_start"]), int(h["char_end"])],
            "heading_path": h.get("heading_path") or "",
        })
    return {"results": out}


# Llama.cpp integration (load once, with fallbacks)
_LLM = None
def _get_llm():
    global _LLM
    if _LLM is not None:
        return _LLM
    try:
        from llama_cpp import Llama

        def _build(n_batch: int, use_mmap: bool, use_mlock: bool) -> Llama:
            return Llama(
                model_path=str(LLM_MODEL_PATH),
                n_ctx=LLM_CTX,
                n_threads=LLM_THREADS,
                n_batch=n_batch,
                use_mmap=use_mmap,
                use_mlock=use_mlock,
                verbose=False,
            )

        # Try fast CPU settings first (as requested)
        try:
            _LLM = _build(LLM_BATCH, LLM_USE_MMAP_DEFAULT, LLM_USE_MLOCK_DEFAULT)
            return _LLM
        except Exception as e1:
            # Gentle fallback: slightly smaller batch
            try:
                _LLM = _build(min(LLM_BATCH, 768), LLM_USE_MMAP_DEFAULT, LLM_USE_MLOCK_DEFAULT)
                print("LLM fallback: n_batch=768. First error:", e1)
                return _LLM
            except Exception as e2:
                # Windows/low-RAM fallback: disable mmap/mlock
                try:
                    _LLM = _build(min(LLM_BATCH, 768), False, False)
                    print("LLM fallback: mmap/mlock disabled. Second error:", e2)
                    return _LLM
                except Exception as e3:
                    print("LLM load error:", e3)
                    return None
    except Exception as e:
        print("LLM import error:", e)
        return None


def _build_context_blocks(query: str, hits: List[Dict[str, Any]], max_chars: int = 6000) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Build a compact context string with [S#] markers and return the sources metadata.
    """
    blocks: List[str] = []
    sources: List[Dict[str, Any]] = []
    used = 0
    sid = 1
    for h in hits:
        txt = (h.get("text") or "").strip().replace("\r", " ")
        if not txt:
            continue
        snippet = txt[:1000]
        label = f"S{sid}"
        head = f"[{label}] doc={h['file_id']}, page={h.get('page')}, vec={h.get('vec_id')}"
        block = f"{head}\n{snippet}"
        if used + len(block) > max_chars and sid > 1:
            break
        blocks.append(block)
        sources.append({
            "sid": label,
            "file_id": h["file_id"],
            "page": int(h.get("page") or -1),
            "vec_id": int(h["vec_id"]) if "vec_id" in h and h["vec_id"] is not None else -1,
            "score": float(h.get("score") or 0.0),
        })
        used += len(block)
        sid += 1
    return "\n\n---\n\n".join(blocks), sources


def _chat_prompt(query: str, context: str) -> str:
    # Tuned to extract/quote from tiny contexts and always cite.
    return (
        "You are a careful assistant.\n"
        "RULES:\n"
        "1) Answer ONLY using the Context blocks below.\n"
        "2) Always include at least one inline citation like [S1].\n"
        "3) If the question asks what the document says (or requests a quote), "
        "   repeat the most relevant text from the context verbatim; case-insensitive match is OK.\n"
        "4) If nothing relevant is present, reply exactly: I don't know.\n"
        "5) Do not add decorative separators or headings—just answer.\n\n"
        "Example:\n"
        "Context blocks:\n"
        "[S1] doc=abc, page=1, vec=0\nHello, PDF!\n\n"
        "Question: What does this document say?\n"
        "Answer: \"Hello, PDF!\" [S1]\n\n"
        f"Context blocks:\n{context}\n\n"
        f"Question: {query}\n"
        "Answer:"
    )


@app.post("/api/query")
async def api_query(request: Request, body: QueryIn):
    """
    Retrieve top_k, build compact context with citations, call llama.cpp (low-temp),
    stream tokens via SSE if 'stream' is true or client Accepts event-stream.
    Otherwise return JSON with final answer + sources.
    """
    k = int(body.top_k or 8)
    qvec = _encode_query_vec(body.query_text)
    hits = _search_both(qvec, top_k=max(50, k * 10))

    # scope
    if body.scope == "current":
        if not body.doc:
            return JSONResponse({"error": "scope=current requires 'doc'"}, status_code=400)
        hits = [h for h in hits if h["file_id"] == body.doc]

    # take top-k (FAISS distance). Optionally you could add reranker here too.
    hits = hits[:k]
    context, sources = _build_context_blocks(body.query_text, hits)

    # ---- Extractive fast-path (works even if no model is available)
    short_snips = [(h.get("text") or "").strip() for h in hits if (h.get("text") or "").strip()]
    qlow = (body.query_text or "").strip().lower()
    wants_stream = bool(body.stream) or ("text/event-stream" in request.headers.get("accept", "").lower())
    if short_snips:
        best = short_snips[0]
        if len(best) <= 120 or "what does this pdf say" in qlow or "what does this document say" in qlow:
            sid = sources[0]["sid"] if sources else "S1"
            fast_ans = f"\"{best}\" [{sid}]"
            if wants_stream:
                def _fast_sse():
                    yield f"event: token\ndata: {json.dumps({'token': fast_ans})}\n\n"
                    yield "event: done\ndata: {}\n\n"
                return StreamingResponse(_fast_sse(), media_type="text/event-stream")
            return {"query": body.query_text, "answer": fast_ans, "sources": sources}

    if not context.strip() and body.scope == "current" and body.doc:
        try:
            jp = page_json_path(body.doc, 1)
            if jp.exists():
                data = json.loads(jp.read_text(encoding="utf-8"))
                txt = (data.get("text") or "").strip()
                if txt:
                    context = f"[S1] doc={body.doc}, page=1, vec=na\n{txt[:1000]}"
                    sources = [{"sid":"S1","file_id":body.doc,"page":1,"vec_id":-1,"score":0.0}]
        except Exception:
            pass

    llm = _get_llm()
    if llm is None:
        # model not available; return context + sources so UI can still display
        return JSONResponse(
            {
                "query": body.query_text,
                "answer": None,
                "notice": "llama.cpp model not available; returning sources only.",
                "sources": sources,
                "context_preview": context[:1000],
            },
            status_code=503,
        )

    prompt = _chat_prompt(body.query_text, context)

    # SSE?
    def _gen_sse():
        # stream tokens as {"token": "..."} to match frontend parser
        try:
            for out in llm(
                prompt=prompt,
                max_tokens=MAX_TOK_QUERY,
                stream=True,
                stop=["</s>", "<|eot_id|>", "<|end_of_text|>"],
                **LLM_GEN_DEFAULTS,
            ):
                tok = out.get("choices", [{}])[0].get("text", "")
                if tok:
                    yield f"event: token\ndata: {json.dumps({'token': tok})}\n\n"
        except Exception as e:
            yield f"event: token\ndata: {json.dumps({'token': '', 'error': str(e)})}\n\n"
        finally:
            yield "event: done\ndata: {}\n\n"

    if wants_stream:
        return StreamingResponse(_gen_sse(), media_type="text/event-stream")

    # Non-streaming: run to completion then return JSON
    try:
        out = llm(
            prompt=prompt,
            max_tokens=MAX_TOK_QUERY,
            stream=False,
            stop=["</s>", "<|eot_id|>", "<|end_of_text|>"],
            **LLM_GEN_DEFAULTS,
        )
        answer = (out.get("choices", [{}])[0].get("text") or "").strip()
    except Exception as e:
        return JSONResponse({"error": f"llm error: {e}"}, status_code=500)

    return {"query": body.query_text, "answer": answer, "sources": sources, "context_preview": context[:1000]}

# -----------------------------------------------------------------------------
# Step 10 — Insights & Contradictions
# -----------------------------------------------------------------------------

def _build_citable_context(hits: List[Dict[str, Any]], max_chars: int = 2500) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Collapse multiple chunk hits from the same [doc:page] to a single 'best' snippet
    (lowest FAISS distance), then build labeled context blocks.
    """
    # Pick best (lowest score) per [doc:page]
    best_by_label: Dict[str, Dict[str, Any]] = {}
    for h in hits:
        doc = h["file_id"]
        page = int(h.get("page") or -1)
        label = f"{doc}:{page}"
        txt = (h.get("text") or "").strip().replace("\r", " ")
        if not txt:
            continue
        score = float(h.get("score") or 0.0)
        prev = best_by_label.get(label)
        if prev is None or score < prev["score"]:
            best_by_label[label] = {"text": txt, "score": score}

    # Emit blocks sorted by ascending score
    blocks: List[str] = []
    sources: List[Dict[str, Any]] = []
    used = 0
    for label, rec in sorted(best_by_label.items(), key=lambda kv: kv[1]["score"]):
        snippet = rec["text"][:1000]
        block = f"[{label}]\n{snippet}"
        if used + len(block) > max_chars and blocks:
            break
        blocks.append(block)
        doc_id, page_str = label.rsplit(":", 1)
        sources.append({"doc": doc_id, "page": int(page_str), "score": float(rec["score"])})
        used += len(block)

    return "\n\n---\n\n".join(blocks), sources


def _shrink_prompt_to_ctx(llm, build_prompt_fn, selection: str, context: str, *, max_new_tokens: int, margin: int = 32):
    """
    Ensure (prompt tokens + max_new_tokens) <= n_ctx by iteratively dropping the last context block.
    Falls back to hard char trim if only one block remains.
    Returns (prompt, final_context).
    """
    try:
        n_ctx = int(getattr(llm, "n_ctx", 2048))
    except Exception:
        n_ctx = 2048

    parts = context.split("\n\n---\n\n") if context else []
    while True:
        prompt = build_prompt_fn(selection, context)
        try:
            n_prompt = len(llm.tokenize(prompt.encode("utf-8")))
        except Exception:
            return prompt, context

        if n_prompt + max_new_tokens + margin <= n_ctx:
            return prompt, context

        if len(parts) > 1:
            parts = parts[:-1]
            context = "\n\n---\n\n".join(parts)
        else:
            context = context[: max(1200, int(len(context) * 0.7))]
            return build_prompt_fn(selection, context), context



def _insights_prompt(mode: str, selection: str, context: str) -> str:
    """
    Build a strict prompt for insights modes (non-contradictions).
    Model must use only the provided context and cite like [doc:page].
    """
    rules = (
        "You are a careful analyst.\n"
        "Use ONLY the Context. Always include citations like [doc:page] taken from the context labels.\n"
        "If there is insufficient evidence, reply exactly: insufficient evidence.\n"
        "Do not add headings; just list items as bullets."
    )
    task_by_mode = {
        "keypoints": "Summarize 5–7 key points from the Selection and Context. One short bullet per point; cite each bullet.",
        "definitions": "List important terms and their definitions present. Format: - term — definition [doc:page].",
        "claims": "Extract factual claims. For each: - claim — evidence \"...\" [doc:page].",
        "actions": "List action items or obligations with party names if present. Format: - actor: action [doc:page].",
    }
    task = task_by_mode.get(mode, "Summarize key points with citations.")
    return (
        f"{rules}\n\nSelection:\n{selection.strip()}\n\n"
        f"Context:\n{context}\n\n"
        f"{task}\nAnswer:"
    )


def _extract_json_object(s: str) -> Optional[Dict[str, Any]]:
    """Best-effort: return first top-level {...} parsed as JSON, else None."""
    try:
        i = s.find("{")
        j = s.rfind("}")
        if i != -1 and j != -1 and j > i:
            return json.loads(s[i : j + 1])
    except Exception:
        return None
    return None


# --- Heuristics for contradictions (polarity & domain cues) ---
_NEG_WORDS = re.compile(r"(?:\bnot\b|\bnever\b|\bno\b|cannot|can't|won't|without|prohibit(?:ed|s|ing)?|forbid(?:den|s|ding)?|disallow(?:ed|s|ing)?|must\s+not|shall\s+not|should\s+not|\bis\s+not\b|\bare\s+not\b)", re.I)
_POS_WORDS = re.compile(r"(?:\bmay\b|\bcan\b|allowed|permitted|\bis\s+allowed\b|\bare\s+allowed\b|\bshall\b|\bshould\b|\bmust\b)", re.I)

_KEY_TERM_PAIRS: List[Tuple[re.Pattern, re.Pattern]] = [
    (re.compile(r"copy|reproduc", re.I), re.compile(r"prohibit|forbid|not\s+allow|without\s+permission", re.I)),
    (re.compile(r"\bonly\s*K4\b", re.I), re.compile(r"\bK[123]\b", re.I)),
]

_ACTION_VERBS = re.compile(
    r"\b(must|shall|should|will|need to|required to|responsible for|implement|provide|submit|complete|review|approve|"
    r"follow|conduct|perform|update|notify|document)\b",
    re.I,
)

def _no_actions(bullets: List[str]) -> bool:
    """Return True if the bullets contain no actionable content."""
    if not bullets:
        return True
    L = [b.strip().lower() for b in bullets if b and b.strip()]
    # obvious “none / no action” signals
    if L and all((" none" in b or b.startswith("none") or "no action" in b) for b in L):
        return True
    # if nothing looks like an action verb, treat as no actions
    return not any(_ACTION_VERBS.search(b) for b in L)

def _heuristic_contradiction(selection: str, candidate: str) -> Optional[str]:
    s = selection.lower()
    c = candidate.lower()

    # polarity flip like "prohibited" vs "may"
    if _NEG_WORDS.search(s) and _POS_WORDS.search(c):
        return "Selection forbids; candidate permits."
    if _POS_WORDS.search(s) and _NEG_WORDS.search(c):
        return "Selection permits; candidate forbids."

    # domain pairs
    for a, b in _KEY_TERM_PAIRS:
        if a.search(s) and b.search(c):
            return "Selection and candidate assert incompatible conditions."
        if b.search(s) and a.search(c):
            return "Selection and candidate assert incompatible conditions."

    return None


def _judge_contradiction(llm, selection: str, cand_label: str, cand_text: str) -> Optional[Dict[str, Any]]:
    """
    Ask the model if Candidate C supports/contradicts/is unrelated to Selection S.
    Expect one-line JSON: {"label":"supports|contradicts|unrelated","why":"...","cite":"[doc:page]"}
    """
    prompt = (
        "You are a verifier.\n"
        "Read the Selection S and the Candidate C.\n"
        "Reply on ONE line in JSON exactly:\n"
        '{"label":"supports|contradicts|unrelated","why":"ONE short sentence","cite":"[doc:page]"}\n\n'
        f"Selection (S): {selection.strip()}\n"
        f"Candidate (C {cand_label}): {cand_text[:800].strip()}\n"
        "Answer:"
    )
    try:
        out = llm(
            prompt=prompt,
            max_tokens=96,
            stream=False,
            stop=["</s>", "<|eot_id|>", "<|end_of_text|>"],
            **LLM_GEN_DEFAULTS,
        )
        text = (out.get("choices", [{}])[0].get("text") or "").strip()
        obj = _extract_json_object(text) or {}
        lab = str(obj.get("label", "")).lower().strip()
        if lab not in ("supports", "contradicts", "unrelated"):
            return None
        return {"label": lab, "why": str(obj.get("why", "")).strip(), "cite": str(obj.get("cite", f"[{cand_label}]")).strip()}
    except Exception:
        return None


def _priority_sort(h: Dict[str, Any], want_page: Optional[int]) -> Tuple[int, float]:
    p = int(h.get("page") or -999)
    if want_page is None:
        return (0, float(h.get("score") or 0.0))
    delta = abs(p - want_page)
    band = 0 if delta == 0 else (1 if delta <= 1 else (2 if delta <= 2 else 3))
    return (band, float(h.get("score") or 0.0))


@app.post("/api/insights")
async def api_insights(body: InsightsIn):
    """
    Insights / contradictions endpoint.

    Body: { text, mode: "keypoints|definitions|claims|actions|contradictions",
            scope: "current|all", doc?, page?, top_k? }

    - Retrieves top_k passages (biased to same doc and near page if provided).
    - For non-contradictions: builds citable context ([doc:page]) and asks the LLM to list bullets with citations.
    - For contradictions: compares Selection vs each candidate with a mini-judge prompt and returns only 'contradicts'.
    """
    k = int(body.top_k or 12)
    qvec = _encode_query_vec(body.text)
    # generous retrieval so we can filter/sort locally
    hits = _search_both(qvec, top_k=max(60, k * 4))

    # Scope filters
    if body.scope == "current":
        if not body.doc:
            return JSONResponse({"error": "scope=current requires 'doc'"}, status_code=400)
        hits = [h for h in hits if h["file_id"] == body.doc]

    # Page-aware prioritization
    hits.sort(key=lambda h: _priority_sort(h, body.page))
    hits = hits[: max(48, k * 3)]  # keep extra for contradictions judging

    # Build citable context for non-contradictions
    context, sources = _build_citable_context(hits[: max(20, k)])

    llm = _get_llm()

    # ----- Non-contradictions modes -----
    if body.mode != "contradictions":
        if llm is None:
            # Graceful fallback: emit top snippets as bullets with cites
            bullets = []
            for h in hits[:k]:
                doc = h["file_id"]
                page = int(h.get("page") or -1)
                txt = _norm_ws((h.get("text") or "").strip())
                if not txt:
                    continue
                bullets.append((txt[:200] + ("…" if len(txt) > 200 else "")) + f" [{doc}:{page}]")
            # For 'actions', collapse to 'insufficient evidence' if there are no real actions
            if body.mode == "actions" and _no_actions(bullets):
                bullets = ["insufficient evidence"]
            return {
                "mode": body.mode,
                "bullets": bullets[:12],
                "sources": [{"doc": s["doc"], "page": s["page"]} for s in sources],
                "context_preview": context[:800],
                "notice": "llama.cpp model not available; returning heuristic bullets.",
            }

        # Keep answers compact; this is the generation budget
        max_new = MAX_TOK_INSIGHTS

        # Ensure (prompt tokens + max_new) fits the model's n_ctx by trimming context blocks
        prompt, context = _shrink_prompt_to_ctx(
            llm,
            lambda sel, ctx: _insights_prompt(body.mode, sel, ctx),
            body.text,
            context,
            max_new_tokens=max_new,
        )

        try:
            out = llm(
                prompt=prompt,
                max_tokens=max_new,
                stream=False,
                stop=["</s>", "<|eot_id|>", "<|end_of_text|>"],
                **LLM_GEN_DEFAULTS,
            )
            ans = (out.get("choices", [{}])[0].get("text") or "").strip()
        except Exception as e:
            return JSONResponse({"error": f"llm error: {e}"}, status_code=500)

        # Normalize into bullets: take non-empty lines, repair text artifacts
        bullets = [_norm_ws(ln.strip(" -•\t")) for ln in ans.splitlines() if ln.strip()]
        if body.mode == "actions" and _no_actions(bullets):
            bullets = ["insufficient evidence"]

        return {"mode": body.mode, "bullets": bullets[:12], "sources": sources, "context_preview": context[:800]}

    # ----- Contradictions mode -----
    # Return both a dict (for simple CLI printing) and a list (for structured UIs)
    contradictions_map: Dict[str, str] = {}
    contradictions_list: List[Dict[str, Any]] = []

    # Heuristic pass (works with or without model)
    for h in hits[: min(40, len(hits))]:
        doc = h["file_id"]
        page = int(h.get("page") or -1)
        label = f"{doc}:{page}"
        cand_text = _norm_ws((h.get("text") or "").strip())
        if not cand_text:
            continue

        why = _heuristic_contradiction(body.text, cand_text)
        if why:
            msg = f"{why} [{label}]"
            contradictions_map[label] = msg
            contradictions_list.append({
                "doc": doc,
                "page": page,
                "snippet": cand_text[:400] + ("…" if len(cand_text) > 400 else ""),
                "why": why,
                "cite": f"[{label}]",
            })

    if llm is None:
        return {
            "mode": "contradictions",
            "contradictions": contradictions_map,
            "contradictions_list": contradictions_list,
            "sources": sources,
            "context_preview": context[:800],
            "notice": "llama.cpp model not available; heuristics-only contradictions.",
        }

    # With model: run mini-judge for remaining candidates or to confirm
    for h in hits[: min(24, len(hits))]:
        doc = h["file_id"]
        page = int(h.get("page") or -1)
        label = f"{doc}:{page}"
        cand_text = _norm_ws((h.get("text") or "").strip())
        if not cand_text:
            continue

        # If heuristics already flagged it, keep it; else ask the judge
        if label in contradictions_map:
            continue

        verdict = _judge_contradiction(llm, body.text, label, cand_text)
        if verdict and verdict.get("label") == "contradicts":
            why = verdict.get("why", "").strip() or "Contradiction."
            cite = verdict.get("cite", f"[{label}]")
            msg = f"{why} {cite}"
            contradictions_map[label] = msg
            contradictions_list.append({
                "doc": doc,
                "page": page,
                "snippet": cand_text[:400] + ("…" if len(cand_text) > 400 else ""),
                "why": why,
                "cite": cite,
            })

    return {
        "mode": "contradictions",
        "contradictions": contradictions_map,          # map for CLI/PS convenience
        "contradictions_list": contradictions_list,    # structured list for UIs
        "sources": sources,
        "context_preview": context[:800],
    }
