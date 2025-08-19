from __future__ import annotations
import os, json, math
from typing import Any, Dict, List, Tuple, Iterable

import fitz  # PyMuPDF
import numpy as np

from backend.config import Settings

# Optional: heading ONNX hook (stubbed fallback)
def _naive_heading_levels(lines: List[str]) -> List[Dict[str, Any]]:
    """Very simple heuristic: BIG ALL-CAPS or Title Case near top lines."""
    out = []
    for i, t in enumerate(lines[:10]):  # only early lines
        txt = t.strip()
        if not txt: continue
        lvl = 2 if txt.isupper() and len(txt) <= 80 else 3
        out.append({"text": txt, "level": lvl})
    return out

try:
    # if you add your own ONNX detector, expose `detect_headings(page, rawdict)-> List[{text, level, bbox}]`
    from backend.workers.heading_onnx import detect_headings  # type: ignore
except Exception:
    detect_headings = None

def _pick_pages(doc: fitz.Document, n_first: int) -> List[int]:
    """0-based pages: first N and any page referenced in TOC."""
    pages = set(range(min(n_first, len(doc))))
    try:
        toc = doc.get_toc(simple=True)  # [(level, title, page_no)]
        for _, __, pno in toc:
            if 1 <= pno <= len(doc):
                pages.add(pno - 1)
    except Exception:
        pass
    return sorted(pages)

def _page_png(page: fitz.Page, out_path: str, dpi: int):
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat)
    pix.save(out_path)

def _chunks(text: str, size: int, overlap: int) -> List[Tuple[int, int, str]]:
    chunks = []
    i = 0
    n = len(text)
    while i < n:
        j = min(n, i + size)
        chunks.append((i, j, text[i:j]))
        if j == n: break
        i = j - overlap
        if i < 0: i = 0
    return chunks

async def ingest_file_early_pages(
    file_id: str,
    pdf_path: str,
    bus: Any,
    settings: Settings,
    indexer: Any,
    embedder: Any,
) -> None:
    """Extract first N + TOC pages, save JSON/PNGs, embed chunks, add to FAISS hot index."""
    pages_dir = os.path.join(settings.storage_pages_dir, file_id)
    os.makedirs(pages_dir, exist_ok=True)

    await bus.publish(file_id, {"type": "open_pdf", "path": pdf_path})
    doc = fitz.open(pdf_path)
    target_pages = _pick_pages(doc, settings.hot_first_pages_per_pdf)

    all_vectors = []
    all_metas = []

    for p in target_pages:
        page = doc.load_page(p)
        raw = page.get_text("rawdict")
        text = page.get_text("text")

        # headings
        if detect_headings:
            try:
                headings = detect_headings(page, raw)
            except Exception:
                headings = _naive_heading_levels(text.splitlines())
        else:
            headings = _naive_heading_levels(text.splitlines())

        # spans (lightweight from rawdict)
        spans = []
        for block in raw.get("blocks", []):
            for line in block.get("lines", []):
                for sp in line.get("spans", []):
                    spans.append({
                        "text": sp.get("text", ""),
                        "bbox": sp.get("bbox", None),
                        "size": sp.get("size", None),
                        "font": sp.get("font", None),
                    })

        # save JSON
        page_json = {
            "file_id": file_id,
            "page": p + 1,
            "width": page.rect.width,
            "height": page.rect.height,
            "text": text,
            "headings": headings,
            "spans": spans,
        }
        json_path = os.path.join(pages_dir, f"{p+1}.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(page_json, f, ensure_ascii=False, indent=2)

        await bus.publish(file_id, {"type": "page_json", "page": p + 1, "json": json_path})

        # optional PNG preview
        try:
            png_path = os.path.join(pages_dir, f"{p+1}.png")
            _page_png(page, png_path, settings.png_dpi)
            await bus.publish(file_id, {"type": "page_png", "page": p + 1, "png": png_path})
        except Exception as e:
            await bus.publish(file_id, {"type": "warn", "page": p + 1, "msg": f"png skipped: {e}"})

        # chunk + collect for embedding
        for (i0, i1, chunk_txt) in _chunks(text, settings.chunk_size, settings.chunk_overlap):
            if not chunk_txt.strip():
                continue
            meta = {
                "file_id": file_id,
                "page": p + 1,
                "char_start": i0,
                "char_end": i1,
            }
            all_metas.append(meta)
            all_vectors.append(chunk_txt)

        # small batches: embed & add every page
        if all_vectors:
            vecs = embedder.encode(all_vectors)  # np.ndarray [B, D], already L2-normalized
            indexer.add(vecs, all_metas)
            await bus.publish(file_id, {"type": "indexed", "page": p + 1, "added": len(all_metas)})
            # reset batch containers
            all_vectors.clear()
            all_metas.clear()

    doc.close()
