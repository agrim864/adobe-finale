# backend/retrieval.py
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple
import math
import numpy as np

from backend.config import get_settings
from backend.workers.embedder import get_embedder  # you likely have this
from backend.workers.indexer import get_indexer    # expose a singleton in indexer.py

# if your indexer.py doesn't have get_indexer(), you can:
# 1) add it (preferred), or
# 2) use the fallback class below that opens FAISS + SQLite directly.
# see the commented "FallbackIndexer" at the bottom.

@dataclass
class Hit:
    kind: str            # "hot" or "warm"
    vec_id: int
    score: float         # cosine similarity (higher is better)
    meta: Dict[str, Any] # contains at least: doc_hash, page, char_start, char_end, text, heading_path

@dataclass
class RelatedResult:
    doc: str
    page: int
    score: float
    snippet: str
    char_range: Optional[Tuple[int, int]]
    heading_path: List[str]

_settings = get_settings()
_indexer = get_indexer()          # owns hot + warm FAISS indices and metadata
_embedder = get_embedder()        # BGE-small, returns L2-normalized vectors (np.array)

# tiny util: normalize numpy array to unit length
def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 1:
        n = np.linalg.norm(arr)
        return arr / (n + 1e-12)
    n = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / (n + 1e-12)

def embed_query(text: str) -> np.ndarray:
    # returns a 1 x d normalized vector
    vec = _embedder.encode([text], convert_to_numpy=True)
    if vec.ndim == 1:
        vec = vec.reshape(1, -1)
    return _l2_normalize(vec)

def _search_scope_filter(hits: List[Hit], scope: str, doc: Optional[str]) -> List[Hit]:
    if scope == "current" and doc:
        return [h for h in hits if h.meta.get("doc_hash") == doc]
    return hits

def search_both(qvec: np.ndarray, top_k: int = 10, scope: str = "all", doc: Optional[str] = None) -> List[Hit]:
    # query both indices and merge by score
    hot = _indexer.search("hot", qvec, top_k)   # -> List[Tuple[vec_id, score]]
    warm = _indexer.search("warm", qvec, top_k) # same shape

    out: List[Hit] = []
    for vec_id, score in hot:
        meta = _indexer.fetch_meta("hot", [vec_id])[0]
        out.append(Hit(kind="hot", vec_id=vec_id, score=float(score), meta=meta))
    for vec_id, score in warm:
        meta = _indexer.fetch_meta("warm", [vec_id])[0]
        out.append(Hit(kind="warm", vec_id=vec_id, score=float(score), meta=meta))

    # scope filter
    out = _search_scope_filter(out, scope, doc)

    # dedupe same exact snippet by (doc_hash, page, char_start, char_end)
    seen = set()
    deduped: List[Hit] = []
    for h in out:
        key = (
            h.meta.get("doc_hash"),
            h.meta.get("page"),
            h.meta.get("char_start"),
            h.meta.get("char_end"),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(h)

    # sort by score desc, keep top_k
    deduped.sort(key=lambda x: x.score, reverse=True)
    return deduped[:top_k]

# optional rerank using CrossEncoder if present
try:
    from sentence_transformers import CrossEncoder
    _reranker = CrossEncoder(_settings.reranker_model_dir) if _settings.reranker_model_dir else None
except Exception:
    _reranker = None

def maybe_rerank(query_text: str, hits: List[Hit], top_k: int = 5, gap_threshold: float = 0.03) -> List[Hit]:
    if not hits:
        return []
    # if top two are too close, rerank top 10
    if len(hits) >= 2 and abs(hits[0].score - hits[1].score) < gap_threshold and _reranker is not None:
        pairs = [(query_text, h.meta.get("text", "")) for h in hits[:10]]
        scores = _reranker.predict(pairs).tolist()
        reranked = list(zip(hits[:10], scores))
        reranked.sort(key=lambda x: x[1], reverse=True)
        hits = [h for (h, _) in reranked] + hits[10:]
    return hits[:top_k]

def to_related_results(hits: List[Hit]) -> List[RelatedResult]:
    out: List[RelatedResult] = []
    for h in hits:
        meta = h.meta
        out.append(RelatedResult(
            doc=meta.get("doc_hash"),
            page=int(meta.get("page", 1)),
            score=float(h.score),
            snippet=meta.get("text", "")[:1200],  # safe cap
            char_range=(meta.get("char_start"), meta.get("char_end")) if meta.get("char_start") is not None else None,
            heading_path=meta.get("heading_path", []) or []
        ))
    return out

# --------------- fallback if you don't have get_indexer() ---------------
# uncomment and use FallbackIndexer instead of get_indexer() above.
# it expects:
#   - faiss indices at indices/faiss_hot/index.faiss and indices/faiss_warm/index.faiss
#   - sqlite with a table "vectors(id INTEGER PRIMARY KEY, doc_hash TEXT, page INT, char_start INT, char_end INT, text TEXT, heading_path TEXT)"
# import faiss, sqlite3, json, os
# class FallbackIndexer:
#     def __init__(self):
#         base = _settings.indices_hot_dir
#         self.hot = faiss.read_index(str((base / "index.faiss").resolve()))
#         self.warm = faiss.read_index(str((_settings.indices_warm_dir / "index.faiss").resolve()))
#         self.hot_meta = sqlite3.connect(str((base / "vectors.sqlite").resolve()))
#         self.warm_meta = sqlite3.connect(str((_settings.indices_warm_dir / "vectors.sqlite").resolve()))
#     def search(self, kind: str, qvec: np.ndarray, top_k: int):
#         idx = self.hot if kind == "hot" else self.warm
#         # FAISS expects float32 row-major
#         q = qvec.astype('float32')
#         scores, ids = idx.search(q, top_k)  # returns arrays
#         # convert inner-product to cosine score; indexes built on normalized vecs -> scores already cosine
#         return [(int(ids[0, i]), float(scores[0, i])) for i in range(top_k) if ids[0, i] != -1]
#     def fetch_meta(self, kind: str, ids: List[int]):
#         conn = self.hot_meta if kind == "hot" else self.warm_meta
#         q = f"SELECT id, doc_hash, page, char_start, char_end, text, heading_path FROM vectors WHERE id IN ({','.join('?'*len(ids))})"
#         rows = {r[0]: r for r in conn.execute(q, ids)}
#         metas = []
#         for vid in ids:
#             r = rows.get(vid)
#             if not r:
#                 metas.append({})
#                 continue
#             hp = []
#             try:
#                 hp = json.loads(r[6]) if r[6] else []
#             except Exception:
#                 pass
#             metas.append({
#                 "id": r[0], "doc_hash": r[1], "page": r[2],
#                 "char_start": r[3], "char_end": r[4],
#                 "text": r[5] or "", "heading_path": hp,
#             })
#         return metas
# _indexer = FallbackIndexer()
