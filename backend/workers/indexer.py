# backend/workers/indexer.py
from __future__ import annotations
import sqlite3, threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Tuple

import faiss
import numpy as np

IndexKind = Literal["hot", "warm"]

class FaissStore:
    """
    Owns two FAISS indices (hot/warm) and a SQLite sidecar:
      vectors(kind TEXT, vec_id INTEGER, file_id TEXT, page INT,
              char_start INT, char_end INT, heading_path TEXT, text TEXT)
    We wrap HNSW with IndexIDMap2 to control ids.
    """
    def __init__(self, base_dir: Path, dim: int, *, M: int = 32, efConstruction: int = 128, efSearch: int = 64):
        self.base = Path(base_dir); self.base.mkdir(parents=True, exist_ok=True)
        self.dim = dim; self.M = M; self.efConstruction = efConstruction; self.efSearch = efSearch
        self.paths = {"hot": self.base / "hot.index.faiss", "warm": self.base / "warm.index.faiss"}
        self.db_path = self.base / "vectors.sqlite"
        self._locks = {"hot": threading.Lock(), "warm": threading.Lock(), "db": threading.Lock()}
        self._init_db()
        self._next_id = {"hot": self._load_max_id("hot") + 1, "warm": self._load_max_id("warm") + 1}
        self._idx: Dict[str, faiss.Index] = {}

    # ---- sqlite
    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as con:
            con.execute("""
                CREATE TABLE IF NOT EXISTS vectors (
                  kind TEXT NOT NULL,
                  vec_id INTEGER NOT NULL,
                  file_id TEXT NOT NULL,
                  page INTEGER NOT NULL,
                  char_start INTEGER,
                  char_end INTEGER,
                  heading_path TEXT,
                  text TEXT,
                  PRIMARY KEY(kind, vec_id)
                );
            """)
            con.execute("CREATE INDEX IF NOT EXISTS idx_vectors_file ON vectors(file_id);")
            con.execute("CREATE INDEX IF NOT EXISTS idx_vectors_page ON vectors(file_id, page);")

    def _load_max_id(self, kind: IndexKind) -> int:
        with sqlite3.connect(self.db_path) as con:
            (mx,) = con.execute("SELECT COALESCE(MAX(vec_id), -1) FROM vectors WHERE kind=?", (kind,)).fetchone()
            return int(mx)

    # ---- faiss
    def _new_hnsw(self) -> faiss.Index:
        h = faiss.IndexHNSWFlat(self.dim, self.M)
        h.hnsw.efConstruction = self.efConstruction
        h.hnsw.efSearch = self.efSearch
        return faiss.IndexIDMap2(h)

    def _load_idx(self, kind: IndexKind) -> faiss.Index:
        if kind in self._idx: return self._idx[kind]
        p = self.paths[kind]
        idx = faiss.read_index(str(p)) if p.exists() else self._new_hnsw()
        self._idx[kind] = idx
        return idx

    # ---- public
    def add(self, kind: IndexKind, vecs: np.ndarray, metas: List[Dict[str, Any]]) -> List[int]:
        if vecs.size == 0: return []
        assert vecs.shape[0] == len(metas), "vecs / metas mismatch"
        faiss.normalize_L2(vecs)
        ids = np.arange(self._next_id[kind], self._next_id[kind] + vecs.shape[0], dtype=np.int64)
        self._next_id[kind] += vecs.shape[0]

        idx = self._load_idx(kind)
        with self._locks[kind]:
            idx.add_with_ids(vecs.astype(np.float32), ids)
            faiss.write_index(idx, str(self.paths[kind]))

        # persist metadata
        rows = []
        for vid, m in zip(ids.tolist(), metas):
            c0 = m.get("char_start")
            c1 = m.get("char_end")
            rows.append((
                kind, vid,
                m.get("file_id") or m.get("doc_hash"), int(m.get("page", 0)),
                -1 if c0 is None else int(c0),
                -1 if c1 is None else int(c1),
                m.get("heading_path") or "", m.get("text") or "",
            ))

        with self._locks["db"], sqlite3.connect(self.db_path) as con:
            con.executemany("""INSERT OR REPLACE INTO vectors
              (kind, vec_id, file_id, page, char_start, char_end, heading_path, text)
              VALUES (?, ?, ?, ?, ?, ?, ?, ?)""", rows)
            con.commit()
        return ids.tolist()

    def search(self, kind: IndexKind, qvec: np.ndarray, top_k: int = 10) -> List[Tuple[int, float]]:
        if qvec.ndim == 1:
            qvec = qvec[None, :]
        faiss.normalize_L2(qvec)
        idx = self._load_idx(kind)

        # guards for empty/small indexes (prevents FAISS assertion on Windows)
        ntotal = getattr(idx, "ntotal", 0)
        if ntotal <= 0 or top_k <= 0:
            return []
        k = min(int(top_k), int(ntotal))

        D, I = idx.search(qvec.astype(np.float32), k)
        return list(zip(I[0].tolist(), D[0].tolist()))

    def fetch_meta(self, kind: IndexKind, vec_ids: Iterable[int]) -> List[Dict[str, Any]]:
        ids = list(vec_ids)
        if not ids: return []
        qmarks = ",".join("?" for _ in ids)
        sql = f"SELECT vec_id, file_id, page, char_start, char_end, heading_path, text FROM vectors WHERE kind=? AND vec_id IN ({qmarks})"
        with sqlite3.connect(self.db_path) as con:
            cur = con.execute(sql, (kind, *ids))
            out = []
            for vec_id, file_id, page, c0, c1, hp, tx in cur.fetchall():
                out.append({
                    "vec_id": int(vec_id), "file_id": file_id, "page": int(page),
                    "char_start": None if c0 is None or c0 < 0 else int(c0),
                    "char_end": None if c1 is None or c1 < 0 else int(c1),
                    "heading_path": hp or "", "text": tx or "",
                })
            return out

    def _count_db_rows(self, kind: IndexKind) -> int:
        with sqlite3.connect(self.db_path) as con:
            (n,) = con.execute("SELECT COUNT(*) FROM vectors WHERE kind=?", (kind,)).fetchone()
            return int(n)

    def stats(self) -> Dict[str, Any]:
        out = {}
        for kind in ("hot", "warm"):
            idx = self._load_idx(kind)
            p = self.paths[kind]
            out[kind] = {
                "path": str(p),
                "exists": p.exists(),
                "ntotal": getattr(idx, "ntotal", 0),
                "db_rows": self._count_db_rows(kind),
            }
        out["db_path"] = str(self.db_path)
        return out
