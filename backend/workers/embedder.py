# backend/workers/embedder.py
from __future__ import annotations
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

_model = None

class Embedder:
    def __init__(self, model_dir: str | Path):
        self.model = SentenceTransformer(str(model_dir))

    def encode(self, texts, batch_size: int = 192, convert_to_numpy: bool = True, show_progress_bar: bool = False, **kwargs):
        arr = self.model.encode(texts, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=show_progress_bar, **kwargs)
        return np.asarray(arr, dtype=np.float32)

def get_embedder(model_dir: str | Path) -> Embedder:
    global _model
    if _model is None:
        _model = Embedder(model_dir)
    return _model
