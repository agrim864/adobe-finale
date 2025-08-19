# backend/workers/headings.py
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

# ONNX is optional; we fall back if it's not present or model path isn't set.
try:
    import onnxruntime as ort  # type: ignore
except Exception:  # pragma: no cover
    ort = None  # type: ignore


class HeadingDetector:
    """
    Lightweight wrapper. If an ONNX model path is provided + onnxruntime is available,
    we run it; otherwise we fall back to a heuristic stub.
    """

    def __init__(self, model_path: Optional[Path] = None) -> None:
        self.model_path = Path(model_path) if model_path else None
        self.session: Optional["ort.InferenceSession"] = None

        if self.model_path and ort:
            try:
                so = ort.SessionOptions()
                so.intra_op_num_threads = int(os.environ.get("ORT_INTRA_OP_THREADS", "1"))
                so.inter_op_num_threads = int(os.environ.get("ORT_INTER_OP_THREADS", "1"))
                providers = ["CPUExecutionProvider"]
                self.session = ort.InferenceSession(str(self.model_path), so, providers=providers)
            except Exception:
                # hard fallback to stub
                self.session = None

    def detect(self, text: str) -> List[Dict[str, Any]]:
        if not text:
            return []
        # If no session, use heuristic.
        if self.session is None:
            return self._stub(text)

        # -----
        # NOTE: This block assumes your ONNX model takes a list of lines and returns
        # heading scores per line. Adapt input/output names to your model.
        # We keep this generic so you can plug your model without changing the app.
        # -----
        try:
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            if not lines:
                return []

            # Minimal numeric encoding (toy). Replace with your tokenizer/featurizer.
            # For a real model you’d implement proper tokenization here.
            # We encode each line length and “is upper” as a dumb feature:
            import numpy as np  # local import to avoid hard dependency elsewhere

            feats = []
            for ln in lines:
                is_upper = 1.0 if (ln.isupper() and any(c.isalpha() for c in ln)) else 0.0
                feats.append([min(len(ln), 512) / 512.0, is_upper])

            x = np.asarray(feats, dtype="float32")[None, ...]  # shape (1, T, 2)

            # Guess common names; change to your actual model IO names as needed:
            inputs = {self.session.get_inputs()[0].name: x}
            outputs = self.session.run(None, inputs)
            # Assume outputs[0] = scores per line (T,), higher => heading
            scores = outputs[0].reshape(-1).tolist()

            out: List[Dict[str, Any]] = []
            for ln, s in zip(lines, scores):
                if s >= 0.5:
                    level = 1 if (ln.isupper() or s > 0.8) else 2
                    out.append({"level": level, "text": ln, "score": float(s)})
            return out
        except Exception:
            # If anything goes wrong, use stub so ingestion never fails
            return self._stub(text)

    @staticmethod
    def _stub(text: str) -> List[Dict[str, Any]]:
        heads: List[Dict[str, Any]] = []
        for line in text.splitlines():
            s = line.strip()
            if not s:
                continue
            if s.isupper() and any(c.isalpha() for c in s):
                heads.append({"level": 1, "text": s})
            elif "." in s[:6] and any(ch.isdigit() for ch in s[:2]):
                heads.append({"level": 2, "text": s})
        return heads
