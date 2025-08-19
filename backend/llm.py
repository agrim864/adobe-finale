# backend/llm.py
from __future__ import annotations
from typing import Iterable, List, Dict
import json
from llama_cpp import Llama
from backend.config import get_settings

_settings = get_settings()
_llm: Llama | None = None

def get_llm() -> Llama:
    global _llm
    if _llm is None:
        _llm = Llama(
            model_path=str(_settings.llama_gguf_path),
            n_threads=8,
            n_batch=1024,
            use_mmap=True,
            use_mlock=True,
            verbose=False,
        )
    return _llm

def build_context(passages: List[Dict]) -> str:
    # passages: list of {"doc": "...hash...", "page": int, "text": "..."}
    lines = []
    for p in passages:
        cite = f"[{p['doc']}:{p['page']}]"
        # keep context compact; the model is small
        chunk = p["text"].strip().replace("\n", " ")
        lines.append(f"{cite} {chunk}")
    return "\n".join(lines[:_settings.top_k])

def build_prompt(question: str, passages: List[Dict]) -> List[Dict]:
    sys = (
        "You are a careful analyst. Use only the provided context.\n"
        "Cite sources like [doc:page]. If information is not in the context, say “insufficient evidence.”"
    )
    ctx = build_context(passages)
    user = f"Question:\n{question}\n\nContext:\n{ctx}\n\nAnswer:"
    return [
        {"role": "system", "content": sys},
        {"role": "user", "content": user},
    ]

def generate_answer(question: str, passages: List[Dict]) -> Dict:
    llm = get_llm()
    msgs = build_prompt(question, passages)
    out = llm.create_chat_completion(
        messages=msgs,
        temperature=0.1,
        top_p=0.9,
        max_tokens=640,
        stream=False,
    )
    text = out["choices"][0]["message"]["content"]
    return {"answer": text}

def stream_answer(question: str, passages: List[Dict]) -> Iterable[str]:
    llm = get_llm()
    msgs = build_prompt(question, passages)
    stream = llm.create_chat_completion(
        messages=msgs,
        temperature=0.1,
        top_p=0.9,
        max_tokens=640,
        stream=True,
    )
    # SSE format: "data: <json>\n\n"
    for chunk in stream:
        delta = chunk["choices"][0].get("delta", {}).get("content", "")
        if delta:
            yield f"data: {json.dumps({'token': delta})}\n\n"
    # end event
    yield "event: done\ndata: {}\n\n"
