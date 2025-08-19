# backend/config.py
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    # --- Paths ---
    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[1])
    llama_gguf_path: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[1]
        / "backend"
        / "models"
        / "Meta-Llama-3-8B-Instruct-Q5_K_M.gguf"
    )

    # Local cache model dirs (adjust if yours differ)
    embed_model_dir: Path = Field(
        default=Path(r"C:\local-llm-project\models\hf-cache\mirrors\bge-small-en-v1.5")
    )
    reranker_model_dir: Path = Field(
        default=Path(r"C:\local-llm-project\models\hf-cache\mirrors\bge-reranker-base")
    )

    # Indices
    indices_root: Path = Field(default_factory=lambda: Path.cwd() / "backend" / "indices")
    indices_hot_dir: Path = Field(default_factory=lambda: Path.cwd() / "backend" / "indices" / "faiss_hot")
    indices_warm_dir: Path = Field(default_factory=lambda: Path.cwd() / "backend" / "indices" / "faiss_warm")

    # Storage
    storage_root: Path = Field(default_factory=lambda: Path.cwd() / "backend" / "storage")
    storage_docs_dir: Path = Field(default_factory=lambda: Path.cwd() / "backend" / "storage" / "docs")
    storage_pages_dir: Path = Field(default_factory=lambda: Path.cwd() / "backend" / "storage" / "pages")

    # --- Chunking / retrieval ---
    chunk_size: int = 1000
    chunk_overlap: int = 160
    top_k: int = 10
    rerank_top_k: int = 5

    # --- Headings / TOC ---
    heading_onnx_path: Optional[Path] = Path(r"C:\local-llm-project\models\heading-detector.onnx")
    heading_min_confidence: float = 0.35
    toc_scan_limit: int = 50
    toc_min_dotted_lines: int = 3

    # --- Hot-path ingest ---
    # Set to 0 to ingest ALL pages in the hot pass.
    hot_first_pages_per_pdf: int = 9999
    png_dpi: int = 150
    process_pool_size: int = 8

    # --- FAISS HNSW params ---
    hnsw_M: int = 32
    hnsw_efConstruction: int = 128
    hnsw_efSearch: int = 64

    # --- LLM (llama.cpp) knobs ---
    llama_n_threads: int = 8
    llama_n_batch: int = 1024  # drop to 768 if RAM is tight
    llama_use_mlock: bool = True
    llama_use_mmap: bool = True
    # generation defaults
    llama_temperature: float = 0.1
    llama_top_p: float = 0.9
    llama_max_tokens: int = 640

    # Create required directories on startup
    def ensure_dirs(self) -> None:
        for p in (
            self.indices_root,
            self.indices_hot_dir,
            self.indices_warm_dir,
            self.storage_root,
            self.storage_docs_dir,
            self.storage_pages_dir,
        ):
            Path(p).mkdir(parents=True, exist_ok=True)

    class Config:
        # override via env vars like RAG_TOP_K, RAG_LLAMA_N_THREADS, etc.
        env_prefix = "RAG_"
        case_sensitive = False


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    s = Settings()
    s.ensure_dirs()
    return s
