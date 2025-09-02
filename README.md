# Local LLM Project — Readers Workspace (Full-Stack RAG, Offline-first)

This repo is a complete **local** PDF analysis & Q\&A system built around:

* **FastAPI** backend (uploads → ingest → embeddings → FAISS HNSW retrieval → Llama.cpp generation),
* **React + Vite + Tailwind v4** frontend (uploads, live ingest progress via WS, viewer panes, insights),
* **Offline-first** model workflow (GGUF + mirrored Hugging Face cache).

It’s designed to work on **Windows (PowerShell)** for local dev and **Docker** for easy, reproducible runs. Everything below is tuned for low-temp, reproducible, citation-first outputs.

---

## Table of contents

* [1) What you get](#1-what-you-get)
* [2) Models & settings](#2-models--settings)
* [3) Project layout](#3-project-layout)
* [4) Quickstart](#4-quickstart)

  * [A. Docker (recommended)](#a-docker-recommended)
  * [B. Local dev (Windows + venv + Vite)](#b-local-dev-windows--venv--vite)
* [5) Offline mode & model caching](#5-offline-mode--model-caching)
* [6) Configuration (backend/config.py + env)](#6-configuration-backendconfigpy--env)
* [7) Ingestion & indexing pipeline](#7-ingestion--indexing-pipeline)
* [8) API reference](#8-api-reference)
* [9) Frontend](#9-frontend)
* [10) Tuning & performance](#10-tuning--performance)
* [11) Troubleshooting & gotchas](#11-troubleshooting--gotchas)
* [12) Useful CLI snippets](#12-useful-cli-snippets)
* [13) Roadmap](#13-roadmap)
* [14) License](#14-license)

---

## 1) What you get

* **Upload PDFs** → backend assigns a **content-hash ID** and streams **WebSocket progress** as each page is processed.
* **Early interactivity**: “hot” index covers early pages + TOC first; the rest builds in background (“warm”).
* **Retrieval** via **SentenceTransformers (BGE-small)** → **FAISS HNSW**; optional **BAAI reranker**.
* **Grounded Q\&A** with **Llama.cpp** (Llama-3-8B-Instruct, Q5\_K\_M), deterministic, with inline **\[S#]** citations.
* **Insights endpoint** for keypoints / definitions / claims / actions / contradictions — all **strictly cited**.
* **Offline-first**: mirror all HF assets once, then set env flags to force offline usage.
* **Frontend** viewer panes: PDF preview image, text spans/heading overlay, TOC, insights panel.

---

## 2) Models & settings

**Generator LLM**

* **Meta Llama-3-8B-Instruct Q5\_K\_M** (`.gguf` via llama.cpp)
* Disk \~**6–7 GB**, RAM during use \~**10–12 GB**
* llama.cpp runtime knobs (typical):

  * `n_threads=8`, `n_batch=768–1024`, `temperature=0.0–0.2`, `max_new_tokens=512–768`

**Embeddings / Reranker**

* **Embeddings**: `BAAI/bge-small-en-v1.5` (\~110 MB), **dimension=384** (downloaded / mirrored)
* **Reranker (optional)**: `BAAI/bge-reranker-base` (\~400 MB)
* **Index**: **FAISS HNSW** (`M=32, efConstruction=128, efSearch=64`)

---

## 3) Project layout

```
backend/
  app.py
  config.py
  workers/
    ingest.py        # orchestrates fast hot path + background warm path
    embedder.py      # wraps SentenceTransformers + optional reranker
    indexer.py       # owns FAISS HNSW hot & warm + metadata
  indices/
    faiss_hot/
    faiss_warm/
  storage/
    docs/            # raw PDFs by content hash
    pages/           # per-page JSON + PNG artifacts

frontend/
  index.html
  vite.config.mts
  tsconfig.json
  package.json
  src/
    index.css        # @import "tailwindcss";
    main.tsx
    App.tsx
    components/
      Uploader.tsx
      Buckets.tsx
      PdfPane.tsx
      TranscriptPane.tsx
      InsightsPanel.tsx
    lib/
      api.ts

models/
  llama3-8b/
    Meta-Llama-3-8B-Instruct-Q5_K_M.gguf
  bge-small-en-v1.5/
  bge-reranker-base/    # optional reranker
  hf-cache/             # mirrored HF cache root (if you use it)
```

> **Note**: We keep weights under top-level `models/` (not `backend/models/`). The backend reads paths from config/env.

---

## 4) Quickstart

### A. Docker (recommended)

1. **Prereqs**

* Docker Desktop running (Windows/macOS) with the Linux engine enabled.

2. **Build & run**

```powershell
cd C:\local-llm-project
docker compose up --build
```

* Frontend will be available via the port mapped in your `docker-compose.yml`
  (commonly `http://localhost:5173` mapped to container `:80`).
* Backend lives at `http://localhost:8000` (health at `/api/health`, docs at `/docs`).

3. **Images / compose notes**

* Frontend image is multi-stage: build with Node → serve via **nginx**.
* nginx proxies `/api` and WS traffic to backend; the shipped `nginx.conf` handles both HTTP & WebSockets.
* Backend image is Python 3.11-slim with minimal system deps (git/build-essential for a few wheels).

4. **Persisting data**

* Indices and storage directories (`backend/indices/*`, `backend/storage/*`) are bind-mounted in the compose file (so rebuilding images won’t wipe your data).

5. **Logs**

```powershell
docker compose logs -f backend
docker compose logs -f frontend
```

### B. Local dev (Windows + venv + Vite)

1. **Python**

* **Python 3.10+** (3.11 recommended)
* Create and activate venv:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. **Install backend deps**

> On Windows you can install everything from `requirements.txt`.
> If you run inside Linux (Docker), we gate Windows-only deps via env markers (see Troubleshooting).

```powershell
pip install -r requirements.txt
```

3. **Node**

* Node **22.12.0**

```powershell
cd frontend
npm ci
```

4. **Vite dev server**

* For dev, set the frontend base URL:

```powershell
# from repo root
Set-Content "frontend/.env.local" 'VITE_API_BASE=http://127.0.0.1:8000'
cd frontend
npm run dev
# → http://localhost:5173
```

5. **Backend dev server**

```powershell
$env:WATCHFILES_IGNORE='^watch_.*\.py$|\.pdf$'
uvicorn --reload backend.app:app
# → http://127.0.0.1:8000 (docs at /docs)
```

---

## 5) Offline mode & model caching

### One-time mirror / warm-load (online once)

```powershell
$env:HF_HOME="C:\local-llm-project\models\hf-cache"
$env:HUGGINGFACE_HUB_CACHE=$env:HF_HOME
python .\backend\workers\cache_hf_models.py
# Downloads, mirrors, and verifies:
#  - BAAI/bge-small-en-v1.5
#  - BAAI/bge-reranker-base (optional)
# Prints "Embedding dim: 384" etc. on success.
```

### Force offline (shell)

```powershell
$env:HF_HOME="C:\local-llm-project\models\hf-cache"
$env:HUGGINGFACE_HUB_CACHE=$env:HF_HOME
$env:SENTENCE_TRANSFORMERS_HOME=$env:HF_HOME
$env:HF_HUB_OFFLINE="1"
$env:TRANSFORMERS_OFFLINE="1"
```

### Persist offline flags (User env)

```powershell
[Environment]::SetEnvironmentVariable("HF_HOME",$env:HF_HOME,"User")
[Environment]::SetEnvironmentVariable("HUGGINGFACE_HUB_CACHE",$env:HF_HOME,"User")
[Environment]::SetEnvironmentVariable("SENTENCE_TRANSFORMERS_HOME",$env:HF_HOME,"User")
[Environment]::SetEnvironmentVariable("HF_HUB_OFFLINE","1","User")
[Environment]::SetEnvironmentVariable("TRANSFORMERS_OFFLINE","1","User")
```

### Verify (no internet)

```powershell
python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
e=SentenceTransformer(r'C:\local-llm-project\models\hf-cache\mirrors\bge-small-en-v1.5'); \
r=CrossEncoder(r'C:\local-llm-project\models\hf-cache\mirrors\bge-reranker-base'); \
print('OK:', e.get_sentence_embedding_dimension())"
# Output: OK: 384
```

> **Windows symlink note**: If you hit WinError 1314, set once:
>
> ```powershell
> $env:HF_HUB_DISABLE_SYMLINKS="1"
> $env:HF_HUB_DISABLE_SYMLINKS_WARNING="1"
> ```

Place your **GGUF** here (or point to it via env):

```
models\llama3-8b\Meta-Llama-3-8B-Instruct-Q5_K_M.gguf
```

---

## 6) Configuration (backend/config.py + env)

Centralized via **Pydantic BaseSettings** (prefix **`RAG_`**). `ensure_dirs()` creates folders on import.

**Paths (defaults)**

* `RAG_LLAMA_GGUF_PATH` → `backend/models/Meta-Llama-3-8B-Instruct-Q5_K_M.gguf` (or your top-level `models/...` path)
* `RAG_EMBED_MODEL_DIR` → `C:\local-llm-project\models\hf-cache\mirrors\bge-small-en-v1.5`
* `RAG_RERANKER_MODEL_DIR` → `C:\local-llm-project\models\hf-cache\mirrors\bge-reranker-base`
* `RAG_INDICES_HOT_DIR` → `backend/indices/faiss_hot`
* `RAG_INDICES_WARM_DIR` → `backend/indices/faiss_warm`
* `RAG_STORAGE_DOCS_DIR` → `backend/storage/docs`
* `RAG_STORAGE_PAGES_DIR` → `backend/storage/pages`

**Knobs**

* `RAG_CHUNK_SIZE` (**1000**), `RAG_CHUNK_OVERLAP` (**160**)
* `RAG_TOP_K` (**10**), `RAG_RERANK_TOP_K` (**5**)
* `RAG_HOT_FIRST_PAGES_PER_PDF` (**3**)
* `RAG_PNG_DPI` (**150**)
* `RAG_PROCESS_POOL_SIZE` (**8**)

**Quick check**

```powershell
python -c "from backend.config import get_settings as g; s=g(); \
print(s.llama_gguf_path); print(s.embed_model_dir); print(s.reranker_model_dir); \
print(s.indices_hot_dir); print(s.storage_docs_dir); print(s.chunk_size, s.chunk_overlap)"
```

---

## 7) Ingestion & indexing pipeline

**Hot path (interactive)**

* Open PDF with **PyMuPDF**, process first **N** pages (`hot_first_pages_per_pdf=3`) + TOC-like pages (heuristics: “Table of Contents” / dotted leaders `...... 1`).
* For each page:

  * Extract text + page dims (JSON)
  * Heading detection via ONNX (if provided) or a fallback (ALL-CAPS / “1.2 Title” patterns)
  * Save **JSON** → `backend/storage/pages/<file_id>/<n>.json`
  * Save **PNG** preview → `.../<n>.png` at `png_dpi` (fitz pixmap)
  * Chunk text (`chunk_size` / `chunk_overlap`)
  * Batch-embed with BGE-small (`convert_to_numpy=True`)
  * L2-normalize, **HNSW add** to **hot** FAISS; persist & append metadata row per vector
* WebSocket emits: `queued → start → page_extracted → page_preview → embedded → done_hot`

**Warm path (background)**

* Remaining pages → `ProcessPoolExecutor(size=8)`
* Same extraction/encode/write pipeline, but to the **warm** FAISS index
* Errors surface as `warm_error` events
* Final `done` event at completion

**Metadata**

* Each vector has: `file_id`, `page`, `char_range`, `heading_path`, `raw_text`
* Backed by JSONL/SQLite in `backend/indices/faiss_hot/` (and warm analog)

---

## 8) API reference

> Base URL: `http://127.0.0.1:8000`
> OpenAPI: `/docs` (Swagger), `/redoc`

### Health

* `GET /api/health` → `{"ok": true}`

### Upload & ingest

* `POST /api/upload` (multipart, `files[]`)

  * Streams each file to temp, computes **SHA-256** content hash → if seen, mark `cached=true`, else move to `storage/docs/<hash>.pdf`
  * Returns `{ file_ids: [ "<hash>", ... ] }`

* `WS /api/ws/ingest?file_id=<hash>`

  * Server → **progress events**:

  ```json
  {"event":"queued|start|page_extracted|page_preview|embedded|done_hot|warm_error|done", "page": 1, "total_pages": 10, "detail":"..."}
  ```

### Read/view

* `GET /api/pdf/{doc}/meta`
  → `{ title, page_count, outline? }`

* `GET /api/pdf/{doc}/page/{n}/spans`
  → list of `{ text, bbox, font, size, heading_level }`

* `GET /api/pdf/{doc}/page/{n}/image`
  → PNG bytes at `png_dpi`

* `GET /api/pdf/{doc}/toc`
  → `[{ title, level, page, children: [...] }]`

### Retrieval

* `POST /api/search`
  Body: `{ q: string, top_k?: number, rerank_top_k?: number }`
  → Top hits from **hot + warm** FAISS (optional rerank)

* `POST /api/related`
  Body: `{ text: string, scope: "current"|"all", doc?: string, page?: number, k?: number }`
  → Related passages with snippet + `{doc,page,heading_path,char_range,score}`

* `POST /api/query` (SSE optional)
  Body: `{ query_text, scope: "current"|"all", doc?, top_k?, stream? }`
  Pipeline: retrieve → scope filter → **compact \[S1..] blocks** → **prompt** with “use only Context; always cite \[S#]; say ‘I don’t know’ if not present.”

  * **Streaming**: `text/event-stream` with `event: token` → `{"token":"…"}` and final `event: done`
  * **503 fallback** (no LLM): `{ sources, context_preview, notice }`

### Insights

* `POST /api/insights`
  Body:

  ```json
  {
    "text": "…",
    "mode": "keypoints|definitions|claims|actions|contradictions",
    "scope": "current|all",
    "doc": "optional when scope=current",
    "page": 6,
    "top_k": 12
  }
  ```

  * Non-contradiction: returns bullets + `sources[]` + `context_preview`
  * Contradictions: returns `contradictions{}` + list of `{doc,page,snippet,why,cite}`
  * All items include **strict citations** like `[doc:page]`
  * Graceful outputs even if LLM missing (heuristics)

---

## 9) Frontend

* **Vite + React + Tailwind v4**

  * Tailwind v4 via `@tailwindcss/vite` plugin in `vite.config.mts`
  * `src/index.css` contains only `@import "tailwindcss";`
* **Dev**: `npm run dev` → `http://localhost:5173`
* **Build**: `npm run build` (TypeScript build + Vite build)
* **Preview**: `npm run preview`
* **API base**:

  * **Dev**: set `VITE_API_BASE=http://127.0.0.1:8000` in `frontend/.env.local`
  * **Docker/production**: nginx **proxies `/api`**, so the app can call relative `/api/...`

**Key components**

* `Uploader.tsx` — multi-PDF upload with status
* `Buckets.tsx` — file grouping/overview (if present)
* `PdfPane.tsx` — page image + spans overlay
* `TranscriptPane.tsx` — text view
* `InsightsPanel.tsx` — calls `/api/insights` with modes
* `lib/api.ts` — small wrapper around fetch/SSE/WS

---

## 10) Tuning & performance

**Llama.cpp**

* `n_threads`: start with **physical cores**; tune up to available cores
* `n_batch`: **768–1024** helps throughput; keep temperature **0.0–0.2** for determinism
* Windows: use `use_mmap=False`, `use_mlock=False` if you hit memory mapping issues

**FAISS HNSW**

* Build: `M=32`, `efConstruction=128` (good balance of build time vs recall)
* Query: `efSearch=64` (raise for higher recall with more latency)

**Retrieval**

* Keep vectors **L2-normalized** (already handled)
* Increase `top_k` and enable reranker for precision-sensitive queries

---

## 11) Troubleshooting & gotchas

### Docker build: Windows-only wheels on Linux

* **Error**: `No matching distribution found for pywin32==311`
  **Fix**: gate Windows-only deps in `requirements.txt`:

  ```text
  pywin32==311 ; platform_system == "Windows"
  pyreadline3==3.5.4 ; platform_system == "Windows"
  ```

### Docker build: Vite/TypeScript fails with TS6133 (`'React' is declared but its value is never read`)

* New JSX transform doesn’t require `import React from 'react'`.
  **Fix**: remove unused `import React` lines **or** set `noUnusedLocals: false` in `tsconfig.json`.
  The simplest: **delete** `import React from 'react'` from `src/App.tsx` (and similar files).

### Docker build: git / build tools missing

* If `pip` needs to compile wheels or install from a git URL:

  * Ensure Dockerfile has:

    ```dockerfile
    RUN apt-get update && apt-get install -y --no-install-recommends \
        git build-essential && rm -rf /var/lib/apt/lists/*
    ```

### nginx config missing

* If image build fails at `COPY nginx.conf ...` make sure `frontend/nginx.conf` exists.
  **Example config** (works for API + WS):

  ```nginx
  server {
    listen 80;
    server_name _;
    root   /usr/share/nginx/html;
    index  index.html;

    # SPA fallback
    location / {
      try_files $uri /index.html;
    }

    # API proxy
    location /api/ {
      proxy_pass         http://backend:8000;
      proxy_http_version 1.1;
      proxy_set_header   Upgrade $http_upgrade;
      proxy_set_header   Connection "upgrade";
      proxy_set_header   Host $host;
    }

    # WebSocket path(s)
    location /api/ws/ {
      proxy_pass         http://backend:8000;
      proxy_http_version 1.1;
      proxy_set_header   Upgrade $http_upgrade;
      proxy_set_header   Connection "upgrade";
      proxy_set_header   Host $host;
    }
  }
  ```

### Vite runtime error: context/store

* If you copied `store.ts(x)` and see syntax/JSX errors around `<Ctx.Provider value={{ ... }}>`, ensure:

  * File extension matches content (`.tsx` for JSX),
  * `tsconfig.json` has `"jsx": "react-jsx"` and includes the file in `include`.

### HuggingFace cache on Windows

* If HF warns about symlinks, set:

  ```powershell
  $env:HF_HUB_DISABLE_SYMLINKS="1"
  $env:HF_HUB_DISABLE_SYMLINKS_WARNING="1"
  ```

---

## 12) Useful CLI snippets

**Health**

```powershell
curl.exe http://127.0.0.1:8000/api/health
# {"ok": true}
```

**Create two tiny PDFs**

```powershell
python -c "import fitz, pathlib; r=pathlib.Path(r'C:\local-llm-project'); \
d=fitz.open(); p=d.new_page(); p.insert_text((72,72),'Hello A\nTABLE OF CONTENTS\n1. Intro ...... 1'); d.save(r/'a.pdf'); \
d=fitz.open(); p=d.new_page(); p.insert_text((72,72),'Hello B\nCONTENTS\n1. Start ...... 1'); d.save(r/'b.pdf')"
```

**Upload both**

```powershell
curl.exe -F "files=@C:/local-llm-project/a.pdf;type=application/pdf" `
         -F "files=@C:/local-llm-project/b.pdf;type=application/pdf" `
         http://127.0.0.1:8000/api/upload
```

**Watch ingest via WS**
Use the UI, or a small Python one-liner/`watch_*.py` helper to print WS events.

**Verify artifacts**

```powershell
# $ID from upload response
Get-ChildItem "backend\storage\pages\$ID\"
Get-Content -Raw "backend\storage\pages\$ID\1.json"
```

**Search**

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/search" `
  -Method Post -ContentType "application/json" `
  -Body (@{ q = "contents"; top_k = 5; rerank_top_k = 3 } | ConvertTo-Json -Compress)
```

**PDF Read APIs**

```powershell
# Meta
Invoke-RestMethod http://127.0.0.1:8000/api/pdf/$ID/meta

# Spans JSON
Invoke-RestMethod http://127.0.0.1:8000/api/pdf/$ID/page/1/spans | ConvertTo-Json -Depth 5

# Preview image
Invoke-WebRequest http://127.0.0.1:8000/api/pdf/$ID/page/1/image -OutFile test.png

# TOC
Invoke-RestMethod http://127.0.0.1:8000/api/pdf/$ID/toc | ConvertTo-Json -Depth 5
```

**Insights examples**

```powershell
$BASE="http://127.0.0.1:8000"; $ID="<file_id>"

# Keypoints
$payload=@{text="Agile Tester foundation overview";mode="keypoints";scope="current";doc=$ID;page=6;top_k=8}|ConvertTo-Json -Compress
Invoke-WebRequest "$BASE/api/insights" -Method Post -ContentType "application/json" -Body $payload | % Content

# Contradictions
$payload=@{text="Copying this document is prohibited.";mode="contradictions";scope="current";doc=$ID;page=1;top_k=24}|ConvertTo-Json -Compress
Invoke-WebRequest "$BASE/api/insights" -Method Post -ContentType "application/json" -Body $payload | % Content
```

---

## 13) Roadmap

* Lightweight SQLite/duckdb **metadata store** with richer fields (authors, inferred sections).
* Per-doc **mini-rerank** using heading proximity + section weights.
* **Batch** /api/query with per-row citations for CSV workflows.
* **GPU** optional build (CUDA) for onnxruntime / FAISS / llama.cpp.
* Multi-tenant bucketization + auth headers.

---

## 14) License

Choose a license for your repo (e.g., MIT/Apache-2.0/Proprietary) and drop it in `LICENSE`.

---

### Appendix — Compose & Scripts (reference)

**Backend Dockerfile (essentials)**

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# System deps for some wheels and git-based packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    git build-essential && rm -rf /var/lib/apt/lists/*

# Requirements first (layer cache)
COPY requirements.txt /app/requirements.txt
RUN python -m pip install --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.txt

# Copy source
COPY backend /app/backend
EXPOSE 8000
CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"]
```

**Frontend Dockerfile (multi-stage + nginx)**

```dockerfile
# ---------- build ----------
FROM node:20-alpine AS build
WORKDIR /app
COPY frontend/package*.json ./
RUN npm ci || npm install
COPY frontend ./
RUN npm run build

# ---------- serve ----------
FROM nginx:1.27-alpine
COPY frontend/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 80
```

**nginx.conf** (see full example in Troubleshooting)

**frontend/.env.local (dev)**

```
VITE_API_BASE=http://127.0.0.1:8000
```

**Tailwind v4**

* `vite.config.mts` uses `@tailwindcss/vite`
* `src/index.css` contains just `@import "tailwindcss";`

---
