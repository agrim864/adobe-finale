import os

# Force a plain-file cache (no symlinks) *before* imports
os.environ.setdefault("HF_HOME", r"C:\local-llm-project\models\hf-cache")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", os.environ["HF_HOME"])
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer, CrossEncoder

CACHE = os.environ["HF_HOME"]
EMB = "BAAI/bge-small-en-v1.5"
RERANK = "BAAI/bge-reranker-base"

mirror_root = os.path.join(CACHE, "mirrors")
os.makedirs(mirror_root, exist_ok=True)

print(f"Using HF cache: {CACHE}")

# Download snapshots into regular dirs (no symlinks)
emb_dir = snapshot_download(
    repo_id=EMB,
    cache_dir=CACHE,
    local_dir=os.path.join(mirror_root, "bge-small-en-v1.5"),
    local_dir_use_symlinks=False,
)
rerank_dir = snapshot_download(
    repo_id=RERANK,
    cache_dir=CACHE,
    local_dir=os.path.join(mirror_root, "bge-reranker-base"),
    local_dir_use_symlinks=False,
)

# Warm load directly from those dirs
emb = SentenceTransformer(emb_dir)
print("Embedding dim:", emb.get_sentence_embedding_dimension())

reranker = CrossEncoder(rerank_dir)
print("Reranker test:", float(reranker.predict([('hello world','hi there')])[0]))
print("All good.")
