import os
import sys
import tempfile
from pathlib import Path

# Автотесты идут офлайн: хэш-эмбеддинги и extractive-генератор, отдельное временное хранилище.
_tmp = tempfile.mkdtemp(prefix="rag_tests_")
os.environ.update({
    "EMBED_BACKEND": "hash", "USE_RERANKER": "0", "LLM_BACKEND": "extractive",
    "RAG_STORAGE_DIR": _tmp, "RAG_RAW_DIR": str(Path(_tmp) / "raw"),
})
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
