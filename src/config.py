"""Все гиперпараметры и пути проекта. Значения можно переопределить переменными окружения."""
import os
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# --- пути -------------------------------------------------------------------
DATA_DIR = ROOT / "data"                                   # сюда кладутся исходные документы + metadata.csv
RAW_DIR = Path(os.getenv("RAG_RAW_DIR", ROOT / "static" / "raw"))      # неизменяемое хранилище оригиналов
STORAGE_DIR = Path(os.getenv("RAG_STORAGE_DIR", ROOT / "storage"))     # SQLite + Chroma + логи
DB_PATH = STORAGE_DIR / "meta.sqlite3"
CHROMA_DIR = STORAGE_DIR / "chroma"
QUARANTINE_LOG = STORAGE_DIR / "quarantine.jsonl"
RULES_PATH = Path(os.getenv("RAG_RULES_PATH", ROOT / "rules.json"))
GOLDEN_SET_PATH = ROOT / "golden_set.json"

# --- воспроизводимость ------------------------------------------------------
SEED = 42

# --- эмбеддинги -------------------------------------------------------------
# e5   : sentence-transformers, мультиязычная модель (основной режим)
# hash : детерминированные хэш-векторы, только для автотестов без интернета
EMBED_BACKEND = os.getenv("EMBED_BACKEND", "e5")
EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")

# --- чанкинг (в словах; см. README, раздел «Гиперпараметры») -----------------
CHUNK_SIZE_WORDS = int(os.getenv("CHUNK_SIZE_WORDS", 150))
CHUNK_OVERLAP_WORDS = int(os.getenv("CHUNK_OVERLAP_WORDS", 30))   # 20 %

# --- поиск ------------------------------------------------------------------
TOP_K_CANDIDATES = int(os.getenv("TOP_K_CANDIDATES", 100))   # сколько кандидатов берём из каждого поиска
TOP_K_FINAL = int(os.getenv("TOP_K_FINAL", 5))               # сколько чанков отдаём в LLM
RRF_K = 60
USE_BM25 = os.getenv("USE_BM25", "1") == "1"
USE_RERANKER = os.getenv("USE_RERANKER", "1") == "1"
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
# Пороги «данных недостаточно». 0 / None = выключено. Подбираются скриптом src/evaluate.py.
MIN_DENSE_SCORE = float(os.getenv("MIN_DENSE_SCORE", 0.0))
_min_rerank = os.getenv("MIN_RERANK_SCORE", "")
MIN_RERANK_SCORE = float(_min_rerank) if _min_rerank else None

# --- генерация --------------------------------------------------------------
# llm        : любой OpenAI-совместимый API (OpenAI, Ollama, LM Studio, vLLM, YandexGPT-прокси и т.п.)
# extractive : без LLM, ответ собирается из лучших предложений (для тестов и запуска без ключа)
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
LLM_BACKEND = os.getenv("LLM_BACKEND") or ("llm" if (LLM_API_KEY or LLM_BASE_URL) else "extractive")

FALLBACK_MESSAGE = "Данных недостаточно"


def set_seed(seed: int = SEED) -> None:
    """Фиксирует seed во всех библиотеках, которые могут быть установлены."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass
