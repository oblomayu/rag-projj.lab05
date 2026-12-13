"""Слой 3: база знаний (производная структура). Chroma хранит чанк + вектор + метаданные источника.

Любое изменение оригиналов (загрузка/удаление) через KnowledgeBase автоматически пересчитывает
эмбеддинги только для затронутых документов; rebuild_all() пересобирает всю базу с нуля.
"""
import logging
from pathlib import Path

import chromadb

from . import config, security, storage
from .chunker import chunk_pages
from .embedder import get_embedder
from .parser import parse

log = logging.getLogger("rag.indexer")
COLLECTION = "chunks"


class KnowledgeBase:
    def __init__(self):
        config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        self.embedder = get_embedder()
        self.client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        self.col = self._open_collection()

    def _open_collection(self):
        sig = self.embedder.signature
        col = self.client.get_or_create_collection(
            COLLECTION, metadata={"hnsw:space": "cosine", "embedder": sig})
        stored = (col.metadata or {}).get("embedder")
        if stored != sig:
            raise RuntimeError(
                f"База построена другой моделью эмбеддингов ({stored}), а сейчас выбрана {sig}. "
                "Выполните: python -m src.ingest --rebuild")
        return col

    # ------------------------------------------------------------------ индексация
    def index_document(self, doc_id: str) -> int:
        doc = storage.get_document(doc_id)
        if not doc:
            raise KeyError(doc_id)
        self.col.delete(where={"doc_id": doc_id})                       # пересчёт: сначала убираем старые чанки
        pages = parse(config.RAW_DIR / doc["stored_name"])
        chunks = chunk_pages(pages)
        clean = []
        for c in chunks:
            hits = security.scan_text(c.text)
            if hits:                                                    # prompt injection -> карантин
                security.quarantine(doc_id, doc["filename"], c.page, c.text, hits)
                log.warning("Чанк %s стр. %s помещён в карантин: %s", doc["filename"], c.page, hits)
                continue
            clean.append(c)
        if clean:
            vectors = self.embedder.embed_passages([c.text for c in clean])
            self.col.add(
                ids=[f"{doc_id}:{c.page}:{c.index}" for c in clean],
                documents=[c.text for c in clean],
                embeddings=vectors.tolist(),
                metadatas=[{"doc_id": doc_id, "filename": doc["filename"], "stored_name": doc["stored_name"],
                            "rel_path": doc["rel_path"], "section": doc["section"] or "",
                            "page": c.page, "chunk_index": c.index} for c in clean],
            )
        storage.mark_indexed(doc_id, len(clean))
        return len(clean)

    def add_file(self, path: Path, **meta) -> tuple[str, int]:
        """Загрузка оригинала -> метаданные -> парсинг -> чанки -> эмбеддинги -> векторная БД."""
        doc_id, created = storage.add_document(Path(path), **meta)
        n = self.index_document(doc_id) if created else (storage.get_document(doc_id) or {}).get("n_chunks", 0)
        return doc_id, n

    def delete_document(self, doc_id: str) -> bool:
        self.col.delete(where={"doc_id": doc_id})
        return storage.delete_document(doc_id)

    def sync(self) -> dict:
        """Приводит индекс в соответствие с хранилищем: индексирует непроиндексированное, чистит сирот."""
        docs = {d["doc_id"]: d for d in storage.list_documents()}
        indexed_ids = {m["doc_id"] for m in self.col.get(include=["metadatas"])["metadatas"]}
        orphans = indexed_ids - docs.keys()
        for doc_id in orphans:
            self.col.delete(where={"doc_id": doc_id})
        todo = [d for d in docs.values() if not d["indexed"] or d["doc_id"] not in indexed_ids]
        for d in todo:
            if d["indexed"] and d["n_chunks"] == 0:
                continue                      # документ целиком попал в карантин — это не ошибка
            self.index_document(d["doc_id"])
        return {"reindexed": len(todo), "orphans_removed": len(orphans)}

    def rebuild_all(self) -> int:
        """Полная пересборка (смена модели эмбеддингов / параметров чанкинга)."""
        try:
            self.client.delete_collection(COLLECTION)
        except Exception:
            pass
        storage.reset_indexed()
        self.col = self._open_collection()
        total = 0
        for d in storage.list_documents():
            total += self.index_document(d["doc_id"])
        return total

    def count(self) -> int:
        return self.col.count()
