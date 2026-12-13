"""Слой 4: поиск. Dense (Chroma, косинус) + BM25 (своя реализация) -> RRF (своя реализация) -> reranker.

Вариант 1 (гибридный поиск + RRF) и вариант 2 (cross-encoder реранкер) из блока 6.
"""
import logging
import math
from collections import Counter
from dataclasses import dataclass, field

from . import config
from .indexer import KnowledgeBase
from .textutil import tokenize

log = logging.getLogger("rag.retriever")


@dataclass
class Hit:
    chunk_id: str
    text: str
    doc_id: str
    filename: str
    stored_name: str
    rel_path: str
    page: int
    dense_score: float | None = None
    dense_rank: int | None = None
    bm25_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    meta: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- BM25 (Okapi), своя реализация
class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = docs
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avgdl = (sum(self.len) / len(docs)) if docs else 0.0
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for tf, dl in zip(self.tf, self.len):
            s = 0.0
            for t in set(query):
                f = tf.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1)))
            out.append(s)
        return out


# ----------------------------------------------------------------------------- RRF, своя реализация
def rrf(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal Rank Fusion: score(d) = sum_i 1 / (k + rank_i(d)), rank начинается с 1."""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + 1.0 / (k + rank)
    return fused


class Retriever:
    def __init__(self, kb: KnowledgeBase):
        self.kb = kb
        self._bm25_cache: tuple | None = None
        self._reranker = None
        self._reranker_failed = False

    # --- BM25 строится по чанкам разрешённых документов и кэшируется
    def _bm25_index(self, doc_ids: list[str]):
        key = (tuple(sorted(doc_ids)), self.kb.count())
        if self._bm25_cache and self._bm25_cache[0] == key:
            return self._bm25_cache[1]
        data = self.kb.col.get(where={"doc_id": {"$in": doc_ids}}, include=["documents", "metadatas"])
        index = (BM25([tokenize(t) for t in data["documents"]]), data["ids"], data["documents"], data["metadatas"])
        self._bm25_cache = (key, index)
        return index

    def _load_reranker(self):
        if self._reranker is None and not self._reranker_failed:
            try:
                from sentence_transformers import CrossEncoder
                self._reranker = CrossEncoder(config.RERANK_MODEL, max_length=512)
            except Exception as e:                       # нет модели/интернета — работаем без реранкера
                log.warning("Реранкер недоступен (%s) — продолжаем без него", e)
                self._reranker_failed = True
        return self._reranker

    @staticmethod
    def _to_hit(cid: str, text: str, meta: dict) -> Hit:
        return Hit(chunk_id=cid, text=text, doc_id=meta["doc_id"], filename=meta["filename"],
                   stored_name=meta["stored_name"], rel_path=meta.get("rel_path", meta["filename"]),
                   page=int(meta["page"]), meta=meta)

    def retrieve(self, query: str, allowed_doc_ids: list[str], top_k: int | None = None,
                 use_bm25: bool | None = None, use_rerank: bool | None = None) -> list[Hit]:
        top_k = top_k or config.TOP_K_FINAL
        use_bm25 = config.USE_BM25 if use_bm25 is None else use_bm25
        use_rerank = config.USE_RERANKER if use_rerank is None else use_rerank
        if not allowed_doc_ids or self.kb.count() == 0:
            return []

        hits: dict[str, Hit] = {}

        # 1) dense-поиск с pre-filter по метаданным (список разрешённых документов)
        qv = self.kb.embedder.embed_query(query)
        n = min(config.TOP_K_CANDIDATES, self.kb.count())
        res = self.kb.col.query(query_embeddings=[qv.tolist()], n_results=n,
                                where={"doc_id": {"$in": allowed_doc_ids}},
                                include=["documents", "metadatas", "distances"])
        dense_ids = []
        for rank, (cid, doc, meta, dist) in enumerate(
                zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]), start=1):
            h = hits.setdefault(cid, self._to_hit(cid, doc, meta))
            h.dense_score, h.dense_rank = 1.0 - float(dist), rank
            dense_ids.append(cid)

        # 2) лексический BM25 по тем же разрешённым документам
        rankings = [dense_ids]
        if use_bm25:
            bm25, ids, docs, metas = self._bm25_index(allowed_doc_ids)
            scores = bm25.scores(tokenize(query))
            order = sorted(range(len(ids)), key=lambda i: scores[i], reverse=True)
            order = [i for i in order if scores[i] > 0][:config.TOP_K_CANDIDATES]
            bm_ids = []
            for rank, i in enumerate(order, start=1):
                h = hits.setdefault(ids[i], self._to_hit(ids[i], docs[i], metas[i]))
                h.bm25_rank = rank
                bm_ids.append(ids[i])
            rankings.append(bm_ids)

        # 3) слияние рангов RRF
        fused = rrf(rankings, config.RRF_K)
        for cid, score in fused.items():
            hits[cid].rrf_score = score
        ordered = sorted(hits.values(), key=lambda h: h.rrf_score, reverse=True)

        # 4) реранкинг cross-encoder'ом топ-N кандидатов
        if use_rerank:
            ce = self._load_reranker()
            if ce is not None:
                cand = ordered[:config.TOP_K_CANDIDATES]
                scores = ce.predict([(query, h.text) for h in cand], batch_size=16, show_progress_bar=False)
                for h, s in zip(cand, scores):
                    h.rerank_score = float(s)
                ordered = sorted(cand, key=lambda h: h.rerank_score, reverse=True)
        return ordered[:top_k]
