"""Оркестратор: вопрос -> правила (pre-filter) -> поиск -> генерация -> post-filter -> лог."""
import re
from dataclasses import dataclass, field

from . import config, storage
from .generator import get_generator
from .indexer import KnowledgeBase
from .retriever import Hit, Retriever
from .rules_engine import RulesEngine


@dataclass
class Source:
    n: int
    filename: str
    stored_name: str
    rel_path: str
    page: int
    chunk_id: str
    snippet: str
    score: float | None = None


@dataclass
class Answer:
    text: str
    status: str                         # ok | no_data | rejected
    sources: list[Source] = field(default_factory=list)
    retrieved: list[Source] = field(default_factory=list)     # всё, что нашёл поиск (для отладки и оценки)
    rules_applied: list[str] = field(default_factory=list)
    reason: str = ""


def _hit_score(h: Hit) -> float | None:
    return h.rerank_score if h.rerank_score is not None else (h.dense_score if h.dense_score is not None else h.rrf_score)


def _to_source(n: int, h: Hit) -> Source:
    return Source(n=n, filename=h.filename, stored_name=h.stored_name, rel_path=h.rel_path, page=h.page,
                  chunk_id=h.chunk_id, snippet=h.text[:300], score=_hit_score(h))


class RAGPipeline:
    def __init__(self):
        self.kb = KnowledgeBase()
        self.retriever = Retriever(self.kb)
        self.rules = RulesEngine()
        self.generator = get_generator(self.rules.fallback_message)

    def reload_rules(self) -> None:
        self.rules.reload()
        self.generator.fallback = self.rules.fallback_message

    def ask(self, question: str, user: str = "anonymous", role: str = "employee", *, top_k: int | None = None,
            use_bm25: bool | None = None, use_rerank: bool | None = None, log: bool = True) -> Answer:
        ans = self._ask(question, role, top_k, use_bm25, use_rerank)
        if log:
            storage.log_query(
                user, role, question, ans.text, ans.status,
                {"cited": [vars(s) for s in ans.sources], "retrieved": [vars(s) for s in ans.retrieved]},
                ans.rules_applied)
        return ans

    def _ask(self, question, role, top_k, use_bm25, use_rerank) -> Answer:
        fallback = self.rules.fallback_message
        pf = self.rules.pre_retrieval(role)                              # 1) pre-retrieval правила
        allowed = storage.allowed_doc_ids(pf.allow_access, pf.exclude_status)
        hits = self.retriever.retrieve(question, allowed, top_k, use_bm25, use_rerank)   # 2) поиск
        retrieved = [_to_source(i, h) for i, h in enumerate(hits, start=1)]

        if not hits:                                                      # 3) fallback: пустая выдача
            return Answer(fallback, "no_data", [], retrieved, pf.applied, "поиск ничего не нашёл")
        top = hits[0]
        if top.rerank_score is not None and config.MIN_RERANK_SCORE is not None and top.rerank_score < config.MIN_RERANK_SCORE:
            return Answer(fallback, "no_data", [], retrieved, pf.applied, f"rerank {top.rerank_score:.2f} ниже порога")
        dense = [h.dense_score for h in hits if h.dense_score is not None]
        if config.MIN_DENSE_SCORE > 0 and (not dense or max(dense) < config.MIN_DENSE_SCORE):
            return Answer(fallback, "no_data", [], retrieved, pf.applied, "косинусная близость ниже порога")

        text, reason = "", ""
        for attempt in range(self.rules.max_retries + 1):                 # 4) генерация + post-filter
            text = self.generator.generate(question, hits, retry=attempt > 0)
            if text.strip().rstrip(".").lower() == fallback.lower():
                return Answer(fallback, "no_data", [], retrieved, pf.applied, "модель ответила «данных недостаточно»")
            ok, reason = self.rules.post_filter(text, len(hits))
            if ok:
                break
        else:
            return Answer(fallback, "rejected", [], retrieved, pf.applied, f"ответ отклонён post-filter: {reason}")

        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(hits)})
        sources = [_to_source(n, hits[n - 1]) for n in cited]
        return Answer(text, "ok", sources, retrieved, pf.applied)
