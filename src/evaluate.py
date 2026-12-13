"""Прогон golden_set.json: проверка поиска, ссылок на источники и отказа «Данных недостаточно».

  python -m src.evaluate                 # роль admin (видит все документы)
  python -m src.evaluate --no-rerank     # сравнение конфигураций для README
  python -m src.evaluate --no-bm25

Формат golden_set.json (список объектов):
  question, expected_answer, source_files (список путей относительно data/), answer_type: answer | insufficient_context
Необязательно: source_pages (список номеров страниц), role.
"""
import argparse
import json

from . import config, storage
from .pipeline import RAGPipeline


def _norm(path: str) -> str:
    return path.replace("\\", "/").strip().lower()


def load_golden(path=None) -> list[dict]:
    with open(path or config.GOLDEN_SET_PATH, encoding="utf-8") as f:
        items = json.load(f)
    out = []
    for it in items:
        files = it.get("source_files") or it.get("source_file") or []
        out.append({
            "id": it.get("id", f"Q{len(out) + 1:02d}"),
            "question": it["question"],
            "expected": it.get("expected_answer") or it.get("answer") or "",
            "files": [_norm(f) for f in ([files] if isinstance(files, str) else files)],
            "pages": it.get("source_pages") or [],
            "no_answer": it.get("answer_type") == "insufficient_context",
            "role": it.get("role"),
        })
    return out


def _matches(src, expected_files: list[str], expected_pages: list[int]) -> bool:
    ok = any(_norm(src.rel_path) == f or _norm(src.filename) == f.rsplit("/", 1)[-1] for f in expected_files)
    return ok and (not expected_pages or src.page in expected_pages)


def main() -> None:
    config.set_seed()
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", default="admin")
    ap.add_argument("--golden", default=None)
    ap.add_argument("--no-bm25", action="store_true")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--top-k", type=int, default=None)
    args = ap.parse_args()

    pipe = RAGPipeline()
    outdated = {d["rel_path"] for d in storage.list_documents() if d["status"] == "outdated"}
    rows, ans_scores, noans_scores = [], [], []
    for g in load_golden(args.golden):
        a = pipe.ask(g["question"], user="evaluate", role=g["role"] or args.role, log=False,
                     top_k=args.top_k, use_bm25=False if args.no_bm25 else None,
                     use_rerank=False if args.no_rerank else None)
        top_score = a.retrieved[0].score if a.retrieved else None
        row = {"id": g["id"], "no_answer": g["no_answer"], "status": a.status,
               "leak_outdated": any(s.rel_path in outdated for s in a.retrieved)}
        if g["no_answer"]:
            row["pass"] = a.status != "ok"
            noans_scores.append(top_score)
        else:
            row["retrieval_hit"] = any(_matches(s, g["files"], g["pages"]) for s in a.retrieved)
            row["cited_hit"] = any(_matches(s, g["files"], g["pages"]) for s in a.sources)
            row["pass"] = a.status == "ok" and row["cited_hit"]
            ans_scores.append(top_score)
        row["answer"] = a.text[:160].replace("\n", " ")
        rows.append(row)
        mark = "OK " if row["pass"] else "FAIL"
        print(f"{mark} {g['id']}  status={a.status:<8} top_score={top_score if top_score is None else round(top_score, 3)}  {row['answer']}")

    ans = [r for r in rows if not r["no_answer"]]
    noans = [r for r in rows if r["no_answer"]]
    print("\n=== Итоги ===")
    print(f"Вопросов с ответом: {len(ans)}")
    print(f"  нужный файл найден поиском (hit@{args.top_k or config.TOP_K_FINAL}): {sum(r['retrieval_hit'] for r in ans)}/{len(ans)}")
    print(f"  нужный файл указан в ссылках ответа:        {sum(r['cited_hit'] for r in ans)}/{len(ans)}")
    print(f"Вопросов без ответа: {len(noans)}  — корректный отказ: {sum(r['pass'] for r in noans)}/{len(noans)}")
    print(f"Попаданий устаревших документов в выдачу: {sum(r['leak_outdated'] for r in rows)}")
    if ans_scores and noans_scores:
        print("\nДля подбора порога MIN_RERANK_SCORE / MIN_DENSE_SCORE:")
        print(f"  мин. top-score среди вопросов С ответом:   {min(s for s in ans_scores if s is not None):.3f}")
        print(f"  макс. top-score среди вопросов БЕЗ ответа: {max(s for s in noans_scores if s is not None):.3f}")
    with open(config.STORAGE_DIR / "eval_report.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
