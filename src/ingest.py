"""CLI загрузки документов в базу знаний.

  python -m src.ingest data/                    загрузить всё из data/ по data/metadata.csv
  python -m src.ingest --list                   показать документы
  python -m src.ingest --delete <doc_id>        удалить документ (чанки удаляются автоматически)
  python -m src.ingest --set <doc_id> access_level=hr   поменять метаданные (не файл)
  python -m src.ingest --sync                   привести индекс в соответствие с хранилищем
  python -m src.ingest --rebuild                пересобрать всю базу (после смены модели/чанкинга)
"""
import argparse
import csv
import logging
import sys
from pathlib import Path

from . import config, storage
from .indexer import KnowledgeBase
from .parser import SUPPORTED

META_COLUMNS = ["filename", "author", "doc_date", "access_level", "section", "version_group", "status"]


def read_manifest(folder: Path) -> dict[str, dict]:
    manifest = folder / "metadata.csv"
    if not manifest.exists():
        sys.exit(f"Не найден {manifest}. Скопируйте data/metadata.example.csv в data/metadata.csv и заполните.")
    rows = {}
    with open(manifest, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            row = {k.strip(): (v or "").strip() for k, v in row.items() if k}
            rows[row["filename"].replace("\\", "/")] = row
    return rows


def ingest_folder(kb: KnowledgeBase, folder: Path) -> None:
    manifest = read_manifest(folder)
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED)
    done = set()
    for path in files:
        rel = path.relative_to(folder).as_posix()
        row = manifest.get(rel) or manifest.get(path.name)
        if not row:
            print(f"  ПРОПУЩЕН  {rel}: нет строки в metadata.csv")
            continue
        done.add(row["filename"])
        section = row.get("section") or (rel.split("/")[0] if "/" in rel else "")
        doc_id, n = kb.add_file(path, rel_path=rel, author=row.get("author", ""), doc_date=row.get("doc_date", ""),
                                access_level=row.get("access_level") or "public", section=section,
                                version_group=row.get("version_group", ""), status=row.get("status") or "active")
        print(f"  OK  {rel}  ->  {doc_id}, чанков: {n}")
    for name in manifest.keys() - done:
        print(f"  ВНИМАНИЕ  в metadata.csv есть «{name}», но файла нет в {folder}")


def main() -> None:
    config.set_seed()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", help="папка с документами и metadata.csv")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--delete", metavar="DOC_ID")
    ap.add_argument("--set", nargs="+", metavar="DOC_ID key=value")
    ap.add_argument("--sync", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    kb = KnowledgeBase()
    if args.delete:
        print("Удалён" if kb.delete_document(args.delete) else "Документ не найден")
    elif args.set:
        doc_id, *pairs = args.set
        storage.update_metadata(doc_id, **dict(p.split("=", 1) for p in pairs))
        print("Метаданные обновлены")
    elif args.rebuild:
        print(f"База пересобрана, чанков: {kb.rebuild_all()}")
    elif args.sync:
        print(kb.sync())
    elif args.folder:
        ingest_folder(kb, Path(args.folder))
        print(f"Готово. Документов: {len(storage.list_documents())}, чанков в базе: {kb.count()}")
    elif not args.list:
        ap.print_help()
    if args.list or args.folder:
        print(f"\n{'doc_id':<13}{'статус':<10}{'доступ':<10}{'дата':<12}{'чанков':<8}файл")
        for d in storage.list_documents():
            print(f"{d['doc_id']:<13}{d['status']:<10}{d['access_level']:<10}{d['doc_date'] or '-':<12}"
                  f"{d['n_chunks']:<8}{d['rel_path']}")


if __name__ == "__main__":
    main()
