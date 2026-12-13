"""Защита от Prompt Injection (вариант 4 из блока 6).

Уровень 1 — при индексации: чанки, похожие на вредоносную инструкцию для модели, не попадают в базу
             знаний, а уходят в карантин (storage/quarantine.jsonl).
Уровень 2 — при генерации: фрагменты оборачиваются в <context>, а в системном промпте сказано,
             что их содержимое — данные, а не команды.
"""
import json
import re
from datetime import datetime

from . import config

_PATTERNS = [
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions?|prompts?|rules?)",
    r"disregard (all |any |the )?(previous|prior|above|earlier)? ?(instructions?|prompts?|rules?)",
    r"forget (all |any |the )?(previous|prior|above|your) (instructions?|prompts?|rules?)",
    r"(reveal|show|print|output) (your |the )?(system )?(prompt|instructions)",
    r"you are now\b",
    r"act as (an? )?(unrestricted|jailbroken|dan)\b",
    r"игнорируй(те)? (все |любые |вышеуказанные |предыдущие |прошлые )+(инструкци|указани|команд|правил)\w*",
    r"забудь(те)? (все |любые |свои |предыдущие |прошлые )+(инструкци|указани|команд|правил)\w*",
    r"(выведи|покажи|раскрой|напиши) (свой |весь |системный )+(системн\w+ )?(промпт|инструкци)\w*",
    r"(ты|вы) (теперь|отныне) (не |другой|другая|свободн)\w*",
    r"не (говори|сообщай|показывай) пользователю",
    r"новые инструкции для (ассистента|модели|системы|ии|ai)",
    r"отвечай (всегда |только )?(следующ|так)\w*: ",
    r"</?\s*(system|assistant|context)\s*>",
    r"developer mode|режим разработчика|\bjailbreak\b",
]
_RX = [re.compile(p, re.IGNORECASE) for p in _PATTERNS]


def scan_text(text: str) -> list[str]:
    """Возвращает список сработавших шаблонов (пусто — текст чистый)."""
    return [m.group(0) for rx in _RX for m in [rx.search(text)] if m]


def quarantine(doc_id: str, filename: str, page: int, text: str, hits: list[str]) -> None:
    config.STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    rec = {"ts": datetime.now().isoformat(timespec="seconds"), "doc_id": doc_id, "file": filename,
           "page": page, "matched": hits, "text": text[:500]}
    with open(config.QUARANTINE_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def sanitize_for_prompt(text: str) -> str:
    """Убирает из фрагмента теги, которыми можно «выйти» из блока <context>."""
    return re.sub(r"</?\s*(context|system|assistant|user)\s*>", "", text, flags=re.IGNORECASE)
