"""Слой 2.2: СОБСТВЕННАЯ реализация чанкинга (без LangChain/LlamaIndex).

Алгоритм:
  1. Текст страницы делится на «единицы» — строки и предложения (длинные предложения режутся по словам).
  2. Единицы накапливаются в чанк, пока не будет превышен лимит CHUNK_SIZE слов.
  3. Следующий чанк начинается с «хвоста» предыдущего объёмом до OVERLAP слов (перекрытие, ~20 %).
     Если последняя единица длиннее перекрытия, берутся её последние OVERLAP слов.
  4. Строки Markdown-таблиц не разрываются посреди строки, а в продолжение таблицы добавляется её шапка.
Чанки не пересекают границу страницы — так номер страницы в ссылке на источник всегда точный.
"""
import re
from dataclasses import dataclass

from . import config
from .parser import Page

_SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+(?=[A-ZА-ЯЁ«\"“(\d])")
_TABLE_SEP = re.compile(r"^\|[\s:|\-]+\|$")


@dataclass
class Chunk:
    text: str
    page: int
    index: int          # порядковый номер чанка внутри документа


def _n_words(s: str) -> int:
    return len(s.split())


def _split_units(text: str, max_words: int) -> list[str]:
    units: list[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if line.startswith("|") or _n_words(line) <= max_words:
            units.append(line)
            continue
        for sent in _SENT_SPLIT.split(line):             # длинная строка -> предложения
            words = sent.split()
            for i in range(0, len(words), max_words):    # предложение длиннее лимита -> режем по словам
                units.append(" ".join(words[i:i + max_words]))
    return units


def chunk_page(page: Page, size: int, overlap: int, start_index: int = 0) -> list[Chunk]:
    units = _split_units(page.text, size)
    chunks: list[Chunk] = []
    cur: list[str] = []
    cur_words = 0
    fresh = 0                        # сколько новых (не из перекрытия) единиц в текущем чанке
    header: list[str] = []           # шапка текущей Markdown-таблицы
    prev_unit = ""

    def emit() -> None:
        body = list(cur)
        if body and body[0].startswith("|") and header and body[0] not in header and body[0] != "":
            if not (_TABLE_SEP.match(body[0]) or body[0] == header[0]):
                body = header + body                      # продолжение таблицы — повторяем шапку
        chunks.append(Chunk("\n".join(body), page.number, start_index + len(chunks)))

    for i, u in enumerate(units):
        if _TABLE_SEP.match(u) and prev_unit.startswith("|"):
            header = [prev_unit, u]
        elif not u.startswith("|"):
            header = []
        w = _n_words(u)
        if cur and cur_words + w > size and fresh > 0:
            emit()
            tail: list[str] = []
            tw = 0
            for x in reversed(cur):
                xw = _n_words(x)
                if tw + xw > overlap:
                    break
                tail.insert(0, x)
                tw += xw
            if not tail and overlap > 0:
                if cur[-1].startswith("|"):               # строка таблицы неделима — переносим её целиком
                    tail = [cur[-1]]
                else:                                     # длинная единица — берём её последние слова
                    tail = [" ".join(cur[-1].split()[-overlap:])]
                tw = _n_words(tail[0])
            cur, cur_words, fresh = tail, tw, 0
        cur.append(u)
        cur_words += w
        fresh += 1
        prev_unit = u
    if cur and fresh > 0:
        emit()
    return chunks


def chunk_pages(pages: list[Page], size: int | None = None, overlap: int | None = None) -> list[Chunk]:
    size = size or config.CHUNK_SIZE_WORDS
    overlap = config.CHUNK_OVERLAP_WORDS if overlap is None else overlap
    if overlap >= size:
        raise ValueError("overlap должен быть меньше размера чанка")
    out: list[Chunk] = []
    for p in pages:
        out.extend(chunk_page(p, size, overlap, start_index=len(out)))
    return out
