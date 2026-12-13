"""Слой 2.1: парсинг. Текст PDF/DOCX/TXT/MD, таблицы -> Markdown, OCR для сканов.

Результат — список страниц: Page(number, text). Номер страницы нужен для ссылок на источник.
DOCX не хранит вёрстку, поэтому номер страницы определяется по разрывам страниц в файле
(для коротких документов без разрывов это «стр. 1»).
"""
import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED = {".pdf", ".docx", ".txt", ".md", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
MIN_CHARS_FOR_TEXT_LAYER = 20      # меньше символов на странице -> считаем её сканом и запускаем OCR
OCR_LANG = "rus+eng"
OCR_DPI = 300


@dataclass
class Page:
    number: int
    text: str
    ocr: bool = False


# ----------------------------------------------------------------------------- таблицы
def table_to_markdown(rows: list[list]) -> str:
    rows = [[re.sub(r"\s+", " ", (c or "")).strip() for c in r] for r in rows if r]
    rows = [r for r in rows if any(r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "|".join(["---"] * width) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- OCR
def ocr_image(img) -> str:
    try:
        import pytesseract
    except ImportError as e:
        raise RuntimeError("Для OCR нужен пакет pytesseract (pip install pytesseract)") from e
    try:
        return pytesseract.image_to_string(img, lang=OCR_LANG)
    except pytesseract.TesseractNotFoundError as e:
        raise RuntimeError(
            "Не найден Tesseract OCR. Установите программу (см. README, раздел «Установка») "
            "и языковой пакет rus."
        ) from e


# ----------------------------------------------------------------------------- PDF
def parse_pdf(path: Path) -> list[Page]:
    import pdfplumber

    pages: list[Page] = []
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            tables = page.find_tables()
            body = page
            for t in tables:                       # текст вне таблиц, чтобы не дублировать содержимое таблиц
                body = body.outside_bbox(t.bbox)
            text = (body.extract_text() or "").strip()
            md_tables = [table_to_markdown(t.extract()) for t in tables]
            md_tables = [m for m in md_tables if m]
            if len(text) < MIN_CHARS_FOR_TEXT_LAYER and not md_tables:
                img = page.to_image(resolution=OCR_DPI).original      # страница-скан -> картинка -> OCR
                pages.append(Page(i, ocr_image(img).strip(), ocr=True))
                continue
            pages.append(Page(i, "\n\n".join([text] + md_tables).strip()))
    return pages


# ----------------------------------------------------------------------------- DOCX
def parse_docx(path: Path) -> list[Page]:
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(str(path))
    pages: dict[int, list[str]] = {1: []}
    current = 1
    for child in doc.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(child, doc)
            xml = child.xml
            if "lastRenderedPageBreak" in xml:           # Word уже посчитал разрыв перед этим абзацем
                current += 1
            text = para.text.strip()
            if text:
                style = (para.style.name or "") if para.style is not None else ""
                m = re.match(r"Heading (\d)", style)
                if m:
                    text = "#" * int(m.group(1)) + " " + text
                pages.setdefault(current, []).append(text)
            if 'w:type="page"' in xml:                   # явный разрыв страницы внутри абзаца
                current += 1
        elif tag == "tbl":
            rows = [[cell.text for cell in row.cells] for row in Table(child, doc).rows]
            md = table_to_markdown(rows)
            if md:
                pages.setdefault(current, []).append(md)
    return [Page(n, "\n".join(parts)) for n, parts in sorted(pages.items()) if parts]


# ----------------------------------------------------------------------------- TXT / MD / картинки
def parse_text(path: Path) -> list[Page]:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1251"):
        try:
            return [Page(1, raw.decode(enc).strip())]
        except UnicodeDecodeError:
            continue
    return [Page(1, raw.decode("utf-8", errors="replace").strip())]


def parse_image(path: Path) -> list[Page]:
    from PIL import Image
    return [Page(1, ocr_image(Image.open(path)).strip(), ocr=True)]


def parse(path: Path) -> list[Page]:
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        pages = parse_pdf(path)
    elif ext == ".docx":
        pages = parse_docx(path)
    elif ext in {".txt", ".md"}:
        pages = parse_text(path)
    elif ext in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
        pages = parse_image(path)
    else:
        raise ValueError(f"Формат {ext} не поддерживается. Поддерживаются: {sorted(SUPPORTED)}")
    return [p for p in pages if p.text.strip()]
