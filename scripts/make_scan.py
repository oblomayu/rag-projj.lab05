"""Делает «скан» (PDF без текстового слоя, только картинка) из любого текста — для проверки OCR.

  python scripts/make_scan.py "Текст документа..." data/6_scans/scan_demo.pdf
  python scripts/make_scan.py --file memo.txt data/6_scans/scan_demo.pdf
Лучше, конечно, распечатать и отсканировать настоящий документ — это и есть «скан» для блока 1.
"""
import argparse
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf",
         "/Library/Fonts/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"]


def render(text: str, out: Path, size: int = 34) -> None:
    font_path = next((f for f in FONTS if Path(f).exists()), None)
    font = ImageFont.truetype(font_path, size) if font_path else ImageFont.load_default()
    lines = [l for para in text.split("\n") for l in (textwrap.wrap(para, 60) or [""])]
    img = Image.new("RGB", (1654, 2339), "white")            # A4 при 200 dpi
    draw = ImageDraw.Draw(img)
    y = 120
    for line in lines:
        draw.text((120, y), line, fill="black", font=font)
        y += int(size * 1.5)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".pdf":
        img.save(out, "PDF", resolution=200)
    else:
        img.save(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?", default="")
    ap.add_argument("out")
    ap.add_argument("--file")
    a = ap.parse_args()
    render(Path(a.file).read_text(encoding="utf-8") if a.file else a.text, Path(a.out))
    print("Создан", a.out)
