"""Общие функции для лексических операций: токенизация и грубый стемминг русского языка."""
import re

_ENDINGS = sorted(
    ["ами", "ями", "ого", "его", "ому", "ему", "ыми", "ими", "ией", "ает", "ует", "ают", "уют", "ить", "ать", "еть",
     "ая", "яя", "ой", "ей", "ом", "ем", "ах", "ях", "ую", "юю", "ые", "ие", "ых", "их", "ов", "ев", "ам", "ям",
     "ий", "ый", "ия", "ию", "ть", "ся", "а", "я", "у", "ю", "ы", "и", "е", "о", "ь"],
    key=len, reverse=True)
STOPWORDS = {
    "какой", "какая", "какие", "каков", "каковы", "какого", "какую", "что", "как", "где", "когда", "для", "кого",
    "нужно", "надо", "ли", "или", "при", "это", "над", "под", "про", "после", "перед", "сколько", "делать",
    "если", "его", "они", "есть", "быть", "ещё", "уже", "мне", "нас", "вас", "чем", "так", "тоже", "можно",
    "the", "and", "for", "with",
}


def stem(token: str) -> str:
    if len(token) > 4 and re.match(r"[а-яё]", token):
        for end in _ENDINGS:
            if token.endswith(end) and len(token) - len(end) >= 3:
                return token[: -len(end)]
    return token


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in re.findall(r"\w+", text.lower().replace("ё", "е"))]


def content_tokens(text: str) -> list[str]:
    """Значимые токены запроса: без стоп-слов и слишком коротких."""
    return [stem(t) for t in re.findall(r"\w+", text.lower().replace("ё", "е")) if len(t) >= 3 and t not in STOPWORDS]
