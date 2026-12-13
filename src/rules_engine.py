"""Редактор правил IF-THEN (rules.json).

pre_retrieval — до поиска: какие документы доступны роли (по метаданным access_level / status).
post_filter   — после генерации: например, «в ответе обязана быть ссылка на источник».
fallback      — что отвечать, если поиск ничего не дал или ответ отклонён.
"""
import json
import re
from dataclasses import dataclass, field

from . import config


@dataclass
class PreFilter:
    allow_access: set = field(default_factory=set)
    exclude_status: set = field(default_factory=set)
    applied: list = field(default_factory=list)


def _match(cond: dict, ctx: dict) -> bool:
    for key, expected in cond.items():
        value = ctx.get(key)
        options = expected if isinstance(expected, list) else [expected]
        if "*" in options:
            continue
        if value not in options:
            return False
    return True


def validate_rules(rules: dict) -> list[str]:
    """Возвращает список ошибок в структуре правил (пустой — всё в порядке)."""
    errors = []
    if not isinstance(rules.get("pre_retrieval"), list):
        errors.append("pre_retrieval должен быть списком правил")
    else:
        for i, r in enumerate(rules["pre_retrieval"]):
            if not isinstance(r.get("if"), dict) or not isinstance(r.get("then"), dict):
                errors.append(f"правило #{i + 1}: нужны объекты if и then")
    if not isinstance(rules.get("fallback", {}).get("message"), str):
        errors.append("fallback.message должен быть строкой")
    return errors


class RulesEngine:
    def __init__(self, path=None):
        self.path = path or config.RULES_PATH
        self.reload()

    def reload(self) -> None:
        with open(self.path, encoding="utf-8") as f:
            self.rules = json.load(f)
        errors = validate_rules(self.rules)
        if errors:
            raise ValueError("Ошибка в rules.json: " + "; ".join(errors))

    @property
    def roles(self) -> list[str]:
        return self.rules.get("roles", ["employee"])

    @property
    def fallback_message(self) -> str:
        return self.rules.get("fallback", {}).get("message", config.FALLBACK_MESSAGE)

    def pre_retrieval(self, role: str) -> PreFilter:
        pf = PreFilter()
        for rule in self.rules.get("pre_retrieval", []):
            if _match(rule["if"], {"role": role}):
                then = rule["then"]
                pf.allow_access |= set(then.get("allow_access", []))
                pf.exclude_status |= set(then.get("exclude_status", []))
                pf.applied.append(rule.get("name", "без названия"))
        return pf

    def post_filter(self, answer: str, n_context: int) -> tuple[bool, str]:
        """(прошёл ли ответ проверку, причина отклонения)."""
        cfg = self.rules.get("post_filter", {})
        if cfg.get("require_citation", True):
            cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer) if 1 <= int(n) <= n_context}
            if not cited:
                return False, "в ответе нет ссылки на источник"
        return True, ""

    @property
    def max_retries(self) -> int:
        return int(self.rules.get("post_filter", {}).get("max_retries", 1))
