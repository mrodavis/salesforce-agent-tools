"""A deliberately small SOQL interpreter for the mock org. It understands the subset
the query builder emits and parses string literals the way Salesforce does, so an
injection attempt that survives escaping would show up here as extra rows.
"""

from __future__ import annotations

import re
from typing import Any

_TOKEN = re.compile(
    r"\s*(?:(?P<str>'(?:\\.|[^'\\])*')|(?P<num>-?\d+(?:\.\d+)?(?![\d-]))|(?P<date>\d{4}-\d{2}-\d{2})"
    r"|(?P<op>!=|<=|>=|=|<|>)|(?P<punct>[(),])|(?P<word>[A-Za-z_][A-Za-z0-9_.]*))"
)
_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", "b": "\b", "f": "\f", '"': '"', "'": "'", "\\": "\\"}


class MalformedQuery(ValueError):
    pass


def tokenize(soql: str) -> list[tuple[str, str]]:
    pos, out = 0, []
    soql = soql.strip()
    while pos < len(soql):
        m = _TOKEN.match(soql, pos)
        if not m or m.end() == pos:
            raise MalformedQuery(f"unexpected input at {soql[pos : pos + 20]!r}")
        kind = m.lastgroup or ""
        out.append((kind, m.group(kind)))
        pos = m.end()
    return out


def unescape(raw: str, like: bool = False) -> str | re.Pattern[str]:
    """raw is the text between the quotes. For LIKE, returns a compiled pattern."""
    text, regex, i = [], [], 0
    while i < len(raw):
        ch = raw[i]
        if ch == "\\":
            if i + 1 >= len(raw):
                raise MalformedQuery("dangling escape")
            nxt = raw[i + 1]
            if nxt in _ESCAPES:
                text.append(_ESCAPES[nxt])
                regex.append(re.escape(_ESCAPES[nxt]))
            elif like and nxt in "_%":
                regex.append(re.escape(nxt))
            else:
                raise MalformedQuery(f"invalid escape sequence \\{nxt}")
            i += 2
            continue
        text.append(ch)
        regex.append(".*" if like and ch == "%" else "." if like and ch == "_" else re.escape(ch))
        i += 1
    if like:
        return re.compile("^" + "".join(regex) + "$", re.IGNORECASE | re.DOTALL)
    return "".join(text)


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]):
        self.t, self.i = tokens, 0

    def peek(self) -> tuple[str, str] | None:
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self, kind: str | None = None, word: str | None = None) -> str:
        tok = self.peek()
        if tok is None or (kind and tok[0] != kind) or (word and tok[1].upper() != word):
            raise MalformedQuery(f"expected {word or kind}, got {tok}")
        self.i += 1
        return tok[1]

    def at(self, word: str) -> bool:
        tok = self.peek()
        return tok is not None and tok[0] == "word" and tok[1].upper() == word

    def literal(self, like: bool = False) -> Any:
        kind, val = self.peek() or ("", "")
        self.i += 1
        if kind == "str":
            return unescape(val[1:-1], like=like)
        if kind == "num":
            return float(val) if "." in val else int(val)
        if kind == "date":
            return val
        if kind == "word" and val.lower() in ("true", "false", "null"):
            return {"true": True, "false": False, "null": None}[val.lower()]
        raise MalformedQuery(f"expected a literal, got {val!r}")

    def condition(self) -> tuple[str, str, Any]:
        fld = self.take("word")
        if self.at("LIKE"):
            self.i += 1
            return (fld, "LIKE", self.literal(like=True))
        if self.at("IN"):
            self.i += 1
            self.take("punct")
            vals = [self.literal()]
            while self.peek() == ("punct", ","):
                self.i += 1
                vals.append(self.literal())
            self.take("punct")
            return (fld, "IN", vals)
        return (fld, self.take("op"), self.literal())

    def parse(self) -> dict[str, Any]:
        self.take("word", "SELECT")
        fields = [self.take("word")]
        while self.peek() == ("punct", ","):
            self.i += 1
            fields.append(self.take("word"))
        self.take("word", "FROM")
        q: dict[str, Any] = {"fields": fields, "sobject": self.take("word"), "where": [], "order": None, "limit": None}
        if self.at("WHERE"):
            # Disjunctive normal form: OR of AND-groups (AND binds tighter, as in SOQL).
            self.i += 1
            group: list[tuple[str, str, Any]] = []
            q["where"] = [group]
            while True:
                group.append(self.condition())
                if self.at("AND"):
                    self.i += 1
                elif self.at("OR"):
                    self.i += 1
                    group = []
                    q["where"].append(group)
                else:
                    break
        if self.at("ORDER"):
            self.i += 1
            self.take("word", "BY")
            fld, direction = self.take("word"), "ASC"
            if self.at("ASC") or self.at("DESC"):
                direction = self.take("word").upper()
            q["order"] = (fld, direction)
        if self.at("LIMIT"):
            self.i += 1
            q["limit"] = int(self.take("num"))
        if self.peek() is not None:
            raise MalformedQuery(f"unexpected {self.peek()}")
        return q


def parse(soql: str) -> dict[str, Any]:
    return _Parser(tokenize(soql)).parse()


def _norm(v: Any) -> Any:
    return v.lower() if isinstance(v, str) else v


def matches(record: dict[str, Any], where: list[list[tuple[str, str, Any]]]) -> bool:
    return not where or any(_all(record, group) for group in where)


def _all(record: dict[str, Any], conds: list[tuple[str, str, Any]]) -> bool:
    for fld, op, val in conds:
        cur = record.get(fld)
        if op == "LIKE":
            if not (isinstance(cur, str) and val.match(cur)):
                return False
        elif op == "IN":
            if _norm(cur) not in [_norm(v) for v in val]:
                return False
        elif op == "=":
            if _norm(cur) != _norm(val):
                return False
        elif op == "!=":
            if _norm(cur) == _norm(val):
                return False
        else:
            if cur is None or val is None:
                return False
            a, b = _norm(cur), _norm(val)
            if not {"<": a < b, ">": a > b, "<=": a <= b, ">=": a >= b}[op]:
                return False
    return True


def run(q: dict[str, Any], table: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [r for r in table.values() if matches(r, q["where"])]
    if q["order"]:
        fld, direction = q["order"]
        rows.sort(key=lambda r: (r.get(fld) is None, _norm(r.get(fld))), reverse=direction == "DESC")
    if q["limit"]:
        rows = rows[: q["limit"]]
    return [{f: r.get(f) for f in q["fields"]} for r in rows]
