"""Brand-mention extractors: the current (v1) and candidate (v2) rules.

Both take an answer text and return the set of canonical brand names it
mentions. v1 is a naive case-insensitive substring test, which is what a
quick first extractor tends to be. v2 matches whole words and phrases only,
and resolves aliases to the canonical brand.
"""

import re
from typing import Any, Iterable, List, Optional, Pattern, Set, Tuple


class Brand:
    """A canonical brand with the surface forms that refer to it."""

    def __init__(self, name: str, aliases: Iterable[str] = ()) -> None:
        if not name.strip():
            raise ValueError("brand name must not be empty")
        self.name = name.strip()
        forms = [self.name] + [a.strip() for a in aliases if a.strip()]
        # Longest first, so "Bluewren Labs" is tried before "Bluewren".
        self.forms: List[str] = sorted(set(forms), key=lambda f: (-len(f), f.lower()))


def _encodable(text: str) -> bool:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def check_utf8(value: Any, where: str) -> None:
    """Reject a lone surrogate in any key or value of parsed JSON; it could not be printed."""
    # A loop, not recursion, so deeply nested input cannot overflow the stack.
    pending: List[Tuple[Optional[str], Any]] = [(None, value)]
    while pending:
        path, item = pending.pop()
        if isinstance(item, str) and not _encodable(item):
            field = "a value" if path is None else "'%s'" % path
            raise ValueError("%s: %s is not valid UTF-8 text (lone surrogate)" % (where, field))
        if isinstance(item, dict):
            for key, child in item.items():
                if not _encodable(key):
                    raise ValueError("%s: key %s is not valid UTF-8 text (lone surrogate)" % (where, ascii(key)))
                pending.append((key if path is None else "%s.%s" % (path, key), child))
        elif isinstance(item, list):
            pending.extend(("%s[%d]" % (path or "", i), child) for i, child in enumerate(item))


def load_brands(raw: Any) -> List[Brand]:
    """Validate the brand catalog: a non-empty list of {name, aliases?} objects."""
    if not isinstance(raw, list):
        raise ValueError("brands file must be a JSON list of {\"name\", \"aliases\"} objects")
    if not raw:
        raise ValueError("brands file has no brands")
    brands: List[Brand] = []
    seen: Set[str] = set()
    for index, item in enumerate(raw):
        where = "brands[%d]" % index
        if not isinstance(item, dict):
            raise ValueError("%s: must be an object with a 'name' field" % where)
        check_utf8(item, where)
        if "name" not in item:
            raise ValueError("%s: missing field 'name'" % where)
        name = item["name"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError("%s: 'name' must be a non-empty string" % where)
        where = "brands[%d] (%s)" % (index, name.strip())
        raw_aliases = item.get("aliases", [])
        if not isinstance(raw_aliases, list) or not all(isinstance(a, str) for a in raw_aliases):
            raise ValueError("%s: 'aliases' must be a list of strings" % where)
        if name.strip().lower() in seen:
            raise ValueError("%s: duplicate brand name" % where)
        seen.add(name.strip().lower())
        try:
            brands.append(Brand(name, raw_aliases))
        except ValueError as exc:
            raise ValueError("%s: %s" % (where, exc))
    return brands


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


class SubstringExtractor:
    """v1: a brand is mentioned if its canonical name occurs as a substring.

    v1 has no alias table, so "Bluewren" alone is missed and "Ora" is found
    inside "ignorance" or "adorable".
    """

    name = "v1-substring"

    def __init__(self, brands: Iterable[Brand]) -> None:
        self.brands = list(brands)

    def extract(self, text: str) -> Set[str]:
        haystack = _normalise(text)
        found: Set[str] = set()
        for brand in self.brands:
            if _normalise(brand.name) in haystack:
                found.add(brand.name)
        return found


class BoundaryAliasExtractor:
    """v2: whole-word, case-insensitive matches of any surface form.

    "Ora" does not match inside "ignorance" or "Oracle". Whitespace inside an
    alias matches any run of whitespace, so "Bluewren  Labs" still matches.
    """

    name = "v2-boundary-alias"

    def __init__(self, brands: Iterable[Brand]) -> None:
        self.brands = list(brands)
        self._patterns: List[Tuple[str, Pattern[str]]] = []
        for brand in self.brands:
            for form in brand.forms:
                parts = [re.escape(p) for p in form.split()]
                body = r"\s+".join(parts)
                pattern = re.compile(r"(?<![\w])" + body + r"(?![\w])", re.IGNORECASE)
                self._patterns.append((brand.name, pattern))

    def extract(self, text: str) -> Set[str]:
        found: Set[str] = set()
        for name, pattern in self._patterns:
            if pattern.search(text):
                found.add(name)
        return found
