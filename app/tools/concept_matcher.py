"""Literal concept aliases shared by theme assignment and route verification."""
import re
import unicodedata
from functools import lru_cache


@lru_cache(maxsize=4096)
def _pattern(term):
    # English abbreviations must match whole words, including next to Chinese text.
    pieces = re.split(r"[\s‐‑–—-]+", term.strip())
    expression = r"[\s‐‑–—-]+".join(re.escape(piece) for piece in pieces)
    if re.match(r"[a-z0-9]", term, re.I):
        expression = r"(?<![a-z0-9])" + expression
    if re.search(r"[a-z0-9]$", term, re.I):
        expression += r"(?![a-z0-9])"
    return re.compile(expression, re.I)


_COMPARISON_BEFORE = re.compile(
    r"\b(?:compar(?:e[ds]?|ing)\b[^.!?;。！？；,，]{0,64}\b(?:with|to|against|and)"
    r"|compar(?:e[ds]?|ing)|evaluat(?:e[ds]?|ing)\s+against|comparison\s+(?:with|to)"
    r"|against|versus|vs\.?|unlike|outperform(?:s|ed|ing)?|without|rather\s+than"
    r"|(?:did\s+not|does\s+not|do\s+not|don.t|didn.t)\s+(?:use|adopt|apply))\s+"
    r"(?:(?:a|an|the)\s+)?(?:(?:standard|conventional|traditional|original|vanilla|existing)\s+){0,2}$"
    r"|(?:相比于|相较于|对比|未采用|未使用|不采用|不使用|无需|排除)\s*$"
    r"|\bas\s+(?:a|the)\s+baseline\s*[:,]?\s*$",
    re.I,
)
_COMPARISON_AFTER = re.compile(
    r"^\s*(?:baseline\b"
    r"|(?:进行)?(?:相比较|相比|不同|对比|比较))",
    re.I,
)
_BASELINE_ROLE_AFTER = re.compile(
    r"^\s*(?:(?:is|was|were)\s+(?:used\s+)?(?:as\s+)?(?:a|the)\s+(?:comparison\s+)?baseline\b"
    r"|as\s+(?:a|the)\s+(?:comparison\s+)?baseline\b"
    r"|(?:作为|用作|为)(?:一个|一种)?(?:对比)?基线)", re.I,
)
_ADOPTION_BEFORE = re.compile(
    r"\b(?:builds?\s+on|built\s+on|improv(?:e[ds]?|ing)\s+(?:on|upon))"
    r"\s+(?:the\s+)?$|(?:基于|改进)\s*$",
    re.I,
)


def exclude_comparison_mentions(text: str, terms: list[str]) -> tuple[str, list[str]]:
    """Identify local comparison or negation cues around each method occurrence."""
    text = unicodedata.normalize("NFKC", text)
    blocked = []
    mentions = []
    for term in terms:
        term = unicodedata.normalize("NFKC", term).strip()
        if not term:
            continue
        for match in _pattern(term).finditer(text):
            start, end = match.span()
            before, after = text[max(0, start - 96):start], text[end:end + 48]
            if _BASELINE_ROLE_AFTER.match(after) or _COMPARISON_BEFORE.search(before) or (
                _COMPARISON_AFTER.match(after) and not _ADOPTION_BEFORE.search(before)
            ):
                blocked.append((start, end))
                mentions.append(match.group())
    # Mask only the mentioned method so a separate adoption in the same sentence can still count.
    visible = list(text)
    for start, end in blocked:
        visible[start:end] = " " * (end - start)
    return "".join(visible), list(dict.fromkeys(mentions))


def concept_hits(groups, fields):
    """Keep at most one observed spelling per field and canonical concept."""
    hits = []
    for field, value in fields.items():
        if not value:
            continue
        text = unicodedata.normalize("NFKC", str(value))
        for concept, aliases in groups.items():
            for term in (concept, *aliases):
                term = unicodedata.normalize("NFKC", term).strip()
                if term and (match := _pattern(term).search(text)):
                    hits.append({"field": field, "concept": concept, "term": match.group()})
                    break
    return hits
