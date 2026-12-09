"""Numeric grounding: every number in the agent's answer must come from a tool result or from the question.

The model never does pricing arithmetic. Before an answer reaches a trader, each number in it is matched against
the numbers in this run's tool results (allowing for rounding to the decimals shown, percentages of fractions,
k/m/bn suffixes and sign). Unmatched numbers fail the check: the agent gets one chance to recompute with tools or
drop them, then the answer is withheld and escalated.

Not checked: identifiers (EQD-1, HED-00001, P-101), ISO dates and tenors written as 3M / 1Y.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

STRIP = [
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),  # ISO dates
    re.compile(r"\b[A-Z]{1,6}-\d+\b"),  # identifiers: EQD-1, HED-00001, P-101, RUN-...
    re.compile(r"\b\d{1,3}\s?[DWMY]\b"),  # tenors: 3M, 1Y, 6 M
    re.compile(r"\bRUN-[0-9a-f]+\b"),
]
NUM = re.compile(
    r"(?<![\w.])([-−]?)\$?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\s?(%|bp|bps|k|m|mm|bn|million|billion|thousand)?(?![\w])",
    re.I,
)
SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mm": 1e6, "million": 1e6, "bn": 1e9, "billion": 1e9}


@dataclass
class Token:
    text: str
    value: float
    tol: float
    alts: tuple[tuple[float, float], ...] = ()  # (value, tolerance) alternatives, e.g. 23.4% -> 0.234


def tokens(text: str) -> list[Token]:
    for rx in STRIP:
        text = rx.sub(" ", text)
    out = []
    for m in NUM.finditer(text):
        sign, whole, frac, unit = m.group(1), m.group(2).replace(",", ""), m.group(3) or "", (m.group(4) or "")
        v = float(whole + frac) * (-1 if sign else 1)
        dec = len(frac) - 1 if frac else 0
        tol = 0.5 * 10**-dec + 1e-9
        u = unit.lower()
        alts: tuple[tuple[float, float], ...] = ()
        if u == "%":
            alts = ((v / 100, tol / 100),)
        elif u in ("bp", "bps"):
            alts = ((v / 10_000, tol / 10_000),)
        elif u in SCALE:
            v, tol = v * SCALE[u], tol * SCALE[u]
        out.append(Token(m.group(0).strip(), v, tol, alts))
    return out


def source_numbers(obj) -> list[float]:
    out: list[float] = []
    if isinstance(obj, bool):
        return out
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            out += source_numbers(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out += source_numbers(v)
    elif isinstance(obj, str):
        try:
            out += source_numbers(json.loads(obj))
        except (ValueError, TypeError):
            out += [t.value for t in tokens(obj)] + [a for t in tokens(obj) for a, _ in t.alts]
    return out


def _matches(t: Token, sources: list[float]) -> bool:
    for s in sources:
        if abs(abs(t.value) - abs(s)) <= t.tol:
            return True
        for a, tol in t.alts:  # 23.4% shown from 0.2341: compare at the precision shown
            if abs(abs(a) - abs(s)) <= tol + 1e-12:
                return True
    return False


def check(answer: str, sources: list[float]) -> list[str]:
    """The numbers in `answer` that no source supports (empty = grounded)."""
    return [t.text for t in tokens(answer) if not _matches(t, sources)]
