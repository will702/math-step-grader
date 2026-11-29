# ruff: noqa: BLE001
"""Robust parsing of one handwritten-math LaTeX line into SymPy objects.

``parse_line`` never raises. The line is normalised (spacing commands, ``\\left``/``\\right``,
leading ``\\Rightarrow`` ...), split on top-level relations (``=  <  >  \\le  \\ge  \\ne``) and each
piece is handed to ``latex2sympy2_extended``. Disjunctions (``atau`` / ``\\lor`` / ``\\pm``) become
``alts``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

import sympy as sp

from mathgrader.data.tokenizer import detokenize
from mathgrader.grading._guard import guarded

try:  # heavy import (ANTLR); keep failure non-fatal
    from latex2sympy2_extended import latex2sympy as _l2s
except Exception:  # pragma: no cover
    _l2s = None

MAX_LEN = 400
MAX_EXPONENT = 10_000
MAX_FACTORIAL = 1_000
MAX_DIGITS = 200
_BIG_MSG = "ekspresi terlalu besar untuk dihitung (pangkat/faktorial/angka terlalu besar)"

_LEADING = re.compile(
    r"^\s*(?:\\Rightarrow|\\Leftrightarrow|\\rightarrow|\\implies|\\iff|\\therefore|\\Longrightarrow"
    r"|\\Longleftrightarrow|=>|<=>|⇒|⇔|∴)\s*"
)
_SPACING = re.compile(r"\\(?:,|;|:|!|quad|qquad| )|~|\\displaystyle|\\textstyle|\\limits")
_OR = re.compile(
    r"\\(?:text|mathrm|textrm|mbox)\s*\{\s*(?:a\s*t\s*a\s*u|o\s*r)\s*\}|\\lor\b|\\vee\b"
    r"|\ba\s?t\s?a\s?u\b|\bor\b|;"
)
_DEGREE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:\^\s*\{?\s*\\circ\s*\}?|°)")
_LEAD_REL = re.compile(
    r"^(\\leqslant|\\geqslant|\\leq|\\geq|\\neq|\\le|\\ge|\\ne|\\lt|\\gt|<=|>=|!=|≤|≥|≠|<|>|=)"
    r"(?![a-zA-Z])\s*"
)
_POW_INT = re.compile(r"(?<![\d.])(\d+)\s*\^\s*(?:\{\s*(\d+)\s*\}|(\d+))")
_EXP_ANY = re.compile(r"\^\s*\{?\s*(\d+)")
_FACT_INT = re.compile(r"(\d+)\s*!|\{\s*(\d+)\s*\}\s*!")
_REL_TOKENS = [
    ("\\leqslant", "<="), ("\\geqslant", ">="), ("\\leq", "<="), ("\\geq", ">="),
    ("\\neq", "!="), ("\\le", "<="), ("\\ge", ">="), ("\\ne", "!="), ("\\lt", "<"),
    ("\\gt", ">"), ("<=", "<="), (">=", ">="), ("!=", "!="), ("≤", "<="), ("≥", ">="),
    ("≠", "!="), ("<", "<"), (">", ">"), ("=", "="),
]  # fmt: skip


@dataclass
class ParsedLine:
    """Result of parsing one line.

    kind: 'equation' | 'inequality' | 'expression' | 'chain' | 'unparseable'.
    ``exprs`` holds all pieces (len>=2 for relations); ``rels[i]`` relates ``exprs[i]`` and
    ``exprs[i+1]``. ``lhs``/``rhs`` are the first/last piece. ``alts`` holds the other disjuncts
    (``x=2 atau x=3``) of a disjunctive line.
    """

    kind: str
    lhs: Any = None
    rhs: Any = None
    exprs: list[Any] = field(default_factory=list)
    rel: str | None = None
    error_msg: str = ""
    rels: list[str] = field(default_factory=list)
    alts: list[ParsedLine] = field(default_factory=list)
    source: str = ""
    lead_rel: str | None = None  # line started with a relation (continuation): "= x+1", "< 5"


def _decimal_commas(s: str) -> str:
    """Indonesian decimal comma (``2,5`` -> ``2.5``) outside ``( ) [ ] \\{ \\}`` groups."""
    out: list[str] = []
    stack: list[str] = []
    for i, c in enumerate(s):
        if c in "([":
            stack.append(c)
        elif c in ")]":
            if stack:
                stack.pop()
        elif c in "{}" and i > 0 and s[i - 1] == "\\":
            if c == "{":
                stack.append(c)
            elif stack:
                stack.pop()
        elif c == "," and not stack and 0 < i < len(s) - 1 and s[i - 1].isdigit() \
                and s[i + 1].isdigit():
            c = "."
        out.append(c)
    return "".join(out)


def scan_dangerous(s: str) -> str | None:
    """Reject input whose evaluation could be astronomically expensive (bigint blow-up).

    Returns an Indonesian error message, or ``None`` if the line looks safe. Pure-integer power
    towers are reduced innermost-first so ``2^{2^{3}}`` is fine but ``2^{2^{40}}`` is not.
    """
    if re.search(rf"\d{{{MAX_DIGITS + 1},}}", s):
        return _BIG_MSG
    if re.search(r"!\s*!", s):
        return _BIG_MSG
    for m in re.finditer(r"\)\s*!", s):  # factorial of a parenthesised pure-number group
        depth, j = 0, m.start()
        while j >= 0:
            depth += (s[j] == ")") - (s[j] == "(")
            if depth == 0:
                break
            j -= 1
        inner = s[j + 1 : m.start()]
        if not re.search(r"[a-zA-Z]", inner.replace("\\times", "").replace("\\cdot", "")) and (
            "^" in inner or "!" in inner
        ):
            return _BIG_MSG
    huge = "9" * (MAX_DIGITS + 50)  # stand-in for a value too big to ever use as base/exponent
    for _ in range(60):
        s = re.sub(r"\(\s*(\d+)\s*\)", r"\1", s)
        if any(int(m.group(1)) > MAX_EXPONENT for m in _EXP_ANY.finditer(s)):
            return _BIG_MSG
        if any(int(m.group(1) or m.group(2)) > MAX_FACTORIAL for m in _FACT_INT.finditer(s)):
            return _BIG_MSG
        m = _POW_INT.search(s)
        if m is None:
            return None
        b, e = int(m.group(1)), int(m.group(2) or m.group(3))
        if b > 10**MAX_DIGITS and e > 1:
            return _BIG_MSG
        if b > 1 and e * math.log10(b) > MAX_DIGITS:
            val = huge  # harmless as a plain value, but rejected as base/exponent/factorial
        else:
            val = str(b**e)
        s = s[: m.start()] + val + s[m.end() :]
    return _BIG_MSG


def clean_latex(s: str) -> str:
    """Normalise raw OCR/handwriting LaTeX (no semantic changes)."""
    s = detokenize(s.strip()).replace("−", "-").replace("–", "-").replace("×", r"\times ").replace("÷", r"\div ")
    s = re.sub(r"\\left\s*\.|\\right\s*\.", "", s)
    s = re.sub(r"\\(?:left|right|big|Big|bigg|Bigg)\s*(?=[\(\)\[\]|\\{}])", "", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = _SPACING.sub(" ", s).replace("&", " ").replace("\\\\", " ")
    s = _DEGREE.sub(lambda m: "(" + m.group(1) + r"\cdot\frac{\pi}{180})", s)
    s = re.sub(r"\^\s*\{?\s*\\circ\s*\}?", "", s)
    for _ in range(3):  # repeated: "\Rightarrow \therefore"
        s2 = _LEADING.sub("", s)
        if s2 == s:
            break
        s = s2
    s = re.sub(r"\\frac\s*(\d)\s*(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt\s*(\d)", r"\\sqrt{\1}", s)
    s = _decimal_commas(s)
    s = re.sub(r"[\s.,;:]+$", "", s.strip())
    return re.sub(r"\s+", " ", s).strip()


def _split_top(s: str, tokens: list[tuple[str, str]]) -> tuple[list[str], list[str]]:
    """Split ``s`` on top-level (bracket depth 0) relation tokens."""
    parts: list[str] = []
    rels: list[str] = []
    depth = 0
    i, start = 0, 0
    while i < len(s):
        c = s[i]
        if c in "{([":
            depth += 1
        elif c in "})]":
            depth -= 1
        elif depth == 0:
            for tok, norm in tokens:
                if s.startswith(tok, i):
                    end = i + len(tok)
                    if tok.startswith("\\") and end < len(s) and s[end].isalpha():
                        continue  # e.g. \left, \leftarrow
                    if tok == "=" and i > 0 and s[i - 1] in "<>!\\":
                        continue
                    parts.append(s[start:i])
                    rels.append(norm)
                    i = end - 1
                    start = end
                    break
        i += 1
    parts.append(s[start:])
    return parts, rels


def _split_alts(s: str) -> list[str]:
    segs = [p for p in _OR.split(s)]
    out: list[str] = []
    for seg in segs:
        seg = seg.strip()
        if not seg:
            continue
        if "\\pm" in seg or "\\mp" in seg:
            out.append(seg.replace("\\pm", "+").replace("\\mp", "-"))
            out.append(seg.replace("\\pm", "-").replace("\\mp", "+"))
        else:
            out.append(seg)
    return out


def _to_expr(piece: str) -> Any:
    """Parse a relation-free piece; raise ValueError on failure."""
    piece = piece.strip()
    if not piece:
        raise ValueError("bagian kosong")
    if _l2s is None:
        raise ValueError("latex2sympy tidak tersedia")
    expr = guarded(_l2s, piece, timeout=3.0, default=None, heavy=False)
    if expr is None or not isinstance(expr, sp.Basic):
        raise ValueError(f"tidak bisa mem-parse: {piece}")
    if isinstance(expr, (sp.Eq, sp.core.relational.Relational, sp.logic.boolalg.BooleanFunction)):
        raise ValueError(f"relasi bersarang: {piece}")  # noqa: TRY004
    expr = guarded(expr.doit, timeout=3.0, default=expr, heavy=False)
    if expr.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
        raise ValueError("nilai tak terdefinisi")
    if expr.has(sp.Float):
        expr = guarded(
            sp.nsimplify, expr, rational=True, timeout=3.0, default=expr, heavy=False
        )
    return expr


def _parse_segment(seg: str) -> ParsedLine:
    parts, rels = _split_top(seg, _REL_TOKENS)
    try:
        exprs = [_to_expr(p) for p in parts]
    except ValueError as e:
        return ParsedLine("unparseable", error_msg=str(e), source=seg)
    if not rels:
        return ParsedLine("expression", lhs=exprs[0], rhs=None, exprs=exprs, source=seg)
    if all(r == "=" for r in rels):
        kind = "equation" if len(rels) == 1 else "chain"
        rel = "="
    else:
        kind, rel = "inequality", rels[0]
    return ParsedLine(
        kind, lhs=exprs[0], rhs=exprs[-1], exprs=exprs, rel=rel, rels=rels, source=seg
    )


def parse_line(latex: str) -> ParsedLine:
    """Parse one LaTeX line. Never raises."""
    try:
        s = clean_latex(latex or "")
        if not s:
            return ParsedLine("unparseable", error_msg="baris kosong", source=latex or "")
        if len(s) > MAX_LEN:
            return ParsedLine("unparseable", error_msg="baris terlalu panjang", source=s)
        danger = scan_dangerous(s)
        if danger:
            return ParsedLine("unparseable", error_msg=danger, source=s)
        lead = None
        m = _LEAD_REL.match(s)
        if m:
            lead = dict(_REL_TOKENS)[m.group(1)]
            s = s[m.end() :].strip()
            if not s:
                return ParsedLine("unparseable", error_msg="baris kosong", source=latex or "")
        segs = _split_alts(s)
        if not segs:
            return ParsedLine("unparseable", error_msg="baris kosong", source=s)
        parsed = [_parse_segment(seg) for seg in segs]
        bad = next((p for p in parsed if p.kind == "unparseable"), None)
        if bad is not None:
            return ParsedLine("unparseable", error_msg=bad.error_msg, source=s)
        first = parsed[0]
        first.alts = parsed[1:]
        first.source = s
        first.lead_rel = lead
        return first
    except Exception as e:  # pragma: no cover - defensive
        return ParsedLine("unparseable", error_msg=f"{type(e).__name__}: {e}", source=latex or "")
