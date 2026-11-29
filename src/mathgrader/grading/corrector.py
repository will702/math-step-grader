# ruff: noqa: BLE001
"""Suggest a correct replacement for a wrong step."""

from __future__ import annotations

import re

import editdistance
import sympy as sp

from mathgrader.grading._guard import guarded
from mathgrader.grading.equivalence import equivalent
from mathgrader.grading.latex_to_sympy import ParsedLine, clean_latex, parse_line

_TOKEN = re.compile(r"\\[a-zA-Z]+|\d+|[a-zA-Z]|\S")


def _tokens(s: str) -> list[str]:
    return _TOKEN.findall(clean_latex(s))


def _transforms(e: sp.Expr) -> list[sp.Expr]:
    """Alternative forms of an expression (each computed under a time budget)."""
    outs: list[sp.Expr] = []
    for fn in (sp.expand, sp.factor, sp.cancel, sp.together, sp.apart, sp.simplify, sp.powsimp):
        r = guarded(fn, e, timeout=2.0, default=None)
        if r is not None:
            outs.append(r)
    return outs


def _parse_to_line(p: ParsedLine, new_exprs: list[sp.Expr]) -> ParsedLine:
    return ParsedLine(p.kind, new_exprs[0], new_exprs[-1], new_exprs, p.rel, rels=list(p.rels))


def _lin(e: sp.Expr, sym: sp.Symbol) -> tuple[sp.Expr, sp.Expr] | None:
    """(a, b) with e = a*sym + b if e is linear in ``sym`` (no other symbols), else None."""
    if e.free_symbols - {sym}:
        return None
    p = sp.Poly(sp.expand(e), sym)
    return (p.coeff_monomial(sym), p.coeff_monomial(1)) if p.degree() <= 1 else None


def _equation_candidates(prev: ParsedLine, want_solved: bool) -> list[sp.Basic]:
    lhs, rhs = prev.exprs[0], prev.exprs[-1]
    cands: list[sp.Basic] = []
    syms = sorted(lhs.free_symbols | rhs.free_symbols, key=lambda s: s.name)
    for s in syms:
        sol = guarded(lambda s=s: sp.solveset(sp.Eq(lhs, rhs), s, sp.S.Reals), timeout=3.0)
        if isinstance(sol, sp.FiniteSet) and len(syms) == 1 and len(sol) == 1:
            cands.append(sp.Eq(s, next(iter(sol))))
        elif isinstance(sol, sp.FiniteSet) and len(syms) == 1 and sol:
            cands.extend(sp.Eq(s, v) for v in sol)  # joined later
        elif len(syms) > 1:
            sols = guarded(lambda s=s: sp.solve(sp.Eq(lhs, rhs), s), timeout=3.0)
            if sols and len(sols) == 1:
                cands.append(sp.Eq(s, sp.simplify(sols[0])))
    if want_solved and cands:
        return cands
    solved, cands = cands, []
    if len(syms) == 1:
        lin_l, lin_r = _lin(lhs, syms[0]), _lin(rhs, syms[0])
        if lin_l and lin_r and lin_l[0] != lin_r[0]:  # collected form: (a-c) x = d-b
            cands.append(sp.Eq((lin_l[0] - lin_r[0]) * syms[0], lin_r[1] - lin_l[1]))
    for f in _transforms(lhs):
        for g in _transforms(rhs):
            cands.append(sp.Eq(f, g, evaluate=False))
    diff = guarded(sp.expand, lhs - rhs, timeout=2.0)
    if diff is not None:
        cands.append(sp.Eq(diff, 0, evaluate=False))
        fd = guarded(sp.factor, diff, timeout=2.0)
        if fd is not None:
            cands.append(sp.Eq(fd, 0, evaluate=False))
    return cands or solved


def _latex_of(c: sp.Basic | list[sp.Basic]) -> str:
    return sp.latex(c).replace(r"\left(", "(").replace(r"\right)", ")")


def suggest_correction(prev_correct_latex: str, wrong_latex: str) -> str | None:
    """A correct next step after ``prev_correct_latex`` in the shape of ``wrong_latex``.

    Equation steps: if the student isolated a variable, give the solved form (``x = 2``, roots
    joined with ``\\text{ atau }``); otherwise the simplified / expanded / factored / rearranged
    form of the previous step closest (token edit distance) to the student's line. Returns
    ``None`` when nothing safe can be produced.
    """
    try:
        prev = parse_line(prev_correct_latex)
        wrong = parse_line(wrong_latex)
        if prev.kind == "unparseable":
            return None
        wrong_toks = _tokens(wrong_latex)

        if prev.kind in ("equation", "chain", "inequality") and not prev.alts:
            solved_shape = (
                wrong.kind == "equation"
                and wrong.lhs is not None
                and isinstance(wrong.lhs, sp.Symbol)
            ) or (wrong.kind == "equation" and isinstance(wrong.rhs, sp.Symbol))
            if prev.kind == "equation":
                cands = _equation_candidates(prev, solved_shape)
                if solved_shape and not cands:
                    cands = _equation_candidates(prev, False)
                several = (
                    solved_shape
                    and len(cands) > 1
                    and all(isinstance(c, sp.Eq) for c in cands)
                    and len({c.lhs for c in cands}) == 1
                )
                if several:  # several roots
                    roots = sorted(cands, key=lambda c: sp.default_sort_key(c.rhs))
                    return r" \text{ atau } ".join(sp.latex(c) for c in roots)
                cands = [c for c in cands if _valid_eq(prev, c)]
            else:
                cands = _ineq_candidates(prev)
            return _closest(cands, prev_correct_latex, wrong_toks)

        if prev.kind == "expression":
            e = prev.exprs[0]
            cands = [t for t in _transforms(e) if equivalent(prev, _expr_line(t)) is not False]
            return _closest(cands, prev_correct_latex, wrong_toks)
        return None
    except Exception:
        return None


def _expr_line(e: sp.Expr) -> ParsedLine:
    return ParsedLine("expression", e, None, [e])


def _ineq_candidates(prev: ParsedLine) -> list[sp.Basic]:
    rel = sp.Rel(prev.exprs[0], prev.exprs[1], prev.rels[0].replace("!=", "!="))
    syms = rel.free_symbols
    if len(syms) != 1:
        return []
    s = next(iter(syms))
    sol = guarded(lambda: sp.solveset(rel, s, sp.S.Reals), timeout=3.0)
    if sol is None or isinstance(sol, sp.ConditionSet):
        return []
    try:
        return [sol.as_relational(s)]
    except Exception:
        return []


def _valid_eq(prev: ParsedLine, c: sp.Basic) -> bool:
    if not isinstance(c, sp.Eq):
        return False
    new = ParsedLine("equation", c.lhs, c.rhs, [c.lhs, c.rhs], "=", rels=["="])
    return equivalent(prev, new) is not False


def _closest(cands: list[sp.Basic], prev_latex: str, wrong_toks: list[str]) -> str | None:
    prev_toks = _tokens(prev_latex)
    best: tuple[int, str] | None = None
    seen: set[str] = set()
    for c in cands:
        latex = _latex_of(c)
        if latex in seen:
            continue
        seen.add(latex)
        toks = _tokens(latex)
        if toks == prev_toks:
            continue  # no progress
        d = editdistance.eval(toks, wrong_toks) if wrong_toks else len(toks)
        if best is None or d < best[0]:
            best = (d, latex)
    return best[1] if best else None
