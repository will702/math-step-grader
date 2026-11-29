# ruff: noqa: BLE001, S112
"""Equivalence of two parsed lines (expressions, equations, inequalities).

All functions return ``True`` / ``False`` / ``None`` (``None`` = undecidable within budget) and
never raise. Heavy SymPy calls go through :func:`mathgrader.grading._guard.guarded`.
"""

from __future__ import annotations

import random
import warnings
from dataclasses import replace

import numpy as np
import sympy as sp

from mathgrader.grading._guard import guarded
from mathgrader.grading.latex_to_sympy import ParsedLine

_EXACT_TOL = sp.Float(10) ** -30  # |value| below this (at 50 digits) counts as zero
_REL = {
    "=": sp.Eq, "!=": sp.Ne, "<=": sp.Le, "<": sp.Lt, ">=": sp.Ge, ">": sp.Gt,
}  # fmt: skip

# ---------------------------------------------------------------------------------------------
# numeric helpers
# ---------------------------------------------------------------------------------------------


def _sample_points(n_syms: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Complex-typed sample points: mostly positive reals plus a few negative reals."""
    pts = []
    for k in range(10):
        v = rng.uniform(0.3, 3.7, size=n_syms)
        if k >= 6:
            v = -rng.uniform(0.3, 3.7, size=n_syms)
        pts.append(v.astype(complex))
    return pts


def _eval_many(exprs: list[sp.Expr], syms: list[sp.Symbol]) -> list[list[complex | None]] | None:
    """Evaluate each expr at shared random points. ``None`` entries mark invalid values."""
    rng = np.random.default_rng(12345)
    pts = _sample_points(len(syms), rng)
    try:
        fns = [sp.lambdify(syms, e, modules="numpy") for e in exprs]
    except Exception:
        return None
    out: list[list[complex | None]] = [[] for _ in exprs]
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        for p in pts:
            for j, f in enumerate(fns):
                try:
                    v = complex(f(*p)) if syms else complex(f())
                except Exception:
                    out[j].append(None)
                    continue
                out[j].append(v if np.isfinite(v) else None)
    return out


def _nonzero(v: sp.Expr) -> bool | None:
    """Is a (numeric) value clearly non-zero at 50-digit precision? ``None`` if not a finite number."""
    try:
        if not v.is_number or v.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
            return None
        return bool(abs(v) > _EXACT_TOL)
    except Exception:
        return None


def _eval_at(e: sp.Expr, pt: dict) -> sp.Expr | None:
    """Exact substitution, then 50-digit evaluation; ``None`` at singular points."""
    v = e.subs(pt)  # exact first: evalf(subs=) would turn 0/0 into 0
    if v.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
        return None
    return v.evalf(50)


def _numeric_compare(a: sp.Expr, b: sp.Expr) -> bool | None:
    """Compare two expressions at random *exact rational* points with 50-digit evaluation.

    ``False`` on any real mismatch (no float relative tolerance, so ``x + 10^9`` vs
    ``x + 10^9 + 1`` differ).
    """
    syms = sorted(a.free_symbols | b.free_symbols, key=lambda s: s.name)
    rng = random.Random(12345)
    valid = 0
    for k in range(10):
        sign = -1 if k >= 6 else 1
        pt = {s: sp.Rational(sign * rng.randint(2, 40), rng.choice((1, 3, 7, 10))) for s in syms}
        try:
            va = guarded(lambda pt=pt: _eval_at(a, pt), timeout=2.0, default=None, heavy=False)
            vb = guarded(lambda pt=pt: _eval_at(b, pt), timeout=2.0, default=None, heavy=False)
            if va is None or vb is None:
                continue
            if k >= 6 and (abs(sp.im(va)) > _EXACT_TOL or abs(sp.im(vb)) > _EXACT_TOL):
                continue  # branch cuts: only compare negative points when both are real
            diff = va - vb
        except Exception:
            continue
        nz = _nonzero(diff)
        if nz is None:
            continue
        if nz:
            return False
        valid += 1
    return True if valid >= 3 else None


def expr_equiv(a: sp.Expr, b: sp.Expr) -> bool | None:
    """Are two SymPy expressions identical as functions?"""
    try:
        d = a - b
        if d == 0:
            return True
        if d.is_Number:
            return False
        if not d.free_symbols:
            z = guarded(lambda: sp.simplify(d) == 0, timeout=1.0, default=None, heavy=False)
            if z:
                return True
            v = guarded(lambda: d.evalf(50), timeout=2.0, default=None, heavy=False)
            nz = _nonzero(v) if v is not None else None
            if nz is None:
                return None
            return not nz
        res = _numeric_compare(a, b)
        if res is not None:
            return res
        z = guarded(lambda: sp.simplify(d) == 0, timeout=2.0, default=None)
        return True if z else None
    except Exception:
        return None


def _const_ratio(d_new: sp.Expr, d_old: sp.Expr) -> sp.Expr | None | bool:
    """Return the constant ``c`` with ``d_new = c * d_old``; ``False`` if none; ``None`` unknown."""
    if d_old == 0 and d_new == 0:
        return sp.Integer(1)
    if d_old == 0 or d_new == 0:
        return False
    ratio = guarded(lambda: sp.cancel(sp.together(d_new / d_old)), timeout=2.0, default=None)
    if ratio is not None and ratio.is_number and ratio != 0:
        return ratio
    if ratio is not None and not ratio.free_symbols:
        return False
    if ratio is not None and ratio.is_rational_function():
        return False  # cancelled rational function that is not constant
    # numeric fallback: ratio constant across random points
    syms = sorted(d_new.free_symbols | d_old.free_symbols, key=lambda s: s.name)
    vals = _eval_many([d_new, d_old], syms)
    if vals is None:
        return None
    rs = [vn / vo for vn, vo in zip(*vals, strict=True) if vn is not None and vo not in (None, 0)]
    if len(rs) < 3:
        return None
    if all(abs(r - rs[0]) <= 1e-6 * (1 + abs(rs[0])) for r in rs) and abs(rs[0]) > 1e-9:
        return sp.nsimplify(float(rs[0].real)) if abs(rs[0].imag) < 1e-9 else None
    return False


# ---------------------------------------------------------------------------------------------
# relation semantics
# ---------------------------------------------------------------------------------------------


def _disjuncts(p: ParsedLine) -> list[ParsedLine]:
    return [p, *p.alts]


def _conditions(p: ParsedLine) -> list[sp.Basic]:
    """sympy relationals (or True/False) of one disjunct (conjunction of consecutive pairs)."""
    return [_REL[r](p.exprs[i], p.exprs[i + 1]) for i, r in enumerate(p.rels)]


def _all_symbols(*ps: ParsedLine) -> set[sp.Symbol]:
    syms: set[sp.Symbol] = set()
    for p in ps:
        for q in _disjuncts(p):
            for e in q.exprs:
                syms |= e.free_symbols
    return syms


def _solution_set(p: ParsedLine, sym: sp.Symbol) -> sp.Set | None:
    total: sp.Set = sp.S.EmptySet
    for q in _disjuncts(p):
        cur: sp.Set = sp.S.Reals
        for c in _conditions(q):
            s = guarded(lambda c=c: sp.solveset(c, sym, sp.S.Reals), timeout=3.0, default=None)
            if s is None or isinstance(s, sp.ConditionSet) or s.has(sp.ConditionSet):
                return None
            cur = cur.intersect(s)
        total = total.union(cur)
    return total


def _sets_equal(a: sp.Set, b: sp.Set) -> bool | None:
    if a == b:
        return True
    r1 = guarded(lambda: a.is_subset(b), timeout=2.0, default=None)
    r2 = guarded(lambda: b.is_subset(a), timeout=2.0, default=None)
    if r1 is False or r2 is False:
        return False
    if r1 and r2:
        return True
    return None


def _is_ineq(p: ParsedLine) -> bool:
    return p.kind == "inequality"


def _normal_form(p: ParsedLine) -> tuple[str, sp.Expr] | None:
    """Single-condition relation as ``(op, D)`` meaning ``D op 0`` with op in = != < <=."""
    if len(p.rels) != 1 or p.alts:
        return None
    r, a, b = p.rels[0], p.exprs[0], p.exprs[1]
    if r in (">", ">="):
        return ("<" if r == ">" else "<="), b - a
    return r, a - b


def _rearranged_equiv(old: ParsedLine, new: ParsedLine) -> bool | None:
    """Single equations that are not proportional may still be rearrangements of each other:
    solve both for a shared symbol and compare the solution sets."""
    syms = sorted(_all_symbols(old) & _all_symbols(new), key=lambda x: x.name)
    for sym in syms:
        sols = []
        for p in (old, new):
            eq = sp.Eq(p.exprs[0], p.exprs[1])
            r = guarded(lambda eq=eq, sym=sym: sp.solve(eq, sym), timeout=3.0, default=None)
            if not r or not isinstance(r, list):
                sols = None
                break
            sols.append(r)
        if sols is None:
            continue
        so, sn = sols
        verdict: bool | None = True
        for xs, ys in ((so, sn), (sn, so)):
            for x in xs:
                res = [expr_equiv(x, y) for y in ys]
                if any(r is True for r in res):
                    continue
                if all(r is False for r in res):
                    return False
                verdict = None
        if verdict:
            return True
    return None


def _multivar_relation_equiv(old: ParsedLine, new: ParsedLine) -> bool | None:
    no, nn = _normal_form(old), _normal_form(new)
    if no is None or nn is None:
        return None
    if no[0] != nn[0]:
        return False
    c = _const_ratio(nn[1], no[1])
    if c is None:
        return None
    if c is False:
        if no[0] in ("=", "!="):
            return _rearranged_equiv(old, new)  # e.g. F = ma  ->  a = F/m
        return False
    if no[0] in ("<", "<="):
        return bool(c > 0) if c.is_number else None
    return True


def relation_equiv(old: ParsedLine, new: ParsedLine) -> bool | None:
    """Equivalence of two relation lines (equations / inequalities / chains / disjunctions)."""
    syms = _all_symbols(old, new)
    if len(syms) <= 1:
        sym = next(iter(syms)) if syms else sp.Symbol("x")
        s_old, s_new = _solution_set(old, sym), _solution_set(new, sym)
        if s_old is not None and s_new is not None:
            res = _sets_equal(s_old, s_new)
            if res is not None:
                return res
        if _is_ineq(old) or _is_ineq(new):
            return None
    res = _multivar_relation_equiv(old, new)
    if res is not None:
        return res
    return None


def _as_exprs(p: ParsedLine) -> list[sp.Expr]:
    """Expressions that a bare expression line may legitimately be compared with."""
    out: list[sp.Expr] = []
    if len(p.exprs) >= 2 and not p.alts:
        out.extend(p.exprs)
        if len(p.exprs) == 2:
            out.append(p.exprs[0] - p.exprs[1])
    return out


def _is_relation(p: ParsedLine) -> bool:
    return p.kind in ("equation", "chain", "inequality")


def equivalent(ref: ParsedLine, new: ParsedLine) -> bool | None:
    """Is ``new`` a valid (equivalent) next step after ``ref``?"""
    try:
        if ref.kind == "expression" and new.kind == "expression":
            return expr_equiv(ref.exprs[0], new.exprs[0])
        if _is_relation(ref) and _is_relation(new):
            return relation_equiv(ref, new)
        if ref.kind == "expression" and _is_relation(new):
            # expression -> equation: the expression must reappear as a side of the equation
            res = [expr_equiv(ref.exprs[0], e) for q in _disjuncts(new) for e in q.exprs]
            if any(r is True for r in res):
                return True
            return None if any(r is None for r in res) else False
        if _is_relation(ref) and new.kind == "expression":
            # equation -> bare expression (student dropped "= 0"): must match a side or lhs-rhs
            res = [expr_equiv(e, new.exprs[0]) for e in _as_exprs(ref)]
            if any(r is True for r in res):
                return True
            return None if any(r is None for r in res) else False
    except Exception:
        return None
    return None


def resolve_continuation(
    ref: ParsedLine | None, new: ParsedLine
) -> tuple[ParsedLine, ParsedLine | None]:
    """Resolve a line that starts with a relation (``= x+1``, ``< 5``) using the reference line.

    Returns ``(resolved_new, comparison_ref)``. ``= expr`` is an expression equal to the
    reference's last expression (rhs for an equation); other leading relations prepend that
    expression to form a full relation. Lines without a leading relation pass through unchanged.
    """
    if new.lead_rel is None:
        return new, ref
    base = replace(new, lead_rel=None)
    if ref is None or not ref.exprs:
        return base, ref
    prev = ref.exprs[-1]
    if new.lead_rel == "=" and new.kind == "expression":
        return base, ParsedLine("expression", lhs=prev, exprs=[prev], source=ref.source)
    rels = [new.lead_rel, *new.rels]
    exprs = [prev, *new.exprs]
    kind = "chain" if all(r == "=" for r in rels) else "inequality"
    rel = "=" if kind == "chain" and len(rels) == 1 else rels[0]
    if kind == "chain" and len(rels) == 1:
        kind = "equation"
    return (
        replace(base, kind=kind, lhs=prev, rhs=exprs[-1], exprs=exprs, rel=rel, rels=rels),
        ref,
    )


def advance_ref(ref: ParsedLine | None, new: ParsedLine) -> ParsedLine:
    """Reference for the next comparison: an equation stays the reference across bare rewrites."""
    if ref is not None and _is_relation(ref) and new.kind == "expression":
        return ref
    return new
