# ruff: noqa: BLE001, S112
"""Synthetic SMP/SMA solution chains (with optional injected, propagated errors).

A :class:`Chain` is ``given line + ops``; every op maps the previous :class:`Line` to the next
one using real algebra (SymPy), so an injected error at index ``i`` is *re-derived* through the
remaining ops (the student keeps working correctly from their wrong line) and
``first_error_line == i`` by construction.

Families: linear equations (1 and 2 sides, parentheses, fractions), linear inequalities,
quadratics by factoring, expanding (FOIL / distribution) and factoring expressions, fraction
simplification, exponent laws.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
import sympy as sp

from mathgrader.grading.equivalence import equivalent
from mathgrader.grading.latex_to_sympy import parse_line

x = sp.Symbol("x")
REL_TEX = {"=": "=", "<": "<", ">": ">", "<=": r"\le", ">=": r"\ge"}
ERROR_TYPES = (
    "sign_flip", "wrong_distribution", "dropped_term", "arithmetic", "exponent_error", "wrong_move"
)  # fmt: skip


# ---------------------------------------------------------------------------------------------
# lines & printing
# ---------------------------------------------------------------------------------------------


def _clean(s: str) -> str:
    return s.replace(r"\left(", "(").replace(r"\right)", ")")


def tex_expr(e: sp.Expr) -> str:
    """Natural-order LaTeX of an evaluated expression (factored products ordered by root size)."""
    if e.is_Mul:
        fs = list(sp.Mul.make_args(e))
        adds = [f for f in fs if f.is_Add or (f.is_Pow and f.base.is_Add and f.exp.is_Integer)]
        rest = [f for f in fs if f not in adds]
        if adds and all(f.is_Number or f.is_Symbol or (f.is_Pow and f.base.is_Symbol) for f in rest):
            def key(f: sp.Expr) -> tuple:
                b = f.base if f.is_Pow else f
                return (abs(b.subs(x, 0)), -sp.degree(b, x) if b.has(x) else 0)

            adds.sort(key=key)
            coef = [f for f in rest if f.is_Number]
            c = sp.Mul(*coef) if coef else sp.Integer(1)
            head = "" if c == 1 else ("-" if c == -1 else sp.latex(c) + " ")
            syms = "".join(sp.latex(f) + " " for f in rest if not f.is_Number)
            body = ""
            for f in adds:
                if f.is_Pow:
                    body += f"({sp.latex(f.base, order='lex')})^{{{f.exp}}}"
                else:
                    body += f"({sp.latex(f, order='lex')})"
            return _clean((head + syms + body).strip())
    return _clean(sp.latex(e, order="lex"))


@dataclass
class Line:
    """One displayed step. ``lhs``/``rhs`` hold the *math* (evaluated); ``fixed_tex`` overrides
    printing for hand-formatted intermediate steps (``7 - 3``, ``\\frac{4}{2}`` ...)."""

    kind: str  # 'eq' | 'ineq' | 'expr' | 'roots'
    lhs: sp.Expr
    rhs: sp.Expr | None = None
    rel: str = "="
    fixed_tex: str | None = None
    dist: tuple | None = None  # (side, coef, inner Add, rest) for wrong_distribution
    pow: tuple | None = None  # (base, exp): line is base**exp (numeric bases stay unevaluated)

    @property
    def tex(self) -> str:
        if self.fixed_tex is not None:
            return self.fixed_tex
        if self.kind == "expr":
            return tex_expr(self.lhs)
        if self.kind == "roots":
            roots = sorted(self.rhs.args, key=sp.default_sort_key)
            return r" \text{ atau } ".join(f"x = {tex_expr(r)}" for r in roots)
        return f"{tex_expr(self.lhs)} {REL_TEX[self.rel]} {tex_expr(self.rhs)}"


def _num(c: sp.Expr) -> str:
    return sp.latex(c)


def _poly_tex(terms: list[tuple[sp.Expr, str]]) -> str:
    """Join ``(coef, monomial)`` terms with natural signs; monomial '' = constant."""
    out = ""
    for c, mono in terms:
        sign = "-" if c < 0 else "+"
        a = abs(c)
        body = _num(a) if (mono == "" or a != 1) else ""
        body += mono
        if not out:
            out = ("-" if sign == "-" else "") + body
        else:
            out += f" {sign} {body}"
    return out


def _coeffs(e: sp.Expr) -> tuple[sp.Expr, sp.Expr] | None:
    p = sp.Poly(sp.expand(e), x)
    if p.degree() > 1:
        return None
    return p.coeff_monomial(x), p.coeff_monomial(1)


# ---------------------------------------------------------------------------------------------
# ops: Line -> Line | None
# ---------------------------------------------------------------------------------------------

Op = Callable[[Line], "Line | None"]


def op_distribute(L: Line) -> Line | None:
    return Line(L.kind, sp.expand(L.lhs), sp.expand(L.rhs), L.rel)


def op_move(L: Line) -> Line | None:
    """Collect x-terms left, constants right, shown unsimplified: ``ax - cx = d - b``."""
    ca, cb = _coeffs(L.lhs) or (None, None)
    cc, cd = _coeffs(L.rhs) or (None, None)
    if ca is None or cc is None or ca == 0:
        return None
    if cc == 0 and cb == 0:
        return None
    left_terms = [(ca, "x")] + ([(-cc, "x")] if cc != 0 else [])
    right_terms = ([(cd, "")] if cd != 0 else []) + ([(-cb, "")] if cb != 0 else [])
    if not right_terms:
        right_terms = [(sp.Integer(0), "")]
    # keep the written form close to what students write: "a x" with explicit spaces
    tex = f"{_poly_tex(left_terms)} {REL_TEX[L.rel]} {_poly_tex(right_terms)}"
    return Line(L.kind, (ca - cc) * x, cd - cb, L.rel, fixed_tex=tex)


def op_combine(L: Line) -> Line | None:
    k = _coeffs(L.lhs)
    m = _coeffs(L.rhs)
    if k is None or m is None:
        return None
    # move any leftovers so that lhs = K x, rhs = M
    return Line(L.kind, (k[0] - m[0]) * x, m[1] - k[1], L.rel)


def make_op_divide(show_frac: bool) -> Op:
    def op(L: Line) -> Line | None:
        co = _coeffs(L.lhs)
        if co is None or co[0] == 0 or co[1] != 0 or L.rhs.has(x):
            return None
        k = co[0]
        rel = L.rel
        if k < 0 and rel in ("<", ">", "<=", ">="):
            rel = {"<": ">", ">": "<", "<=": ">=", ">=": "<="}[rel]
        val = sp.Rational(L.rhs) / k if L.rhs.is_Rational else L.rhs / k
        tex = None
        if show_frac and L.rhs.is_Integer and abs(k) != 1:
            tex = f"x {REL_TEX[rel]} \\frac{{{L.rhs}}}{{{k}}}"
        return Line(L.kind, x, val, rel, fixed_tex=tex)

    return op


def op_value(L: Line) -> Line | None:
    return Line(L.kind, L.lhs, L.rhs, L.rel)


def make_op_clear(den: int, num: sp.Expr) -> Op:
    def op(L: Line) -> Line | None:
        rhs = L.rhs * den
        tex = f"{tex_expr(num)} {REL_TEX[L.rel]} {tex_expr(L.rhs)} \\cdot {den}"
        return Line(L.kind, sp.together(L.lhs * den), rhs, L.rel, fixed_tex=tex)

    return op


def op_factor_quad(L: Line) -> Line | None:
    p = sp.expand(L.lhs - L.rhs)
    if not p.has(x) or sp.Poly(p, x).degree() < 2:
        return None
    c, facs = sp.factor_list(p)
    if any(sp.Poly(f, x).degree() != 1 for f, _ in facs) or not c.is_Integer:
        return None
    facs = sorted(facs, key=lambda fm: (abs(fm[0].subs(x, 0)), fm[0].subs(x, 0)))
    s = ("" if c == 1 else ("-" if c == -1 else f"{c}"))
    for f, m in facs:
        txt = "x" if f == x else f"({sp.latex(f, order='lex')})"
        s += txt + (f"^{{{m}}}" if m > 1 else "")
    prod = sp.Mul(c, *[f**m for f, m in facs])
    return Line("eq", prod, sp.Integer(0), "=", fixed_tex=f"{s} = 0")


def op_roots(L: Line) -> Line | None:
    sols = sp.solve(sp.expand(L.lhs - L.rhs), x)
    if not sols or not all(s.is_Rational for s in sols):
        return None
    return Line("roots", x, sp.FiniteSet(*sols))


def op_factor_expr(L: Line) -> Line | None:
    f = sp.factor(L.lhs)
    if f == L.lhs or f.is_Add:
        return None
    return Line("expr", f)


def op_expand_expr(L: Line) -> Line | None:
    return Line("expr", sp.expand(L.lhs))


def op_cancel(L: Line) -> Line | None:
    return Line("expr", sp.cancel(sp.together(L.lhs)))


def make_op_tex(math: sp.Expr, tex: str) -> Op:
    """Show a hand-formatted intermediate step of an expression chain."""

    def op(L: Line) -> Line | None:
        return Line("expr", math, fixed_tex=tex)

    return op


# ---------------------------------------------------------------------------------------------
# chains
# ---------------------------------------------------------------------------------------------


@dataclass
class Chain:
    lines: list[Line]
    ops: list[Op]
    family: str
    steps: list[str] = field(default_factory=list)
    first_error_line: int | None = None
    error_type: str | None = None

    def __post_init__(self) -> None:
        if not self.steps:
            self.steps = [ln.tex for ln in self.lines]


def _derive(given: Line, ops: list[Op], start: int = 0, lines: list[Line] | None = None):
    lines = list(lines or [given])
    for op in ops[start:]:
        nxt = op(lines[-1])
        if nxt is None:
            return None
        lines.append(nxt)
    return lines


def _dedupe(lines: list[Line], ops: list[Op]) -> tuple[list[Line], list[Op]]:
    """Drop consecutive duplicate lines (keep the first)."""
    keep_l, keep_o = [lines[0]], []
    for i in range(1, len(lines)):
        if lines[i].tex.replace(" ", "") == keep_l[-1].tex.replace(" ", ""):
            continue
        keep_l.append(lines[i])
        keep_o.append(ops[i - 1])
    return keep_l, keep_o


def _build(given: Line, ops: list[Op], family: str) -> Chain | None:
    lines = _derive(given, ops)
    if lines is None:
        return None
    lines, ops = _dedupe(lines, ops)
    if len(lines) < 2:
        return None
    return Chain(lines, ops, family)


def _nz(rng: random.Random, lo: int, hi: int, avoid: tuple[int, ...] = (0,)) -> int:
    while True:
        v = rng.randint(lo, hi)
        if v not in avoid:
            return v


def _rel_pair(rng: random.Random) -> str:
    return rng.choice(["<", ">", "<=", ">="])


def gen_linear(rng: random.Random, ineq: bool = False) -> Chain | None:
    rel = _rel_pair(rng) if ineq else "="
    variant = rng.choice(["simple", "simple", "paren", "paren_const", "both", "frac"])
    x0 = rng.randint(-9, 9)
    a = _nz(rng, -9, 9, (0, 1, -1))
    b = _nz(rng, -12, 12)
    if variant == "simple":
        c = a * x0 + b if rng.random() < 0.75 else rng.randint(-20, 20)
        given = Line("ineq" if ineq else "eq", a * x + b, sp.Integer(c), rel)
        ops: list[Op] = [op_move, op_combine]
    elif variant in ("paren", "paren_const"):
        p = _nz(rng, -9, 9)
        q = _nz(rng, -9, 9) if variant == "paren_const" else 0
        c = a * (x0 + p) + q
        c = c if rng.random() < 0.8 else rng.randint(-30, 30)
        inner = x + p
        given = Line("ineq" if ineq else "eq", sp.expand(a * inner + q), sp.Integer(c), rel,
                     fixed_tex=None, dist=("lhs", sp.Integer(a), inner, sp.Integer(q)))  # fmt: skip
        tex_l = f"{a}({sp.latex(inner, order='lex')})" + (f" {'+' if q > 0 else '-'} {abs(q)}" if q else "")
        given = replace(given, fixed_tex=f"{tex_l} {REL_TEX[rel]} {c}")
        ops = [op_distribute, op_move, op_combine]
    elif variant == "both":
        cc = _nz(rng, -9, 9, (0, a))
        d = a * x0 + b - cc * x0
        d = d if rng.random() < 0.8 else rng.randint(-20, 20)
        given = Line("ineq" if ineq else "eq", a * x + b, cc * x + d, rel)
        ops = [op_move, op_combine]
    else:  # frac: (x+p)/den = c
        den = rng.choice([2, 3, 4, 5, 6])
        p = _nz(rng, -9, 9)
        c = rng.randint(-6, 8)
        num = x + p
        given = Line("ineq" if ineq else "eq", num / den, sp.Integer(c), rel,
                     fixed_tex=f"\\frac{{{sp.latex(num, order='lex')}}}{{{den}}} {REL_TEX[rel]} {c}")  # fmt: skip
        ops = [make_op_clear(den, num), op_move, op_combine]
    tail: list[Op] = [make_op_divide(rng.random() < 0.5), op_value]
    return _build(given, ops + tail, "linear_ineq" if ineq else "linear")


def gen_quadratic(rng: random.Random) -> Chain | None:
    p, q = rng.randint(-8, 8), rng.randint(-8, 8)
    lead = rng.choice([1, 1, 1, 1, 2, 3])
    poly = sp.expand(lead * (x - p) * (x - q))
    if rng.random() < 0.25:  # difference of squares
        k = rng.randint(2, 9)
        poly = x**2 - k**2
    given = Line("eq", poly, sp.Integer(0), "=")
    return _build(given, [op_factor_quad, op_roots], "quadratic")


def gen_expand(rng: random.Random) -> Chain | None:
    if rng.random() < 0.6:
        p, r = rng.choice([1, 1, 1, 2, 3]), rng.choice([1, 1, 2])
        q, s = _nz(rng, -9, 9), _nz(rng, -9, 9)
        f1, f2 = p * x + q, r * x + s
        tex = f"({sp.latex(f1, order='lex')})({sp.latex(f2, order='lex')})"
        given = Line("expr", sp.expand(f1 * f2), fixed_tex=tex)
        foil = [(p * r, "x^{2}"), (p * s, "x"), (q * r, "x"), (q * s, "")]
        foil = [(sp.Integer(c), m) for c, m in foil]
        ops: list[Op] = [make_op_tex(sp.expand(f1 * f2), _poly_tex(foil)), op_expand_expr]
        return _build(given, ops, "expand_foil")
    a, b, c = _nz(rng, -5, 5, (0, 1, -1)), _nz(rng, -5, 5), _nz(rng, -9, 9)
    d, e, f = _nz(rng, -5, 5, (0, 1, -1)), _nz(rng, -5, 5), _nz(rng, -9, 9)
    g1, g2 = b * x + c, e * x + f
    tex = (
        f"{a}({sp.latex(g1, order='lex')}) {'+' if d > 0 else '-'} {abs(d)}"
        f"({sp.latex(g2, order='lex')})"
    )
    total = sp.expand(a * g1 + d * g2)
    given = Line("expr", total, fixed_tex=tex,
                 dist=("lhs", sp.Integer(a), g1, sp.expand(d * g2)))  # fmt: skip
    mid = _poly_tex([(sp.Integer(a * b), "x"), (sp.Integer(a * c), ""),
                     (sp.Integer(d * e), "x"), (sp.Integer(d * f), "")])  # fmt: skip
    return _build(given, [make_op_tex(total, mid), op_expand_expr], "expand_dist")


def gen_factor(rng: random.Random) -> Chain | None:
    r = rng.random()
    if r < 0.4:
        p, q = _nz(rng, -9, 9), _nz(rng, -9, 9)
        poly = sp.expand((x + p) * (x + q))
    elif r < 0.7:
        k = rng.randint(2, 9)
        poly = x**2 - k**2
    else:
        a, b = _nz(rng, 2, 6), _nz(rng, -9, 9)
        poly = sp.expand(a * x * (x + b)) if rng.random() < 0.5 else a * x + a * b
    given = Line("expr", poly)
    return _build(given, [op_factor_expr], "factor")


def gen_fraction(rng: random.Random) -> Chain | None:
    if rng.random() < 0.4:
        g = rng.randint(2, 9)
        a, b = rng.sample([2, 3, 4, 5, 7, 8, 9], 2)
        num, den = a * g, b * g
        given = Line("expr", sp.Rational(num, den), fixed_tex=f"\\frac{{{num}}}{{{den}}}")
        mid = f"\\frac{{{a} \\cdot {g}}}{{{b} \\cdot {g}}}"
        return _build(given, [make_op_tex(sp.Rational(num, den), mid), op_value], "fraction")
    r, s = _nz(rng, -8, 8), _nz(rng, -8, 8, (0,))
    num_poly = sp.expand((x - r) * (x - s))
    den_poly = x - r
    given = Line("expr", sp.cancel(num_poly / den_poly),
                 fixed_tex=f"\\frac{{{tex_expr(num_poly)}}}{{{tex_expr(den_poly)}}}")  # fmt: skip
    fa = "(" + sp.latex(sp.Add(x, -r, evaluate=False), order="none") + ")"
    fb = "(" + sp.latex(sp.Add(x, -s, evaluate=False), order="none") + ")"
    ordered = sorted([(abs(r), fa), (abs(s), fb)])
    mid_num = ordered[0][1] + ordered[1][1]
    mid = f"\\frac{{{mid_num}}}{{{tex_expr(den_poly)}}}"
    return _build(given, [make_op_tex(sp.cancel(num_poly / den_poly), mid), op_cancel], "fraction")


def gen_exponent(rng: random.Random) -> Chain | None:
    kind = rng.choice(["mul", "div", "pow"])
    numeric = rng.random() < 0.4 and kind != "pow"
    base_tex, base = ("2", sp.Integer(rng.choice([2, 3, 5]))) if numeric else ("x", x)
    if numeric:
        base_tex = str(base)
    m, n = rng.randint(2, 9), rng.randint(2, 6)
    if kind == "mul":
        given_tex = f"{base_tex}^{{{m}}} \\cdot {base_tex}^{{{n}}}"
        mid_tex = f"{base_tex}^{{{m}+{n}}}"
        e = m + n
    elif kind == "div":
        m = m + n
        given_tex = f"\\frac{{{base_tex}^{{{m}}}}}{{{base_tex}^{{{n}}}}}"
        mid_tex = f"{base_tex}^{{{m}-{n}}}"
        e = m - n
    else:
        given_tex = f"({base_tex}^{{{m}}})^{{{n}}}"
        mid_tex = f"{base_tex}^{{{m} \\cdot {n}}}"
        e = m * n
        numeric = False
    given = Line("expr", base**e, fixed_tex=given_tex, pow=(base, e))
    step1 = Line("expr", base**e, fixed_tex=mid_tex, pow=(base, e))
    step2 = Line("expr", base**e, fixed_tex=f"{base_tex}^{{{e}}}", pow=(base, e))
    del step2
    # later ops recompute from the *previous line's* power meta (propagates injected errors)
    ops: list[Op] = [lambda L, s=step1: s, _pow_simplify(base_tex)]
    if numeric:
        ops.append(_pow_number)
    return _build(given, ops, "exponent")


def _pow_simplify(base_tex: str) -> Op:
    def op(L: Line) -> Line | None:
        if L.pow is None:
            return None
        b, e = L.pow
        return Line("expr", b**e, fixed_tex=f"{base_tex}^{{{e}}}", pow=(b, e))

    return op


def _pow_number(L: Line) -> Line | None:
    if L.pow is None:
        return None
    b, e = L.pow
    return Line("expr", b**e)


GENERATORS: list[tuple[str, Callable[[random.Random], Chain | None], float]] = [
    ("linear", lambda r: gen_linear(r), 4.0),
    ("linear_ineq", lambda r: gen_linear(r, ineq=True), 1.2),
    ("quadratic", gen_quadratic, 2.0),
    ("expand", gen_expand, 1.5),
    ("factor", gen_factor, 1.0),
    ("fraction", gen_fraction, 1.0),
    ("exponent", gen_exponent, 1.5),
]


def make_chain(rng: random.Random | np.random.Generator, family: str | None = None) -> Chain:
    """Random correct chain (>= 2 lines). Optionally restrict to one generator ``family``."""
    r = _as_random(rng)
    gens = [g for g in GENERATORS if family is None or g[0] == family]
    for _ in range(100):
        _, fn, _w = r.choices(gens, weights=[g[2] for g in gens])[0]
        try:
            ch = fn(r)
        except Exception:
            ch = None
        if ch is not None and 2 <= len(ch.steps) <= 7:
            return ch
    raise RuntimeError("could not generate a chain")


def _as_random(rng: random.Random | np.random.Generator) -> random.Random:
    if isinstance(rng, random.Random):
        return rng
    return random.Random(int(rng.integers(0, 2**31 - 1)))


# ---------------------------------------------------------------------------------------------
# error injection
# ---------------------------------------------------------------------------------------------


def _sides(L: Line) -> list[sp.Expr]:
    return [L.lhs] if L.rhs is None else [L.lhs, L.rhs]


def _with_sides(L: Line, sides: list[sp.Expr]) -> Line:
    return Line(L.kind, sides[0], sides[1] if len(sides) > 1 else None, L.rel)


def _pick_side(L: Line, r: random.Random) -> int:
    n = len(_sides(L))
    if n == 2 and L.lhs.is_Symbol:
        return 1
    if n == 2 and L.rhs.is_Symbol:
        return 0
    return r.randrange(n)


def _roots_edit(L: Line, fn: Callable[[sp.Expr], sp.Expr | None]) -> Line | None:
    roots = list(L.rhs.args)
    i = random.randrange(len(roots))
    new = fn(roots[i])
    if new is None:
        return None
    roots[i] = new
    return Line("roots", x, sp.FiniteSet(*roots))


def err_sign_flip(prev: Line, cur: Line, r: random.Random) -> Line | None:
    if cur.kind == "roots":
        return _roots_edit(cur, lambda v: -v if v != 0 else None)
    sides = _sides(cur)
    i = _pick_side(cur, r)
    terms = list(sp.Add.make_args(sides[i]))
    j = r.randrange(len(terms))
    if terms[j] == 0:
        return None
    terms[j] = -terms[j]
    sides[i] = sp.Add(*terms)
    return _with_sides(cur, sides)


def err_dropped_term(prev: Line, cur: Line, r: random.Random) -> Line | None:
    if cur.kind == "roots":
        return Line("roots", x, sp.FiniteSet(r.choice(list(cur.rhs.args)))) if len(cur.rhs) > 1 else None
    sides = _sides(cur)
    cands = [i for i, s in enumerate(sides) if len(sp.Add.make_args(s)) >= 2]
    if not cands:
        return None
    i = r.choice(cands)
    terms = list(sp.Add.make_args(sides[i]))
    terms.pop(r.randrange(len(terms)))
    sides[i] = sp.Add(*terms)
    return _with_sides(cur, sides)


def err_arithmetic(prev: Line, cur: Line, r: random.Random) -> Line | None:
    delta = r.choice([-3, -2, -1, 1, 2, 3])

    def bump(c: sp.Expr) -> sp.Expr:
        step = sp.Rational(1, c.q) if c.is_Rational and not c.is_Integer else 1
        return c + delta * step

    if cur.kind == "roots":
        return _roots_edit(cur, lambda v: v + delta if v.is_Rational else None)
    sides = _sides(cur)
    i = _pick_side(cur, r)
    terms = list(sp.Add.make_args(sides[i]))
    j = r.randrange(len(terms))
    c, rest = terms[j].as_coeff_Mul()
    nc = bump(c)
    if nc == 0:
        nc = c + 2 * delta
    terms[j] = nc * rest
    sides[i] = sp.Add(*terms)
    return _with_sides(cur, sides)


def err_exponent(prev: Line, cur: Line, r: random.Random) -> Line | None:
    if cur.pow is not None:
        b, e = cur.pow
        ne = e + r.choice([-1, 1]) if r.random() < 0.7 else (e * 2 if e > 1 else e + 1)
        if ne < 1:
            ne = e + 1
        bt = str(b)
        return Line("expr", b**ne, fixed_tex=f"{bt}^{{{ne}}}", pow=(b, ne))
    if cur.kind == "roots":
        return None
    sides = _sides(cur)
    pows = [(i, p) for i, s in enumerate(sides) for p in s.atoms(sp.Pow)
            if p.exp.is_Integer and p.exp >= 2 and p.base.is_Symbol]  # fmt: skip
    if not pows:
        return None
    i, pw = r.choice(pows)
    ne = pw.exp + r.choice([-1, 1])
    sides[i] = sides[i].xreplace({pw: pw.base**ne})
    return _with_sides(cur, sides)


def err_wrong_move(prev: Line, cur: Line, r: random.Random) -> Line | None:
    if prev.kind not in ("eq", "ineq"):
        return None
    sides = _sides(prev)
    cands = [i for i, s in enumerate(sides) if len(sp.Add.make_args(sp.expand(s))) >= 2]
    if not cands:
        return None
    i = r.choice(cands)
    terms = list(sp.Add.make_args(sp.expand(sides[i])))
    t = terms.pop(r.randrange(len(terms)))
    new = [sp.expand(s) for s in sides]
    new[i] = sp.Add(*terms)
    new[1 - i] = new[1 - i] + t  # moved across '=' without changing sign
    return _with_sides(prev, new)


def err_wrong_distribution(prev: Line, cur: Line, r: random.Random) -> Line | None:
    if prev.dist is None:
        return None
    _, c, inner, rest = prev.dist
    terms = list(sp.Add.make_args(inner))
    t0 = r.choice(terms)
    wrong = c * t0 + (inner - t0) + rest  # a(b+c) -> ab + c
    other = [] if prev.rhs is None else [sp.expand(prev.rhs)]
    return _with_sides(prev, [sp.expand(wrong), *other])


ERRORS: dict[str, tuple[Callable[[Line, Line, random.Random], Line | None], str]] = {
    "sign_flip": (err_sign_flip, "cur"),
    "wrong_distribution": (err_wrong_distribution, "prev"),
    "dropped_term": (err_dropped_term, "cur"),
    "arithmetic": (err_arithmetic, "cur"),
    "exponent_error": (err_exponent, "cur"),
    "wrong_move": (err_wrong_move, "prev"),
}
ERROR_WEIGHTS = {"sign_flip": 3, "wrong_distribution": 4, "dropped_term": 2, "arithmetic": 3,
                 "exponent_error": 4, "wrong_move": 3}  # fmt: skip


def inject_error(
    chain: Chain, rng: random.Random | np.random.Generator, max_tries: int = 40
) -> Chain | None:
    """Corrupt one line (index >= 1) and re-derive the remaining lines from it.

    Returns a new :class:`Chain` with ``first_error_line`` / ``error_type`` set, or ``None`` if
    no valid corruption was found. The corrupted line is verified to be NOT equivalent to its
    predecessor with the real checker.
    """
    r = _as_random(rng)
    n = len(chain.lines)
    if n < 2:
        return None
    for _ in range(max_tries):
        idx = r.randrange(1, n)
        etype = r.choices(list(ERRORS), weights=[ERROR_WEIGHTS[k] for k in ERRORS])[0]
        fn, _ = ERRORS[etype]
        try:
            wrong = fn(chain.lines[idx - 1], chain.lines[idx], r)
            if wrong is None:
                continue
            if wrong.tex.replace(" ", "") == chain.lines[idx].tex.replace(" ", ""):
                continue
            if equivalent(parse_line(chain.lines[idx - 1].tex), parse_line(wrong.tex)) is not False:
                continue
            lines = _derive(chain.lines[0], chain.ops[idx:], 0, chain.lines[:idx] + [wrong])
        except Exception:
            continue
        if lines is None:
            continue
        # ops indices follow the original chain: lines[k+1] = ops[k](lines[k]); dedupe after
        keep = _dedupe_after(lines, idx)
        return Chain(keep, chain.ops, chain.family, first_error_line=idx, error_type=etype)
    return None


def _dedupe_after(lines: list[Line], idx: int) -> list[Line]:
    """Drop consecutive duplicate lines *after* the error line (indices <= idx unchanged)."""
    out = lines[: idx + 1]
    for ln in lines[idx + 1 :]:
        if ln.tex.replace(" ", "") != out[-1].tex.replace(" ", ""):
            out.append(ln)
    return out


def sample_problem(
    rng: random.Random | np.random.Generator, error_rate: float = 0.6, family: str | None = None
) -> Chain:
    """A chain, with probability ``error_rate`` carrying one injected error."""
    r = _as_random(rng)
    for _ in range(50):
        ch = make_chain(r, family)
        if r.random() < error_rate:
            bad = inject_error(ch, r)
            if bad is not None:
                return bad
            continue
        return ch
    return make_chain(r, family)

