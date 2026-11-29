import sympy as sp

from mathgrader.grading.latex_to_sympy import ParsedLine, parse_line

x = sp.Symbol("x")


def test_equation_and_cleaning():
    p = parse_line(r"\Rightarrow \left(x-2\right)\left(x-3\right) = 0,")
    assert isinstance(p, ParsedLine) and p.kind == "equation"
    assert sp.expand(p.lhs) == x**2 - 5 * x + 6 and p.rhs == 0 and p.rel == "="


def test_spacing_and_alignment_chars():
    p = parse_line(r"2x+3 &= 7 \\")
    assert p.kind == "equation" and p.rhs == 7
    p = parse_line(r"\therefore\ x = 2\quad .")
    assert p.kind == "equation" and p.rhs == 2


def test_expression_frac_sqrt_implicit_mult():
    p = parse_line(r"\frac{2x}{4} + \sqrt{16}\cdot 3")
    assert p.kind == "expression"
    assert sp.simplify(p.lhs - (x / 2 + 12)) == 0
    assert parse_line(r"3(x+2)(x-1)").kind == "expression"
    assert parse_line(r"2 \times 3").lhs == 6


def test_inequality_and_relations():
    p = parse_line(r"x \le 3")
    assert p.kind == "inequality" and p.rel == "<="
    assert parse_line(r"2x > 4").rel == ">"
    p = parse_line(r"1 < x \leq 5")
    assert p.kind == "inequality" and p.rels == ["<", "<="] and len(p.exprs) == 3


def test_chain():
    p = parse_line(r"2(x+3) = 2x+6 = 10")
    assert p.kind == "chain" and len(p.exprs) == 3


def test_disjunction_and_pm():
    p = parse_line(r"x = 2 \text{ atau } x = 3")
    assert p.kind == "equation" and len(p.alts) == 1
    p = parse_line(r"x = \pm 2")
    assert len(p.alts) == 1 and {p.rhs, p.alts[0].rhs} == {2, -2}


def test_unparseable_never_raises():
    for s in ["", "x+", r"\frac{", "???", "=", r"\unknown{3}", "a" * 1000]:
        p = parse_line(s)
        assert p.kind == "unparseable" and p.error_msg


def test_spaced_ocr_tokens_are_joined():
    assert parse_line("1 2").lhs == 12
    p = parse_line("x = 1 2")
    assert p.kind == "equation" and p.rhs == 12
    p = parse_line("2 x + 1 0 = 3 0")
    assert sp.expand(p.lhs - (2 * x + 10)) == 0 and p.rhs == 30
    assert parse_line("0 . 5").lhs == sp.Rational(1, 2)
    y = sp.Symbol("y")
    assert sp.expand(parse_line("2 x y").lhs - 2 * x * y) == 0


def test_dangerous_input_is_rejected_quickly():
    for s in [r"2^{2^{40}}", r"10^{10^{9}}", r"9^{9^{9^{9}}}", r"x^{10001}", r"5000!",
              r"(2^{40})!", r"10^{300}!", "9" * 201, r"(9999^{9999})^{9999}"]:
        p = parse_line(s)
        assert p.kind == "unparseable", s
        assert "terlalu besar" in p.error_msg
    assert parse_line(r"2^{2^{3}}").lhs == 256
    assert parse_line(r"10^{9}").lhs == 10**9
    assert parse_line(r"10!").lhs == 3628800
    assert parse_line(r"x^{10000}").kind == "expression"


def test_degrees_are_converted():
    for s in [r"\sin 30^\circ", r"\sin 30^{\circ}", r"\sin 30°"]:
        assert sp.simplify(parse_line(s).lhs - sp.Rational(1, 2)) == 0, s
    assert sp.simplify(parse_line(r"90^\circ").lhs - sp.pi / 2) == 0


def test_decimal_comma():
    assert parse_line("x = 2,5").rhs == sp.Rational(5, 2)
    from mathgrader.grading.latex_to_sympy import clean_latex

    assert clean_latex(r"x \in (2,5)") == r"x \in (2,5)"
    assert clean_latex(r"x \in [1,3]") == r"x \in [1,3]"
    assert clean_latex(r"\{1,2\}") == r"\{1,2\}"


def test_leading_relation_is_marked():
    p = parse_line("= x^2+2x+1")
    assert p.kind == "expression" and p.lead_rel == "="
    assert parse_line(r"\Leftrightarrow = 3").lead_rel == "="
    assert parse_line(r"\le 5").lead_rel == "<="
    assert parse_line("x = 5").lead_rel is None
