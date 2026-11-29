from mathgrader.grading.checker import grade_steps


def statuses(*lines):
    r = grade_steps(list(lines))
    return r.first_error_line, r.statuses


def test_correct_linear_chain():
    first, st = statuses("2x+3=7", "2x=4", "x=2")
    assert first is None and st == ["given", "ok", "ok"]


def test_sign_error_line2_and_propagation():
    first, st = statuses("2x+3=7", "2x=7+3", "2x=10", "x=5")
    assert first == 1
    assert st == ["given", "error", "ok_after_error", "ok_after_error"]
    r = grade_steps(["2x+3=7", "2x=10"])
    assert "baris 1" in r.lines[1].message


def test_factoring_chain():
    first, st = statuses(
        "x^2-5x+6=0", "(x-2)(x-3)=0", r"x=2 \text{ atau } x=3"
    )
    assert first is None, st
    first, _ = statuses("x^2-5x+6=0", "(x-2)(x-3)=0", r"x=2 \text{ atau } x=4")
    assert first == 2


def test_expression_simplification_and_transition():
    assert statuses("x^2-5x+6", "(x-2)(x-3)")[0] is None
    assert statuses("x^2-5x+6", "(x-2)(x-4)")[0] == 1
    assert statuses("3x+2x", "5x", "6x")[0] == 2
    assert statuses(r"\frac{x^2-9}{x-3}", "x+3")[0] is None
    # expression -> equation transition
    assert statuses("x^2-5x+6", "(x-2)(x-3)=0", "x=2 \\text{ atau } x=3")[0] is None


def test_chained_equality():
    assert statuses("2(x+3)=2x+6=10", "x=2")[0] is None
    assert statuses("2(x+3)=2x+5=10")[0] is None  # single line: nothing to compare
    assert statuses("2x+3=7", "2x=4=5")[0] == 1


def test_inequality():
    assert statuses("2x<6", "x<3")[0] is None
    assert statuses("-2x<6", "x>-3")[0] is None
    assert statuses("-2x<6", "x<-3")[0] == 1
    assert statuses("x+1 \\le 4", "x \\le 3")[0] is None


def test_unparseable_line_is_skipped():
    first, st = statuses("2x+3=7", "2x+=4", "2x=4", "x=3")
    assert st[1] == "unparseable" and first == 3


def test_topk_robustness():
    cands = [
        [("2x+3=7", 0.9)],
        [("2x=9", 0.45), ("2x=4", 0.40), ("2x=1", 0.1)],  # OCR confuses 4/9
        [("x=2", 0.8)],
    ]
    r = grade_steps(cands)
    assert r.first_error_line is None
    assert r.lines[1].latex == "2x=4" and r.lines[1].used_alternative
    # a genuine error stays visible when the right alternative is far less probable
    cands[1] = [("2x=9", 0.9), ("2x=4", 0.02)]
    r = grade_steps(cands)
    assert r.first_error_line == 1 and not r.lines[1].used_alternative


def test_multivariable():
    assert statuses("2x+3y=6", "y=(6-2x)/3")[0] is None
    assert statuses("2x+3y=6", "y=(6+2x)/3")[0] == 1


def test_continuation_lines():
    assert statuses("(x+1)^2", "= x^2+2x+1", "= x^2+2x+2") == (
        2, ["given", "ok", "error"])
    assert statuses("(x+1)^2", r"\Leftrightarrow = x^2+2x+1")[1] == ["given", "ok"]
    # continuation after an equation compares with the previous rhs
    assert statuses("2x+3=7", "= 7")[1][1] == "ok"
    assert statuses("2x+3=7", "= 5")[1][1] == "error"
    # leading inequality operators prepend the previous expression
    assert statuses("x^2", r"< 5")[1] == ["given", "ok"]


def test_multivariable_rearrangements():
    assert statuses("F = ma", r"a = \frac{F}{m}")[1] == ["given", "ok"]
    assert statuses("xy = 6", r"y = \frac{6}{x}")[1] == ["given", "ok"]
    assert statuses(r"v = \frac{s}{t}", "s = vt")[1] == ["given", "ok"]
    assert statuses("F = ma", "a = Fm")[1] == ["given", "error"]


def test_big_number_arithmetic_is_exact():
    assert statuses(r"12345 \times 6789", "83810215")[1] == ["given", "error"]
    assert statuses(r"12345 \times 6789", "83810205")[1] == ["given", "ok"]
    assert statuses("2^{30}", "1073741825")[1] == ["given", "error"]
    assert statuses("2^{30}", "1073741824")[1] == ["given", "ok"]
    assert statuses("x + 10^9", "x + 10^9 + 1")[1] == ["given", "error"]
    assert statuses("x + 10^9", "10^9 + x")[1] == ["given", "ok"]


def test_degrees_and_decimal_comma_in_steps():
    assert statuses(r"\sin 30^\circ", r"\frac{1}{2}")[1] == ["given", "ok"]
    assert statuses("2x = 5", "x = 2,5")[1] == ["given", "ok"]
    assert statuses("2x = 5", "x = 3,5")[1] == ["given", "error"]


def test_dangerous_lines_do_not_hang():
    first, st = statuses("2^{2^{40}}", "10^{10^{9}}", "9^{9^{9^{9}}}")
    assert st == ["unparseable"] * 3 and first is None


def test_robust_keeps_beam_order_as_top1():
    # candidate probs are not sorted: the first (beam top-1) must still be used as top-1
    r = grade_steps([[("2x+3=7", 0.5)], [("2x=4", 0.2), ("2x=5", 0.8)]])
    assert r.lines[1].latex == "2x=4" and r.statuses == ["given", "ok"]
