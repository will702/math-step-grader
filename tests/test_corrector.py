from mathgrader.grading.checker import grade_steps
from mathgrader.grading.corrector import suggest_correction


def test_solved_form_when_student_isolates_x():
    assert suggest_correction("2x+3=7", "x=3") == "x = 2"


def test_same_shape_equation():
    out = suggest_correction("3(x+2)=9", "3x+2=9")
    assert out == "3 x + 6 = 9"


def test_roots():
    out = suggest_correction("(x-2)(x-3)=0", "x=2")
    assert "x = 2" in out and "x = 3" in out


def test_expression():
    out = suggest_correction("(x+1)^2", "x^2+1")
    assert out == "x^{2} + 2 x + 1"


def test_suggestion_is_equivalent_and_none_on_garbage():
    prev = "4x-8=12"
    s = suggest_correction(prev, "x=3")
    assert grade_steps([prev, s]).first_error_line is None
    assert suggest_correction("???", "x=1") is None
