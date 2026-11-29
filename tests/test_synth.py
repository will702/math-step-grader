import random

from mathgrader.data.synth_steps import GENERATORS, inject_error, make_chain, sample_problem
from mathgrader.grading.checker import grade_steps
from mathgrader.grading.equivalence import equivalent
from mathgrader.grading.latex_to_sympy import parse_line


def test_every_family_generates_correct_chains():
    r = random.Random(3)
    for fam, _, _ in GENERATORS:
        for _ in range(10):
            ch = make_chain(r, fam)
            assert len(ch.steps) >= 2
            res = grade_steps(ch.steps)
            assert res.first_error_line is None, (fam, ch.steps, res.statuses)


def test_inject_error_always_non_equivalent():
    r = random.Random(11)
    n = 0
    for _ in range(150):
        bad = inject_error(make_chain(r), r)
        if bad is None:
            continue
        n += 1
        i = bad.first_error_line
        assert i >= 1 and bad.error_type
        assert equivalent(parse_line(bad.steps[i - 1]), parse_line(bad.steps[i])) is False
    assert n >= 100


def test_checker_finds_injected_index():
    r = random.Random(2024)
    hits, errs = 0, 0
    for _ in range(200):
        ch = sample_problem(r, error_rate=0.6)
        errs += ch.first_error_line is not None
        hits += grade_steps(ch.steps).first_error_line == ch.first_error_line
    assert errs > 60
    assert hits / 200 >= 0.95, hits


def test_error_types_covered():
    r = random.Random(5)
    seen = set()
    for _ in range(300):
        bad = inject_error(make_chain(r), r)
        if bad:
            seen.add(bad.error_type)
    assert seen == {
        "sign_flip", "wrong_distribution", "dropped_term", "arithmetic", "exponent_error",
        "wrong_move",
    }


def test_make_synth_has_no_split_leakage(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path

    from mathgrader.data.tokenizer import normalize

    script = Path(__file__).resolve().parents[1] / "scripts" / "make_synth.py"
    subprocess.run(
        [sys.executable, str(script), "--out", str(tmp_path), "--n-pages", "30", "--n-lines", "150",
         "--seed", "1"],
        check=True, capture_output=True,
    )
    sets = {}
    for split in ("train", "val", "test"):
        s = set()
        for kind in ("lines", "pages"):
            for row in (tmp_path / kind / split / "labels.jsonl").read_text().splitlines():
                r = json.loads(row)
                s |= {normalize(q["latex"]) for q in r["lines"]} if kind == "pages" else {
                    normalize(r["latex"])}
        sets[split] = s
    assert sets["train"] and sets["test"]
    assert not sets["train"] & sets["val"]
    assert not sets["train"] & sets["test"]
    assert not sets["val"] & sets["test"]
