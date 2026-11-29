"""Step-by-step grading of a multi-line derivation.

Semantics
---------
* The first parseable line is ``given``.
* Every later parseable line is compared with the *reference line*, i.e. the last parseable
  line (see :func:`mathgrader.grading.equivalence.advance_ref`). Unparseable lines are skipped
  and do not change the reference.
* Equivalent -> ``ok`` (or ``ok_after_error`` once an error has been seen). Not equivalent ->
  ``error``. Undecidable comparisons are treated as equivalent (avoid false alarms).
* Error propagation: after the first error the reference becomes the erroneous line, so later
  lines that are consistent with the student's own (wrong) line are marked ``ok_after_error``
  rather than flagged again. A line inconsistent with its predecessor is a new ``error``.
  ``first_error_line`` always holds the first error (0-based) or ``None``.
* Input may be plain strings or top-k candidate lists ``[(latex, prob), ...]``; the latter are
  resolved with :mod:`mathgrader.grading.robust`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from mathgrader.grading.equivalence import advance_ref, equivalent, resolve_continuation
from mathgrader.grading.latex_to_sympy import ParsedLine, parse_line
from mathgrader.grading.robust import Candidates, Chosen, choose_candidates


@dataclass
class LineResult:
    index: int
    latex: str
    status: str  # given | ok | error | ok_after_error | unparseable
    message: str
    used_alternative: bool = False
    confidence: float | None = None
    candidates: Candidates = field(default_factory=list)
    ref_index: int | None = None  # line this one was compared against


@dataclass
class GradeResult:
    lines: list[LineResult]
    first_error_line: int | None

    @property
    def statuses(self) -> list[str]:
        return [ln.status for ln in self.lines]


def grade_steps(lines: list[str] | list[Candidates]) -> GradeResult:
    """Grade a list of LaTeX lines (or top-k candidate lists per line)."""
    chosen: list[Chosen]
    if lines and not isinstance(lines[0], str):
        chosen = choose_candidates(lines)  # type: ignore[arg-type]
    else:
        chosen = [Chosen(str(s), None, False, []) for s in lines]

    results: list[LineResult] = []
    ref: ParsedLine | None = None
    ref_idx: int | None = None
    first_error: int | None = None
    for i, ch in enumerate(chosen):
        parsed = parse_line(ch.latex)
        cmp_ref = ref
        if parsed.kind != "unparseable":
            parsed, cmp_ref = resolve_continuation(ref, parsed)
        res = LineResult(
            i, ch.latex, "unparseable", "", ch.used_alternative, ch.prob, ch.candidates
        )
        if parsed.kind == "unparseable":
            res.message = f"Baris tidak bisa dibaca/di-parse ({parsed.error_msg})"
        elif ref is None:
            res.status, res.message = "given", "Baris awal (soal / diketahui)"
        else:
            res.ref_index = ref_idx
            ok = equivalent(cmp_ref, parsed) is not False
            if ok:
                if first_error is None:
                    res.status, res.message = "ok", "Langkah benar"
                else:
                    res.status = "ok_after_error"
                    res.message = (
                        f"Konsisten dengan baris {ref_idx + 1} (kesalahan terbawa dari "
                        f"baris {first_error + 1})"
                    )
            else:
                res.status = "error"
                res.message = f"Langkah tidak ekuivalen dengan baris {ref_idx + 1}"
                if first_error is None:
                    first_error = i
        if parsed.kind != "unparseable":
            new_ref = advance_ref(ref, parsed)
            if new_ref is parsed:
                ref_idx = i
            ref = new_ref
        results.append(res)
    return GradeResult(results, first_error)
