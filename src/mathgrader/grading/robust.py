"""Pick, per line, the OCR candidate that keeps the derivation chain consistent.

Given top-k candidates ``[(latex, prob), ...]`` for every line, a greedy left-to-right pass keeps
the top-1 candidate when it is consistent with the previous chosen line. Otherwise a lower-ranked
candidate whose probability is within ``margin`` of the top-1 and that *is* equivalent to the
previous line is preferred (an OCR slip such as ``3`` vs ``8`` should not be reported as a student
error). If none qualifies, top-1 is used, so genuine student errors stay visible.
"""

from __future__ import annotations

from dataclasses import dataclass

from mathgrader.grading.equivalence import advance_ref, equivalent, resolve_continuation
from mathgrader.grading.latex_to_sympy import ParsedLine, parse_line

Candidates = list[tuple[str, float]]


@dataclass
class Chosen:
    latex: str
    prob: float | None
    used_alternative: bool
    candidates: Candidates


def choose_candidates(
    candidate_lists: list[Candidates], margin: float = 0.25
) -> list[Chosen]:
    """Greedy chain-consistent candidate selection (see module docstring)."""
    out: list[Chosen] = []
    ref: ParsedLine | None = None
    for cands in candidate_lists:
        cands = list(cands) if cands else [("", 0.0)]  # beam order: first is top-1
        top_latex, top_prob = cands[0]  # may not have the max prob; beam order wins
        top_parsed, top_ref = resolve_continuation(ref, parse_line(top_latex))
        pick, pick_parsed, used = (top_latex, top_prob), top_parsed, False

        top_ok = top_parsed.kind != "unparseable" and (
            top_ref is None or equivalent(top_ref, top_parsed) is not False
        )
        if not top_ok:
            for latex, prob in cands[1:]:
                if prob < top_prob - margin:
                    continue
                parsed, p_ref = resolve_continuation(ref, parse_line(latex))
                if parsed.kind == "unparseable":
                    continue
                if p_ref is None or equivalent(p_ref, parsed) is True:
                    pick, pick_parsed, used = (latex, prob), parsed, True
                    break
        if pick_parsed.kind != "unparseable":
            ref = advance_ref(ref, pick_parsed)
        out.append(Chosen(pick[0], pick[1], used, list(cands)))
    return out
