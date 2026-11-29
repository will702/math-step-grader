"""LaTeX tokenizer, normalizer and vocabulary."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

PAD, SOS, EOS, UNK = 0, 1, 2, 3
SPECIALS = ["<pad>", "<sos>", "<eos>", "<unk>"]

_TOKEN_RE = re.compile(r"\\[a-zA-Z]+|\\.|[0-9]|[a-zA-Z]|\S")
_SPACING_CMDS = re.compile(r"\\(?:,|;|:|!|quad|qquad|ntnospace)(?![a-zA-Z])|\\ ")
_MATHRM_RE = re.compile(r"\\(?:mathrm|text|textrm|mathbf|operatorname)\s*\{([^{}]*)\}")
_ALIASES = {
    r"\dfrac": r"\frac",
    r"\tfrac": r"\frac",
    r"\le": r"\leq",
    r"\ge": r"\geq",
    r"\leqslant": r"\leq",
    r"\geqslant": r"\geq",
    r"\ne": r"\neq",
    r"\lbrace": r"\{",
    r"\rbrace": r"\}",
    r"\cdotp": r"\cdot",
    r"\ldots": r"\dots",
    r"\cdots": r"\dots",
}
_DROP = {r"\displaystyle", r"\textstyle", r"\scriptstyle", r"\left", r"\right", r"\big", r"\Big",
         r"\bigg", r"\Bigg", r"\limits", r"\nolimits"}


def tokenize(latex: str) -> list[str]:
    """Split LaTeX into tokens: commands (\\frac), braces, ^ _, single digits/letters."""
    return _TOKEN_RE.findall(latex)


_TEXT_CMD_RE = re.compile(r"\\(text|mathrm|textrm|mbox|operatorname)\s*\{([^{}]*)\}")
_DIGIT_JOIN_RE = re.compile(r"(?<=\d) (?=[\d.])|(?<=\.) (?=\d)")
_BRACE_SP_RE = re.compile(r" ?([{^_]) ?| (?=\})")


def _join_text(m: re.Match) -> str:
    return "\\" + m.group(1) + "{" + re.sub(r"\s+", "", m.group(2)) + "}"


def detokenize(latex: str) -> str:
    r"""Undo the space-joined token output of the OCR decoder for downstream parsing.

    Joins digit runs / decimals (``1 2`` -> ``12``, ``0 . 5`` -> ``0.5``), joins letters inside
    ``\text{..}`` / ``\mathrm{..}`` and drops spaces around ``{ ^ _`` and before ``}``. Adjacent
    letters stay separated (``2 x y`` is a product of two variables, never the symbol ``xy``).
    Idempotent.
    """
    s = _TEXT_CMD_RE.sub(_join_text, latex)
    s = _DIGIT_JOIN_RE.sub("", s)
    return _BRACE_SP_RE.sub(lambda m: m.group(1) or "", s).strip()


def normalize(latex: str) -> str:
    """Canonicalize a LaTeX string; output is tokens joined by single spaces."""
    s = latex.strip()
    if s.startswith("$") and s.endswith("$"):
        s = s.strip("$")
    s = _SPACING_CMDS.sub(" ", s)
    prev = None
    while prev != s:  # unwrap (possibly nested) \mathrm{..}
        prev = s
        s = _MATHRM_RE.sub(lambda m: m.group(1), s)
    out: list[str] = []
    toks = tokenize(s)
    i = 0
    while i < len(toks):
        t = toks[i]
        if t == r"\left" and i + 1 < len(toks) and toks[i + 1] == ".":
            i += 2
            continue
        if t == r"\right" and i + 1 < len(toks) and toks[i + 1] == ".":
            i += 2
            continue
        if t in _DROP:
            i += 1
            continue
        out.append(_ALIASES.get(t, t))
        i += 1
    return " ".join(out)


class Vocab:
    def __init__(self, tokens: list[str] | None = None):
        self.itos: list[str] = list(tokens) if tokens else list(SPECIALS)
        if self.itos[: len(SPECIALS)] != SPECIALS:
            raise ValueError("vocab must start with the special tokens")
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    @property
    def tokens(self) -> list[str]:
        return list(self.itos)

    @classmethod
    def build(cls, latex_iter: Iterable[str], min_freq: int = 1) -> Vocab:
        counter: Counter[str] = Counter()
        for latex in latex_iter:
            counter.update(tokenize(normalize(latex)))
        extra = sorted(t for t, c in counter.items() if c >= min_freq)
        return cls(SPECIALS + extra)

    def encode(self, tokens: list[str], add_special: bool = True) -> list[int]:
        ids = [self.stoi.get(t, UNK) for t in tokens]
        return [SOS, *ids, EOS] if add_special else ids

    def decode(self, ids: Iterable[int]) -> str:
        out = []
        for i in ids:
            i = int(i)
            if i == EOS:
                break
            if i in (PAD, SOS) or not (0 <= i < len(self.itos)):
                continue
            if i == UNK:
                continue
            out.append(self.itos[i])
        return " ".join(out)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"tokens": self.itos}, ensure_ascii=False, indent=0))

    @classmethod
    def load(cls, path: str | Path) -> Vocab:
        return cls(json.loads(Path(path).read_text())["tokens"])
