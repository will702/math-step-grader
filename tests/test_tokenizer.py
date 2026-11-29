from mathgrader.data.tokenizer import EOS, PAD, SOS, UNK, Vocab, normalize, tokenize


def test_commands_single_tokens():
    assert tokenize(r"\frac{a}{b}") == [r"\frac", "{", "a", "}", "{", "b", "}"]
    assert tokenize(r"\alpha^2_{12}") == [r"\alpha", "^", "2", "_", "{", "1", "2", "}"]
    assert tokenize("x + 12 = \\{ \\}") == ["x", "+", "1", "2", "=", r"\{", r"\}"]


def test_normalize():
    assert normalize(r"\left( \dfrac{1}{2} \right)") == r"( \frac { 1 } { 2 } )"
    assert normalize(r"\displaystyle x \, + y") == "x + y"
    assert normalize(r"\mathrm{sin} x") == "s i n x"
    assert normalize("$x^2$") == "x ^ 2"
    assert normalize(r"a \le b") == r"a \leq b"


def test_vocab_roundtrip(tmp_path):
    latex = [r"\frac{a}{b}+\alpha", "x^{2}=4"]
    v = Vocab.build(latex)
    assert (PAD, SOS, EOS, UNK) == (0, 1, 2, 3)
    assert v.itos[:4] == ["<pad>", "<sos>", "<eos>", "<unk>"]
    toks = tokenize(normalize(latex[0]))
    ids = v.encode(toks)
    assert ids[0] == SOS and ids[-1] == EOS
    assert v.decode(ids) == " ".join(toks)
    assert tokenize(v.decode(ids)) == toks
    assert v.encode(["zzz"], add_special=False) == [UNK]
    v.save(tmp_path / "v.json")
    assert Vocab.load(tmp_path / "v.json").itos == v.itos


def test_min_freq():
    v = Vocab.build(["a b", "a c"], min_freq=2)
    assert "a" in v.stoi and "b" not in v.stoi


def test_detokenize_joins_digits_decimals_and_text():
    from mathgrader.data.tokenizer import detokenize

    assert detokenize("1 2") == "12"
    assert detokenize("0 . 5") == "0.5"
    assert detokenize(r"x = 1 2 . 5") == "x = 12.5"
    assert detokenize(r"\frac { 1 } { 2 } + x ^ { 2 }") == r"\frac{1}{2} + x^{2}"
    assert detokenize(r"x = 1 \text { a t a u } x = 2") == r"x = 1 \text{atau} x = 2"
    assert detokenize(r"\mathrm { a t a u }") == r"\mathrm{atau}"
    once = detokenize(r"2 x + 1 0 = 3 0")
    assert detokenize(once) == once


def test_detokenize_keeps_variables_separate():
    from mathgrader.data.tokenizer import detokenize, normalize

    assert detokenize("2 x y") == "2 x y"
    for s in [r"2 x y = 1 2", r"\frac { a } { b } x", r"x ^ { 2 } y _ { 1 }", r"\text { a t a u }"]:
        assert normalize(detokenize(s)) == normalize(s)  # metrics re-tokenize: unaffected
