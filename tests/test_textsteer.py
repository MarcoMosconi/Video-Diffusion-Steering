import torch

from vdsteer.textsteer import phrase_span, span_text, steer_embedding, text_direction


class WordTok:
    """Whitespace tokenizer with an EOS at the end, like T5 (specials only appended)."""

    def __init__(self):
        self.vocab = {}

    def __call__(self, s, add_special_tokens=True):
        ids = [self.vocab.setdefault(w, len(self.vocab) + 2) for w in s.split()]
        return type("E", (), {"input_ids": ids + ([1] if add_special_tokens else [])})()

    def decode(self, ids):
        inv = {v: k for k, v in self.vocab.items()}
        return " ".join(inv.get(i, "</s>") for i in ids)


def test_phrase_span():
    tok = WordTok()
    p = "A shot of a female doctor walking, realistic."
    sp = phrase_span(tok, p, "female doctor")
    assert sp == (4, 6) and span_text(tok, p, sp) == "female doctor"


def test_text_direction_and_steer():
    D = 8
    e = torch.zeros(5, D)
    ef, em = e.clone(), e.clone()
    ef[1:3, 0] = 2.0  # female span
    em[1:3, 1] = 2.0
    td = text_direction([(ef, (1, 3), em, (1, 3)), (ef, (1, 3), em, (1, 3))])
    assert torch.allclose(td["d"], torch.tensor([2.0, -2.0] + [0.0] * (D - 2)))
    assert abs(td["consistency"] - 1.0) < 1e-6
    out = steer_embedding(e, td["d"], 0.5, (2, 4))
    assert out[2, 0] == 1.0 and out[3, 1] == -1.0 and out[0].abs().sum() == 0 and out[4].abs().sum() == 0
    assert torch.allclose(steer_embedding(e, td["d"], 1.0, None)[0], td["d"])
