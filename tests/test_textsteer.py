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


def test_random_direction_matches_norm():
    from vdsteer.textsteer import random_direction

    d = torch.randn(32)
    r = random_direction(d, seed=3)
    assert torch.isclose(r.norm(), d.norm()) and abs(float(torch.nn.functional.cosine_similarity(r, d, 0))) < 0.9


def test_first_k_callback_swaps_embeddings(tiny_pipe, tier, embeds):
    """k = all steps == steered throughout; k = 1 differs from both steered and neutral runs."""
    import numpy as np

    from vdsteer.generate import generate
    from vdsteer.textsteer import first_k_callback

    cond, uncond = embeds
    steered = cond.clone()
    steered[:, 1:3] += 3.0
    run = lambda c, k=None: generate(tiny_pipe, c, uncond, 11, tier, output_type="latent",
                                     callback=None if k is None else first_k_callback(k, cond),
                                     callback_tensor_inputs=None if k is None else ["prompt_embeds"])[0]
    full, neutral = run(steered), run(cond)
    assert torch.equal(run(steered, k=tier["steps"]), full)
    k1 = run(steered, k=1)
    assert not torch.equal(k1, full) and not torch.equal(k1, neutral)
