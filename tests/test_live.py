"""Live demo forecasts: one per typed word, and no word's forecast depends on later words.

Uses the real tokenizers (skipped if not cached) with a tiny random backbone sized to their vocabulary.
"""

import os

import pytest
import torch

from src.live import forecast

os.environ.setdefault("HF_HUB_OFFLINE", "1")
transformers = pytest.importorskip("transformers")

MODELS = {
    "facebook/xglm-564M": lambda v: transformers.XGLMConfig(
        vocab_size=v, d_model=16, num_layers=2, attention_heads=2, ffn_dim=32, max_position_embeddings=160,
        pad_token_id=1),
    "FacebookAI/xlm-roberta-base": lambda v: transformers.XLMRobertaConfig(
        vocab_size=v, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32,
        max_position_embeddings=160, pad_token_id=1),
}


@pytest.fixture(scope="module", params=list(MODELS))
def setup(request):
    from src.model import SwitchPredictor

    try:
        tok = transformers.AutoTokenizer.from_pretrained(request.param)
    except OSError:
        pytest.skip(f"{request.param} tokenizer not cached")
    torch.manual_seed(0)
    model = SwitchPredictor.from_config(MODELS[request.param](len(tok)), dropout=0.0).eval()
    return model, tok


def test_every_word_gets_a_forecast_including_the_last(setup):
    model, tok = setup
    f = forecast("Yo no sé, but I think so", model, tok, threshold=0.5)
    assert [w.word for w in f] == ["Yo", "no", "sé", "but", "I", "think", "so"]
    assert all(w.scored for w in f)
    for w in f:
        assert 0.0 <= w.p_switch <= 1.0
        assert w.switch == (w.p_switch >= 0.5)
        assert abs(sum(w.p_duration) - 1.0) < 1e-5
        assert w.duration in ("1-2", "3-6", "7+")


@pytest.mark.parametrize("prefix, rest", [("Yo no sé,", " but I think so"), ("Oh no, 風雨", "突襲 again")])
def test_forecasts_do_not_depend_on_later_words(setup, prefix, rest):
    model, tok = setup
    short = forecast(prefix, model, tok, threshold=0.5)
    full = forecast(prefix + rest, model, tok, threshold=0.5)
    for a, b in zip(short, full[: len(short)]):
        assert a.word == b.word
        if a.scored and b.scored:
            assert a.p_switch == pytest.approx(b.p_switch, abs=1e-5)
            assert a.p_duration == pytest.approx(b.p_duration, abs=1e-5)


def test_empty_text(setup):
    model, tok = setup
    assert forecast("   ", model, tok, threshold=0.5) == []
