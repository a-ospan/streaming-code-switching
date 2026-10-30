"""Per-position predictions: every output row must point at the right sentence and word.

Uses the real tokenizers (skipped if not cached) with a tiny random backbone, so it runs on CPU.
"""

import os

import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from src.dataset import SwitchDataset, make_collate
from src.labels import IGNORE, make_labels
from src.tokens import tokenize

os.environ.setdefault("HF_HUB_OFFLINE", "1")
transformers = pytest.importorskip("transformers")

from scripts.train import predict  # noqa: E402
from src.model import SwitchPredictor  # noqa: E402

MODELS = ["FacebookAI/xlm-roberta-base", "facebook/xglm-564M"]
SENTENCES = [  # (row_id, sent_idx, pair, text, languages)
    (7, 0, "Spanish-English", "Yo no sé, but I think so", ["es", "es", "es", "en", "en", "en", "en"]),
    (7, 1, "Spanish-English", "I love tacos de mi abuela", ["en", "en", "en", "es", "es", "es"]),
    (42, 3, "Chinese-English", "我今天很busy所以不能去", ["zh", "zh", "zh", "zh", "en", "zh", "zh", "zh", "zh", "zh"]),
]


@pytest.fixture(scope="module", params=MODELS)
def tok(request):
    try:
        return transformers.AutoTokenizer.from_pretrained(request.param)
    except OSError:
        pytest.skip(f"{request.param} tokenizer not cached")


def frame() -> pd.DataFrame:
    rows = []
    for row_id, sent_idx, pair, text, langs in SENTENCES:
        toks = tokenize(text)
        assert len(toks) == len(langs), text
        y_sw, y_dur = make_labels(langs)
        rows.append(dict(row_id=row_id, sent_idx=sent_idx, pair=pair, strata=pair, text=text,
                         starts=[t.start for t in toks], ends=[t.end for t in toks], y_sw=y_sw, y_dur=y_dur))
    return pd.DataFrame(rows)


def tiny_model(tok):
    cfg = transformers.AutoConfig.from_pretrained(tok.name_or_path)
    small = dict(num_hidden_layers=2, hidden_size=32, num_attention_heads=2, intermediate_size=64) \
        if cfg.model_type != "xglm" else dict(num_layers=2, d_model=32, attention_heads=2, ffn_dim=64)
    for k, v in small.items():
        setattr(cfg, k, v)
    torch.manual_seed(0)
    return SwitchPredictor.from_config(cfg, dropout=0.0)


def test_each_prediction_row_matches_its_word_label(tok):
    df = frame()
    ds = SwitchDataset(df, tok)
    loader = DataLoader(ds, batch_size=2, collate_fn=make_collate(tok.pad_token_id))
    out = pd.DataFrame(predict(tiny_model(tok), loader, "cpu"))

    # one row per valid position, and nothing else
    n_valid = sum(sum(k >= 0 for k in ds[i]["pred_index"]) for i in range(len(ds)))
    assert len(out) == n_valid > 0
    assert not out.duplicated(["row_id", "sent_idx", "word_pos"]).any()

    # the stored labels are exactly the word-level labels at (row_id, sent_idx, word_pos)
    by_key = df.set_index(["row_id", "sent_idx"])
    for r in out.itertuples():
        src = by_key.loc[(r.row_id, r.sent_idx)]
        assert r.pair == src.pair
        assert r.y_sw == src.y_sw[r.word_pos]
        assert r.y_dur == src.y_dur[r.word_pos]
        assert r.word_pos < len(src.starts) - 1          # the last word never has a target
    assert (out.y_sw != IGNORE).all()

    # probabilities are valid and the switch point after "sé," (word 2 of sentence (7, 0)) is present
    assert out.p_switch.between(0, 1).all()
    assert (out[["p_dur_0", "p_dur_1", "p_dur_2"]].sum(axis=1) - 1).abs().max() < 1e-5
    sw = out[(out.row_id == 7) & (out.sent_idx == 0) & (out.word_pos == 2)]
    assert len(sw) == 1 and sw.y_sw.item() == 1 and sw.y_dur.item() == 1
