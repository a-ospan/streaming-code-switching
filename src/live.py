"""Live forecasts for text typed by a user: at every word, the switch probability and duration guess.

Used by the live demo (notebooks/train_colab.ipynb, step 18). The text goes through the same steps as
evaluation: our word tokenizer (src.tokens), the prefix-only alignment (src.streaming), and one forward
pass of the causal model. Each word's forecast is read at the last subword of the prefix that ends at
that word, so it depends only on the words typed so far.

The last word gets a forecast too: it answers "will the NEXT word, not yet typed, switch?". To reuse
encode_sentence, which never scores a sentence's last word, an empty phantom word is placed at the end
of the text; it adds no characters and carries no target.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from src.labels import IGNORE
from src.streaming import encode_sentence
from src.tokens import tokenize

DURATION_CLASSES = ("1-2", "3-6", "7+")


@dataclass
class WordForecast:
    word: str
    scored: bool                  # False when the alignment cannot read a prediction at this word
    p_switch: float | None = None
    switch: bool | None = None    # p_switch >= threshold
    p_duration: tuple[float, float, float] | None = None  # 1-2, 3-6, 7+ (meaningful when switch)

    @property
    def duration(self) -> str | None:
        if self.p_duration is None:
            return None
        return DURATION_CLASSES[max(range(3), key=lambda i: self.p_duration[i])]


def load_run(run: str, checkpoints: Path, runs: Path, device: str | None = None):
    """Load a finished run: (model, tokenizer, threshold, max_length). The threshold is the one the run
    chose on training data, as in scripts/evaluate.py."""
    from transformers import AutoConfig, AutoTokenizer

    from src.model import SwitchPredictor

    cfg = json.loads((runs / run / "config.json").read_text())
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    model = SwitchPredictor.from_config(AutoConfig.from_pretrained(cfg["model"]), dropout=0.0)
    model.load_state_dict(torch.load(checkpoints / run / "model.pt", map_location="cpu", weights_only=True))
    return model.to(device).eval(), tok, cfg["threshold"], cfg["max_length"]


@torch.no_grad()
def forecast(text: str, model, tokenizer, threshold: float, max_length: int = 128) -> list[WordForecast]:
    words = tokenize(text)
    if not words:
        return []
    n = len(words)
    starts = [w.start for w in words] + [len(text)]  # phantom empty word: lets the last real word be scored
    ends = [w.end for w in words] + [len(text)]
    enc = encode_sentence(text, starts, ends, [0] * n + [IGNORE], [IGNORE] * (n + 1), tokenizer, max_length)
    device = next(model.parameters()).device
    ids = torch.tensor([enc.input_ids], device=device)
    out = model(input_ids=ids, attention_mask=torch.ones_like(ids))
    p_sw = out.sw_logits[0].float().softmax(-1)[:, 1].tolist()
    p_dur = out.dur_logits[0].float().softmax(-1).tolist()
    result = []
    for t, w in enumerate(words):
        k = enc.pred_index[t]
        if k < 0:
            result.append(WordForecast(w.text, scored=False))
        else:
            result.append(WordForecast(w.text, True, p_sw[k], p_sw[k] >= threshold, tuple(p_dur[k])))
    return result
