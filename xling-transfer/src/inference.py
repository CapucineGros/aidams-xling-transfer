"""Single-example inference with word-level occlusion explanations (used by the demo)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

from models.advanced import NLIEncoder
from models.utils import get_device, model_size_mb
from src.preprocessing import LABELS, Example, clean_text, validate_pair

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = ROOT / "models" / "checkpoints"


class Predictor:
    """Loads a fine-tuned checkpoint and answers entailment queries.

    Args:
        checkpoint: path to a ``.pt`` file written by :func:`src.training.train`.
        device: ``"auto"``, ``"cpu"``, ``"cuda"`` or ``"mps"``.
    """

    def __init__(self, checkpoint: str | Path, device: str = "auto"):
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.device = get_device(device)
        self.tok = AutoTokenizer.from_pretrained(ck["model_name"])
        self.model = NLIEncoder(ck["model_name"], pretrained=False)
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(self.device).eval()
        self.max_len = ck.get("max_len", 128)
        self.model_name = ck["model_name"]
        self.size_mb = model_size_mb(self.model)

    @torch.no_grad()
    def _probs(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        enc = self.tok([p for p, _ in pairs], [h for _, h in pairs], truncation=True, max_length=self.max_len,
                       padding=True, return_tensors="pt").to(self.device)
        return torch.softmax(self.model(**enc).float(), -1).cpu().numpy()

    def predict(self, premise: str, hypothesis: str) -> dict[str, Any]:
        """Return label, per-class probabilities and latency (ms). Raises ValueError on bad input."""
        validate_pair(premise, hypothesis)
        premise, hypothesis = clean_text(premise), clean_text(hypothesis)
        t0 = time.perf_counter()
        probs = self._probs([(premise, hypothesis)])[0]
        ms = 1000 * (time.perf_counter() - t0)
        return {"label": LABELS[int(probs.argmax())], "probs": dict(zip(LABELS, map(float, probs))),
                "confidence": float(probs.max()), "latency_ms": ms}

    def explain(self, premise: str, hypothesis: str, side: str = "hypothesis") -> list[tuple[str, float]]:
        """Occlusion importance of each unit of ``side`` (a word, or a 2-character chunk for
        unspaced scripts such as Chinese and Thai).

        Importance = drop in the predicted-class probability when the unit is removed.
        Positive values support the prediction, negative values argue against it.
        """
        validate_pair(premise, hypothesis)
        premise, hypothesis = clean_text(premise), clean_text(hypothesis)
        text = hypothesis if side == "hypothesis" else premise
        if " " in text:
            units, joiner = text.split(" "), " "
        else:  # no word boundaries: occlude fixed 2-character chunks
            units, joiner = [text[i : i + 2] for i in range(0, len(text), 2)], ""
        base = self._probs([(premise, hypothesis)])[0]
        cls = int(base.argmax())
        variants = []
        for i in range(len(units)):
            rest = joiner.join(units[:i] + units[i + 1 :]) or "."
            variants.append((premise, rest) if side == "hypothesis" else (rest, hypothesis))
        probs = np.concatenate([self._probs(variants[i : i + 32]) for i in range(0, len(variants), 32)])
        return [(u, float(base[cls] - probs[i, cls])) for i, u in enumerate(units)]
