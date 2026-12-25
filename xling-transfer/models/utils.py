"""Small helpers shared by models and training code."""
from __future__ import annotations

import os
import random

import numpy as np
import torch
from torch import nn


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device(prefer: str = "auto") -> torch.device:
    """Pick CUDA, then Apple MPS, then CPU (unless ``prefer`` forces one)."""
    if prefer != "auto":
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_params(model: nn.Module, trainable_only: bool = False) -> int:
    """Number of (trainable) parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def model_size_mb(model: nn.Module) -> float:
    """Size of the parameters in MB (fp32 storage)."""
    return sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6


def freeze(model: nn.Module, spec: str) -> None:
    """Freeze part of an encoder-based NLI model.

    ``spec`` is one of:
      * ``"none"``        - fine-tune everything;
      * ``"embeddings"``  - freeze the (sub)word embedding matrix only;
      * ``"layers:K"``    - freeze embeddings and the lowest ``K`` transformer layers.

    Freezing the lower part keeps the cross-lingual alignment learned during
    pre-training from drifting towards English (Wu & Dredze 2019).
    """
    if spec == "none":
        return
    enc = model.encoder
    for p in enc.embeddings.parameters():
        p.requires_grad = False
    if spec == "embeddings":
        return
    if spec.startswith("layers:"):
        k = int(spec.split(":")[1])
        for layer in enc.encoder.layer[:k]:
            for p in layer.parameters():
                p.requires_grad = False
        return
    raise ValueError(f"unknown freeze spec {spec!r}")
