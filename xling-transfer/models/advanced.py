"""Transformer NLI classifier used for zero-shot cross-lingual transfer."""
from __future__ import annotations

import torch
from torch import nn
from transformers import AutoConfig, AutoModel


class NLIEncoder(nn.Module):
    """Pre-trained multilingual encoder + our own classification head.

    The premise/hypothesis pair is encoded as ``[CLS] premise [SEP] hypothesis [SEP]``
    (the tokenizer adds the special tokens); the first-token hidden state goes through
    dropout, a tanh projection and a linear layer to 3 logits. We deliberately do not
    use the encoder's pre-trained pooler so mBERT and XLM-R share exactly the same head.

    Args:
        model_name: Hugging Face id (``xlm-roberta-base``, ``bert-base-multilingual-cased``...).
        num_labels: number of classes (3 for NLI).
        dropout: dropout before the head.
    """

    def __init__(self, model_name: str, num_labels: int = 3, dropout: float = 0.1,
                 pretrained: bool = True):
        super().__init__()
        if pretrained:
            self.encoder = AutoModel.from_pretrained(model_name, add_pooling_layer=False)
        else:  # random weights from the config: used by unit tests (no download of weights)
            self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(model_name), add_pooling_layer=False)
        h = self.encoder.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(h, h), nn.Tanh(),
                                  nn.Dropout(dropout), nn.Linear(h, num_labels))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                token_type_ids: torch.Tensor | None = None, **_) -> torch.Tensor:
        """Return logits of shape ``(batch, num_labels)``."""
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None and self.encoder.config.model_type == "bert":
            kwargs["token_type_ids"] = token_type_ids
        hidden = self.encoder(**kwargs).last_hidden_state[:, 0]
        return self.head(hidden)
