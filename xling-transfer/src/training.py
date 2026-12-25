"""Fine-tuning loop for zero-shot cross-lingual NLI (train on English only)."""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from models.advanced import NLIEncoder
from models.utils import count_params, freeze, get_device, model_size_mb, set_seed
from src.evaluation import evaluate_languages
from src.preprocessing import ALL_LANGS, load_split, load_train, make_loader

ROOT = Path(__file__).resolve().parents[1]

DEFAULTS: dict[str, Any] = dict(
    name="run", model_name="xlm-roberta-base", seed=42,
    train_size=20000, epochs=2, lr=2e-5, batch_size=32, max_len=128, warmup=0.1,
    weight_decay=0.01, dropout=0.1, freeze="none", train_lang="en", device="auto",
    eval_langs=ALL_LANGS, eval_split="test", eval_limit=None, save_checkpoint=False,
    out_dir="results/runs",
)


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Read a YAML config, apply DEFAULTS underneath and ``overrides`` on top."""
    with open(path, encoding="utf-8") as f:
        cfg = {**DEFAULTS, **(yaml.safe_load(f) or {})}
    cfg.update(overrides or {})
    return cfg


def train(cfg: dict[str, Any]) -> dict[str, Any]:
    """Fine-tune on English XNLI, select the epoch on the *English* dev set (so the
    protocol stays zero-shot), then evaluate on every language in ``cfg['eval_langs']``.

    Writes ``config.json``, ``metrics.json`` and ``preds.npz`` into ``out_dir/name``.
    """
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    out = ROOT / cfg["out_dir"] / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(cfg["model_name"])
    model = NLIEncoder(cfg["model_name"], dropout=cfg["dropout"])
    freeze(model, cfg["freeze"])
    model.to(device)

    train_ex = load_train(cfg["train_lang"], cfg["train_size"], cfg["seed"])
    dev_ex = load_split("en", "validation")
    train_loader = make_loader(train_ex, tok, cfg["batch_size"], cfg["max_len"], shuffle=True)
    # reseed so the shuffling order depends only on cfg['seed']
    g = torch.Generator().manual_seed(cfg["seed"])
    train_loader.generator = g

    params = [p for p in model.parameters() if p.requires_grad]
    no_decay = ("bias", "LayerNorm.weight", "layer_norm")
    groups = [
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and not any(x in n for x in no_decay)],
         "weight_decay": cfg["weight_decay"]},
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and any(x in n for x in no_decay)],
         "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=cfg["lr"])
    total = len(train_loader) * cfg["epochs"]
    sched = get_linear_schedule_with_warmup(opt, int(cfg["warmup"] * total), total)
    loss_fn = nn.CrossEntropyLoss()

    log, best_acc, best_state, t_start = [], -1.0, None, time.time()
    for epoch in range(cfg["epochs"]):
        model.train()
        running, steps = 0.0, 0
        for batch in train_loader:
            labels = batch.pop("labels").to(device)
            logits = model(**{k: v.to(device) for k, v in batch.items()})
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            running += loss.item(); steps += 1
            if steps % 50 == 0:
                print(f"[{cfg['name']}] epoch {epoch+1} step {steps}/{len(train_loader)} loss {running/steps:.4f}", flush=True)
        dev_metrics, _ = evaluate_languages(model, tok, ["en"], device, "validation", cfg["batch_size"] * 2, cfg["max_len"])
        dev_acc = dev_metrics["en"]["acc"]
        log.append({"epoch": epoch + 1, "train_loss": running / steps, "dev_en_acc": dev_acc})
        print(f"[{cfg['name']}] epoch {epoch+1}: loss {running/steps:.4f}  dev-en acc {dev_acc:.4f}", flush=True)
        if dev_acc > best_acc:
            best_acc, best_state = dev_acc, copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    train_seconds = time.time() - t_start
    model.load_state_dict(best_state)

    metrics, probs = evaluate_languages(model, tok, cfg["eval_langs"], device, cfg["eval_split"],
                                        cfg["batch_size"] * 2, cfg["max_len"], cfg["eval_limit"])
    result = {"name": cfg["name"], "log": log, "best_dev_en_acc": best_acc, "train_seconds": train_seconds,
              "n_params": count_params(model), "n_trainable": count_params(model, True),
              "size_mb": model_size_mb(model), "device": str(device), "per_language": metrics,
              "avg_acc": float(np.mean([m["acc"] for m in metrics.values()]))}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(out / "preds.npz", **{l: p.astype(np.float16) for l, p in probs.items()})
    if cfg["save_checkpoint"]:
        ck = ROOT / "models" / "checkpoints"
        ck.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "model_name": cfg["model_name"], "max_len": cfg["max_len"]},
                   ck / f"{cfg['name']}.pt")
    print(f"[{cfg['name']}] avg acc over {len(metrics)} langs: {result['avg_acc']:.4f}  ({train_seconds/60:.1f} min train)")
    return result
