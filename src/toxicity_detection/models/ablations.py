"""Graduate architecture ablation training and evaluation (uncased BERTurk & DistilBERTurk)."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    get_linear_schedule_with_warmup,
)

from toxicity_detection.evaluation.metrics import compute_classification_metrics
from toxicity_detection.models.berturk import (
    DEFAULT_MAX_LENGTH,
    DynamicPaddingCollator,
    ToxicityDataset,
    save_berturk_artifact,
)
from toxicity_detection.training.seed import set_seed
from toxicity_detection.training.trainer import evaluate_model, train_epoch

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AblationSpec:
    """Specification of a controlled transformer architecture ablation."""

    key: str
    display_name: str
    model_id: str
    do_lower_case: bool
    ablation_axis: str
    description: str


ABLATION_SPECS: dict[str, AblationSpec] = {
    "berturk_uncased": AblationSpec(
        key="berturk_uncased",
        display_name="BERTurk Uncased (dbmdz/bert-base-turkish-uncased)",
        model_id="dbmdz/bert-base-turkish-uncased",
        do_lower_case=True,
        ablation_axis="Orthographic Casing",
        description="Isolates the contribution of Turkish casing (İ/i, I/ı, proper nouns, ALL-CAPS emphasis) while holding 12-layer BERT architecture constant.",
    ),
    "distilberturk_cased": AblationSpec(
        key="distilberturk_cased",
        display_name="DistilBERTurk Cased (dbmdz/distilbert-base-turkish-cased)",
        model_id="dbmdz/distilbert-base-turkish-cased",
        do_lower_case=False,
        ablation_axis="Encoder Depth & Capacity",
        description="Isolates the contribution of transformer depth (6 layers, ~66M params vs. 12 layers, 110.6M params) while preserving Turkish cased vocabulary.",
    ),
}


def _build_optimizer_param_groups(
    model: PreTrainedModel, weight_decay: float
) -> list[dict[str, Any]]:
    """Build AdamW parameter groups excluding bias and LayerNorm weights across BERT/DistilBERT."""
    no_decay_tokens = ("bias", "LayerNorm.weight", "layer_norm.weight")
    return [
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if not any(tok in n for tok in no_decay_tokens)
            ],
            "weight_decay": weight_decay,
        },
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if any(tok in n for tok in no_decay_tokens)
            ],
            "weight_decay": 0.0,
        },
    ]


def load_ablation_tokenizer(spec: AblationSpec) -> PreTrainedTokenizerBase:
    """Load tokenizer for an ablation checkpoint."""
    return AutoTokenizer.from_pretrained(
        spec.model_id,
        do_lower_case=spec.do_lower_case,
    )


def load_ablation_model(
    spec: AblationSpec, num_labels: int = 2
) -> PreTrainedModel:
    """Load pretrained sequence classification model for an ablation checkpoint."""
    config = AutoConfig.from_pretrained(spec.model_id, num_labels=num_labels)
    return AutoModelForSequenceClassification.from_pretrained(
        spec.model_id, config=config
    )


def predict_texts(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
    device: torch.device,
    max_length: int = DEFAULT_MAX_LENGTH,
    batch_size: int = 64,
    num_workers: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Run deterministic batched inference and return (preds, probs_toxic)."""
    dataset = ToxicityDataset(texts=texts, labels=None)
    collator = DynamicPaddingCollator(tokenizer=tokenizer, max_length=max_length)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    model.eval()
    all_preds: list[int] = []
    all_probs: list[float] = []

    use_amp = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_amp and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    logits = model(**batch).logits
            else:
                logits = model(**batch).logits
            probs = torch.softmax(logits.float(), dim=-1)[:, 1]
            preds = torch.argmax(logits, dim=-1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())

    return np.array(all_preds, dtype=int), np.array(all_probs, dtype=float)


def train_and_refit_ablation(
    model_factory: Any,
    tokenizer: PreTrainedTokenizerBase,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    out_dir: str | Path,
    metadata: dict[str, Any],
    max_length: int = DEFAULT_MAX_LENGTH,
    batch_size: int = 32,
    learning_rate: float = 2e-5,
    max_epochs: int = 4,
    patience: int = 2,
    warmup_ratio: float = 0.1,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    seed: int = 42,
    device: torch.device | None = None,
    num_workers: int = 2,
) -> tuple[PreTrainedModel, dict[str, Any]]:
    """Run controlled Stage 1 validation selection + Stage 2 train+val refit for an ablation model."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    set_seed(seed)
    collator = DynamicPaddingCollator(tokenizer=tokenizer, max_length=max_length)

    train_dataset = ToxicityDataset(
        texts=train_df["text_raw"].tolist(),
        labels=train_df["label_binary"].tolist(),
    )
    val_dataset = ToxicityDataset(
        texts=val_df["text_raw"].tolist(),
        labels=val_df["label_binary"].tolist(),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size * 2,
        shuffle=False,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # Stage 1: Model selection on train -> val
    stage1_start = time.time()
    model_s1 = model_factory()
    num_params = int(sum(p.numel() for p in model_s1.parameters()))
    model_s1.to(device)

    optimizer = torch.optim.AdamW(
        _build_optimizer_param_groups(model_s1, weight_decay), lr=learning_rate
    )
    total_steps = len(train_loader) * max_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * warmup_ratio),
        num_training_steps=total_steps,
    )

    history: list[dict[str, Any]] = []
    best_macro_f1 = -1.0
    best_epoch = 1
    best_val_metrics: dict[str, Any] = {}
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        train_loss = train_epoch(
            model=model_s1,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            grad_clip=grad_clip,
        )
        val_loss, val_preds, val_probs = evaluate_model(
            model=model_s1, loader=val_loader, device=device
        )
        ep_dur = round(time.time() - t0, 2)
        val_metrics = compute_classification_metrics(
            y_true=val_df["label_binary"],
            y_pred=val_preds,
            y_prob=val_probs,
        )
        val_f1 = val_metrics["macro_f1"]
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_macro_f1": val_f1,
                "val_accuracy": val_metrics["accuracy"],
                "val_pr_auc": val_metrics["pr_auc"],
                "duration_seconds": ep_dur,
                "metrics": val_metrics,
            }
        )
        logger.info(
            "  [%s] Stage 1 Ep %d/%d | TrainLoss=%.4f ValLoss=%.4f ValF1=%.4f (%.1fs)",
            metadata.get("ablation_key", "ablation"),
            epoch,
            max_epochs,
            train_loss,
            val_loss,
            val_f1,
            ep_dur,
        )
        if val_f1 > best_macro_f1:
            best_macro_f1 = val_f1
            best_epoch = epoch
            best_val_metrics = val_metrics
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    stage1_duration = round(time.time() - stage1_start, 2)
    del model_s1, optimizer, scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Stage 2: Full Refit on combined train + val for exact best_epoch epochs
    combined_df = pd.concat([train_df, val_df], ignore_index=True)
    refit_dataset = ToxicityDataset(
        texts=combined_df["text_raw"].tolist(),
        labels=combined_df["label_binary"].tolist(),
    )
    refit_loader = DataLoader(
        refit_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    set_seed(seed)
    final_model = model_factory()
    final_model.to(device)
    refit_optimizer = torch.optim.AdamW(
        _build_optimizer_param_groups(final_model, weight_decay), lr=learning_rate
    )
    refit_total_steps = len(refit_loader) * best_epoch
    refit_scheduler = get_linear_schedule_with_warmup(
        refit_optimizer,
        num_warmup_steps=int(refit_total_steps * warmup_ratio),
        num_training_steps=refit_total_steps,
    )

    refit_start = time.time()
    refit_losses: list[dict[str, Any]] = []
    for ep in range(1, best_epoch + 1):
        loss_ep = train_epoch(
            model=final_model,
            loader=refit_loader,
            optimizer=refit_optimizer,
            scheduler=refit_scheduler,
            device=device,
            grad_clip=grad_clip,
        )
        refit_losses.append({"epoch": ep, "train_loss": round(loss_ep, 4)})
        logger.info(
            "  [%s] Stage 2 Refit Ep %d/%d | Loss=%.4f",
            metadata.get("ablation_key", "ablation"),
            ep,
            best_epoch,
            loss_ep,
        )
    refit_duration = round(time.time() - refit_start, 2)

    peak_vram_mib = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
        if device.type == "cuda"
        else 0.0
    )

    experiment_config = {
        **metadata,
        "num_parameters": num_params,
        "selected_epoch": best_epoch,
        "max_length": max_length,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "warmup_ratio": warmup_ratio,
        "weight_decay": weight_decay,
        "random_seed": seed,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "peak_vram_mib": peak_vram_mib,
        "stage1_duration_seconds": stage1_duration,
        "refit_duration_seconds": refit_duration,
        "total_train_seconds": round(stage1_duration + refit_duration, 2),
        "combined_train_val_samples": len(combined_df),
        "validation_best_macro_f1": best_val_metrics["macro_f1"],
        "validation_best_metrics": best_val_metrics,
        "training_history": history,
        "refit_losses": refit_losses,
    }

    save_berturk_artifact(
        model=final_model,
        tokenizer=tokenizer,
        config=experiment_config,
        out_dir=out_dir,
    )
    final_model.eval()
    return final_model, experiment_config
