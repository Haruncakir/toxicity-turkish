"""Pure-PyTorch gradient attribution methods: Input x Gradient and Integrated Gradients."""

from __future__ import annotations

import logging
from typing import Any

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from toxicity_detection.explainability.alignment import (
    align_token_scores_to_units,
    segment_surface_units,
)

logger = logging.getLogger(__name__)


def _forward_prob_from_embeds(
    model: PreTrainedModel,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor,
    token_type_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute scalar P(toxic | inputs_embeds) supporting both BERT and DistilBERT."""
    kwargs: dict[str, Any] = {
        "inputs_embeds": inputs_embeds,
        "attention_mask": attention_mask,
    }
    if token_type_ids is not None and "token_type_ids" in model.forward.__code__.co_varnames:
        kwargs["token_type_ids"] = token_type_ids
    logits = model(**kwargs).logits
    probs = torch.softmax(logits.float(), dim=-1)[:, 1]
    return probs


def compute_input_x_gradient(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
    record_ids: list[str],
    device: torch.device,
    max_length: int = 128,
) -> list[dict[str, Any]]:
    """Compute Input x Gradient attributions for P(toxic | x) aligned to surface units."""
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError(
            "compute_input_x_gradient requires a Hugging Face fast tokenizer with offset mapping."
        )

    model.eval()
    emb_layer = model.get_input_embeddings()
    results: list[dict[str, Any]] = []

    for idx, (rec_id, text) in enumerate(zip(record_ids, texts, strict=True)):
        encoded = tokenizer(
            text,
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        token_type_ids = encoded.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device)

        offsets = [(int(o[0]), int(o[1])) for o in encoded["offset_mapping"][0].tolist()]
        special_mask = [int(v) for v in encoded["special_tokens_mask"][0].tolist()]

        model.zero_grad(set_to_none=True)
        embeds = emb_layer(input_ids).detach().clone().requires_grad_(True)
        prob = _forward_prob_from_embeds(model, embeds, attention_mask, token_type_ids)
        prob.sum().backward()

        assert embeds.grad is not None
        token_scores = (
            (embeds * embeds.grad).sum(dim=-1).squeeze(0).detach().cpu().numpy().tolist()
        )
        raw_toks = tokenizer.convert_ids_to_tokens(input_ids.squeeze(0).cpu().tolist())
        pred_prob = float(prob.item())

        units = segment_surface_units(text)
        aligned = align_token_scores_to_units(
            units=units,
            offsets=offsets,
            token_scores=token_scores,
            special_mask=special_mask,
        )

        results.append(
            {
                "record_id": rec_id,
                "text": text,
                "method": "input_x_gradient",
                "baseline_reference": "none_local_gradient",
                "pred_prob_toxic": round(pred_prob, 6),
                "pred_label": int(pred_prob >= 0.5),
                "raw_tokens": raw_toks,
                "raw_scores": [round(float(v), 6) for v in token_scores],
                "words": aligned.words,
                "word_offsets": aligned.word_offsets,
                "word_scores": aligned.word_scores,
                "is_word": aligned.is_word,
                "covered_indices": aligned.covered_indices,
                "eligible_indices": aligned.eligible_indices,
                "attribution_sum": round(float(sum(aligned.word_scores)), 6),
            }
        )
        if (idx + 1) % 100 == 0 or (idx + 1) == len(texts):
            logger.info("  Input x Gradient progress: %d / %d", idx + 1, len(texts))

    return results


def compute_integrated_gradients(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
    record_ids: list[str],
    device: torch.device,
    max_length: int = 128,
    n_steps: int = 32,
) -> list[dict[str, Any]]:
    """Compute Integrated Gradients (Sundararajan et al., 2017) for P(toxic | x).

    Uses [PAD] embeddings as the baseline for content tokens while preserving [CLS]/[SEP],
    distinct from Partition SHAP and faithfulness perturbation which use [MASK].
    """
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError(
            "compute_integrated_gradients requires a Hugging Face fast tokenizer with offset mapping."
        )

    model.eval()
    emb_layer = model.get_input_embeddings()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    pad_tok = tokenizer.pad_token or "[PAD]"
    special_ids = set(tokenizer.all_special_ids)

    alphas = torch.linspace(1.0 / n_steps, 1.0, steps=n_steps, device=device)
    results: list[dict[str, Any]] = []

    for idx, (rec_id, text) in enumerate(zip(record_ids, texts, strict=True)):
        encoded = tokenizer(
            text,
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        token_type_ids = encoded.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device)

        offsets = [(int(o[0]), int(o[1])) for o in encoded["offset_mapping"][0].tolist()]
        special_mask = [int(v) for v in encoded["special_tokens_mask"][0].tolist()]

        baseline_ids = input_ids.clone()
        for pos in range(baseline_ids.shape[1]):
            if int(baseline_ids[0, pos].item()) not in special_ids:
                baseline_ids[0, pos] = pad_id

        with torch.no_grad():
            input_embeds = emb_layer(input_ids)
            baseline_embeds = emb_layer(baseline_ids)
            pred_prob = float(
                _forward_prob_from_embeds(
                    model, input_embeds, attention_mask, token_type_ids
                ).item()
            )
            base_prob = float(
                _forward_prob_from_embeds(
                    model, baseline_embeds, attention_mask, token_type_ids
                ).item()
            )

        diff = input_embeds - baseline_embeds
        scaled_embeds = (
            baseline_embeds + alphas.view(-1, 1, 1) * diff
        ).detach().clone().requires_grad_(True)
        attn_batch = attention_mask.expand(n_steps, -1)
        ttype_batch = token_type_ids.expand(n_steps, -1) if token_type_ids is not None else None

        model.zero_grad(set_to_none=True)
        probs_batch = _forward_prob_from_embeds(
            model, scaled_embeds, attn_batch, ttype_batch
        )
        probs_batch.sum().backward()

        assert scaled_embeds.grad is not None
        avg_grad = scaled_embeds.grad.mean(dim=0, keepdim=True)
        ig_scores = (diff * avg_grad).sum(dim=-1).squeeze(0).detach().cpu().numpy().tolist()
        raw_toks = tokenizer.convert_ids_to_tokens(input_ids.squeeze(0).cpu().tolist())

        units = segment_surface_units(text)
        aligned = align_token_scores_to_units(
            units=units,
            offsets=offsets,
            token_scores=ig_scores,
            special_mask=special_mask,
        )

        completeness_error = abs(sum(aligned.word_scores) - (pred_prob - base_prob))
        results.append(
            {
                "record_id": rec_id,
                "text": text,
                "method": "integrated_gradients",
                "baseline_reference": pad_tok,
                "pred_prob_toxic": round(pred_prob, 6),
                "pred_label": int(pred_prob >= 0.5),
                "base_value": round(base_prob, 6),
                "completeness_error": round(float(completeness_error), 6),
                "raw_tokens": raw_toks,
                "raw_scores": [round(float(v), 6) for v in ig_scores],
                "words": aligned.words,
                "word_offsets": aligned.word_offsets,
                "word_scores": aligned.word_scores,
                "is_word": aligned.is_word,
                "covered_indices": aligned.covered_indices,
                "eligible_indices": aligned.eligible_indices,
                "attribution_sum": round(float(sum(aligned.word_scores)), 6),
            }
        )
        if (idx + 1) % 100 == 0 or (idx + 1) == len(texts):
            logger.info("  Integrated Gradients progress: %d / %d", idx + 1, len(texts))

    return results
