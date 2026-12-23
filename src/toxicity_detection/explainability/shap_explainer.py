"""Partition SHAP token attribution and offset-aligned Turkish surface-word aggregation."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import shap
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from toxicity_detection.explainability.alignment import (
    align_token_scores_to_units,
    segment_surface_units,
)

logger = logging.getLogger(__name__)


def merge_wordpiece_attributions(
    tokens: list[str],
    scores: list[float],
    special_tokens: set[str] | None = None,
) -> tuple[list[str], list[float]]:
    """Merge WordPiece subword tokens ('##...') into surface strings by additive summing.

    Kept for backward compatibility with token-only callers; primary explainers use
    character-offset alignment via toxicity_detection.explainability.alignment.
    """
    if special_tokens is None:
        special_tokens = {"[CLS]", "[SEP]", "[PAD]", "[MASK]", "[UNK]", "<s>", "</s>", "<pad>"}

    words: list[str] = []
    word_scores: list[float] = []

    for tok, sc in zip(tokens, scores, strict=True):
        tok_clean = str(tok).strip()
        if not tok_clean or tok_clean in special_tokens:
            continue
        val = float(sc)
        if tok_clean.startswith("##") and words:
            words[-1] = words[-1] + tok_clean[2:]
            word_scores[-1] = word_scores[-1] + val
        else:
            words.append(tok_clean.removeprefix("##"))
            word_scores.append(val)

    return words, [round(s, 6) for s in word_scores]


class OffsetPreservingTextMasker(shap.maskers.Text):
    """SHAP Text masker that preserves original Turkish text verbatim and tracks offsets.

    Fixes two shap.maskers.Text issues on Turkish fast WordPiece tokenizers:
    1. Enforces consistent truncation (max_length) when building token segments.
    2. Reconstructs unmasked text verbatim and masks tokens via exact character spans
       without stripping/normalizing whitespace or assuming ASCII-only continuation rules.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        mask_token: str | None = None,
        collapse_mask_token: bool = False,
        max_length: int = 128,
    ) -> None:
        if not getattr(tokenizer, "is_fast", False):
            raise ValueError(
                "OffsetPreservingTextMasker requires a Hugging Face fast tokenizer with offset mapping."
            )
        super().__init__(
            tokenizer=tokenizer,
            mask_token=mask_token,
            collapse_mask_token=collapse_mask_token,
            output_type="string",
        )
        self.max_length = max_length
        self._offsets_s: list[tuple[int, int]] = []
        self._special_mask_s: list[int] = []

    def token_segments(self, s: str) -> tuple[list[str], list[int]]:
        """Return original-string slices and token IDs aligned to tokenizer offset_mapping."""
        token_data = self.tokenizer(
            s,
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
            truncation=True,
            max_length=self.max_length,
        )
        offsets = [
            (0, 0) if o is None else (int(o[0]), int(o[1]))
            for o in token_data["offset_mapping"]
        ]
        special_mask = [int(v) for v in token_data["special_tokens_mask"]]
        self._offsets_s = offsets
        self._special_mask_s = special_mask

        parts: list[str] = []
        for i, (a, b) in enumerate(offsets):
            if b <= a or special_mask[i] == 1:
                parts.append("")
            elif i + 1 < len(offsets) and offsets[i + 1][1] > offsets[i + 1][0]:
                parts.append(s[a : max(b, offsets[i + 1][0])])
            else:
                parts.append(s[a:b])
        return parts, list(token_data["input_ids"])

    def _update_s_cache(self, s: str) -> None:
        if self._s != s:
            self._s = s
            tokens, token_ids = self.token_segments(s)
            self._tokenized_s = np.array(token_ids)
            self._segments_s = np.array(tokens)

    def __call__(self, mask: Any, s: str) -> tuple[np.ndarray]:
        mask_arr = self._standardize_mask(mask, s)
        self._update_s_cache(s)

        if self.keep_prefix > 0:
            mask_arr = mask_arr.copy()
            mask_arr[: self.keep_prefix] = True
        if self.keep_suffix > 0:
            mask_arr = mask_arr.copy()
            mask_arr[-self.keep_suffix :] = True

        if bool(np.all(mask_arr)):
            return (np.array([s]),)

        parts: list[str] = []
        cursor = 0
        prev_masked = False
        for idx, keep in enumerate(mask_arr):
            a, b = self._offsets_s[idx]
            if b <= a or self._special_mask_s[idx] == 1:
                continue
            if a > cursor:
                parts.append(s[cursor:a])
            if keep:
                parts.append(s[a:b])
                prev_masked = False
            else:
                if not self.collapse_mask_token or not prev_masked:
                    if parts and parts[-1] and not parts[-1][-1].isspace() and not prev_masked:
                        parts.append(" ")
                    parts.append(self.mask_token)
                    prev_masked = True
            cursor = max(cursor, b)

        if cursor < len(s):
            parts.append(s[cursor:])
        return (np.array(["".join(parts)]),)

    def clustering(self, s: str) -> np.ndarray:
        """Build partition clustering respecting Turkish WordPiece adjacency via offsets."""
        self._update_s_cache(s)
        sep_token = getattr(self.tokenizer, "sep_token", None)
        special_tokens = [sep_token] if sep_token is not None else []
        tokens: list[str] = []
        for i, seg in enumerate(self._segments_s):
            a, b = self._offsets_s[i]
            if (
                i > 0
                and b > a
                and self._offsets_s[i - 1][1] > self._offsets_s[i - 1][0]
                and a == self._offsets_s[i - 1][1]
            ):
                tokens.append("##" + seg.strip())
            else:
                tokens.append(seg.strip())

        if len(tokens) <= 1:
            return np.zeros((0, 4))
        pt = shap.maskers._text.partition_tree(tokens, special_tokens)
        pt[:, 2] = pt[:, 3]
        if pt[:, 2].max() > 0:
            pt[:, 2] /= pt[:, 2].max()
        return pt


def _make_toxic_probability_predictor(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    max_length: int = 128,
    batch_size: int = 64,
):
    """Create a batched callable mapping list[str] -> np.ndarray of P(toxic | x)."""
    use_amp = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_amp and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    def _predict(texts: Any) -> np.ndarray:
        text_list = [str(t) for t in texts]
        probs_all: list[float] = []
        model.eval()
        with torch.no_grad():
            for i in range(0, len(text_list), batch_size):
                chunk = text_list[i : i + batch_size]
                encoded = tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(device) for k, v in encoded.items()}
                if use_amp:
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        logits = model(**encoded).logits
                else:
                    logits = model(**encoded).logits
                probs = torch.softmax(logits.float(), dim=-1)[:, 1]
                probs_all.extend(probs.cpu().numpy().tolist())
        return np.array(probs_all, dtype=float)

    return _predict


def compute_partition_shap(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
    record_ids: list[str],
    device: torch.device,
    max_length: int = 128,
    batch_size: int = 64,
    max_evals: int = 256,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Compute Partition SHAP attributions mapped via character offsets onto Turkish surface units.

    Explains P(toxic | x) directly using [MASK] perturbation baseline so positive attributions
    push toward toxic (class 1) and negative attributions push toward clean (class 0).
    """
    predictor = _make_toxic_probability_predictor(
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_length=max_length,
        batch_size=batch_size,
    )
    mask_tok = tokenizer.mask_token or "[MASK]"
    masker = OffsetPreservingTextMasker(
        tokenizer=tokenizer,
        mask_token=mask_tok,
        collapse_mask_token=False,
        max_length=max_length,
    )
    explainer = shap.Explainer(
        predictor,
        masker,
        algorithm="partition",
        seed=seed,
    )

    results: list[dict[str, Any]] = []

    for idx, (rec_id, text) in enumerate(zip(record_ids, texts, strict=True)):
        explanation = explainer([text], max_evals=max_evals, silent=True)
        raw_vals = np.asarray(explanation.values[0], dtype=float).tolist()
        base_val = float(np.asarray(explanation.base_values[0]).reshape(-1)[0])
        pred_prob = float(predictor([text])[0])

        encoded = tokenizer(
            text,
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
            truncation=True,
            max_length=max_length,
        )
        raw_toks = tokenizer.convert_ids_to_tokens(encoded["input_ids"])
        offsets = [(int(o[0]), int(o[1])) for o in encoded["offset_mapping"]]
        special_mask = [int(v) for v in encoded["special_tokens_mask"]]

        if len(raw_vals) != len(offsets):
            raise ValueError(
                f"SHAP token count ({len(raw_vals)}) != tokenizer offset count ({len(offsets)}) for {rec_id}"
            )

        units = segment_surface_units(text)
        aligned = align_token_scores_to_units(
            units=units,
            offsets=offsets,
            token_scores=raw_vals,
            special_mask=special_mask,
        )

        results.append(
            {
                "record_id": rec_id,
                "text": text,
                "method": "partition_shap",
                "baseline_reference": mask_tok,
                "pred_prob_toxic": round(pred_prob, 6),
                "pred_label": int(pred_prob >= 0.5),
                "base_value": round(base_val, 6),
                "raw_tokens": raw_toks,
                "raw_scores": [round(float(v), 6) for v in raw_vals],
                "words": aligned.words,
                "word_offsets": aligned.word_offsets,
                "word_scores": aligned.word_scores,
                "is_word": aligned.is_word,
                "covered_indices": aligned.covered_indices,
                "eligible_indices": aligned.eligible_indices,
                "attribution_sum": round(float(sum(aligned.word_scores)), 6),
            }
        )
        if (idx + 1) % 50 == 0 or (idx + 1) == len(texts):
            logger.info("  Partition SHAP progress: %d / %d", idx + 1, len(texts))

    return results
