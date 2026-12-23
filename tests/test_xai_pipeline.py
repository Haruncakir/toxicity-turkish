"""CPU unit and regression tests for surface-word XAI alignment, SHAP, gradients, and faithfulness."""

from __future__ import annotations

import unicodedata
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import AutoTokenizer, BertConfig, BertForSequenceClassification

from toxicity_detection.config import (
    BERTURK_SELECTED_MODEL_DIR,
    TIER2_LOCKED_PARQUET_PATH,
)
from toxicity_detection.explainability import (
    OffsetPreservingTextMasker,
    align_token_scores_to_units,
    compare_xai_methods_bootstrap,
    compute_input_x_gradient,
    compute_integrated_gradients,
    compute_partition_shap,
    evaluate_faithfulness_for_attributions,
    evaluate_random_baseline_faithfulness,
    merge_wordpiece_attributions,
    reconstruct_masked_text,
    segment_surface_units,
    verify_records_surface_alignment,
)


def _load_real_berturk_tokenizer_and_tiny_model():
    """Load the repo BERTurk fast tokenizer paired with a tiny 1-layer CPU BERT model."""
    tokenizer = AutoTokenizer.from_pretrained(BERTURK_SELECTED_MODEL_DIR)
    config = BertConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        num_labels=2,
    )
    torch.manual_seed(42)
    model = BertForSequenceClassification(config)
    model.eval()
    return model, tokenizer


def test_wordpiece_merge_preserves_additivity():
    """Verify legacy WordPiece ## merging sums scores cleanly and excludes special tokens."""
    toks = ["[CLS]", "yetenek", "##siz", "##sin", ".", "[SEP]"]
    scores = [0.05, 0.20, 0.15, 0.10, -0.02, 0.01]
    words, w_scores = merge_wordpiece_attributions(toks, scores)
    assert words == ["yeteneksizsin", "."]
    assert np.isclose(w_scores[0], 0.45)
    assert np.isclose(w_scores[1], -0.02)


def test_surface_segmentation_turkish_morphology_and_punctuation():
    """Verify Turkish agglutinative words, apostrophes, dotted/dotless I, and punctuation."""
    text = "  İstanbul'da Iğdır'dan gelen “İŞBİRLİĞİ”, gerçekten?! 😊  "
    units = segment_surface_units(text)
    texts = [u.text for u in units]
    assert texts == [
        "İstanbul'da",
        "Iğdır'dan",
        "gelen",
        "“",
        "İŞBİRLİĞİ",
        "”",
        ",",
        "gerçekten",
        "?",
        "!",
        "😊",
    ]
    assert [u.text for u in units if u.is_word] == [
        "İstanbul'da",
        "Iğdır'dan",
        "gelen",
        "İŞBİRLİĞİ",
        "gerçekten",
    ]
    assert reconstruct_masked_text(text, [[u.start, u.end] for u in units], set()) == text

    # Masking "İŞBİRLİĞİ" replaces only the full word, keeping surrounding quotes/spaces verbatim
    idx_word = texts.index("İŞBİRLİĞİ")
    masked = reconstruct_masked_text(text, [[u.start, u.end] for u in units], {idx_word}, "[MASK]")
    assert masked == "  İstanbul'da Iğdır'dan gelen “[MASK]”, gerçekten?! 😊  "


def test_unicode_nfd_and_nfc_alignment_conservation():
    """Verify NFD combining marks keep words intact and preserve attribution sums."""
    _, tokenizer = _load_real_berturk_tokenizer_and_tiny_model()
    nfc_text = "Çok özgünsün, İstanbul'da İŞBİRLİĞİ!"
    nfd_text = unicodedata.normalize("NFD", nfc_text)

    units_nfc = segment_surface_units(nfc_text)
    units_nfd = segment_surface_units(nfd_text)
    assert [u.text for u in units_nfc if u.is_word] == ["Çok", "özgünsün", "İstanbul'da", "İŞBİRLİĞİ"]
    assert len(units_nfd) == len(units_nfc)
    assert sum(u.is_word for u in units_nfd) == 4

    enc = tokenizer(
        nfd_text,
        return_offsets_mapping=True,
        return_special_tokens_mask=True,
        truncation=True,
        max_length=128,
    )
    scores = [0.25 if sp == 0 else 9.0 for sp in enc["special_tokens_mask"]]
    aligned = align_token_scores_to_units(
        units=units_nfd,
        offsets=enc["offset_mapping"],
        token_scores=scores,
        special_mask=enc["special_tokens_mask"],
    )
    expected_sum = sum(s for s, sp in zip(scores, enc["special_tokens_mask"], strict=True) if sp == 0)
    assert np.isclose(sum(aligned.word_scores), expected_sum)


def test_offset_preserving_masker_exact_reconstruction():
    """Verify OffsetPreservingTextMasker returns exact verbatim input when unmasked."""
    _, tokenizer = _load_real_berturk_tokenizer_and_tiny_model()
    masker = OffsetPreservingTextMasker(tokenizer, mask_token="[MASK]", collapse_mask_token=False)
    text = "  Çok   özgünsün,  İstanbul'da   mı?  "
    mask_len = masker.shape(text)[1]
    out_unmasked = masker(np.ones(mask_len, dtype=bool), text)[0][0]
    assert out_unmasked == text


def test_tier2_real_record_parity_across_all_methods():
    """Regression test on locked Tier 2 record syn2_004c0329b516ab14 (previously failed SHAP)."""
    t2_df = pd.read_parquet(TIER2_LOCKED_PARQUET_PATH)
    row = t2_df.loc[t2_df["record_id"] == "syn2_004c0329b516ab14"].iloc[0]
    text = str(row["text"])
    rid = str(row["record_id"])

    model, tokenizer = _load_real_berturk_tokenizer_and_tiny_model()
    device = torch.device("cpu")

    shap_res = compute_partition_shap(
        model, tokenizer, [text], [rid], device=device, max_length=128, batch_size=4, max_evals=32, seed=42
    )
    ixg_res = compute_input_x_gradient(model, tokenizer, [text], [rid], device=device, max_length=128)
    ig_res = compute_integrated_gradients(
        model, tokenizer, [text], [rid], device=device, max_length=128, n_steps=8
    )

    # All three must expose identical surface units, offsets, and eligible word indices
    verify_records_surface_alignment(
        {"partition_shap": shap_res, "input_x_gradient": ixg_res, "integrated_gradients": ig_res}
    )

    # Previously SHAP split "özgünsün" into ["özgün", "sün"] (16 units instead of 10)
    assert shap_res[0]["words"] == [
        "Çok",
        "özgünsün",
        ",",
        "kopyaladığın",
        "kişinin",
        "yazım",
        "hatalarını",
        "bile",
        "korumuşsun",
        ".",
    ]
    assert len(shap_res[0]["eligible_indices"]) == 8
    assert shap_res[0]["baseline_reference"] == "[MASK]"
    assert ig_res[0]["baseline_reference"] == "[PAD]"
    assert ixg_res[0]["baseline_reference"] == "none_local_gradient"


def test_faithfulness_whole_word_masking_and_no_artificial_spaces(monkeypatch):
    """Ensure faithfulness queries mask whole words without injecting artificial spaces."""
    model, tokenizer = _load_real_berturk_tokenizer_and_tiny_model()
    text = "Çok özgünsün, kopyaladığın kişinin yazım hatalarını bile korumuşsun."
    seen_queries: list[str] = []

    from toxicity_detection.explainability import faithfulness as faith_mod

    orig_factory = faith_mod._make_toxic_probability_predictor

    def _spy_factory(*args: Any, **kwargs: Any):
        real_pred = orig_factory(*args, **kwargs)

        def _wrapped(texts: Any) -> np.ndarray:
            seen_queries.extend(str(t) for t in texts)
            return real_pred(texts)

        return _wrapped

    monkeypatch.setattr(faith_mod, "_make_toxic_probability_predictor", _spy_factory)

    shap_res = compute_partition_shap(
        model, tokenizer, [text], ["r1"], device=torch.device("cpu"), max_length=128, max_evals=16, seed=42
    )
    # Force strongest supporting attribution onto "özgünsün" (index 1) matching predicted polarity
    pred_lbl = shap_res[0]["pred_label"]
    target_val = 0.99 if pred_lbl == 1 else -0.99
    other_val = 0.01 if pred_lbl == 1 else -0.01
    shap_res[0]["word_scores"] = [
        target_val if i == 1 else other_val for i in range(len(shap_res[0]["words"]))
    ]

    faith_res = evaluate_faithfulness_for_attributions(
        model=model,
        tokenizer=tokenizer,
        attributions=shap_res,
        device=torch.device("cpu"),
        top_k_fractions=(0.1,),
        top_k_fixed=(1,),
        max_length=128,
    )
    assert faith_res["summary"]["n_records"] == 1

    # Unperturbed text must appear verbatim without spaces before commas/periods
    assert seen_queries[0] == text
    # Top-1 comprehensiveness query must mask whole word "özgünsün" cleanly
    assert any("Çok [MASK], kopyaladığın" in q for q in seen_queries)
    # Top-1 sufficiency query must keep only "özgünsün" + structural punctuation
    assert any("[MASK] özgünsün, [MASK]" in q for q in seen_queries)
    # Must never contain fragmented subwords or artificial spaces inside words
    assert all("özgün sün" not in q and "özgün [MASK]" not in q and "[MASK]sün" not in q for q in seen_queries)

    # Random baseline must reuse the identical eligible word pool and count
    rand_res = evaluate_random_baseline_faithfulness(
        model=model,
        tokenizer=tokenizer,
        reference_attributions=shap_res,
        device=torch.device("cpu"),
        n_trials=3,
        seed=42,
        top_k_fractions=(0.1,),
        top_k_fixed=(1,),
        max_length=128,
    )
    assert rand_res["summary"]["n_random_trials"] == 3


def test_empty_whitespace_emoji_and_truncation_edge_cases():
    """Verify empty, whitespace-only, symbol-only, and truncated inputs never crash and stay aligned."""
    model, tokenizer = _load_real_berturk_tokenizer_and_tiny_model()
    device = torch.device("cpu")
    long_text = " ".join(f"kelime{i}" for i in range(60))
    texts = ["", "   ", "😊", "??!", long_text]
    rids = ["e_empty", "e_ws", "e_emoji", "e_punct", "e_trunc"]

    shap_res = compute_partition_shap(
        model, tokenizer, texts, rids, device=device, max_length=24, batch_size=4, max_evals=16, seed=42
    )
    ixg_res = compute_input_x_gradient(model, tokenizer, texts, rids, device=device, max_length=24)
    ig_res = compute_integrated_gradients(
        model, tokenizer, texts, rids, device=device, max_length=24, n_steps=4
    )

    verify_records_surface_alignment(
        {"partition_shap": shap_res, "input_x_gradient": ixg_res, "integrated_gradients": ig_res}
    )

    assert shap_res[0]["words"] == [] and shap_res[0]["eligible_indices"] == []
    assert shap_res[1]["words"] == [] and shap_res[1]["eligible_indices"] == []
    assert shap_res[2]["words"] == ["😊"] and shap_res[2]["eligible_indices"] == [0]
    assert shap_res[3]["words"] == ["?", "?", "!"] and shap_res[3]["eligible_indices"] == [0, 1, 2]
    # Truncated input should restrict eligible_indices strictly to covered units within max_length=24
    assert len(shap_res[4]["eligible_indices"]) < len(shap_res[4]["words"])

    faith = evaluate_faithfulness_for_attributions(
        model, tokenizer, shap_res, device=device, max_length=24, batch_size=4
    )
    assert faith["summary"]["n_records"] == 5

    boot = compare_xai_methods_bootstrap(
        scores_a=[r["aopc_comp_frac"] for r in faith["per_record"]],
        scores_b=[0.0] * len(faith["per_record"]),
        higher_is_better=True,
        n_bootstraps=50,
        seed=42,
    )
    assert 0.0 < boot["laplace_p_value"] <= 1.0


def test_alignment_mismatch_raises():
    """Verify verify_records_surface_alignment fails loudly on inconsistent units."""
    rec_a = [{"record_id": "1", "words": ["a", "b"], "word_offsets": [[0, 1], [2, 3]], "eligible_indices": [0, 1]}]
    rec_b = [{"record_id": "1", "words": ["a", "c"], "word_offsets": [[0, 1], [2, 3]], "eligible_indices": [0, 1]}]
    with pytest.raises(ValueError, match="Surface alignment mismatch"):
        verify_records_surface_alignment({"a": rec_a, "b": rec_b})
