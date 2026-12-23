"""CPU unit tests for graduate architecture ablations using lightweight mock BERT and DistilBERT models."""

from __future__ import annotations

import pandas as pd
import torch
from transformers import (
    BertConfig,
    BertForSequenceClassification,
    BertTokenizer,
    DistilBertConfig,
    DistilBertForSequenceClassification,
)

from toxicity_detection.models.ablations import (
    ABLATION_SPECS,
    predict_texts,
    train_and_refit_ablation,
)
from toxicity_detection.models.berturk import load_berturk_artifact


def _make_mock_tokenizer(tmp_path) -> BertTokenizer:
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text(
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\ntemiz\ngüzel\nkötü\nhakaret\nörnek\nmetin\n",
        encoding="utf-8",
    )
    return BertTokenizer(vocab_file=str(vocab_file), do_lower_case=True)


def _make_tiny_dfs() -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = pd.DataFrame(
        {
            "text_raw": [
                "temiz güzel örnek metin",
                "kötü hakaret metin",
                "temiz örnek",
                "hakaret kötü örnek",
            ],
            "label_binary": [0, 1, 0, 1],
        }
    )
    val_df = pd.DataFrame(
        {
            "text_raw": ["temiz metin", "kötü hakaret"],
            "label_binary": [0, 1],
        }
    )
    return train_df, val_df


def test_ablation_specs_defined():
    """Ensure both promised Field 10 architecture ablations are configured."""
    assert "berturk_uncased" in ABLATION_SPECS
    assert "distilberturk_cased" in ABLATION_SPECS
    assert ABLATION_SPECS["berturk_uncased"].do_lower_case is True
    assert ABLATION_SPECS["distilberturk_cased"].do_lower_case is False


def test_train_and_refit_mock_bert_and_distilbert_cpu(tmp_path):
    """Verify end-to-end Stage 1 + Stage 2 refit + inference on CPU for both BERT and DistilBERT."""
    tokenizer = _make_mock_tokenizer(tmp_path)
    train_df, val_df = _make_tiny_dfs()

    # 1. Tiny BERT
    bert_cfg = BertConfig(
        vocab_size=len(tokenizer),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        num_labels=2,
    )
    bert_dir = tmp_path / "bert_out"
    model_b, exp_b = train_and_refit_ablation(
        model_factory=lambda: BertForSequenceClassification(bert_cfg),
        tokenizer=tokenizer,
        train_df=train_df,
        val_df=val_df,
        out_dir=bert_dir,
        metadata={"ablation_key": "mock_bert"},
        max_length=16,
        batch_size=2,
        max_epochs=1,
        device=torch.device("cpu"),
        num_workers=0,
    )
    assert exp_b["selected_epoch"] == 1
    assert (bert_dir / "model.safetensors").exists()
    preds, probs = predict_texts(
        model_b, tokenizer, ["temiz metin", "kötü hakaret"], torch.device("cpu"), max_length=16
    )
    assert len(preds) == 2
    assert all(0.0 <= p <= 1.0 for p in probs)

    # 2. Tiny DistilBERT (verifies no token_type_ids issues & DistilBERT layer_norm handling)
    distil_cfg = DistilBertConfig(
        vocab_size=len(tokenizer),
        dim=16,
        n_layers=1,
        n_heads=2,
        hidden_dim=32,
        num_labels=2,
    )
    distil_dir = tmp_path / "distil_out"
    # DistilBERT expects no token_type_ids; test wrapper tokenizer stripping token_type_ids
    distil_tok = _make_mock_tokenizer(tmp_path)
    distil_tok.model_input_names = ["input_ids", "attention_mask"]
    _model_d, exp_d = train_and_refit_ablation(
        model_factory=lambda: DistilBertForSequenceClassification(distil_cfg),
        tokenizer=distil_tok,
        train_df=train_df,
        val_df=val_df,
        out_dir=distil_dir,
        metadata={"ablation_key": "mock_distilbert"},
        max_length=16,
        batch_size=2,
        max_epochs=1,
        device=torch.device("cpu"),
        num_workers=0,
    )
    assert exp_d["selected_epoch"] == 1
    loaded_d, _, loaded_cfg = load_berturk_artifact(distil_dir, device="cpu")
    assert loaded_cfg["ablation_key"] == "mock_distilbert"
    d_preds, d_probs = predict_texts(
        loaded_d, distil_tok, ["temiz metin", "kötü hakaret"], torch.device("cpu"), max_length=16
    )
    assert len(d_preds) == 2
    assert all(0.0 <= p <= 1.0 for p in d_probs)
