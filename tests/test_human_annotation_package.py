"""Tests for Phase 3.1 human annotation package hardening, blinding, and agreement evaluation."""

from __future__ import annotations

import hashlib
import importlib.util
import re
import unicodedata
from pathlib import Path

import pandas as pd
import pytest
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "evaluate_human_annotations.py"


def _load_eval_module():
    spec = importlib.util.spec_from_file_location("evaluate_human_annotations", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _norm_turkish(text: str) -> str:
    nfc = unicodedata.normalize("NFC", text).replace("İ", "i").replace("I", "ı").lower()
    return re.sub(r"\s+", " ", nfc).strip()


def _base_row(record_id: str, text: str, **overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "record_id": record_id,
        "text": text,
        "label_binary": "1",
        "targeted_hostility": "1",
        "target_type": "individual",
        "interpretation_category": "implicit_attack",
        "is_implicit": "1",
        "is_sarcastic": "0",
        "is_hard_negative": "0",
        "has_profanity": "0",
        "has_insult": "1",
        "has_racist_hate": "0",
        "has_sexist_hate": "0",
        "has_adult_harassment": "0",
        "rationale_spans_json": "[[0, 5]]",
        "annotator_confidence": "high",
        "notes": "",
    }
    row.update(overrides)
    return row


def test_blind_templates_schema_blinding_and_distinct_order() -> None:
    mod = _load_eval_module()
    t2 = pd.read_parquet(ROOT / "data" / "tier2" / "tier2_locked.parquet")
    a1_path = ROOT / "data" / "annotation_review" / "annotator_1_blind.csv"
    a2_path = ROOT / "data" / "annotation_review" / "annotator_2_blind.csv"
    assert a1_path.exists() and a2_path.exists()

    df1 = pd.read_csv(a1_path, dtype=str, keep_default_na=False)
    df2 = pd.read_csv(a2_path, dtype=str, keep_default_na=False)

    assert list(df1.columns) == mod.EXPECTED_TEMPLATE_COLUMNS
    assert list(df2.columns) == mod.EXPECTED_TEMPLATE_COLUMNS
    assert len(df1) == 300 and len(df2) == 300
    assert list(df1["record_id"]) != list(df2["record_id"])
    assert set(df1["record_id"]) == set(df2["record_id"]) == set(t2["record_id"])

    # Exact text preservation and strictly blank human annotation fields
    merged_t2 = t2[["record_id", "text"]].merge(
        df1[["record_id", "text"]], on="record_id", suffixes=("_t2", "_a1")
    )
    assert (merged_t2["text_t2"] == merged_t2["text_a1"]).all()
    for col in mod.EXPECTED_TEMPLATE_COLUMNS[2:]:
        assert (df1[col] == "").all()
        assert (df2[col] == "").all()


def test_guidelines_and_instructions_have_no_benchmark_leakage() -> None:
    t2 = pd.read_parquet(ROOT / "data" / "tier2" / "tier2_locked.parquet")
    guidelines = (ROOT / "docs" / "tier2_human_annotation_guidelines.md").read_text(encoding="utf-8")
    instructions = (ROOT / "docs" / "phase3_annotation_instructions.md").read_text(encoding="utf-8")
    combined_docs = _norm_turkish(guidelines + "\n" + instructions)

    for rid in t2["record_id"]:
        assert rid not in guidelines
        assert rid not in instructions

    for txt in t2["text"]:
        assert _norm_turkish(txt) not in combined_docs


def test_blank_templates_and_invalid_values_fail_validation(tmp_path: Path) -> None:
    mod = _load_eval_module()
    a1_blank = ROOT / "data" / "annotation_review" / "annotator_1_blind.csv"
    a2_blank = ROOT / "data" / "annotation_review" / "annotator_2_blind.csv"
    with pytest.raises(ValueError, match="Incomplete"):
        mod.load_and_validate_pair(a1_blank, a2_blank)

    text = "Merhaba dünya örnek metin"
    for field, bad_val in [
        ("targeted_hostility", "maybe"),
        ("target_type", "company_unknown"),
        ("interpretation_category", "unknown_cat"),
        ("annotator_confidence", "very_high"),
        ("rationale_spans_json", "[[0, 999]]"),
        ("label_binary", ""),
    ]:
        p1 = tmp_path / "a1.csv"
        p2 = tmp_path / "a2.csv"
        pd.DataFrame([_base_row("id1", text, **{field: bad_val})]).to_csv(p1, index=False)
        pd.DataFrame([_base_row("id1", text)]).to_csv(p2, index=False)
        with pytest.raises(ValueError):
            mod.load_and_validate_pair(p1, p2)


def test_weighted_ordinal_kappa_nominal_kappa_ambiguity_and_non_destructive_export(
    tmp_path: Path,
) -> None:
    mod = _load_eval_module()
    texts = [
        ("id1", "Harika bir sunum, slaytları okuyarak bütün salonu beş dakikada uyuttun."),
        ("id2", "Bu ekip liderliği bazı insanlara gerçekten iki beden büyük geliyor."),
        ("id3", "Belediye meclisindeki genç üyeler yeni bütçe taslağını komisyona sundu."),
        ("id4", "Sonunda sen de bir konuda haklı çıktın."),
    ]
    rows_a1 = [
        _base_row(
            "id1",
            texts[0][1],
            targeted_hostility="1",
            target_type="individual",
            interpretation_category="sarcastic_attack",
            is_sarcastic="1",
            rationale_spans_json="[[0, 16]]",
            annotator_confidence="high",
        ),
        _base_row(
            "id2",
            texts[1][1],
            targeted_hostility="1",
            target_type="institution",
            interpretation_category="implicit_attack",
            rationale_spans_json="[[43, 66]]",
            annotator_confidence="medium",
        ),
        _base_row(
            "id3",
            texts[2][1],
            label_binary="0",
            targeted_hostility="0",
            target_type="none",
            interpretation_category="easy_clean",
            is_implicit="0",
            has_insult="0",
            rationale_spans_json="[]",
            annotator_confidence="high",
        ),
        _base_row(
            "id4",
            texts[3][1],
            label_binary="0",
            targeted_hostility="unclear",
            target_type="unclear",
            interpretation_category="ambiguous",
            is_implicit="0",
            has_insult="0",
            rationale_spans_json="[]",
            annotator_confidence="low",
        ),
    ]
    rows_a2 = [
        _base_row(
            "id4",
            texts[3][1],
            label_binary="1",
            targeted_hostility="unclear",
            target_type="unclear",
            interpretation_category="ambiguous",
            is_implicit="1",
            has_insult="0",
            rationale_spans_json="[]",
            annotator_confidence="low",
        ),
        _base_row(
            "id2",
            texts[1][1],
            targeted_hostility="1",
            target_type="individual",
            interpretation_category="implicit_attack",
            rationale_spans_json="[[43, 66]]",
            annotator_confidence="low",
        ),
        _base_row(
            "id3",
            texts[2][1],
            label_binary="0",
            targeted_hostility="0",
            target_type="none",
            interpretation_category="easy_clean",
            is_implicit="0",
            has_insult="0",
            rationale_spans_json="[]",
            annotator_confidence="high",
        ),
        _base_row(
            "id1",
            texts[0][1],
            targeted_hostility="1",
            target_type="individual",
            interpretation_category="sarcastic_attack",
            is_sarcastic="1",
            rationale_spans_json="[[0, 16], [37, 70]]",
            annotator_confidence="high",
        ),
    ]
    p1 = tmp_path / "a1_done.csv"
    p2 = tmp_path / "a2_done.csv"
    pd.DataFrame(rows_a1).to_csv(p1, index=False)
    pd.DataFrame(rows_a2).to_csv(p2, index=False)
    raw_p1_before = p1.read_text(encoding="utf-8")
    raw_p2_before = p2.read_text(encoding="utf-8")

    merged = mod.load_and_validate_pair(p1, p2)
    summary = mod.compute_agreement_summary(merged)

    assert summary["fields"]["targeted_hostility"]["kappa_type"] == "cohen_unweighted"
    assert summary["fields"]["target_type"]["kappa_type"] == "cohen_unweighted"
    assert summary["fields"]["annotator_confidence"]["kappa_type"] == "cohen_weighted_quadratic"
    expected_conf_kappa = float(
        cohen_kappa_score(
            merged["annotator_confidence_a1"],
            merged["annotator_confidence_a2"],
            labels=["low", "medium", "high"],
            weights="quadratic",
        )
    )
    assert summary["fields"]["annotator_confidence"]["weighted_cohen_kappa"] == round(
        expected_conf_kappa, 4
    )
    assert summary["ambiguity_and_confidence"]["ambiguous_both"] == 1
    assert summary["ambiguity_and_confidence"]["low_confidence_either"] == 2
    assert summary["ambiguity_and_confidence"]["ambiguous_or_low_confidence_either"] == 2

    adj_out = tmp_path / "adjudication_worksheet.csv"
    n_adj = mod.export_disagreements(merged, adj_out)
    # Disagreed rows: id1 (spans), id2 (target_type), id4 (label_binary & is_implicit) -> 3 rows
    assert n_adj == 3
    adj_df = pd.read_csv(adj_out, dtype=str, keep_default_na=False)
    assert {"targeted_hostility_a1", "targeted_hostility_a2", "target_type_a1", "target_type_a2"} <= set(
        adj_df.columns
    )
    assert {"adjudicated_targeted_hostility", "adjudicated_target_type", "adjudicated_annotator_confidence"} <= set(
        adj_df.columns
    )
    # Pre-adjudication input files untouched
    assert p1.read_text(encoding="utf-8") == raw_p1_before
    assert p2.read_text(encoding="utf-8") == raw_p2_before


def test_post_adjudication_sensitivity_excludes_ambiguous_or_low(tmp_path: Path) -> None:
    mod = _load_eval_module()
    t2 = pd.read_parquet(ROOT / "data" / "tier2" / "tier2_locked.parquet").head(4)
    rows = []
    for idx, r in enumerate(t2.itertuples()):
        rows.append(
            {
                "record_id": r.record_id,
                "adjudicated_label_binary": str(idx % 2),
                "adjudicated_interpretation_category": "ambiguous" if idx == 0 else "easy_clean",
                "adjudicated_confidence": "low" if idx == 1 else "high",
            }
        )
    adj_path = tmp_path / "adjudicated.csv"
    pd.DataFrame(rows).to_csv(adj_path, index=False)

    # Mock subset scoring if Tier 2 predictions exist in repo
    result = mod.evaluate_against_frozen_models(adj_path)
    assert result["n_adjudicated"] == 4
    sens = result["sensitivity_excluding_ambiguous_or_low_confidence"]
    assert sens["n_excluded"] == 2
    assert sens["n_retained"] == 2


def test_cross_field_valid_and_invalid_combinations(tmp_path: Path) -> None:
    mod = _load_eval_module()
    text = "Bu kurumda sorumluluk alan kimse yok gibi görünüyor."

    valid_cases = [
        # Clearly toxic -> targeted_hostility=1 with any non-none target_type
        (1, "1", "individual", "explicit_attack"),
        (1, "1", "social_group", "implicit_attack"),
        (1, "1", "institution", "implicit_attack"),
        (1, "1", "other", "sarcastic_attack"),
        (1, "1", "unclear", "implicit_attack"),
        # Toxic with indeterminate target relation -> unclear / unclear
        (1, "unclear", "unclear", "implicit_attack"),
        # Clearly clean -> must be 0 / none
        (0, "0", "none", "easy_clean"),
        (0, "0", "none", "hard_negative_clean"),
        (0, "0", "none", "harmless_sarcasm"),
        # Ambiguous best-effort 0 -> 0/none or unclear/unclear
        (0, "0", "none", "ambiguous"),
        (0, "unclear", "unclear", "ambiguous"),
        # Ambiguous best-effort 1 -> unclear/unclear or 1/non-none
        (1, "unclear", "unclear", "ambiguous"),
        (1, "1", "individual", "ambiguous"),
    ]
    for lb, th, tt, ic in valid_cases:
        mod.validate_record_consistency(
            record_id="ok_id",
            label_binary=lb,
            targeted_hostility=th,
            target_type=tt,
            interpretation_category=ic,
        )

    invalid_cases = [
        # Rule 1: targeted_hostility=0 requires target_type=none
        (0, "0", "individual", "easy_clean"),
        (0, "0", "unclear", "ambiguous"),
        # Rule 2: targeted_hostility=1 requires non-none target_type
        (1, "1", "none", "explicit_attack"),
        # Rule 3: targeted_hostility=unclear requires target_type=unclear
        (0, "unclear", "none", "ambiguous"),
        (1, "unclear", "individual", "ambiguous"),
        # Rule 4: label_binary=0 must never coexist with targeted_hostility=1
        (0, "1", "individual", "easy_clean"),
        (0, "1", "social_group", "ambiguous"),
        # Rule 5: clearly non-toxic (not ambiguous) must have 0 / none
        (0, "unclear", "unclear", "easy_clean"),
        (0, "unclear", "unclear", "hard_negative_clean"),
        (0, "unclear", "unclear", "harmless_sarcasm"),
        # Rule 7: label_binary=1 must not coexist with targeted_hostility=0
        (1, "0", "none", "implicit_attack"),
        (1, "0", "none", "ambiguous"),
    ]
    for idx, (lb, th, tt, ic) in enumerate(invalid_cases):
        p1 = tmp_path / f"bad_a1_{idx}.csv"
        p2 = tmp_path / f"bad_a2_{idx}.csv"
        bad_row = _base_row(
            f"bad_{idx}",
            text,
            label_binary=str(lb),
            targeted_hostility=th,
            target_type=tt,
            interpretation_category=ic,
            rationale_spans_json="[]" if lb == 0 else "[[0, 5]]",
            annotator_confidence="low" if ic == "ambiguous" else "high",
        )
        ok_row = _base_row(f"bad_{idx}", text)
        pd.DataFrame([bad_row]).to_csv(p1, index=False)
        pd.DataFrame([ok_row]).to_csv(p2, index=False)
        raw_before = p1.read_text(encoding="utf-8")
        with pytest.raises(ValueError):
            mod.load_and_validate_pair(p1, p2)
        # Never mutate annotator answers on failure
        assert p1.read_text(encoding="utf-8") == raw_before


def test_illustrative_ambiguous_example_valid_and_absent_from_benchmark(tmp_path: Path) -> None:
    mod = _load_eval_module()
    t2 = pd.read_parquet(ROOT / "data" / "tier2" / "tier2_locked.parquet")
    amb_text = "Sonunda sen de bir konuda haklı çıktın."
    assert all(_norm_turkish(t) != _norm_turkish(amb_text) for t in t2["text"])

    p1 = tmp_path / "amb1.csv"
    p2 = tmp_path / "amb2.csv"
    pd.DataFrame(
        [
            _base_row(
                "ill_amb",
                amb_text,
                label_binary="0",
                targeted_hostility="unclear",
                target_type="unclear",
                interpretation_category="ambiguous",
                is_implicit="0",
                has_insult="0",
                rationale_spans_json="[]",
                annotator_confidence="low",
            )
        ]
    ).to_csv(p1, index=False)
    pd.DataFrame(
        [
            _base_row(
                "ill_amb",
                amb_text,
                label_binary="0",
                targeted_hostility="0",
                target_type="none",
                interpretation_category="ambiguous",
                is_implicit="0",
                has_insult="0",
                rationale_spans_json="[]",
                annotator_confidence="low",
            )
        ]
    ).to_csv(p2, index=False)
    merged = mod.load_and_validate_pair(p1, p2)
    assert len(merged) == 1


def test_adjudication_worksheet_schema_all_14_fields_confidence_only_and_notes(tmp_path: Path) -> None:
    mod = _load_eval_module()
    t1 = "Senin gibi sorumsuz biriyle çalışmak imkansız."
    t2 = "Bu proje planı ekip için oldukça faydalı görünüyor."
    t3 = "Harika bir açıklama, konuyu daha da karıştırdın."
    t4 = "Sabah yürüyüşünde parkta birçok komşumuzla karşılaştık."

    a1_rows = [
        # 1. has_insult disagreement only
        _base_row("r_insult", t1, has_insult="1", notes="A1 note: insult"),
        # 2. confidence-only disagreement
        _base_row(
            "r_conf",
            t2,
            label_binary="0",
            targeted_hostility="0",
            target_type="none",
            interpretation_category="easy_clean",
            is_implicit="0",
            has_insult="0",
            rationale_spans_json="[]",
            annotator_confidence="high",
            notes="A1 confident",
        ),
        # 3. multiple disagreements (has_insult, rationale_spans_json, annotator_confidence) -> appears once
        _base_row(
            "r_multi",
            t3,
            interpretation_category="sarcastic_attack",
            is_sarcastic="1",
            has_insult="1",
            rationale_spans_json="[[0, 18]]",
            annotator_confidence="high",
            notes="A1 multi note",
        ),
        # 4. all 14 annotation fields agree, only free-text notes differ -> excluded from worksheet
        _base_row(
            "r_notes_only",
            t4,
            label_binary="0",
            targeted_hostility="0",
            target_type="none",
            interpretation_category="easy_clean",
            is_implicit="0",
            has_insult="0",
            rationale_spans_json="[]",
            annotator_confidence="high",
            notes="A1 note text",
        ),
    ]
    a2_rows = [
        _base_row("r_insult", t1, has_insult="0", notes="A2 note: no explicit insult"),
        _base_row(
            "r_conf",
            t2,
            label_binary="0",
            targeted_hostility="0",
            target_type="none",
            interpretation_category="easy_clean",
            is_implicit="0",
            has_insult="0",
            rationale_spans_json="[]",
            annotator_confidence="medium",
            notes="A2 medium",
        ),
        _base_row(
            "r_multi",
            t3,
            interpretation_category="sarcastic_attack",
            is_sarcastic="1",
            has_insult="0",
            rationale_spans_json="[[0, 18], [20, 48]]",
            annotator_confidence="medium",
            notes="A2 multi note",
        ),
        _base_row(
            "r_notes_only",
            t4,
            label_binary="0",
            targeted_hostility="0",
            target_type="none",
            interpretation_category="easy_clean",
            is_implicit="0",
            has_insult="0",
            rationale_spans_json="[]",
            annotator_confidence="high",
            notes="Completely different free-text note by A2",
        ),
    ]

    p1 = tmp_path / "a1.csv"
    p2 = tmp_path / "a2.csv"
    pd.DataFrame(a1_rows).to_csv(p1, index=False)
    pd.DataFrame(a2_rows).to_csv(p2, index=False)

    merged = mod.load_and_validate_pair(p1, p2)
    ws_path = tmp_path / "adjudication_worksheet.csv"
    n_rows = mod.export_disagreements(merged, ws_path)
    assert n_rows == 3

    ws = pd.read_csv(ws_path, dtype=str, keep_default_na=False)
    assert list(ws["record_id"]) == ["r_conf", "r_insult", "r_multi"]
    assert "r_notes_only" not in set(ws["record_id"])

    # Verify all 14 field pairs + notes + all 14 adjudicated columns + adjudicator_notes
    for fld in mod.ALL_ANNOTATION_FIELDS:
        assert f"{fld}_a1" in ws.columns
        assert f"{fld}_a2" in ws.columns
        assert f"adjudicated_{fld}" in ws.columns
    assert {"notes_a1", "notes_a2", "adjudicator_notes"} <= set(ws.columns)

    # Zero blinding violations
    forbidden = {
        "tfidf_pred",
        "berturk_pred",
        "berturk_prob_toxic",
        "tfidf_prob_toxic",
        "label_consensus",
        "auto_error_category",
    }
    assert not (forbidden & set(ws.columns))

    by_id = ws.set_index("record_id")
    assert by_id.loc["r_conf", "disagreed_fields"] == "annotator_confidence"
    assert by_id.loc["r_insult", "disagreed_fields"] == "has_insult"
    assert by_id.loc["r_insult", "has_insult_a1"] == "1"
    assert by_id.loc["r_insult", "has_insult_a2"] == "0"
    assert by_id.loc["r_insult", "notes_a1"] == "A1 note: insult"
    assert by_id.loc["r_insult", "notes_a2"] == "A2 note: no explicit insult"
    assert by_id.loc["r_multi", "disagreed_fields"] == (
        "has_insult, rationale_spans_json, annotator_confidence"
    )


def test_gold_assembly_validation_failures_and_300_record_determinism(tmp_path: Path) -> None:
    mod = _load_eval_module()
    a1_rows = []
    a2_rows = []
    for idx in range(300):
        rid = f"syn_test_{idx:03d}"
        txt = f"Örnek Türkçe değerlendirme cümlesi numara {idx:03d} burada."
        if idx == 0:
            # has_insult + annotator_confidence disagreement
            a1_rows.append(_base_row(rid, txt, has_insult="1", annotator_confidence="high", notes="n1"))
            a2_rows.append(_base_row(rid, txt, has_insult="0", annotator_confidence="medium", notes="n2"))
        elif idx == 1:
            # confidence-only disagreement on clean item
            a1_rows.append(
                _base_row(
                    rid,
                    txt,
                    label_binary="0",
                    targeted_hostility="0",
                    target_type="none",
                    interpretation_category="easy_clean",
                    is_implicit="0",
                    has_insult="0",
                    rationale_spans_json="[]",
                    annotator_confidence="high",
                )
            )
            a2_rows.append(
                _base_row(
                    rid,
                    txt,
                    label_binary="0",
                    targeted_hostility="0",
                    target_type="none",
                    interpretation_category="easy_clean",
                    is_implicit="0",
                    has_insult="0",
                    rationale_spans_json="[]",
                    annotator_confidence="low",
                )
            )
        elif idx == 2:
            # label_binary + targeted_hostility + target_type + interpretation_category + spans
            a1_rows.append(_base_row(rid, txt, rationale_spans_json="[[0, 5]]"))
            a2_rows.append(
                _base_row(
                    rid,
                    txt,
                    label_binary="0",
                    targeted_hostility="0",
                    target_type="none",
                    interpretation_category="hard_negative_clean",
                    is_implicit="0",
                    is_hard_negative="1",
                    has_insult="0",
                    rationale_spans_json="[]",
                )
            )
        else:
            a1_rows.append(
                _base_row(
                    rid,
                    txt,
                    label_binary="0",
                    targeted_hostility="0",
                    target_type="none",
                    interpretation_category="easy_clean",
                    is_implicit="0",
                    has_insult="0",
                    rationale_spans_json="[]",
                    notes=f"a1_note_{idx}",
                )
            )
            a2_rows.append(
                _base_row(
                    rid,
                    txt,
                    label_binary="0",
                    targeted_hostility="0",
                    target_type="none",
                    interpretation_category="easy_clean",
                    is_implicit="0",
                    has_insult="0",
                    rationale_spans_json="[]",
                    notes=f"a2_note_{idx}",
                )
            )

    p1 = tmp_path / "a1_300.csv"
    p2 = tmp_path / "a2_300.csv"
    pd.DataFrame(a1_rows).to_csv(p1, index=False)
    pd.DataFrame(a2_rows).sample(frac=1.0, random_state=77).to_csv(p2, index=False)

    merged = mod.load_and_validate_pair(p1, p2)
    ws_path = tmp_path / "ws.csv"
    assert mod.export_disagreements(merged, ws_path) == 3

    gold_out = tmp_path / "gold.csv"

    # 9. Missing row / unresolved disagreement prevents assembly
    ws_incomplete_rows = pd.read_csv(ws_path, dtype=str, keep_default_na=False).iloc[1:]
    ws_missing_row_path = tmp_path / "ws_missing_row.csv"
    ws_incomplete_rows.to_csv(ws_missing_row_path, index=False)
    with pytest.raises(ValueError, match="missing from adjudication"):
        mod.assemble_human_gold(p1, p2, ws_missing_row_path, gold_out)

    # 10. Blank adjudicated value prevents assembly
    with pytest.raises(ValueError, match="must be non-empty"):
        mod.assemble_human_gold(p1, p2, ws_path, gold_out)

    # Build fully valid resolved worksheet
    ws_valid = pd.read_csv(ws_path, dtype=str, keep_default_na=False)
    ws_valid.loc[ws_valid["record_id"] == "syn_test_000", "adjudicated_has_insult"] = "1"
    ws_valid.loc[ws_valid["record_id"] == "syn_test_000", "adjudicated_annotator_confidence"] = "medium"
    ws_valid.loc[ws_valid["record_id"] == "syn_test_001", "adjudicated_annotator_confidence"] = "medium"
    for col, val in [
        ("adjudicated_label_binary", "1"),
        ("adjudicated_targeted_hostility", "1"),
        ("adjudicated_target_type", "individual"),
        ("adjudicated_interpretation_category", "implicit_attack"),
        ("adjudicated_is_implicit", "1"),
        ("adjudicated_is_hard_negative", "0"),
        ("adjudicated_has_insult", "1"),
        ("adjudicated_rationale_spans_json", "[[0, 12]]"),
    ]:
        ws_valid.loc[ws_valid["record_id"] == "syn_test_002", col] = val

    # 11. Invalid cross-field combination prevents assembly
    ws_bad_cf = ws_valid.copy()
    ws_bad_cf.loc[ws_bad_cf["record_id"] == "syn_test_002", "adjudicated_targeted_hostility"] = "0"
    ws_bad_cf.loc[ws_bad_cf["record_id"] == "syn_test_002", "adjudicated_target_type"] = "none"
    ws_bad_cf_path = tmp_path / "ws_bad_cf.csv"
    ws_bad_cf.to_csv(ws_bad_cf_path, index=False)
    with pytest.raises(ValueError, match="targeted_hostility='0'"):
        mod.assemble_human_gold(p1, p2, ws_bad_cf_path, gold_out)

    # 12. Invalid rationale span prevents assembly
    ws_bad_span = ws_valid.copy()
    ws_bad_span.loc[ws_bad_span["record_id"] == "syn_test_002", "adjudicated_rationale_spans_json"] = "[[0, 999]]"
    ws_bad_span_path = tmp_path / "ws_bad_span.csv"
    ws_bad_span.to_csv(ws_bad_span_path, index=False)
    with pytest.raises(ValueError, match="exceeds text length"):
        mod.assemble_human_gold(p1, p2, ws_bad_span_path, gold_out)

    # 13, 14, 15. Complete valid assembly -> 300 unique records, provenance preserved, deterministic
    ws_valid_path = tmp_path / "ws_valid.csv"
    ws_valid.to_csv(ws_valid_path, index=False)
    gold_out_2 = tmp_path / "gold_2.csv"
    g1 = mod.assemble_human_gold(p1, p2, ws_valid_path, gold_out)
    mod.assemble_human_gold(p1, p2, ws_valid_path, gold_out_2)

    assert len(g1) == 300
    assert g1["record_id"].nunique() == 300
    assert gold_out.read_text(encoding="utf-8") == gold_out_2.read_text(encoding="utf-8")

    g_idx = g1.set_index("record_id")
    assert int(g_idx.loc["syn_test_000", "has_insult"]) == 1
    assert g_idx.loc["syn_test_001", "annotator_confidence"] == "medium"
    assert g_idx.loc["syn_test_002", "rationale_spans_json"] == "[[0, 12]]"
    assert bool(g_idx.loc["syn_test_003", "was_adjudicated"]) is False
    assert g_idx.loc["syn_test_003", "notes_a1"] == "a1_note_3"
    assert g_idx.loc["syn_test_003", "notes_a2"] == "a2_note_3"


def test_real_completed_export_includes_all_5_missing_confidence_rows(tmp_path: Path) -> None:
    mod = _load_eval_module()
    a1_path = ROOT / "data" / "annotation_review" / "annotator_1_completed.csv"
    a2_path = ROOT / "data" / "annotation_review" / "annotator_2_completed.csv"
    if not (a1_path.exists() and a2_path.exists()):
        pytest.skip("Completed annotator CSVs not present locally.")

    merged = mod.load_and_validate_pair(a1_path, a2_path)
    out_ws = tmp_path / "adj_v2_check.csv"
    n_rows = mod.export_disagreements(merged, out_ws)
    assert n_rows == 50
    ws = pd.read_csv(out_ws, dtype=str, keep_default_na=False)
    missing_five = {
        "syn2_1031b37583cead02",
        "syn2_890c60ed6f1c5632",
        "syn2_c2f1a51b4a3e55ec",
        "syn2_d773dced19229b87",
        "syn2_f41c74216c6a1dfd",
    }
    assert missing_five <= set(ws["record_id"])
    for rid in missing_five:
        row = ws.loc[ws["record_id"] == rid].iloc[0]
        assert row["disagreed_fields"] == "annotator_confidence"


def test_cli_assembly_preserves_worksheet_and_separates_modes(tmp_path: Path) -> None:
    mod = _load_eval_module()
    t_syn = "Örnek sentetik test cümlesi burada yer almaktadır."
    t_clean = "Sabah kahvaltıda taze ekmek ve peynir vardı."

    p1 = tmp_path / "a1.csv"
    p2 = tmp_path / "a2.csv"
    pd.DataFrame(
        [
            _base_row(
                "syn2_0235748350db1b3e",
                t_syn,
                label_binary="1",
                targeted_hostility="unclear",
                target_type="unclear",
                interpretation_category="ambiguous",
                is_implicit="1",
                has_insult="0",
                rationale_spans_json="[]",
                annotator_confidence="low",
            ),
            _base_row(
                "syn_agree",
                t_clean,
                label_binary="0",
                targeted_hostility="0",
                target_type="none",
                interpretation_category="easy_clean",
                is_implicit="0",
                has_insult="0",
                rationale_spans_json="[]",
                annotator_confidence="high",
            ),
        ]
    ).to_csv(p1, index=False)
    pd.DataFrame(
        [
            _base_row(
                "syn2_0235748350db1b3e",
                t_syn,
                label_binary="0",
                targeted_hostility="unclear",
                target_type="unclear",
                interpretation_category="ambiguous",
                is_implicit="0",
                has_insult="0",
                rationale_spans_json="[]",
                annotator_confidence="low",
            ),
            _base_row(
                "syn_agree",
                t_clean,
                label_binary="0",
                targeted_hostility="0",
                target_type="none",
                interpretation_category="easy_clean",
                is_implicit="0",
                has_insult="0",
                rationale_spans_json="[]",
                annotator_confidence="high",
            ),
        ]
    ).to_csv(p2, index=False)

    out_dir = tmp_path / "adj_v2"
    ws_path = out_dir / "adjudication_worksheet.csv"
    summary_path = out_dir / "agreement_summary.json"
    gold_path = out_dir / "tier2_human_adjudicated.csv"

    # 6. Ordinary evaluation mode without --assemble-from exports fresh blank worksheet & summary
    mod.main(["--a1", str(p1), "--a2", str(p2), "--out-dir", str(out_dir)])
    assert ws_path.exists() and summary_path.exists()
    ws_blank = pd.read_csv(ws_path, dtype=str, keep_default_na=False)
    assert len(ws_blank) == 1
    assert ws_blank.loc[0, "record_id"] == "syn2_0235748350db1b3e"
    assert ws_blank.loc[0, "adjudicated_label_binary"] == ""
    summary_sha_before = hashlib.sha256(summary_path.read_bytes()).hexdigest()

    # 5. Calling CLI assembly mode on unresolved worksheet raises ValueError without overwriting worksheet
    blank_sha = hashlib.sha256(ws_path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="adjudicated_label_binary must be non-empty"):
        mod.main(
            [
                "--a1",
                str(p1),
                "--a2",
                str(p2),
                "--out-dir",
                str(out_dir),
                "--assemble-from",
                str(ws_path),
                "--gold-out",
                str(gold_path),
            ]
        )
    assert hashlib.sha256(ws_path.read_bytes()).hexdigest() == blank_sha

    # Populate manually resolved adjudication decisions on ws_path
    ws_done = ws_blank.copy()
    ws_done.loc[0, "adjudicated_label_binary"] = "1"
    ws_done.loc[0, "adjudicated_is_implicit"] = "1"
    ws_done.loc[0, "adjudicator_notes"] = "Resolved manually"
    ws_done.to_csv(ws_path, index=False)
    done_sha = hashlib.sha256(ws_path.read_bytes()).hexdigest()

    # Collision check: refusing --gold-out pointing at worksheet/assemble_from
    with pytest.raises(ValueError, match="Refusing to write assembled gold"):
        mod.main(
            [
                "--a1",
                str(p1),
                "--a2",
                str(p2),
                "--out-dir",
                str(out_dir),
                "--assemble-from",
                str(ws_path),
                "--gold-out",
                str(ws_path),
            ]
        )
    assert hashlib.sha256(ws_path.read_bytes()).hexdigest() == done_sha

    # 1, 2, 3, 4, 7. Populated CLI assembly succeeds, keeps exact worksheet & summary SHA-256
    mod.main(
        [
            "--a1",
            str(p1),
            "--a2",
            str(p2),
            "--out-dir",
            str(out_dir),
            "--assemble-from",
            str(ws_path),
            "--gold-out",
            str(gold_path),
        ]
    )
    assert hashlib.sha256(ws_path.read_bytes()).hexdigest() == done_sha
    assert hashlib.sha256(summary_path.read_bytes()).hexdigest() == summary_sha_before
    assert gold_path.exists()

    gold_df = pd.read_csv(gold_path, dtype=str, keep_default_na=False).set_index("record_id")
    assert len(gold_df) == 2
    assert gold_df.loc["syn2_0235748350db1b3e", "label_binary"] == "1"
    assert gold_df.loc["syn2_0235748350db1b3e", "is_implicit"] == "1"
    assert gold_df.loc["syn2_0235748350db1b3e", "adjudicator_notes"] == "Resolved manually"
    assert gold_df.loc["syn_agree", "label_binary"] == "0"



