"""Canonical surface-word segmentation and character-offset attribution alignment."""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SurfaceUnit:
    """A single surface unit anchored to character offsets in the original text."""

    index: int
    text: str
    start: int
    end: int
    is_word: bool


@dataclass(frozen=True)
class SurfaceAlignmentResult:
    """Aligned surface-word representation and attribution vector for a text."""

    words: list[str]
    word_offsets: list[list[int]]
    word_scores: list[float]
    is_word: list[bool]
    covered_indices: list[int]
    eligible_indices: list[int]


def _is_word_char(ch: str) -> bool:
    """Return True if ch is a Unicode letter, number, combining mark, or underscore."""
    if ch == "_":
        return True
    cat = unicodedata.category(ch)
    return bool(cat) and cat[0] in ("L", "N", "M")


def segment_surface_units(text: str) -> list[SurfaceUnit]:
    """Segment text into non-overlapping surface units with exact character offsets.

    Word units keep Turkish letters, digits, combining diacritics (for NFD inputs),
    and internal apostrophes/hyphens (e.g. "İstanbul'da", "e-posta") intact while
    isolating adjacent punctuation and symbols into separate non-word units.
    """
    units: list[SurfaceUnit] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        if _is_word_char(ch):
            start = i
            i += 1
            while i < n:
                nxt = text[i]
                if _is_word_char(nxt) or (
                    nxt in ("'", "’", "-") and (i + 1 < n) and _is_word_char(text[i + 1])
                ):
                    i += 1
                else:
                    break
            units.append(
                SurfaceUnit(
                    index=len(units),
                    text=text[start:i],
                    start=start,
                    end=i,
                    is_word=True,
                )
            )
        else:
            units.append(
                SurfaceUnit(
                    index=len(units),
                    text=ch,
                    start=i,
                    end=i + 1,
                    is_word=False,
                )
            )
            i += 1
    return units


def align_token_scores_to_units(
    units: Sequence[SurfaceUnit],
    offsets: Sequence[tuple[int, int] | list[int]],
    token_scores: Sequence[float],
    special_mask: Sequence[int | bool] | None = None,
) -> SurfaceAlignmentResult:
    """Map model tokenizer scores onto canonical SurfaceUnits via character offsets.

    Preserves total attribution sum across non-special tokens overlapping units.
    When a single token overlaps multiple units, its score is split proportionally
    by character overlap length.
    """
    if len(offsets) != len(token_scores):
        raise ValueError(
            f"Length mismatch between offsets ({len(offsets)}) and token_scores ({len(token_scores)})"
        )
    if special_mask is not None and len(special_mask) != len(token_scores):
        raise ValueError(
            f"Length mismatch between special_mask ({len(special_mask)}) and token_scores ({len(token_scores)})"
        )

    n_units = len(units)
    raw_unit_scores = [0.0] * n_units
    covered_set: set[int] = set()

    if n_units > 0:
        for idx, (offset, score) in enumerate(zip(offsets, token_scores, strict=True)):
            if special_mask is not None and bool(special_mask[idx]):
                continue
            t_start, t_end = int(offset[0]), int(offset[1])
            if t_end <= t_start:
                continue

            overlaps: list[tuple[int, int]] = []
            for unit in units:
                if unit.end <= t_start:
                    continue
                if unit.start >= t_end:
                    break
                ov = min(unit.end, t_end) - max(unit.start, t_start)
                if ov > 0:
                    overlaps.append((unit.index, ov))

            if not overlaps:
                continue

            total_ov = sum(ov for _, ov in overlaps)
            val = float(score)
            for u_idx, ov in overlaps:
                raw_unit_scores[u_idx] += val * (ov / total_ov)
                covered_set.add(u_idx)

    covered_indices = sorted(covered_set)
    word_eligible = [u.index for u in units if u.is_word and u.index in covered_set]
    eligible_indices = word_eligible if word_eligible else covered_indices

    return SurfaceAlignmentResult(
        words=[u.text for u in units],
        word_offsets=[[u.start, u.end] for u in units],
        word_scores=[round(s, 6) for s in raw_unit_scores],
        is_word=[u.is_word for u in units],
        covered_indices=covered_indices,
        eligible_indices=eligible_indices,
    )


def reconstruct_masked_text(
    text: str,
    word_offsets: Sequence[Sequence[int] | tuple[int, int]],
    masked_indices: set[int],
    mask_token: str = "[MASK]",
) -> str:
    """Reconstruct text with selected surface units replaced by mask_token.

    When masked_indices is empty, returns the original text verbatim without
    introducing or collapsing whitespace.
    """
    if not masked_indices or not word_offsets:
        return text

    parts: list[str] = []
    cursor = 0
    for idx in sorted(masked_indices):
        if idx < 0 or idx >= len(word_offsets):
            continue
        start, end = int(word_offsets[idx][0]), int(word_offsets[idx][1])
        if end <= start or start < cursor:
            continue
        if start > cursor:
            parts.append(text[cursor:start])
        parts.append(mask_token)
        cursor = end

    if cursor < len(text):
        parts.append(text[cursor:])
    return "".join(parts)


def verify_records_surface_alignment(
    method_records: dict[str, list[dict[str, Any]]],
) -> None:
    """Assert that every attribution method shares identical words, offsets, and eligible indices."""
    names = list(method_records.keys())
    if len(names) <= 1:
        return
    ref_name = names[0]
    ref_recs = method_records[ref_name]
    for other_name in names[1:]:
        other_recs = method_records[other_name]
        if len(other_recs) != len(ref_recs):
            raise ValueError(
                f"Record count mismatch between {ref_name} ({len(ref_recs)}) and {other_name} ({len(other_recs)})"
            )
        for ref_r, oth_r in zip(ref_recs, other_recs, strict=True):
            if ref_r["record_id"] != oth_r["record_id"]:
                raise ValueError(
                    f"Record ID order mismatch: {ref_r['record_id']} vs {oth_r['record_id']}"
                )
            for field in ("words", "word_offsets", "eligible_indices"):
                if ref_r.get(field) != oth_r.get(field):
                    raise ValueError(
                        f"Surface alignment mismatch on {ref_r['record_id']} field '{field}' "
                        f"between {ref_name} and {other_name}"
                    )
