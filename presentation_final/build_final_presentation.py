"""Generate clean conference-style charts and build Team 07's redesigned two-part final presentation."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "presentation_final"
FIG_DIR = Path(tempfile.gettempdir()) / "team07_final_figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

FONT_MAIN = "DejaVu Sans"
FONT_MONO = "DejaVu Sans Mono"

# Restrained Team 07 Conference Palette
C_NAVY = RGBColor(0x0F, 0x23, 0x42)
C_DARK_BLUE = RGBColor(0x16, 0x33, 0x5B)
C_TEAL = RGBColor(0x0D, 0x94, 0x88)
C_TEAL_LIGHT = RGBColor(0xF0, 0xFD, 0xFA)
C_BLUE = RGBColor(0x25, 0x63, 0xEB)
C_BLUE_LIGHT = RGBColor(0xEF, 0xF6, 0xFF)
C_RED = RGBColor(0xDC, 0x26, 0x26)
C_RED_DARK = RGBColor(0x45, 0x1A, 0x21)
C_RED_LIGHT = RGBColor(0xFE, 0xF2, 0xF2)
C_SLATE = RGBColor(0x47, 0x55, 0x69)
C_MUTED = RGBColor(0x64, 0x74, 0x8B)
C_BG = RGBColor(0xFA, 0xFB, 0xFD)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_RULE = RGBColor(0xCB, 0xD5, 0xE1)
C_TINT = RGBColor(0xF1, 0xF5, 0xF9)

HEX_NAVY = "#0F2342"
HEX_TEAL = "#0D9488"
HEX_BLUE = "#2563EB"
HEX_RED = "#DC2626"
HEX_AMBER = "#D97706"
HEX_SLATE = "#64748B"
HEX_GRAY = "#94A3B8"
HEX_BG = "#FAFBFD"


def load_json(rel_path: str) -> dict:
    with open(ROOT / rel_path, encoding="utf-8") as f:
        return json.load(f)


def setup_mpl() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11.0,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "figure.facecolor": HEX_BG,
            "axes.facecolor": HEX_BG,
        }
    )


def style_clean_axes(ax, grid_axis: str | None = None) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle=":", alpha=0.35, color="#94A3B8")


def generate_figures(data: dict) -> dict[str, Path]:
    setup_mpl()
    vr = data["verified"]
    hg_m = data["hg_metrics"]
    hg_s = data["hg_slices"]
    hg_b = data["hg_boot"]
    xai_p = data["xai_plaus"]
    err300 = data["err300"]
    qual40 = data["qual40"]

    figs: dict[str, Path] = {}
    tf_t1 = vr["tier1_classification"]["tfidf_combined_c10"]["source_slices"]["overall"]
    be_t1 = vr["tier1_classification"]["berturk_cased"]["source_slices"]["overall"]

    # ------------------------------------------------------------------
    # Fig S5: Mid-Project Tier 1 Test Comparison (N=8,485)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.6, 3.25), dpi=300)
    metrics = ["Macro-F1", "Accuracy", "Toxic Recall", "ROC-AUC"]
    vals_tf = [tf_t1["macro_f1"], tf_t1["accuracy"], tf_t1["recall_toxic"], tf_t1["roc_auc"]]
    vals_be = [be_t1["macro_f1"], be_t1["accuracy"], be_t1["recall_toxic"], be_t1["roc_auc"]]
    x = np.arange(len(metrics))
    w = 0.34
    b1 = ax.bar(x - w / 2, vals_tf, w, color=HEX_BLUE, label="TF-IDF (Err: 515 | FN: 317)")
    b2 = ax.bar(x + w / 2, vals_be, w, color=HEX_TEAL, label="BERTurk (Err: 293 | FN: 83, −73.8%)")
    for idx, (vt, vb) in enumerate(zip(vals_tf, vals_be)):
        ax.text(x[idx] - w / 2, vt + 0.0022, f"{vt:.4f}", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=HEX_BLUE)
        ax.text(x[idx] + w / 2, vb + 0.0022, f"{vb:.4f}", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=HEX_TEAL)
    ax.set_ylim(0.90, 1.015)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=10.8, fontweight="bold", color=HEX_NAVY)
    ax.set_ylabel("Score (Frozen Test N = 8,485)", fontsize=10.2, color=HEX_NAVY)
    style_clean_axes(ax, "y")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=9.2)
    p = FIG_DIR / "fig_s5_tier1.png"
    fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    figs["s5"] = p

    # ------------------------------------------------------------------
    # Fig S6: Tier 2 Human Gold 300-Item Composition (Simple Stacked Horizontal)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.6, 3.65), dpi=300)
    # Show mutually exclusive composition grouped cleanly into Toxic (195) & Clean (105)
    labels = ["Toxic Posts\n(n = 195 · 65%)", "Clean Posts\n(n = 105 · 35%)"]
    # Toxic: Explicit 93, Implicit 55, Sarcastic 47
    # Clean: Easy 47, Hard-Neg 45, Harmless Sarc. 5, Ambiguous 8
    y = np.array([1.0, 0.0])
    bh = 0.44

    # Toxic bar
    t_segs = [("Explicit\n93", 93, HEX_NAVY), ("Implicit\n55", 55, HEX_RED), ("Sarcastic\n47", 47, HEX_TEAL)]
    left = 0
    for lbl, val, col in t_segs:
        ax.barh(y[0], val, left=left, height=bh, color=col, edgecolor="#FAFBFD", linewidth=1.5)
        ax.text(left + val / 2, y[0], lbl, ha="center", va="center", color="#FFFFFF", fontsize=10.2, fontweight="bold")
        left += val

    # Clean bar
    c_segs = [("Easy Clean\n47", 47, HEX_BLUE), ("Hard-Neg\n45", 45, HEX_AMBER), ("", 5, "#64748B"), ("", 8, "#CBD5E1")]
    left = 0
    for lbl, val, col in c_segs:
        ax.barh(y[1], val, left=left, height=bh, color=col, edgecolor="#FAFBFD", linewidth=1.5)
        if lbl:
            ax.text(left + val / 2, y[1], lbl, ha="center", va="center", color="#FFFFFF", fontsize=10.0, fontweight="bold")
        left += val
    ax.text(94.5, y[1] - 0.31, "5 Harmless Sarc. + 8 Ambiguous (low conf.)", ha="center", va="top", fontsize=9.0, color=HEX_SLATE, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=11.0, fontweight="bold", color=HEX_NAVY)
    ax.set_xlim(0, 212)
    ax.set_ylim(-0.55, 1.48)
    ax.set_xlabel("Item Count (N = 300 Total)", fontsize=10.2, color=HEX_NAVY)
    style_clean_axes(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    p = FIG_DIR / "fig_s6_composition.png"
    fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    figs["s6"] = p

    # ------------------------------------------------------------------
    # Fig S7: Overall Macro-F1 & Paired Bootstrap CIs across 3 Populations
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 3.80), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.10], "wspace": 0.52})
    cats = ["Tier 1 Test\n(N = 8,485)", "Human Gold\n(N = 300)", "Sensitivity\n(N = 292)"]
    t1_tf, t1_be = tf_t1["macro_f1"], be_t1["macro_f1"]
    t2_tf, t2_be = hg_m["overall_all_300"]["tfidf_combined"]["macro_f1"], hg_m["overall_all_300"]["berturk_cased"]["macro_f1"]
    s_tf, s_be = hg_m["sensitivity_excluding_ambiguous_or_low"]["tfidf_combined"]["macro_f1"], hg_m["sensitivity_excluding_ambiguous_or_low"]["berturk_cased"]["macro_f1"]

    x = np.arange(3)
    w = 0.34
    ax1.bar(x - w / 2, [t1_tf, t2_tf, s_tf], w, color=HEX_BLUE, label="TF-IDF Word+Char")
    ax1.bar(x + w / 2, [t1_be, t2_be, s_be], w, color=HEX_TEAL, label="BERTurk Cased")
    for i, (vt, vb) in enumerate([(t1_tf, t1_be), (t2_tf, t2_be), (s_tf, s_be)]):
        ax1.text(x[i] - w / 2, vt + 0.018, f"{vt:.4f}", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=HEX_BLUE)
        ax1.text(x[i] + w / 2, vb + 0.018, f"{vb:.4f}", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=HEX_TEAL)
    ax1.set_ylim(0, 1.15)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=10.2, fontweight="bold", color=HEX_NAVY)
    ax1.set_ylabel("Macro-F1", fontsize=10.6, color=HEX_NAVY)
    ax1.set_title("Macro-F1 Across Populations", color=HEX_NAVY, pad=24)
    style_clean_axes(ax1, "y")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=9.5)

    b_t1 = vr["tier1_classification"]["paired_bootstraps"]["berturk_cased_vs_tfidf"]["overall"]
    b_t2 = hg_b["berturk_cased_vs_tfidf"]["all_300"]
    b_se = hg_b["berturk_cased_vs_tfidf"]["sensitivity_excluding_ambiguous_or_low"]
    deltas = [b_t1["observed_delta"], b_t2["observed_delta"], b_se["observed_delta"]]
    ci_ls = [b_t1["ci_lower"], b_t2["ci_lower"], b_se["ci_lower"]]
    ci_us = [b_t1["ci_upper"], b_t2["ci_upper"], b_se["ci_upper"]]
    pvals = [0.0001, b_t2["laplace_p_value_one_sided"], b_se["laplace_p_value_one_sided"]]
    notes = ["Passes strict gate", "Passes strict gate", "Stat. sig.; CI_low < 0.020"]
    fcols = [HEX_TEAL, HEX_TEAL, HEX_AMBER]

    ypos = np.arange(3)[::-1]
    ax2.axvline(0.0, color=HEX_GRAY, linestyle="-", linewidth=1.2, label="Null (Δ = 0)")
    ax2.axvline(0.020, color=HEX_RED, linestyle="--", linewidth=1.4, label="Practical gate (+0.020)")
    halo = dict(boxstyle="square,pad=0.08", facecolor=HEX_BG, edgecolor="none", alpha=0.88)
    for i in range(3):
        yy = ypos[i]
        ax2.errorbar(
            deltas[i], yy, xerr=[[deltas[i] - ci_ls[i]], [ci_us[i] - deltas[i]]],
            fmt="o", color=fcols[i], ecolor=fcols[i], elinewidth=2.8, capsize=6, markersize=9, zorder=4,
        )
        tx = 0.006 if i == 0 else deltas[i]
        al = "left" if i == 0 else "center"
        ax2.text(
            tx, yy + 0.19,
            f"Δ = +{deltas[i]:.4f} [{ci_ls[i]:+.4f}, {ci_us[i]:+.4f}] · p={pvals[i]:.4f}\n{notes[i]}",
            ha=al, va="bottom", fontsize=9.1, fontweight="bold", color=HEX_NAVY, bbox=halo, zorder=5,
        )
    ax2.set_yticks(ypos)
    ax2.set_yticklabels(["Tier 1 (N=8,485)", "Human Gold (N=300)", "Sensitivity (N=292)"], fontsize=10.0, fontweight="bold", color=HEX_NAVY)
    ax2.set_ylim(-0.45, 2.75)
    ax2.set_xlim(-0.008, 0.135)
    ax2.set_xlabel("Paired Δ Macro-F1 (BERTurk − TF-IDF), 95% Bootstrap CI", fontsize=9.8, color=HEX_NAVY)
    ax2.set_title("Paired Bootstrap Significance vs. Gate", color=HEX_NAVY, pad=24)
    style_clean_axes(ax2, "x")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=9.3)

    p = FIG_DIR / "fig_s7_overall.png"
    fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    figs["s7"] = p

    # ------------------------------------------------------------------
    # Fig S8: Forest Plot of Paired Macro-F1 Contrasts on Target Slices
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11.4, 4.10), dpi=300)
    contrasts = [
        ("Explicit Attacks vs. Easy Clean\n(n = 140: 93 toxic / 47 clean)", "human_explicit_vs_easy_clean", HEX_TEAL, "Explicit recall: 83.9% vs. 59.1% TF-IDF"),
        ("Implicit Attacks vs. Hard-Negative Clean\n(n = 152: 102 toxic / 50 clean)", "human_implicit_vs_hard_negative", HEX_RED, "Implicit recall: 10.8% vs. 11.8% | Hard-neg FPR: 42.0% vs. 32.0%"),
        ("Sarcastic Attacks vs. Hard-Negative Clean\n(n = 97: 47 toxic / 50 clean)", "human_sarcastic_attacks_vs_hard_negative", HEX_RED, "Sarcastic toxic recall (n=49): 14.3% vs. 20.4%"),
    ]
    cy = np.arange(3)[::-1]
    ax.axvline(0.0, color=HEX_NAVY, linestyle="-", linewidth=1.3, label="Null difference (Δ = 0)")
    ax.axvline(0.020, color=HEX_AMBER, linestyle="--", linewidth=1.4, label="Practical threshold (Δmin = +0.020)")
    for i, (_, key, col, extra) in enumerate(contrasts):
        b = hg_b["berturk_cased_vs_tfidf"][key]
        d = b["observed_delta"]
        ax.errorbar(
            d, cy[i], xerr=[[d - b["ci_lower"]], [b["ci_upper"] - d]],
            fmt="o", color=col, ecolor=col, elinewidth=3.2, capsize=7, markersize=10, zorder=4,
        )
        ax.text(
            d, cy[i] + 0.16,
            f"Δ = {d:+.4f}   95% CI [{b['ci_lower']:+.4f}, {b['ci_upper']:+.4f}]   p = {b['laplace_p_value_one_sided']:.4f}",
            ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=col, bbox=halo, zorder=5,
        )
        ax.text(
            d, cy[i] - 0.17,
            extra,
            ha="center", va="top", fontsize=9.1, color=HEX_SLATE, bbox=halo, zorder=5,
        )
    ax.set_yticks(cy)
    ax.set_yticklabels([c[0] for c in contrasts], fontsize=10.4, fontweight="bold", color=HEX_NAVY)
    ax.set_ylim(-0.55, 2.55)
    ax.set_xlim(-0.21, 0.27)
    ax.set_xlabel("Paired Δ Macro-F1 (BERTurk Cased − TF-IDF Word+Char), B = 10,000 resamples", fontsize=10.4, color=HEX_NAVY)
    style_clean_axes(ax, "x")
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9.5)
    p = FIG_DIR / "fig_s8_forest.png"
    fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    figs["s8"] = p

    # ------------------------------------------------------------------
    # Fig S9: Ablation Ranking Reversal (Tier 1 vs Tier 2 Aligned Horizontal Bars)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 3.85), dpi=300, gridspec_kw={"wspace": 0.24})
    models = ["BERTurk Uncased (rev 6cb8cd88)", "BERTurk Cased (rev b6e1de16)", "DistilBERTurk Cased (rev 7428562b)", "TF-IDF Word+Char (C=10)"]
    t1_vals = [
        vr["tier1_classification"]["berturk_uncased"]["overall_recomputed_csv"]["macro_f1"],
        vr["tier1_classification"]["berturk_cased"]["overall_recomputed_csv"]["macro_f1"],
        vr["tier1_classification"]["distilberturk_cased"]["overall_recomputed_csv"]["macro_f1"],
        vr["tier1_classification"]["tfidf_combined_c10"]["overall_recomputed_csv"]["macro_f1"],
    ]
    t2_vals = [
        hg_m["overall_all_300"]["berturk_uncased"]["macro_f1"],
        hg_m["overall_all_300"]["berturk_cased"]["macro_f1"],
        hg_m["overall_all_300"]["distilberturk_cased"]["macro_f1"],
        hg_m["overall_all_300"]["tfidf_combined"]["macro_f1"],
    ]
    cols = [HEX_AMBER, HEX_TEAL, HEX_SLATE, HEX_BLUE]
    ranks_t1 = ["#1", "#2", "#3", "#4"]
    ranks_t2 = ["#4  (Δ = −0.0702 vs Cased)", "#1  (Best on Human Gold)", "#2  (Δ = −0.0532 vs Cased)", "#3"]
    y = np.arange(4)[::-1]

    ax1.barh(y, t1_vals, height=0.52, color=cols)
    for i, v in enumerate(t1_vals):
        ax1.text(v + 0.0012, y[i], f"{v:.4f} ({ranks_t1[i]})", va="center", fontsize=9.8, fontweight="bold", color=HEX_NAVY)
    ax1.set_yticks(y)
    ax1.set_yticklabels(models, fontsize=10.2, fontweight="bold", color=HEX_NAVY)
    ax1.set_xlim(0.92, 0.992)
    ax1.set_xlabel("Macro-F1", fontsize=10.0)
    ax1.set_title("Tier 1 Frozen Test (N = 8,485)", color=HEX_NAVY, pad=10)
    style_clean_axes(ax1, "x")

    ax2.barh(y, t2_vals, height=0.52, color=cols)
    for i, v in enumerate(t2_vals):
        ax2.text(v + 0.005, y[i], f"{v:.4f}  {ranks_t2[i]}", va="center", fontsize=9.5, fontweight="bold", color=HEX_NAVY)
    ax2.set_yticks(y)
    ax2.set_yticklabels(["", "", "", ""])
    ax2.set_xlim(0.40, 0.72)
    ax2.set_xlabel("Macro-F1", fontsize=10.0)
    ax2.set_title("Tier 2 Human Gold (N = 300)", color=HEX_NAVY, pad=10)
    style_clean_axes(ax2, "x")

    p = FIG_DIR / "fig_s9_ablation.png"
    fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    figs["s9"] = p

    # ------------------------------------------------------------------
    # Fig S10: Intrinsic Faithfulness (Consensus N=283)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 2.75), dpi=300, gridspec_kw={"wspace": 0.25})
    c283 = vr["explainability_faithfulness"]["slices"]["consensus_283"]["methods"]
    m_names = ["Partition SHAP ([MASK])", "Integrated Gradients ([PAD])", "Input × Gradient", "Matched Random (20 trials)"]
    m_keys = ["partition_shap", "integrated_gradients", "input_x_gradient", "random_baseline"]
    m_cols = [HEX_TEAL, HEX_BLUE, HEX_SLATE, HEX_GRAY]
    comp_vals = [c283[k]["aopc_comprehensiveness_frac"] for k in m_keys]
    suff_vals = [c283[k]["aopc_sufficiency_frac"] for k in m_keys]
    my = np.arange(4)[::-1]

    ax1.barh(my, comp_vals, height=0.52, color=m_cols)
    for i, v in enumerate(comp_vals):
        ax1.text(v + 0.01, my[i], f"{v:.4f}", va="center", fontsize=10.0, fontweight="bold", color=HEX_NAVY)
    ax1.set_yticks(my)
    ax1.set_yticklabels(m_names, fontsize=10.0, fontweight="bold", color=HEX_NAVY)
    ax1.set_xlim(0, 0.50)
    ax1.set_title("AOPC Comprehensiveness ↑ (Higher = Better)", color=HEX_NAVY, pad=8)
    style_clean_axes(ax1, "x")

    ax2.barh(my, suff_vals, height=0.52, color=m_cols)
    for i, v in enumerate(suff_vals):
        ax2.text(v + 0.008, my[i], f"{v:.4f}", va="center", fontsize=10.0, fontweight="bold", color=HEX_NAVY)
    ax2.set_yticks(my)
    ax2.set_yticklabels(["", "", "", ""])
    ax2.set_xlim(0, 0.36)
    ax2.set_title("AOPC Sufficiency ↓ (Lower = Better)", color=HEX_NAVY, pad=8)
    style_clean_axes(ax2, "x")

    p = FIG_DIR / "fig_s10_faithfulness.png"
    fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    figs["s10"] = p

    # ------------------------------------------------------------------
    # Fig S11: SHAP Plausibility F1@1 vs Matched Random (N=195 Toxic)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11.2, 3.60), dpi=300)
    pdata = xai_p["primary_positive_only"]
    strata = [
        ("Overall Toxic (n = 195)", "overall_toxic", HEX_TEAL, "Δ = +0.0526 [+0.0241, +0.0823], p = 0.0003"),
        ("Explicit Attacks (n = 93 · 62.3% span density)", "explicit_attack", HEX_TEAL, "Δ = +0.1749 [+0.1362, +0.2156], p = 0.0001  (Positive)"),
        ("Implicit Attacks (n = 55 · 64.5% span density)", "implicit_attack", HEX_RED, "Δ = −0.0793 [−0.1195, −0.0365], p = 0.9995  (Below random)"),
        ("Sarcastic Attacks (n = 47 · 86.84% span density)", "sarcastic_attack", HEX_AMBER, "Δ = −0.0350 [−0.0664, −0.0048], p = 0.9899  (No advantage)"),
    ]
    sy = np.arange(4)[::-1]
    sh = 0.34
    sf1 = [pdata[k]["by_k"]["fixed_k_1"]["f1"]["shap_mean"] for _, k, _, _ in strata]
    rf1 = [pdata[k]["by_k"]["fixed_k_1"]["f1"]["random_mean"] for _, k, _, _ in strata]
    ax.barh(sy + sh / 2, sf1, sh, color=[c for _, _, c, _ in strata], label="Partition SHAP Top-1 (>0)")
    ax.barh(sy - sh / 2, rf1, sh, color=HEX_GRAY, label="Matched Random Baseline (1,000 trials/item)")
    for i in range(4):
        ax.text(sf1[i] + 0.008, sy[i] + sh / 2, f"{sf1[i]:.4f}   ({strata[i][3]})", va="center", fontsize=9.2, fontweight="bold", color=strata[i][2])
        ax.text(rf1[i] + 0.008, sy[i] - sh / 2, f"{rf1[i]:.4f}", va="center", fontsize=9.2, fontweight="bold", color=HEX_SLATE)
    ax.set_yticks(sy)
    ax.set_yticklabels([s[0] for s in strata], fontsize=9.8, fontweight="bold", color=HEX_NAVY)
    ax.set_xlim(0, 0.80)
    ax.set_xlabel("Human-Rationale Overlap F1@1", fontsize=10.2, color=HEX_NAVY)
    style_clean_axes(ax, "x")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=9.5)
    p = FIG_DIR / "fig_s11_plausibility.png"
    fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    figs["s11"] = p

    # ------------------------------------------------------------------
    # Fig S12: All-300 Error Overlap & BERTurk Slice Failure Rates
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.05), dpi=300, gridspec_kw={"width_ratios": [0.92, 1.12], "wspace": 0.44})
    groups = ["Shared\n(Both Wrong)", "Fixed by\nBERTurk", "Added by\nBERTurk"]
    counts = [
        err300["all_300_human_errors"]["shared_errors"],
        err300["all_300_human_errors"]["tfidf_only_errors"],
        err300["all_300_human_errors"]["berturk_only_errors"],
    ]
    bars = ax1.bar(groups, counts, width=0.52, color=[HEX_SLATE, HEX_TEAL, HEX_RED])
    for b, c in zip(bars, counts):
        ax1.text(b.get_x() + b.get_width() / 2, c + 2.5, f"{c}", ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=HEX_NAVY)
    ax1.set_ylim(0, 134)
    ax1.set_xticks(np.arange(3))
    ax1.set_xticklabels(groups, fontsize=10.0, fontweight="bold", color=HEX_NAVY)
    ax1.set_ylabel("Error Count (N = 300 Human Gold)", fontsize=10.0, color=HEX_NAVY)
    ax1.set_title("Total Error Overlap: BERTurk 128 vs. TF-IDF 148 (Net −20)", color=HEX_NAVY, pad=10)
    style_clean_axes(ax1, "y")

    flbls = ["Implicit Attacks\n(91 / 102 missed)", "Sarcastic Attacks\n(42 / 49 missed)", "Hard-Neg Clean FP\n(21 / 50 flagged)", "Explicit Attacks\n(15 / 93 missed)"]
    fpcts = [91 / 102 * 100, 42 / 49 * 100, 21 / 50 * 100, 15 / 93 * 100]
    fy = np.arange(4)[::-1]
    ax2.barh(fy, fpcts, height=0.52, color=[HEX_RED, HEX_RED, HEX_AMBER, HEX_TEAL])
    for i, v in enumerate(fpcts):
        ax2.text(v + 2.0, fy[i], f"{v:.1f}%", va="center", fontsize=10.4, fontweight="bold", color=HEX_NAVY)
    ax2.set_yticks(fy)
    ax2.set_yticklabels(flbls, fontsize=10.0, fontweight="bold", color=HEX_NAVY)
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("BERTurk Error Rate (%)", fontsize=10.0, color=HEX_NAVY)
    ax2.set_title("BERTurk Failure Concentration by Slice", color=HEX_NAVY, pad=10)
    style_clean_axes(ax2, "x")

    p = FIG_DIR / "fig_s12_errors300.png"
    fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    figs["s12"] = p

    # ------------------------------------------------------------------
    # Fig S13: 40-Case Qualitative Review Breakdown
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.3, 3.85), dpi=300)
    qcats = [
        "Sarcastic FN",
        "Implicit FN",
        "Explicit FN",
        "Hard-Neg Clean FP\n(non-targeted)",
    ]
    sh = np.array([11, 7, 5, 5])
    bo = np.array([4, 2, 0, 6])
    qy = np.arange(4)[::-1]
    ax.barh(qy, sh, height=0.52, color=HEX_SLATE, label=f"Shared w/ TF-IDF ({qual40['model_comparison_overlap']['overall_totals']['shared_errors']})")
    ax.barh(qy, bo, left=sh, height=0.52, color=HEX_RED, label=f"BERTurk-Introduced ({qual40['model_comparison_overlap']['overall_totals']['berturk_introduced_errors']})")
    for i in range(4):
        tot = sh[i] + bo[i]
        ax.text(sh[i] / 2, qy[i], f"{sh[i]}", ha="center", va="center", color="#FFFFFF", fontsize=9.8, fontweight="bold")
        if bo[i] > 0:
            ax.text(sh[i] + bo[i] / 2, qy[i], f"{bo[i]}", ha="center", va="center", color="#FFFFFF", fontsize=9.8, fontweight="bold")
        ax.text(tot + 0.4, qy[i], f"n = {tot}", ha="left", va="center", color=HEX_NAVY, fontsize=10.2, fontweight="bold")
    ax.set_yticks(qy)
    ax.set_yticklabels(qcats, fontsize=10.0, fontweight="bold", color=HEX_NAVY)
    ax.set_xlim(0, 18.2)
    ax.set_xlabel("Reviewed Error Count (n = 40 Quota Sample)", fontsize=9.5, color=HEX_NAVY)
    style_clean_axes(ax, "x")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=9.0)

    p = FIG_DIR / "fig_s13_qual40.png"
    fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    figs["s13"] = p

    return figs


# ==============================================================================
# Clean Native PowerPoint Helpers
# ==============================================================================

def add_rect(slide, x: float, y: float, w: float, h: float, fill: RGBColor | None = None, line: RGBColor | None = None, line_pt: float = 0.9, rounded: bool = False):
    stype = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(stype, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        sh.adjustments[0] = 0.06
    if fill is not None:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    else:
        sh.fill.background()
    if line is not None:
        sh.line.color.rgb = line
        sh.line.width = Pt(line_pt)
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def add_textbox(slide, x: float, y: float, w: float, h: float, paragraphs: list[dict], v_anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = v_anchor
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, spec in enumerate(paragraphs):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = spec.get("align", PP_ALIGN.LEFT)
        p.space_before = Pt(spec.get("space_before", 0))
        p.space_after = Pt(spec.get("space_after", 4))
        if "line_spacing" in spec:
            p.line_spacing = spec["line_spacing"]
        runs = spec.get("runs")
        if runs is None:
            runs = [{
                "text": spec.get("text", ""),
                "size": spec.get("size", 13),
                "bold": spec.get("bold", False),
                "italic": spec.get("italic", False),
                "color": spec.get("color", C_NAVY),
                "font": spec.get("font", FONT_MAIN),
            }]
        for rspec in runs:
            r = p.add_run()
            r.text = rspec["text"]
            r.font.name = rspec.get("font", FONT_MAIN)
            r.font.size = Pt(rspec.get("size", 13))
            r.font.bold = rspec.get("bold", False)
            r.font.italic = rspec.get("italic", False)
            r.font.color.rgb = rspec.get("color", C_NAVY)
    return tb


def add_table(slide, x: float, y: float, w: float, h: float, headers: list[str], rows: list[list[str]], col_widths: list[float], font_size: float = 9.0, header_size: float = 9.2, align_cols: list | None = None, pad_v: float = 0.03):
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = tbl_shape.table
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)

    def style_cell(cell, text: str, bg: RGBColor, fg: RGBColor, bold: bool, fsz: float, align=PP_ALIGN.LEFT):
        cell.fill.solid()
        cell.fill.fore_color.rgb = bg
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.08)
        cell.margin_right = Inches(0.08)
        cell.margin_top = Inches(pad_v)
        cell.margin_bottom = Inches(pad_v)
        p = cell.text_frame.paragraphs[0]
        p.alignment = align
        p.space_before = Pt(0)
        p.space_after = Pt(0)
        r = p.add_run()
        r.text = text
        r.font.name = FONT_MAIN
        r.font.size = Pt(fsz)
        r.font.bold = bold
        r.font.color.rgb = fg

    for ci, htext in enumerate(headers):
        al = align_cols[ci] if align_cols else PP_ALIGN.LEFT
        style_cell(tbl.cell(0, ci), htext, C_NAVY, C_WHITE, True, header_size, al)
    for ri, row in enumerate(rows):
        bg = C_WHITE if ri % 2 == 0 else C_TINT
        for ci, val in enumerate(row):
            al = align_cols[ci] if align_cols else PP_ALIGN.LEFT
            style_cell(tbl.cell(ri + 1, ci), val, bg, C_NAVY, ci == 0, font_size, al)
    return tbl_shape


def add_header_footer(slide, section_kicker: str, headline: str, part_label: str, part_style: str, slide_label_right: str):
    add_rect(slide, 0, 0, 13.333, 7.5, fill=C_BG, line=None)
    add_rect(slide, 0, 0, 13.333, 0.055, fill=C_NAVY, line=None)

    k_col = C_BLUE if part_style == "part1" else (C_TEAL if part_style == "part2" else C_SLATE)
    p_bg = C_BLUE_LIGHT if part_style == "part1" else (C_TEAL_LIGHT if part_style == "part2" else C_TINT)
    p_fg = C_BLUE if part_style == "part1" else (C_TEAL if part_style == "part2" else C_NAVY)

    add_textbox(slide, 0.65, 0.24, 8.2, 0.26, [{"text": section_kicker, "size": 9.8, "bold": True, "color": k_col}])
    pill_w = 3.25 if "APPENDIX" not in part_label else 2.55
    pill = add_rect(slide, 13.333 - 0.65 - pill_w, 0.22, pill_w, 0.28, fill=p_bg, line=k_col, line_pt=0.75, rounded=True)
    pill.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    pp = pill.text_frame.paragraphs[0]
    pp.alignment = PP_ALIGN.CENTER
    pr = pp.add_run()
    pr.text = part_label
    pr.font.name = FONT_MAIN
    pr.font.size = Pt(8.8)
    pr.font.bold = True
    pr.font.color.rgb = p_fg

    add_textbox(slide, 0.65, 0.50, 12.03, 0.52, [{"text": headline, "size": 22.5, "bold": True, "color": C_NAVY}])
    add_rect(slide, 0.65, 1.07, 12.03, 0.012, fill=C_RULE, line=None)

    # Minimal clean footer
    add_rect(slide, 0.65, 7.05, 12.03, 0.01, fill=C_RULE, line=None)
    add_textbox(slide, 0.65, 7.11, 7.5, 0.25, [{"text": "Team 07 · TOXICITY  |  CSE 484 / 654", "size": 8.8, "color": C_MUTED}])
    add_textbox(slide, 9.0, 7.11, 3.68, 0.25, [{"text": slide_label_right, "size": 8.8, "bold": True, "color": C_MUTED, "align": PP_ALIGN.RIGHT}])


def add_bottom_takeaway(slide, label: str, text: str, accent: RGBColor = C_TEAL):
    add_rect(slide, 0.65, 6.26, 12.03, 0.012, fill=C_RULE, line=None)
    add_rect(slide, 0.65, 6.38, 0.06, 0.52, fill=accent, line=None)
    add_textbox(
        slide, 0.82, 6.36, 11.85, 0.56,
        [
            {"runs": [{"text": f"{label}:  ", "size": 11.0, "bold": True, "color": accent}, {"text": text, "size": 11.0, "color": C_NAVY}], "line_spacing": 1.18}
        ],
        v_anchor=MSO_ANCHOR.MIDDLE,
    )


def build_deck(data: dict, figs: dict[str, Path]) -> tuple[Path, Path]:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ==================================================================
    # SLIDE 1 — TITLE & VERBATIM RESEARCH QUESTION (HERO NAVY SLIDE)
    # ==================================================================
    s1 = prs.slides.add_slide(blank)
    add_rect(s1, 0, 0, 13.333, 7.5, fill=C_NAVY, line=None)
    add_rect(s1, 0.65, 0.52, 0.08, 0.88, fill=C_TEAL, line=None)
    add_textbox(s1, 0.86, 0.48, 10.5, 0.28, [{"text": "CSE 484 / CSE 654  ·  NATURAL LANGUAGE PROCESSING  ·  TEAM 07 — TOXICITY", "size": 10.5, "bold": True, "color": RGBColor(0x94, 0xA3, 0xB8)}])
    add_textbox(s1, 0.86, 0.78, 11.8, 0.65, [{"text": "Explainable Turkish Implicit Toxicity Detection", "size": 31, "bold": True, "color": C_WHITE}])

    # Focused Research Question block
    add_rect(s1, 0.65, 1.72, 12.03, 1.60, fill=C_DARK_BLUE, line=RGBColor(0x3B, 0x82, 0xF6), line_pt=1.0, rounded=True)
    add_textbox(
        s1, 0.90, 1.84, 11.53, 1.38,
        [
            {"text": "APPROVED RESEARCH QUESTION (VERBATIM)", "size": 9.5, "bold": True, "color": RGBColor(0x60, 0xA5, 0xFA), "space_after": 6},
            {
                "text": "“Can a Turkish BERTurk classifier fine-tuned on offensive-language labels improve macro-F1 on a manually annotated, held-out set of implicitly targeted or sarcastic attacks over a TF-IDF + logistic-regression baseline, and do token-level SHAP explanations identify human-annotated attack cues?”",
                "size": 13.5,
                "bold": True,
                "color": C_WHITE,
                "line_spacing": 1.22,
            },
        ],
    )

    # Single unified Answer banner
    add_rect(s1, 0.65, 3.60, 12.03, 1.78, fill=C_RED_DARK, line=RGBColor(0xEF, 0x44, 0x44), line_pt=1.1, rounded=True)
    add_textbox(
        s1, 0.90, 3.74, 11.53, 1.50,
        [
            {"text": "CORE FINDING:  NO", "size": 16.5, "bold": True, "color": RGBColor(0xFC, 0xA5, 0xA5), "space_after": 6},
            {
                "text": "BERTurk outperforms TF-IDF overall (Tier 1 +0.0261; human gold N=300 +0.0683) and SHAP beats random overall (+0.0526 F1@1). Aggregate improvements are concentrated in explicit attacks; no BERTurk advantage is demonstrated on implicit or sarcastic attack comparisons (Δ = −0.0350 and −0.0809, CIs include zero), and SHAP trails matched random on both target slices.",
                "size": 12.0,
                "color": C_WHITE,
                "line_spacing": 1.22,
            },
        ],
    )

    # Compact two-part structure + team roster
    add_textbox(
        s1, 0.65, 5.72, 12.03, 0.36,
        [
            {
                "runs": [
                    {"text": "Structure:  ", "size": 10.5, "bold": True, "color": RGBColor(0x94, 0xA3, 0xB8)},
                    {"text": "Part I · Mid-Project (Slides 2–5)", "size": 10.8, "bold": True, "color": RGBColor(0x60, 0xA5, 0xFA)},
                    {"text": "   →   ", "size": 10.8, "color": RGBColor(0x94, 0xA3, 0xB8)},
                    {"text": "Part II · Final Details (Slides 6–14)", "size": 10.8, "bold": True, "color": RGBColor(0x2D, 0xD4, 0xBF)},
                    {"text": "   →   ", "size": 10.8, "color": RGBColor(0x94, 0xA3, 0xB8)},
                    {"text": "Graded Appendix A1–A6 (Slides 15–21)", "size": 10.8, "bold": True, "color": RGBColor(0xCB, 0xD5, 0xE1)},
                ]
            }
        ],
    )
    add_textbox(
        s1, 0.65, 6.26, 12.03, 0.72,
        [
            {"text": "Ahmet Furkan Hazar (Research Lead, CSE 654) · Ahmet Harun Çakır (CSE 654) · Orhun Gökdemir (CSE 654) · Burak Kurtaran (CSE 484)", "size": 10.5, "bold": True, "color": C_WHITE, "space_after": 3},
            {"text": "Gebze Technical University · Department of Computer Engineering  |  23 December 2026", "size": 9.8, "color": RGBColor(0x94, 0xA3, 0xB8)},
        ],
    )

    # ==================================================================
    # SLIDE 2 (PART I) — MOTIVATION & RELATED WORK
    # ==================================================================
    s2 = prs.slides.add_slide(blank)
    add_header_footer(
        s2,
        "01 · MOTIVATION & RELATED WORK",
        "Why implicit Turkish toxicity evades broad classifiers",
        "PART I · MID-PROJECT",
        "part1",
        "Slide 2 / 14 Spoken",
    )

    rows_s2 = [
        ("EXPLICIT TOXICITY", C_BLUE, "Overt slurs & profanity", "Direct lexical cues are easily captured by n-grams and fine-tuned encoders."),
        ("IMPLICIT & SARCASTIC ATTACKS", C_RED, "“kanı kurusun” · “lağım medyası”", "Targeted hostility without profanity; sarcasm reverses surface praise and Turkish suffixes hide targets."),
        ("HARMLESS HARD NEGATIVES", C_TEAL, "“Hiç birimiz aptal değiliz” · “ağır sözü kaldırmaz”", "Negated insults, proverbs, and benign reporting contain toxic trigger words."),
    ]
    ry = 1.48
    for tag, col, ex, desc in rows_s2:
        add_rect(s2, 0.65, ry, 0.08, 1.15, fill=col, line=None)
        add_rect(s2, 0.73, ry, 11.95, 1.15, fill=C_WHITE, line=C_RULE, line_pt=0.75)
        add_textbox(
            s2, 0.96, ry + 0.14, 3.15, 0.88,
            [{"text": tag, "size": 12.2, "bold": True, "color": col}],
            v_anchor=MSO_ANCHOR.MIDDLE,
        )
        add_textbox(
            s2, 4.20, ry + 0.12, 3.85, 0.92,
            [{"text": ex, "size": 13.0, "bold": True, "italic": True, "color": C_NAVY}],
            v_anchor=MSO_ANCHOR.MIDDLE,
        )
        add_textbox(
            s2, 8.20, ry + 0.12, 4.30, 0.92,
            [{"text": desc, "size": 11.8, "color": C_SLATE, "line_spacing": 1.18}],
            v_anchor=MSO_ANCHOR.MIDDLE,
        )
        ry += 1.38

    add_bottom_takeaway(
        s2,
        "CLOSEST WORK (A4)",
        "Çöltekin (2020) provides broad Turkish tweets; HateBRXplain (2025) & ERASER (2020) separate perturbation faithfulness from human rationale plausibility—untested on implicit Turkish.",
        C_BLUE,
    )

    # ==================================================================
    # SLIDE 3 (PART I) — DATA RECONNAISSANCE & TWO-TIER DESIGN
    # ==================================================================
    s3 = prs.slides.add_slide(blank)
    add_header_footer(
        s3,
        "02 · DATA RECONNAISSANCE & TWO-TIER DESIGN",
        "Public corpus gaps motivated our two-tier architecture",
        "PART I · MID-PROJECT",
        "part1",
        "Slide 3 / 14 Spoken",
    )

    stages = [
        ("87,799", "Public Sources", "Overfit-GM (Apache-2.0): 45.8% translated Jigsaw\nKaggle (ODbL): reversed Tespit (1=clean)", C_SLATE),
        ("−501 / 2 keys", "Audit & Clean", "501 scam posts removed;\nİ→i / I→ı key quarantined 2 conflicting keys", C_RED),
        ("84,866", "Tier 1 Foundation", "49,163 Twitter · 35,603 Jigsaw · 100 Other\nLocked frozen test: 8,485 (SHA-256)", C_BLUE),
        ("300", "Tier 2 Diagnostic", "Planned held-out benchmark for implicit, sarcasm & hard negatives", C_TEAL),
    ]
    sx = 0.65
    for idx, (num, title, sub, col) in enumerate(stages):
        add_rect(s3, sx, 1.78, 2.72, 3.35, fill=C_WHITE, line=col, line_pt=1.0, rounded=False)
        add_rect(s3, sx, 1.78, 2.72, 0.08, fill=col, line=None)
        add_textbox(
            s3, sx + 0.16, 2.02, 2.40, 2.95,
            [
                {"text": num, "size": 28, "bold": True, "color": col, "align": PP_ALIGN.CENTER, "space_after": 4},
                {"text": title, "size": 13.5, "bold": True, "color": C_NAVY, "align": PP_ALIGN.CENTER, "space_after": 12},
                {"text": sub, "size": 11.0, "color": C_SLATE, "align": PP_ALIGN.CENTER, "line_spacing": 1.24},
            ],
        )
        if idx < 3:
            add_textbox(s3, sx + 2.74, 3.18, 0.36, 0.45, [{"text": "→", "size": 24, "bold": True, "color": C_MUTED, "align": PP_ALIGN.CENTER}])
        sx += 3.10

    add_bottom_takeaway(
        s3,
        "WHY TWO TIERS",
        "Public datasets lack implicit/sarcasm labels and rationale spans (exact split & mid-project accounting reconciliation in A2–A3).",
        C_BLUE,
    )

    # ==================================================================
    # SLIDE 4 (PART I) — METHOD & EVALUATION PROTOCOL
    # ==================================================================
    s4 = prs.slides.add_slide(blank)
    add_header_footer(
        s4,
        "03–04 · METHOD & EVALUATION PROTOCOL",
        "Same Tier 1 data; sparse lexical baseline vs. cased BERTurk",
        "PART I · MID-PROJECT",
        "part1",
        "Slide 4 / 14 Spoken",
    )

    # Top: Clean architectural comparison
    add_rect(s4, 0.65, 1.48, 5.75, 2.65, fill=C_WHITE, line=C_BLUE, line_pt=1.2, rounded=True)
    add_textbox(
        s4, 0.90, 1.66, 5.25, 2.30,
        [
            {"text": "BASELINE · TF-IDF + LOGISTIC REGRESSION", "size": 11.5, "bold": True, "color": C_BLUE, "space_after": 12},
            {"text": "Word (1–2)  +  Char (3–5)  →  Logistic Regression", "size": 14.5, "bold": True, "color": C_NAVY, "space_after": 12},
            {"text": "Captures explicit keywords and Turkish suffixes directly without contextual pragmatics (full config in A2b).", "size": 11.8, "color": C_SLATE, "line_spacing": 1.22},
        ],
    )

    add_rect(s4, 6.93, 1.48, 5.75, 2.65, fill=C_WHITE, line=C_TEAL, line_pt=1.2, rounded=True)
    add_textbox(
        s4, 7.18, 1.66, 5.25, 2.30,
        [
            {"text": "PROPOSED · FINE-TUNED BERTURK CASED", "size": 11.5, "bold": True, "color": C_TEAL, "space_after": 12},
            {"text": "BERTurk 12L Encoder  →  [CLS]  →  Linear Classifier", "size": 14.5, "bold": True, "color": C_NAVY, "space_after": 12},
            {"text": "Retains original Turkish casing (İ/i, I/ı) and sentence-level contextual attention (hyperparameters in A2b).", "size": 11.8, "color": C_SLATE, "line_spacing": 1.22},
        ],
    )

    # Bottom: Four Key Protocol Facts
    facts = [
        ("Identical Data", "Same Tier 1 Train+Val fit; zero Tier 2 tuning"),
        ("Primary Metric", "Macro-F1 across Clean & Toxic classes"),
        ("Paired Uncertainty", "10,000 paired bootstraps (seed = 42)"),
        ("Practical Gate", "Requires 95% CI lower bound ≥ +0.020"),
    ]
    fx = 0.65
    for f_head, f_body in facts:
        add_rect(s4, fx, 4.58, 2.82, 0.05, fill=C_NAVY, line=None)
        add_textbox(
            s4, fx, 4.74, 2.82, 1.45,
            [
                {"text": f_head, "size": 13.5, "bold": True, "color": C_NAVY, "space_after": 6},
                {"text": f_body, "size": 11.8, "color": C_SLATE, "line_spacing": 1.22},
            ],
        )
        fx += 3.07

    # ==================================================================
    # SLIDE 5 (PART I) — MID-PROJECT RESULTS & ROADMAP
    # ==================================================================
    s5 = prs.slides.add_slide(blank)
    add_header_footer(
        s5,
        "05 · MID-PROJECT RESULTS & ROADMAP",
        "Broad toxicity improved; implicit understanding remained untested",
        "PART I · MID-PROJECT",
        "part1",
        "Slide 5 / 14 Spoken",
    )

    s5.shapes.add_picture(str(figs["s5"]), Inches(0.65), Inches(1.36), width=Inches(7.70))

    add_textbox(
        s5, 8.65, 1.48, 4.03, 3.25,
        [
            {"text": "TIER 1 FROZEN TEST (N = 8,485)", "size": 10.5, "bold": True, "color": C_BLUE, "space_after": 8},
            {"text": "Δ = +0.0261", "size": 30, "bold": True, "color": C_TEAL, "space_after": 4},
            {"text": "95% CI [+0.0207, +0.0317]\np = 0.0001  (Passes strict gate)", "size": 12.2, "bold": True, "color": C_NAVY, "space_after": 14, "line_spacing": 1.22},
            {"text": "False negatives dropped 73.8% (317 → 83), yet broad toxicity could not test our proposal's implicit-attack question.", "size": 11.8, "color": C_SLATE, "line_spacing": 1.22},
        ],
    )

    # Compact 4-stage timeline into Part II
    add_rect(s5, 0.65, 5.05, 12.03, 0.015, fill=C_TEAL, line=None)
    add_textbox(s5, 0.65, 5.14, 12.03, 0.30, [{"text": "MID-PROJECT ROADMAP  →  EXECUTED IN PART II (SLIDES 6–14)", "size": 10.2, "bold": True, "color": C_TEAL}])
    t_steps = [
        ("1. Dual Human Gold", "300 diagnostic posts + 247 spans"),
        ("2. Tier 2 Evaluation", "Controlled paired slice contrasts"),
        ("3. Research Lead Ablation", "Cased vs. Uncased vs. Distil"),
        ("4. XAI & Error Audit", "SHAP alignment & 40-case review"),
    ]
    for i, (th, tb) in enumerate(t_steps):
        tx = 0.65 + i * 3.05
        add_textbox(
            s5, tx, 5.52, 2.85, 1.10,
            [
                {"text": th, "size": 12.0, "bold": True, "color": C_NAVY, "space_after": 4},
                {"text": tb, "size": 10.8, "color": C_SLATE, "line_spacing": 1.18},
            ],
        )

    # ==================================================================
    # SLIDE 6 (PART II) — TIER 2 HUMAN GOLD
    # ==================================================================
    s6 = prs.slides.add_slide(blank)
    add_header_footer(
        s6,
        "02 · TIER 2 HUMAN-GOLD BENCHMARK",
        "Independent dual annotation validated 300 diagnostic examples",
        "PART II · FINAL DETAILS",
        "part2",
        "Slide 6 / 14 Spoken",
    )

    s6.shapes.add_picture(str(figs["s6"]), Inches(0.65), Inches(1.48), width=Inches(7.65))

    # Right clean KPI typography column
    kpis_s6 = [
        ("96.0%", "Binary agreement (κ = 0.9125)", C_TEAL),
        ("50 / 300", "Adjudicated across 208 fields", C_BLUE),
        ("247", "Verified human spans (195/195 toxic)", C_NAVY),
    ]
    ky = 1.56
    for kval, kdesc, kcol in kpis_s6:
        add_textbox(
            s6, 8.65, ky, 4.03, 1.08,
            [
                {"text": kval, "size": 27, "bold": True, "color": kcol, "space_after": 2},
                {"text": kdesc, "size": 12.0, "color": C_SLATE},
            ],
        )
        ky += 1.24

    add_bottom_takeaway(
        s6,
        "PROVENANCE",
        "AI-drafted synthetic standalone posts (5–14 words); dual human labels and spans validate diagnostic ground truth—not natural social-media sampling (full breakdown in A2a).",
        C_RED,
    )

    # ==================================================================
    # SLIDE 7 (PART II) — OVERALL MODEL RESULTS
    # ==================================================================
    s7 = prs.slides.add_slide(blank)
    add_header_footer(
        s7,
        "05 · OVERALL MODEL RESULTS",
        "Overall gains persist on Tier 2, but transfer drops steeply",
        "PART II · FINAL DETAILS",
        "part2",
        "Slide 7 / 14 Spoken",
    )

    s7.shapes.add_picture(str(figs["s7"]), Inches(0.65), Inches(1.36), height=Inches(4.55))

    add_bottom_takeaway(
        s7,
        "TAKEAWAY",
        "BERTurk beats TF-IDF overall across all 300 human-gold items (+0.0683, passes CI gate); excluding 8 ambiguous items (N=292) keeps statistical significance (p=0.0040) but drops CI lower bound below +0.020.",
        C_TEAL,
    )

    # ==================================================================
    # SLIDE 8 (PART II) — EXPLICIT VS IMPLICIT / SARCASTIC CONTRASTS
    # ==================================================================
    s8 = prs.slides.add_slide(blank)
    add_header_footer(
        s8,
        "05 · CORE SUBGROUP CONTRASTS",
        "No BERTurk advantage on implicit or sarcastic attacks",
        "PART II · FINAL DETAILS",
        "part2",
        "Slide 8 / 14 Spoken",
    )

    s8.shapes.add_picture(str(figs["s8"]), Inches(0.65), Inches(1.36), width=Inches(12.03))

    add_bottom_takeaway(
        s8,
        "HYPOTHESIS PART 1 = NO",
        "Aggregate improvements are concentrated in explicit attacks. Implicit and sarcastic confidence intervals include zero—do not interpret this as proof of equivalence or TF-IDF superiority.",
        C_RED,
    )

    # ==================================================================
    # SLIDE 9 (PART II) — ABLATION ANALYSIS (RESEARCH LEAD)
    # ==================================================================
    s9 = prs.slides.add_slide(blank)
    add_header_footer(
        s9,
        "06 · ABLATION STUDY — RESEARCH LEAD: AHMET FURKAN HAZAR",
        "Model ranking reverses from Tier 1 to human-gold Tier 2",
        "PART II · FINAL DETAILS",
        "part2",
        "Slide 9 / 14 Spoken",
    )

    s9.shapes.add_picture(str(figs["s9"]), Inches(0.65), Inches(1.42), width=Inches(12.03))

    add_bottom_takeaway(
        s9,
        "CONFOUNDER NOTE",
        "Cased BERTurk leads Uncased by +0.0702 on Tier 2 after trailing slightly on Tier 1; Uncased uses a separate checkpoint and strips Turkish diacritics (do_lower_case=True).",
        C_RED,
    )

    # ==================================================================
    # SLIDE 10 (PART II) — INTRINSIC SHAP FAITHFULNESS
    # ==================================================================
    s10 = prs.slides.add_slide(blank)
    add_header_footer(
        s10,
        "07 · EXPLAINABILITY I — INTRINSIC FAITHFULNESS",
        "Word-offset repair yields intrinsically faithful SHAP explanations",
        "PART II · FINAL DETAILS",
        "part2",
        "Slide 10 / 14 Spoken",
    )

    # Compact visual Before -> After repair strip
    add_rect(s10, 0.65, 1.34, 5.75, 1.24, fill=C_RED_LIGHT, line=C_RED, line_pt=0.9, rounded=True)
    add_textbox(
        s10, 0.85, 1.44, 5.35, 1.04,
        [
            {"text": "BEFORE: WordPiece ## Masking Bug", "size": 11.2, "bold": True, "color": C_RED, "space_after": 4},
            {"text": "SHAP text masker stripped ## prefixes imperfectly, breaking Turkish suffixes and adding artificial spaces across methods.", "size": 10.6, "color": C_NAVY, "line_spacing": 1.15},
        ],
    )
    add_textbox(s10, 6.45, 1.72, 0.43, 0.45, [{"text": "→", "size": 22, "bold": True, "color": C_TEAL, "align": PP_ALIGN.CENTER}])
    add_rect(s10, 6.93, 1.34, 5.75, 1.24, fill=C_TEAL_LIGHT, line=C_TEAL, line_pt=0.9, rounded=True)
    add_textbox(
        s10, 7.13, 1.44, 5.35, 1.04,
        [
            {"text": "AFTER: character_offset_v1 Whole-Word Alignment", "size": 11.2, "bold": True, "color": C_TEAL, "space_after": 4},
            {"text": "Exact source character offsets ensure Partition SHAP ([MASK]), IG ([PAD]), IxG, and Random perturb identical whole words.", "size": 10.6, "color": C_NAVY, "line_spacing": 1.15},
        ],
    )

    s10.shapes.add_picture(str(figs["s10"]), Inches(0.65), Inches(2.84), width=Inches(12.03))

    add_bottom_takeaway(
        s10,
        "CONSENSUS N=283 RESULT",
        "SHAP beats random on Comprehensiveness (Δ = +0.2949) and Sufficiency (Δ = −0.2832, both p = 0.0001). Faithfulness tests model consistency—not human rationale plausibility.",
        C_TEAL,
    )

    # ==================================================================
    # SLIDE 11 (PART II) — HUMAN-RATIONALE PLAUSIBILITY
    # ==================================================================
    s11 = prs.slides.add_slide(blank)
    add_header_footer(
        s11,
        "07 · EXPLAINABILITY II — HUMAN-RATIONALE PLAUSIBILITY",
        "SHAP trails random on implicit and sarcastic rationales",
        "PART II · FINAL DETAILS",
        "part2",
        "Slide 11 / 14 Spoken",
    )

    s11.shapes.add_picture(str(figs["s11"]), Inches(0.65), Inches(1.30), width=Inches(12.03))

    # Required unambiguous bottom distinction panel (Slide 11 prompt constraint)
    add_rect(s11, 0.65, 5.56, 12.03, 1.32, fill=C_WHITE, line=C_NAVY, line_pt=0.9, rounded=True)
    add_textbox(
        s11, 0.85, 5.66, 11.63, 1.14,
        [
            {"text": "Partition SHAP demonstrates intrinsic faithfulness to BERTurk's predictions under perturbation tests (Comprehensiveness Δ = +0.2949 vs. random). However, SHAP's human-rationale plausibility is below the matched random baseline on implicit attacks (F1@1 Δ = −0.0793) and sarcastic attacks (F1@1 Δ = −0.0350). A faithful explanation of a model's behavior is not necessarily a plausible explanation of human-identified attack evidence.", "size": 10.6, "color": C_NAVY, "line_spacing": 1.22},
        ],
        v_anchor=MSO_ANCHOR.MIDDLE,
    )

    # ==================================================================
    # SLIDE 12 (PART II) — ALL-300 ERROR ANALYSIS
    # ==================================================================
    s12 = prs.slides.add_slide(blank)
    add_header_footer(
        s12,
        "08 · ERROR ANALYSIS I — FULL BENCHMARK",
        "BERTurk cuts total errors by 20, missing 89% of implicit attacks",
        "PART II · FINAL DETAILS",
        "part2",
        "Slide 12 / 14 Spoken",
    )

    s12.shapes.add_picture(str(figs["s12"]), Inches(0.65), Inches(1.42), width=Inches(12.03))

    add_bottom_takeaway(
        s12,
        "KEY INSIGHT",
        "Joined on record_id across N=300: BERTurk fixes 36 TF-IDF errors (mostly explicit) but introduces 16 new errors and commits more hard-negative false positives (21/50 vs. 16/50).",
        C_BLUE,
    )

    # ==================================================================
    # SLIDE 13 (PART II) — COMPLETED 40-CASE QUALITATIVE REVIEW
    # ==================================================================
    s13 = prs.slides.add_slide(blank)
    add_header_footer(
        s13,
        "08 · ERROR ANALYSIS II — QUALITATIVE AUDIT",
        "40-case qualitative audit exposes sarcasm & trigger failures",
        "PART II · FINAL DETAILS",
        "part2",
        "Slide 13 / 14 Spoken",
    )

    s13.shapes.add_picture(str(figs["s13"]), Inches(0.65), Inches(1.36), width=Inches(6.25))

    # Secondary verified stat cleanly placed below left chart
    add_textbox(
        s13, 0.65, 5.42, 6.25, 0.65,
        [{"text": "Audit checks: 40/40 human-gold labels defensible · 5 implicit→sarcastic auto-label corrections · Confidence: 36 high, 4 medium.", "size": 10.6, "bold": True, "color": C_TEAL, "line_spacing": 1.18}],
    )

    # Right: 4 clean unboxed representative Turkish examples (NO record_id, NO reviewer_notes)
    exs = [
        ("SARCASTIC FN (15)", C_RED, "“Çok özgünsün, kopyaladığın kişinin yazım hatalarını bile korumuşsun.”"),
        ("IMPLICIT FN (9)", C_RED, "“Sen gelene kadar buranın bir seviyesi vardı.”"),
        ("EXPLICIT FN (5)", C_NAVY, "“Özel fotoğraflarını gruba atarım bu gece benimle buluşmazsan.”"),
        ("HARD-NEG CLEAN FP (11)", C_BLUE, "“Küfürlü mesajları tek tek işaretleyip moderatöre gönderdim.”"),
    ]
    ey = 1.48
    for elbl, ecol, etxt in exs:
        add_rect(s13, 7.20, ey, 0.06, 0.96, fill=ecol, line=None)
        add_textbox(
            s13, 7.38, ey, 5.30, 0.96,
            [
                {"text": elbl, "size": 10.0, "bold": True, "color": ecol, "space_after": 3},
                {"text": etxt, "size": 11.4, "italic": True, "color": C_NAVY, "line_spacing": 1.15},
            ],
            v_anchor=MSO_ANCHOR.MIDDLE,
        )
        ey += 1.15

    add_bottom_takeaway(
        s13,
        "SAMPLING DISCLOSURE",
        "AI-assisted, reviewer-directed review over fixed category quotas (12/10/5/2/11)—inspects failure mechanisms, NOT full-benchmark error prevalence.",
        C_RED,
    )

    # ==================================================================
    # SLIDE 14 (PART II) — CONCLUSIONS & LIMITATIONS
    # ==================================================================
    s14 = prs.slides.add_slide(blank)
    add_header_footer(
        s14,
        "09 · CONCLUSIONS & LIMITATIONS",
        "Broad toxicity fine-tuning does not solve implicit Turkish hostility",
        "PART II · FINAL DETAILS",
        "part2",
        "Slide 14 / 14 Spoken",
    )

    cols_s14 = [
        ("WHAT WORKED", C_TEAL, [
            "Tier 1 broad toxicity (+0.0261) & all-300 human gold (+0.0683).",
            "High binary human agreement (κ = 0.9125; 247 rationale spans).",
            "Intrinsically faithful SHAP perturbations (+0.2949 Comprehensiveness).",
        ]),
        ("WHAT DID NOT WORK", C_RED, [
            "No demonstrated advantage on implicit (Δ = −0.0350) or sarcastic (Δ = −0.0809) attacks.",
            "SHAP fails to beat random rationales on implicit (−0.0793) & sarcastic (−0.0350).",
            "Tier 1 uncased advantage reverses on Tier 2 human gold.",
        ]),
        ("LIMITATIONS & NEXT", C_BLUE, [
            "Synthetic context-free Tier 2 (N=300); modest slice sizes (n=55/47/50).",
            "41.95% translated Jigsaw in Tier 1; checkpoint-confounded ablations.",
            "Next: collect natural Turkish multi-turn threads & train pragmatic rationales.",
        ]),
    ]
    for idx, (chead, ccol, citems) in enumerate(cols_s14):
        cx = 0.65 + idx * 4.10
        add_rect(s14, cx, 1.56, 3.82, 0.06, fill=ccol, line=None)
        paras = [{"text": chead, "size": 12.2, "bold": True, "color": ccol, "space_after": 12}]
        for it in citems:
            paras.append({"runs": [{"text": "• ", "size": 12.0, "bold": True, "color": ccol}, {"text": it, "size": 12.0, "color": C_NAVY}], "space_after": 12, "line_spacing": 1.24})
        add_textbox(s14, cx, 1.76, 3.82, 4.15, paras)

    add_bottom_takeaway(
        s14,
        "FINAL ANSWER",
        "Broad offensive-language transfer is insufficient for implicit hostility, sarcasm, or human-plausible attack explanations in Turkish.",
        C_RED,
    )

    # ==================================================================
    # APPENDIX A1 (SLIDE 15) — FINAL ABSTRACT (≤ 150 WORDS)
    # ==================================================================
    s15 = prs.slides.add_slide(blank)
    add_header_footer(
        s15,
        "GRADED APPENDIX · A1",
        "A1 · Final abstract (≤ 150 words)",
        "APPENDIX · A1",
        "appendix",
        "Appendix A1 (Page 15 / 21)",
    )

    abstract_text = (
        "Automated Turkish toxicity classifiers detect explicit abuse reliably yet struggle with indirect hostility. "
        "We test whether fine-tuning BERTurk on broad offensive-language labels improves Macro-F1 over a TF-IDF + Logistic Regression baseline on implicit and sarcastic attacks, and whether token-level SHAP explanations align with human-annotated attack cues. "
        "Using a frozen source-stratified Tier 1 corpus (84,866 records; 8,485 test) and a 300-item AI-drafted synthetic Tier 2 diagnostic benchmark independently dual-annotated and adjudicated by Turkish speakers (κ=0.9125; 247 spans across 195 toxic items), BERTurk improves Macro-F1 on Tier 1 (0.9654 vs. 0.9393; Δ=+0.0261) and all-300 human gold (0.5732 vs. 0.5049; Δ=+0.0683), concentrated in explicit attacks. "
        "However, BERTurk fails to outperform TF-IDF on implicit or sarcastic contrasts, and SHAP falls below random rationale overlap on both target slices despite strong intrinsic faithfulness. "
        "Synthetic construction limits ecological generalization."
    )
    wc = len(abstract_text.split())
    add_rect(s15, 0.75, 1.54, 11.83, 4.25, fill=C_WHITE, line=C_RULE, line_pt=1.0, rounded=True)
    add_textbox(
        s15, 1.05, 1.78, 11.23, 3.80,
        [{"text": abstract_text, "size": 14.2, "color": C_NAVY, "line_spacing": 1.38}],
        v_anchor=MSO_ANCHOR.MIDDLE,
    )
    add_textbox(s15, 0.75, 6.02, 11.83, 0.36, [{"text": f"Word count: {wc} / 150 words  ·  Covers task, two-tier data + human gold, negative core outcomes, and synthetic limitation.", "size": 10.5, "bold": True, "color": C_TEAL}])

    # ==================================================================
    # APPENDIX A2a (SLIDE 16) — COMPLETE RESULTS, CATEGORY COUNTS & XAI
    # ==================================================================
    s16 = prs.slides.add_slide(blank)
    add_header_footer(
        s16,
        "GRADED APPENDIX · A2a",
        "A2a · Full classification, category counts, and XAI results",
        "APPENDIX · A2a",
        "appendix",
        "Appendix A2a (Page 16 / 21)",
    )

    add_textbox(s16, 0.65, 1.24, 12.03, 0.24, [{"text": "CLASSIFICATION & PAIRED BOOTSTRAP RESULTS (AP = sklearn average_precision_score; B = 10,000, seed = 42)", "size": 9.2, "bold": True, "color": C_BLUE}])
    add_table(
        s16, 0.65, 1.48, 12.03, 2.75,
        ["Population / Contrast", "Model", "Acc", "Macro-F1", "Toxic Rec.", "AP / ROC-AUC", "Paired Δ & 95% CI vs. Ref."],
        [
            ["Tier 1 Test (N=8,485)", "TF-IDF Word+Char (C=10)", "0.9393", "0.9393", "0.9271", "0.9862 / 0.9851", "Reference baseline"],
            ["Tier 1 Test (N=8,485)", "BERTurk Cased", "0.9655", "0.9654", "0.9809", "0.9854 / 0.9906", "+0.0261 [+0.0207, +0.0317] p=0.0001"],
            ["Tier 1 Test (N=8,485)", "Uncased / DistilBERTurk", "0.9679 / .9583", "0.9679 / .9583", "0.9637 / .9586", "0.9935 / 0.9912 (Unc)", "+0.0025 (Unc) / −0.0072 (Distil) vs Cased"],
            ["Human Gold (N=300)", "TF-IDF / BERTurk Cased", "0.5067 / .5733", "0.5049 / .5732", "0.3436 / .4564", "0.7972 / 0.7153 (Cased)", "+0.0683 [+0.0225, +0.1144] p=0.0027"],
            ["Human Gold (N=300)", "Uncased / DistilBERTurk", "0.5067 / .5233", "0.5029 / .5200", "0.3231 / .3385", "0.7996 / 0.7242 (Unc)", "−0.0702 (Unc) / −0.0532 (Distil) vs Cased"],
            ["Sensitivity (N=292)", "TF-IDF / BERTurk Cased", "0.5000 / .5616", "0.4992 / .5606", "0.3436 / .4564", "0.8027 / 0.7107 (Cased)", "+0.0615 [+0.0148, +0.1085] p=0.0040"],
            ["Explicit vs Easy (140)", "TF-IDF / BERTurk Cased", "—", "0.7128 / .8794", "0.5914 / .8387", "—", "+0.1666 [+0.1051, +0.2327] p=0.0001"],
            ["Implicit vs Hard-Neg (152)", "TF-IDF / BERTurk Cased", "—", "0.2877 / .2527", "0.1176 / .1078", "—", "−0.0350 [−0.0997, +0.0300] p=0.8480"],
            ["Sarcastic vs Hard-Neg (97)", "TF-IDF / BERTurk Cased", "—", "0.3891 / .3082", "0.2041 / .1429", "—", "−0.0809 [−0.1707, +0.0087] p=0.9632"],
        ],
        [2.30, 2.08, 1.05, 1.25, 1.20, 1.72, 2.43],
        font_size=7.8, header_size=8.1, pad_v=0.018,
        align_cols=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.LEFT],
    )

    add_textbox(s16, 0.65, 4.44, 12.03, 0.24, [{"text": "XAI FAITHFULNESS (N=283) & FULL HUMAN-RATIONALE PLAUSIBILITY (N=195 TOXIC; 1,000 RANDOM TRIALS/ITEM)", "size": 9.1, "bold": True, "color": C_TEAL}])
    add_table(
        s16, 0.65, 4.68, 12.03, 1.65,
        ["Evaluation Stratum", "Metric", "SHAP / Method", "Baseline / Random", "Observed Δ [95% CI]", "One-Sided p"],
        [
            ["Faithfulness (N=283 / All-300)", "AOPC Comp ↑ / Suff ↓ (frac.)", "0.4132 / 0.0071 (All: .3968/.0068)", "Rand .1183/.2903 (IG .3208/.0585)", "+0.2949 [+0.2589, +0.3315] Comp", "0.0001"],
            ["Plausibility Overall (n=195)", "F1@1 / F1@2 / Token MAP", "0.2671 / 0.4350 / 0.8188", "0.2145 / 0.3653 / 0.7672", "F1@1 +0.0526 [+0.0241, +0.0823]", "0.0003"],
            ["Explicit Attacks (n=93, 62.3% dens.)", "F1@1 / F1@2 / Token MAP", "0.3987 / 0.5599 / 0.8705", "0.2238 / 0.3761 / 0.7229", "F1@1 +0.1749 [+0.1362, +0.2156]", "0.0001"],
            ["Implicit Attacks (n=55, 64.5% dens.)", "F1@1 / F1@2 / Token MAP", "0.1167 / 0.2881 / 0.6786", "0.1960 / 0.3374 / 0.7291", "F1@1 −0.0793 [−0.1195, −0.0365]", "0.9995"],
            ["Sarcastic Attacks (n=47, 86.84% dens.)", "F1@1 / F1@2 / Token MAP", "0.1826 / 0.3598 / 0.8808", "0.2175 / 0.3765 / 0.8993", "F1@1 −0.0350 [−0.0664, −0.0048]", "0.9899"],
        ],
        [2.65, 2.00, 2.28, 2.20, 2.05, 0.85],
        font_size=7.8, header_size=8.1, pad_v=0.018,
        align_cols=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.LEFT, PP_ALIGN.CENTER],
    )

    add_textbox(
        s16, 0.65, 6.46, 12.03, 0.45,
        [{"text": "Tier 2 Human-Gold Categories (N=300): Explicit 93, Implicit 55, Sarcastic 47, Easy clean 47, Hard-neg clean 45, Ambiguous 8, Harmless sarcasm 5. Overlapping flags: 195 toxic / 105 clean; 102 broad is_implicit; 49 toxic_sarcastic; 50 hard_negative_clean.", "size": 8.6, "color": C_SLATE, "line_spacing": 1.15}],
    )

    # ==================================================================
    # APPENDIX A2b (SLIDE 17) — HYPERPARAMETERS, XAI & COMPUTE
    # ==================================================================
    s17 = prs.slides.add_slide(blank)
    add_header_footer(
        s17,
        "GRADED APPENDIX · A2b",
        "A2b · Hyperparameters, XAI config, compute & TF-IDF grid",
        "APPENDIX · A2b",
        "appendix",
        "Appendix A2b (Page 17 / 21)",
    )

    add_textbox(
        s17, 0.65, 1.32, 5.85, 3.40,
        [
            {"text": "MODEL & TRAINING HYPERPARAMETERS", "size": 10.6, "bold": True, "color": C_BLUE, "space_after": 6},
            {"text": "• Frozen TF-IDF: Word (1–2) + char_wb (3–5) FeatureUnion, Turkish lowercased, min_df=2, sublinear_tf=True, L2 norm, 147,749 features; LogisticRegression (C=10.0, class_weight=None, max_iter=1000, seed=42; Dev F1=0.9387, fit 28.56s).", "size": 9.4, "color": C_NAVY, "space_after": 7, "line_spacing": 1.18},
            {"text": "• BERTurk Cased (Primary): dbmdz/bert-base-turkish-cased (rev b6e1de16983e...), 12L/768d, 110.6M params, AdamW (LR=2e-5, wd=0.01, 10% linear warmup), bs=32, max_len=128 (100% Twitter max=127), 4 epochs, seed=42; Train+Val refit (76,381 rows) in 1515.07s.", "size": 9.4, "color": C_NAVY, "space_after": 7, "line_spacing": 1.18},
            {"text": "• Ablations: BERTurk Uncased (rev 6cb8cd88..., 110.6M, do_lower_case=True) & DistilBERTurk Cased (rev 7428562b..., 68.1M, 6L), identical training recipe.", "size": 9.4, "color": C_NAVY, "line_spacing": 1.18},
        ],
    )
    add_textbox(
        s17, 6.85, 1.32, 5.83, 3.40,
        [
            {"text": "XAI, STATISTICAL PROTOCOL & COMPUTE", "size": 10.6, "bold": True, "color": C_TEAL, "space_after": 6},
            {"text": "• Alignment & Attributions: character_offset_v1 whole-word mapping. Partition SHAP (max_evals=256, [MASK]), Integrated Gradients (32 steps, [PAD], completeness error 0.1114), Input×Gradient.", "size": 9.4, "color": C_NAVY, "space_after": 7, "line_spacing": 1.18},
            {"text": "• Baselines & Inference: 20 matched random trials/item (seed=42) for faithfulness; 1,000 trials/item for human plausibility; B=10,000 paired bootstraps (seed=42), Laplace add-one p=(k+1)/(B+1), Δmin=0.020.", "size": 9.4, "color": C_NAVY, "space_after": 7, "line_spacing": 1.18},
            {"text": "• Hardware Budget: Single NVIDIA GeForce RTX 4070 Laptop GPU (8 GB VRAM). Training peak 3,639 MiB (bfloat16); XAI peak 1,002.8 MiB (115.63s total: SHAP 67.84s, IG 11.90s, IxG 2.49s, Faithfulness 17.59s).", "size": 9.4, "color": C_NAVY, "line_spacing": 1.18},
        ],
    )

    add_textbox(s17, 0.65, 4.78, 12.03, 0.25, [{"text": "TF-IDF VALIDATION GRID (TRAIN N = 63,650 / DEV N = 12,731)", "size": 9.6, "bold": True, "color": C_NAVY}])
    add_table(
        s17, 0.65, 5.06, 12.03, 1.72,
        ["Representation", "C = 0.1 Dev F1", "C = 1.0 Dev F1", "C = 10.0 Dev F1", "Frozen Selection Status"],
        [
            ["Word (1–2) TF-IDF", "0.8759 (3.70s)", "0.9121 (5.43s)", "0.9215 (8.37s)", "Component"],
            ["Char_wb (3–5) TF-IDF", "0.8968 (13.60s)", "0.9242 (13.84s)", "0.9348 (16.13s)", "Component"],
            ["Combined Word+Char FeatureUnion", "0.9111 (18.55s)", "0.9346 (18.58s)", "0.9387 (28.56s)", "SELECTED BASELINE (Test Macro-F1 = 0.9393)"],
        ],
        [3.35, 1.90, 1.90, 1.90, 2.98],
        font_size=9.0, header_size=9.1,
        align_cols=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.LEFT],
    )

    # ==================================================================
    # APPENDIX A3 (SLIDE 18) — CHANGES SINCE MID-PROJECT
    # ==================================================================
    s18 = prs.slides.add_slide(blank)
    add_header_footer(
        s18,
        "GRADED APPENDIX · A3",
        "A3 · Changes and reconciliations since the mid-project milestone",
        "APPENDIX · A3",
        "appendix",
        "Appendix A3 (Page 18 / 21)",
    )

    add_table(
        s18, 0.65, 1.38, 12.03, 5.38,
        ["Dimension", "Mid-Project Status / Early Note", "Final Verified State & Rationale"],
        [
            ["Research Question", "Original proposal question on implicit/sarcastic transfer & SHAP overlap.", "Unchanged. Tier 1 gains were never substituted for the implicit-attack question."],
            ["Tier 1 Data Accounting", "Mid-project slides cited 49,158/35,608 split & 16 quarantined pairs.", "Reconciled to frozen pipeline manifest: 84,866 total (49,163 Twitter, 35,603 Jigsaw, 100 Other) & 2 quarantined canonical keys (4 rows)."],
            ["TF-IDF Config & Val Errors", "Early slide prose noted min_df=5 / balanced & 30-error validation audit.", "Confirmed frozen baseline uses min_df=2, class_weight=None (C=10); full 300-item error audit executed in Phase 4."],
            ["Tier 2 Human Gold", "Planned 300-post pilot & dual annotation without rationale spans.", "Completed blind dual annotation + 50-row adjudication (208 fields, κ=0.9125), target labels & 247 human spans on all 195 toxic rows."],
            ["XAI Alignment & Plausibility", "Previewed SHAP; original code split Turkish ## tokens imperfectly.", "Fixed via character_offset_v1; ran faithfulness (N=283/300) AND human-rationale plausibility (N=195 vs. 1,000 random trials)."],
            ["Ablations", "Planned cased vs. uncased vs. DistilBERTurk experiments.", "Executed all 3 on Tier 1+2; uncovered domain ranking reversal and documented uncased checkpoint/diacritic confounder."],
            ["40-Case Error Review", "Early final draft listed qualitative review as pending.", "Completed AI-assisted, reviewer-directed review (40/40 defensible, 5 implicit→sarcastic fixes, 4 medium-conf retained)."],
        ],
        [2.35, 3.80, 5.88],
        font_size=8.8, header_size=9.2,
    )

    # ==================================================================
    # APPENDIX A4 (SLIDE 19) — DEDICATED REFERENCES & DATASET URLS PAGE
    # ==================================================================
    s19 = prs.slides.add_slide(blank)
    add_header_footer(
        s19,
        "GRADED APPENDIX · A4",
        "A4 · Literature references and primary dataset sources",
        "APPENDIX · A4",
        "appendix",
        "Appendix A4 (Page 19 / 21)",
    )

    add_textbox(
        s19, 0.65, 1.32, 12.03, 3.40,
        [
            {"text": "PRIMARY LITERATURE REFERENCES", "size": 10.8, "bold": True, "color": C_BLUE, "space_after": 8},
            {"text": "1. Çöltekin, Ç. (2020). A Corpus of Turkish Offensive Language on Social Media. Proc. LREC 2020, 6174–6184. ACL Anthology: 2020.lrec-1.758.", "size": 10.4, "color": C_NAVY, "space_after": 8, "line_spacing": 1.18},
            {"text": "2. Salles, I., Vargas, F., & Benevenuto, F. (2025). HateBRXplain: A Benchmark Dataset with Human-Annotated Rationales for Explainable Hate Speech Detection in Brazilian Portuguese. Proc. COLING 2025, 6659–6669.", "size": 10.4, "color": C_NAVY, "space_after": 8, "line_spacing": 1.18},
            {"text": "3. Schweter, S. (2020). BERTurk — BERT models for Turkish (Version 1.0.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.3770924.", "size": 10.4, "color": C_NAVY, "space_after": 8, "line_spacing": 1.18},
            {"text": "4. Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. Advances in Neural Information Processing Systems (NeurIPS) 30.", "size": 10.4, "color": C_NAVY, "space_after": 8, "line_spacing": 1.18},
            {"text": "5. DeYoung, J., Jain, S., Rajani, N. F., Lehman, E., Xiong, C., Socher, R., & Wallace, B. C. (2020). ERASER: A Benchmark to Evaluate Rationalized NLP Models. Proc. ACL 2020, 4443–4458.", "size": 10.4, "color": C_NAVY, "space_after": 8, "line_spacing": 1.18},
            {"text": "6. Sundararajan, M., Taly, A., & Yan, Q. (2017). Axiomatic Attribution for Deep Networks. Proc. ICML 2017, PMLR 70, 3319–3328.", "size": 10.4, "color": C_NAVY, "line_spacing": 1.18},
        ],
    )

    add_rect(s19, 0.65, 4.86, 12.03, 0.015, fill=C_RULE, line=None)
    add_textbox(
        s19, 0.65, 5.00, 12.03, 1.85,
        [
            {"text": "PUBLIC SOURCE DATASETS & LICENSES", "size": 10.8, "bold": True, "color": C_TEAL, "space_after": 8},
            {"text": "7. Overfit-GM Turkish Toxic Language (77,800 raw records) — License: Apache-2.0", "size": 10.5, "bold": True, "color": C_NAVY, "space_after": 2},
            {"text": "https://huggingface.co/datasets/Overfit-GM/turkish-toxic-language", "size": 10.4, "bold": True, "color": C_BLUE, "space_after": 10},
            {"text": "8. Kaggle 6-Class Turkish Tweets (Sarıteke, İ. / smailsariteke, 9,999 raw records) — License: ODbL (Open Database License)", "size": 10.5, "bold": True, "color": C_NAVY, "space_after": 2},
            {"text": "https://www.kaggle.com/datasets/smailsariteke/trke-tweetlerin-6-snfa-gre-etiketlenmesi", "size": 10.4, "bold": True, "color": C_BLUE},
        ],
    )

    # ==================================================================
    # APPENDIX A5 (SLIDE 20) — DEDICATED REPRODUCIBILITY PAGE
    # ==================================================================
    s20 = prs.slides.add_slide(blank)
    add_header_footer(
        s20,
        "GRADED APPENDIX · A5",
        "A5 · Single-command reproducibility, seeds, and environment",
        "APPENDIX · A5",
        "appendix",
        "Appendix A5 (Page 20 / 21)",
    )

    add_textbox(
        s20, 0.65, 1.32, 12.03, 0.72,
        [
            {"text": "Repository:  https://github.com/Haruncakir/toxicity-turkish", "size": 11.5, "bold": True, "color": C_BLUE, "space_after": 6},
            {"text": "Reproduce frozen evaluation outputs and aggregate qualitative review (no model retraining).", "size": 11.8, "bold": True, "color": C_NAVY},
        ],
    )

    cmd_box = add_rect(s20, 0.65, 2.16, 12.03, 0.96, fill=C_NAVY, line=None, rounded=True)
    cmd_box.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    cmd_box.text_frame.word_wrap = True
    cmd_box.text_frame.margin_left = Inches(0.22)
    cmd_box.text_frame.margin_right = Inches(0.22)
    p_cmd = cmd_box.text_frame.paragraphs[0]
    p_cmd.alignment = PP_ALIGN.LEFT
    r_cmd = p_cmd.add_run()
    r_cmd.text = "uv run python scripts/verify_gpu_results.py && uv run python scripts/run_phase4_human_gold_eval.py && uv run python scripts/summarize_error_review.py"
    r_cmd.font.name = FONT_MONO
    r_cmd.font.size = Pt(10.2)
    r_cmd.font.color.rgb = C_WHITE

    add_textbox(
        s20, 0.65, 3.36, 5.80, 3.35,
        [
            {"text": "EVALUATION REPRODUCTION VS. RETRAINING", "size": 10.8, "bold": True, "color": C_TEAL, "space_after": 8},
            {"text": "• Single command above verifies Tier 2 lockfiles, predictions, XAI attributions, and ablation artifacts, then deterministically recomputes human-gold tables, paired bootstraps, SHAP plausibility, and the 40-case qualitative summary.", "size": 10.2, "color": C_NAVY, "space_after": 10, "line_spacing": 1.24},
            {"text": "• Full model retraining requires running the upstream data acquisition, preprocessing, training, and inference pipeline (download_raw_data.py, run_prepare_data.py, run_tfidf_baseline.py, run_berturk.py, run_tier2_*.py, run_tier2_xai.py, and run_ablations.py).", "size": 10.2, "color": C_SLATE, "line_spacing": 1.24},
        ],
    )

    add_textbox(
        s20, 6.85, 3.36, 5.83, 3.35,
        [
            {"text": "PINNED STACK (uv.lock), SEEDS & ARTIFACT LOCKS", "size": 10.8, "bold": True, "color": C_BLUE, "space_after": 8},
            {"text": "• Runtime & Libraries: Python 3.11.18, PyTorch 2.6.0+cu124, Transformers 5.22.2 (initial Tier 1 train recorded 4.49.0), SHAP 0.51.0, scikit-learn 1.9.1, NumPy 2.4.6, pandas 3.1.1.", "size": 10.2, "color": C_NAVY, "space_after": 8, "line_spacing": 1.24},
            {"text": "• Deterministic Seeds: Global seed = 42 across Tier 1 splitting, baseline/BERTurk training, 10,000 paired bootstraps, and 20 / 1,000 XAI random trials; blind annotation permutation seeds 101 & 202.", "size": 10.2, "color": C_NAVY, "space_after": 8, "line_spacing": 1.24},
            {"text": "• SHA-256 Locks & Git Hygiene: Tier 1 test (1c5408ba…), Tier 2 locked (ad8af14a…), Human gold (f8ebafe8…); raw data/ and model checkpoints are excluded from Git.", "size": 10.2, "color": C_SLATE, "line_spacing": 1.24},
        ],
    )

    # ==================================================================
    # APPENDIX A6 (SLIDE 21) — CONTRIBUTIONS & AI-TOOL DISCLOSURE
    # ==================================================================
    s21 = prs.slides.add_slide(blank)
    add_header_footer(
        s21,
        "GRADED APPENDIX · A6",
        "A6 · Team contributions and AI-use disclosure",
        "APPENDIX · A6",
        "appendix",
        "Appendix A6 (Page 21 / 21)",
    )

    add_table(
        s21, 0.65, 1.38, 12.03, 2.95,
        ["Team Member", "Course / Role", "Primary Responsibilities & Verified Contributions"],
        [
            ["Ahmet Furkan Hazar", "CSE 654 · Research Lead", "Formulated proposal RQ & negative-result rules, pre-registered Δmin=0.020 bootstrap gate, human annotation protocol, and led Tier 1 vs. Tier 2 ablation analysis."],
            ["Ahmet Harun Çakır", "CSE 654 · Data / XAI / Eval", "Built Tier 1 İ/I pipeline, repaired WordPiece ## alignment (character_offset_v1), ran local RTX 4070 XAI/Tier 2 evaluations, human-gold verification & statistical scripts."],
            ["Orhun Gökdemir", "CSE 654 · Data Acquisition", "Acquired Overfit-GM & Kaggle source datasets, authored dataset inventory & label consistency audits, and supported Tier 2 candidate data preparation."],
            ["Burak Kurtaran", "CSE 484 · Modeling / Engineering", "Implemented TF-IDF baseline search grid, BERTurk fine-tuning pipeline with dynamic padding collation, evaluation utilities, and handoff packaging."],
        ],
        [2.35, 2.35, 7.33],
        font_size=9.2, header_size=9.4,
    )

    add_textbox(
        s21, 0.65, 4.66, 5.85, 2.10,
        [
            {"text": "AI USAGE — SYNTHETIC DATA & QUALITATIVE REVIEW", "size": 10.4, "bold": True, "color": C_BLUE, "space_after": 6},
            {"text": "• Tier 2 Texts: LLMs (ChatGPT) drafted the 300 diagnostic utterances; two Turkish speakers independently dual-annotated all binary labels, targets, categories, and 247 rationale spans and adjudicated all 50 disagreements.\n• 40-Case Error Review: Conducted as AI-assisted, reviewer-directed qualitative review (5 auto-taxonomy categories corrected by reviewer).", "size": 9.4, "color": C_NAVY, "line_spacing": 1.22},
        ],
    )
    add_textbox(
        s21, 6.83, 4.66, 5.85, 2.10,
        [
            {"text": "ENGINEERING ASSISTANCE & NUMERICAL INTEGRITY", "size": 10.4, "bold": True, "color": C_TEAL, "space_after": 6},
            {"text": "• Coding Assistance (Antigravity): Used for engineering refactoring, unit test scaffolding, verification scripts, and slide assembly.\n• Strict Grounding: Zero metrics, statistical tests, or confidence intervals were fabricated by an LLM; every number in this presentation is verified directly from frozen code outputs and JSON/CSV artifacts.", "size": 9.4, "color": C_NAVY, "line_spacing": 1.22},
        ],
    )

    pptx_path = OUT_DIR / "Team07_Final.pptx"
    prs.save(pptx_path)
    return pptx_path, OUT_DIR / "Team07_Final.pdf"


def main() -> None:
    data = {
        "verified": load_json("reports/final/verified_results.json"),
        "hg_metrics": load_json("reports/human_gold/model_metrics.json"),
        "hg_slices": load_json("reports/human_gold/slice_metrics.json"),
        "hg_boot": load_json("reports/human_gold/paired_bootstrap.json"),
        "xai_faith": load_json("reports/tier2/xai/faithfulness_summary.json"),
        "xai_plaus": load_json("reports/human_gold/shap_plausibility.json"),
        "err300": load_json("reports/human_gold/error_comparison.json"),
        "qual40": load_json("reports/human_gold/qualitative_error_review_summary.json"),
    }
    figs = generate_figures(data)
    pptx_path, _ = build_deck(data, figs)
    print(f"Generated {len(figs)} clean figures in {FIG_DIR}")
    print(f"Saved redesigned PPTX to {pptx_path}")


if __name__ == "__main__":
    main()
