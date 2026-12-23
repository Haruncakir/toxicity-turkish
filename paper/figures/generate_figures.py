"""Generate publication-ready IEEE figures for Team 07 research paper from frozen JSON artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = Path(__file__).resolve().parent

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8.0,
        "axes.titlesize": 8.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 6.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    }
)

BLUE = "#0072B2"
ORANGE = "#D55E00"
TEAL = "#009E73"
PURPLE = "#CC79A7"
SLATE = "#4D5560"
LIGHT_BG = "#F6F8FA"


def load_json(rel_path: str) -> dict | list:
    return json.loads((ROOT / rel_path).read_text(encoding="utf-8"))


def make_fig1_pipeline() -> None:
    """Two-Tier Research Design, Verification, and XAI Pipeline Diagram."""
    manifest = load_json("data/processed/manifest.json")
    hg_int = load_json("reports/human_gold/human_gold_integrity.json")
    vr = load_json("reports/final/verified_results.json")

    t1_train = manifest["partitions"]["train"]["count"]
    t1_val = manifest["partitions"]["val"]["count"]
    t1_test = manifest["partitions"]["test"]["count"]
    t1_total = t1_train + t1_val + t1_test
    n_t2 = vr["datasets"]["tier2"]["slice_counts"]["total_records"]
    n_tox = hg_int["distributions"]["label_binary"]["1"]
    n_cln = hg_int["distributions"]["label_binary"]["0"]

    fig, ax = plt.subplots(figsize=(7.16, 2.65))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 36)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#FFFFFF", ec=BLUE, title_c=BLUE, lw=1.05):
        rect = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.3,rounding_size=0.7",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2,
            y + h - 1.5,
            title,
            ha="center",
            va="top",
            fontsize=6.7,
            fontweight="bold",
            color=title_c,
        )
        ax.text(
            x + w / 2,
            y + (h - 2.6) / 2 + 0.3,
            body,
            ha="center",
            va="center",
            fontsize=5.65,
            color="#1F242B",
            linespacing=1.32,
        )

    def arrow(x1, y1, x2, y2, color="#4A5568"):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={"arrowstyle": "-|>,head_width=0.28,head_length=0.45", "color": color, "lw": 0.95},
        )

    # Top row: 4 evenly spaced boxes with 2.4 unit gaps (widths: 21.5, 23.0, 22.0, 22.0)
    box(
        0.8,
        21.0,
        21.5,
        13.2,
        "1. Public Corpora",
        "Overfit-GM (77,800; HF)\n+ Kaggle Tweets (9,999)\nRaw total: 87,799",
        fc=LIGHT_BG,
        ec=SLATE,
        title_c="#1F242B",
    )
    box(
        25.3,
        21.0,
        23.5,
        13.2,
        "2. Policy 4/5 Filtering",
        f"NFC + space norm + Tr-lower\n-2,430 dups, -501 scam, -2 keys\nClean union: {t1_total:,}",
        fc=LIGHT_BG,
        ec=SLATE,
        title_c="#1F242B",
    )
    box(
        51.8,
        21.0,
        22.0,
        13.2,
        "3. Stratified Splits",
        f"Train {t1_train:,} / Val {t1_val:,}\nFrozen Test: {t1_test:,}\n(57.9% Twitter, 42.0% Jigsaw)",
        fc="#EEF5FB",
        ec=BLUE,
        title_c=BLUE,
    )
    box(
        76.8,
        21.0,
        22.4,
        13.2,
        "4. Tier 1 Classifiers",
        "TF-IDF (W+C) + LR (C=10)\nBERTurk Cased (110.6M)\nAblations: Uncased, Distil",
        fc="#EEF5FB",
        ec=BLUE,
        title_c=BLUE,
    )

    arrow(22.7, 27.6, 24.9, 27.6)
    arrow(49.2, 27.6, 51.4, 27.6)
    arrow(74.2, 27.6, 76.4, 27.6)

    # Bottom row: 3 wide boxes with 3.2 unit gaps
    box(
        0.8,
        1.5,
        29.2,
        13.6,
        "5. Tier 2 Benchmark",
        f"N={n_t2} synthetic items (5-14 words)\nBlind double-annotated (k=0.9125)\n{n_tox} toxic (247 spans), {n_cln} clean",
        fc="#FFF6F0",
        ec=ORANGE,
        title_c=ORANGE,
    )
    box(
        33.4,
        1.5,
        31.8,
        13.6,
        "6. Paired Bootstrap Audit",
        "Subgroups: Explicit vs. Implicit vs. Sarc.\n10,000 paired bootstraps (seed=42)\nPractical gate: 95% CI_low >= 0.020",
        fc="#FFF6F0",
        ec=ORANGE,
        title_c=ORANGE,
    )
    box(
        68.6,
        1.5,
        30.6,
        13.6,
        "7. Offset-Aligned XAI Audit",
        "character_offset_v1 (SHAP, IG, IxG)\nFaithfulness: Comp & Suff ([MASK])\nPlausibility: Token MAP, F1@k vs. Rand",
        fc="#EFFAF5",
        ec=TEAL,
        title_c=TEAL,
    )

    arrow(30.4, 8.3, 33.0, 8.3)
    arrow(65.6, 8.3, 68.2, 8.3)

    # Cross-tier arrows in clean middle channel (y=15.4 to 20.6)
    ax.annotate(
        "",
        xy=(50.0, 15.5),
        xytext=(83.5, 20.6),
        arrowprops={
            "arrowstyle": "-|>,head_width=0.28,head_length=0.45",
            "color": BLUE,
            "lw": 0.95,
            "linestyle": "--",
            "connectionstyle": "arc3,rad=-0.08",
        },
    )
    ax.annotate(
        "",
        xy=(88.0, 15.5),
        xytext=(88.0, 20.6),
        arrowprops={"arrowstyle": "-|>,head_width=0.28,head_length=0.45", "color": TEAL, "lw": 0.95},
    )
    ax.text(66.5, 18.0, "Zero-shot evaluation & XAI", fontsize=6.1, color=BLUE, style="italic", ha="center")

    fig.savefig(FIG_DIR / "fig1_pipeline_architecture.png")
    plt.close(fig)


def make_fig2_tier1_vs_tier2() -> None:
    """Two-panel comparison: (a) Tier 1 vs Tier 2 Macro-F1, (b) Paired Bootstrap Delta Macro-F1."""
    vr = load_json("reports/final/verified_results.json")
    t1_pb = load_json("reports/berturk/paired_bootstrap.json")
    hg_mm = load_json("reports/human_gold/model_metrics.json")
    hg_pb = load_json("reports/human_gold/paired_bootstrap.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.75), gridspec_kw={"width_ratios": [1.0, 1.32]})

    # Panel (a)
    models = ["TF-IDF\n(W+C)", "BERTurk\nCased", "BERTurk\nUncased", "Distil-\nBERTurk"]
    t1_scores = [
        vr["tier1_classification"]["tfidf_combined_c10"]["overall_recomputed_csv"]["macro_f1"],
        vr["tier1_classification"]["berturk_cased"]["overall_recomputed_csv"]["macro_f1"],
        vr["tier1_classification"]["berturk_uncased"]["overall_recomputed_csv"]["macro_f1"],
        vr["tier1_classification"]["distilberturk_cased"]["overall_recomputed_csv"]["macro_f1"],
    ]
    t2_scores = [
        hg_mm["overall_all_300"]["tfidf_combined"]["macro_f1"],
        hg_mm["overall_all_300"]["berturk_cased"]["macro_f1"],
        hg_mm["overall_all_300"]["berturk_uncased"]["macro_f1"],
        hg_mm["overall_all_300"]["distilberturk_cased"]["macro_f1"],
    ]

    x = np.arange(len(models))
    w = 0.36
    b1 = ax1.bar(x - w / 2, t1_scores, width=w, color=BLUE, label="Tier 1 Test (N=8,485)")
    b2 = ax1.bar(x + w / 2, t2_scores, width=w, color=ORANGE, label="Tier 2 Gold (N=300)")

    for bar in b1:
        val = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=6.4, color=BLUE)
    for bar in b2:
        val = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=6.4, color=ORANGE)

    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=7.2)
    ax1.set_ylim(0.0, 1.34)
    ax1.set_ylabel("Macro-F1")
    ax1.set_title("(a) Aggregate Generalization Drop", pad=6)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper center", ncol=1, frameon=True, framealpha=0.94, fontsize=6.7)

    # Panel (b)
    comparisons = [
        ("T1 Overall (N=8,485)", t1_pb["overall"]["observed_delta"], t1_pb["overall"]["ci_lower"], t1_pb["overall"]["ci_upper"], True),
        ("T1 Native Twitter (N=4,916)", t1_pb["slices"]["native_twitter"]["observed_delta"], t1_pb["slices"]["native_twitter"]["ci_lower"], t1_pb["slices"]["native_twitter"]["ci_upper"], False),
        ("T1 Jigsaw (N=3,560)", t1_pb["slices"]["jigsaw"]["observed_delta"], t1_pb["slices"]["jigsaw"]["ci_lower"], t1_pb["slices"]["jigsaw"]["ci_upper"], True),
        ("T2 All-300 (N=300)", hg_pb["berturk_cased_vs_tfidf"]["all_300"]["observed_delta"], hg_pb["berturk_cased_vs_tfidf"]["all_300"]["ci_lower"], hg_pb["berturk_cased_vs_tfidf"]["all_300"]["ci_upper"], True),
        ("T2 Sensitivity (N=292)", hg_pb["berturk_cased_vs_tfidf"]["sensitivity_excluding_ambiguous_or_low"]["observed_delta"], hg_pb["berturk_cased_vs_tfidf"]["sensitivity_excluding_ambiguous_or_low"]["ci_lower"], hg_pb["berturk_cased_vs_tfidf"]["sensitivity_excluding_ambiguous_or_low"]["ci_upper"], False),
        ("T2 Explicit vs. Easy (N=140)", hg_pb["berturk_cased_vs_tfidf"]["human_explicit_vs_easy_clean"]["observed_delta"], hg_pb["berturk_cased_vs_tfidf"]["human_explicit_vs_easy_clean"]["ci_lower"], hg_pb["berturk_cased_vs_tfidf"]["human_explicit_vs_easy_clean"]["ci_upper"], True),
        ("T2 Implicit vs. Hard Neg (N=152)", hg_pb["berturk_cased_vs_tfidf"]["human_implicit_vs_hard_negative"]["observed_delta"], hg_pb["berturk_cased_vs_tfidf"]["human_implicit_vs_hard_negative"]["ci_lower"], hg_pb["berturk_cased_vs_tfidf"]["human_implicit_vs_hard_negative"]["ci_upper"], False),
        ("T2 Sarcastic vs. Hard Neg (N=97)", hg_pb["berturk_cased_vs_tfidf"]["human_sarcastic_attacks_vs_hard_negative"]["observed_delta"], hg_pb["berturk_cased_vs_tfidf"]["human_sarcastic_attacks_vs_hard_negative"]["ci_lower"], hg_pb["berturk_cased_vs_tfidf"]["human_sarcastic_attacks_vs_hard_negative"]["ci_upper"], False),
    ]

    y = np.arange(len(comparisons))[::-1]
    ax2.axvline(0.0, color="#2D3748", linewidth=0.9, linestyle="-")
    ax2.axvline(0.020, color=TEAL, linewidth=0.9, linestyle="--", label=r"$\Delta_{\min}=+0.020$")

    for idx, (label, d, lo, hi, passed) in zip(y, comparisons):
        col = TEAL if passed else (ORANGE if lo < 0 else BLUE)
        ax2.errorbar(
            d,
            idx,
            xerr=[[d - lo], [hi - d]],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=1.4,
            capsize=2.8,
            markersize=4.6,
        )
        ax2.text(hi + 0.008, idx, f"{d:+.3f}", va="center", ha="left", fontsize=6.6, color=col, fontweight="bold")

    ax2.set_yticks(y)
    ax2.set_yticklabels([c[0] for c in comparisons], fontsize=7.0)
    ax2.set_xlim(-0.20, 0.36)
    ax2.set_xlabel(r"$\Delta$ Macro-F1 (BERTurk Cased $-$ TF-IDF, 95% CI)")
    ax2.set_title(r"(b) Paired Bootstrap Contrast ($\Delta_{\min}=0.020$)", pad=6)
    ax2.grid(axis="x", linestyle=":", alpha=0.45)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=6.7)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIG_DIR / "fig2_tier1_vs_tier2_macro_f1.png")
    plt.close(fig)


def make_fig3_xai_dissociation() -> None:
    """Two-panel XAI figure: (a) Intrinsic Faithfulness vs Random, (b) Human-Rationale Plausibility Deltas."""
    fs = load_json("reports/tier2/xai/faithfulness_summary.json")
    sp = load_json("reports/human_gold/shap_plausibility.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.85), gridspec_kw={"width_ratios": [1.0, 1.18]})

    # Panel (a)
    ov = fs["overall_summaries"]
    m_keys = ["partition_shap", "integrated_gradients", "input_x_gradient", "random_baseline"]
    m_labels = ["Partition\nSHAP", "Integrated\nGradients", "Input ×\nGradient", "Matched\nRandom"]
    comp = [ov[k]["aopc_comprehensiveness_frac"] for k in m_keys]
    suff = [ov[k]["aopc_sufficiency_frac"] for k in m_keys]

    x = np.arange(len(m_keys))
    w = 0.36
    b1 = ax1.bar(x - w / 2, comp, width=w, color=BLUE, label=r"Comprehensiveness ($\uparrow$)")
    b2 = ax1.bar(x + w / 2, suff, width=w, color=PURPLE, label=r"Sufficiency ($\downarrow$)")

    for bar in b1:
        v = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.010, f"{v:.3f}", ha="center", va="bottom", fontsize=6.2, color=BLUE)
    for bar in b2:
        v = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2 + 0.03, v + 0.010, f"{v:.3f}", ha="center", va="bottom", fontsize=6.2, color="#8A3B6A")

    ax1.set_xticks(x)
    ax1.set_xticklabels(m_labels, fontsize=7.2)
    ax1.set_ylim(0.0, 0.53)
    ax1.set_ylabel("Fractional AOPC (N=300)")
    ax1.set_title("(a) Intrinsic Perturbation Faithfulness", pad=6)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.7)

    # Panel (b)
    prim = sp["primary_positive_only"]
    groups = [
        ("explicit_attack", "Explicit (n=93)", TEAL),
        ("implicit_attack", "Implicit (n=55)", ORANGE),
        ("sarcastic_attack", "Sarcastic (n=47)", BLUE),
    ]
    metrics = [
        ("Token MAP", lambda g: g["token_map"]),
        ("F1@1", lambda g: g["by_k"]["fixed_k_1"]["f1"]),
        ("F1@2", lambda g: g["by_k"]["fixed_k_2"]["f1"]),
    ]

    ax2.axvline(0.0, color="#2D3748", linewidth=0.9)
    y_positions = []
    y_labels = []
    pos = 0
    for m_name, extractor in metrics:
        for g_key, g_label, col in reversed(groups):
            stat = extractor(prim[g_key])
            d = stat["diff"]
            lo = stat["ci_lower"]
            hi = stat["ci_upper"]
            ax2.errorbar(
                d,
                pos,
                xerr=[[d - lo], [hi - d]],
                fmt="o",
                color=col,
                ecolor=col,
                elinewidth=1.4,
                capsize=2.6,
                markersize=4.4,
            )
            ax2.text(
                hi + 0.008 if d >= 0 else lo - 0.008,
                pos,
                f"{d:+.3f}",
                va="center",
                ha="left" if d >= 0 else "right",
                fontsize=6.4,
                color=col,
                fontweight="bold",
            )
            y_positions.append(pos)
            y_labels.append(f"{m_name}: {g_label.split(' ')[0]}")
            pos += 1
        pos += 0.55

    ax2.axhline(2.75, color="#CBD5E0", linestyle=":", linewidth=0.8)
    ax2.axhline(6.30, color="#CBD5E0", linestyle=":", linewidth=0.8)

    ax2.set_yticks(y_positions)
    ax2.set_yticklabels(y_labels, fontsize=7.0)
    ax2.set_xlim(-0.20, 0.305)
    ax2.set_ylim(-0.6, 11.4)
    ax2.set_xlabel(r"$\Delta$ Plausibility (Partition SHAP $-$ Random, 95% CI)")
    ax2.set_title("(b) Human-Rationale Plausibility (N=195 Toxic)", pad=6)
    ax2.grid(axis="x", linestyle=":", alpha=0.45)

    handles = [mpatches.Patch(color=col, label=lbl) for _, lbl, col in groups]
    ax2.legend(handles=handles, loc="upper center", ncol=3, frameon=True, framealpha=0.95, fontsize=6.4, columnspacing=0.9, handlelength=1.1)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIG_DIR / "fig4_xai_faithfulness_vs_plausibility.png")
    plt.close(fig)


def make_fig4_subgroup_diagnostic() -> None:
    """Single-column figure: Subgroup Toxic Recall and Hard-Negative False Positive Rate."""
    sm = load_json("reports/human_gold/slice_metrics.json")["single_class_subsets"]

    model_keys = ["tfidf_combined", "berturk_cased", "berturk_uncased", "distilberturk_cased"]
    model_names = ["TF-IDF (W+C)", "BERTurk Cased", "BERTurk Uncased", "DistilBERTurk"]
    model_colors = [SLATE, BLUE, TEAL, PURPLE]

    slices = [
        ("explicit_attacks", "Explicit\nRecall\n(n=93)", "detection_recall"),
        ("toxic_implicit_attacks", "Implicit\nRecall\n(n=102)", "detection_recall"),
        ("toxic_sarcastic", "Sarcastic\nRecall\n(n=49)", "detection_recall"),
        ("hard_negative_clean", "Hard-Neg\nFPR\n(n=50)", "false_positive_rate"),
    ]

    fig, ax = plt.subplots(figsize=(3.50, 2.75))
    x = np.arange(len(slices))
    w = 0.20

    for i, (m_key, m_name, col) in enumerate(zip(model_keys, model_names, model_colors)):
        vals = [sm[s_key]["models"][m_key][metric_key] for s_key, _, metric_key in slices]
        offset = (i - 1.5) * w
        bars = ax.bar(x + offset, vals, width=w, color=col, label=m_name)
        if m_key in ("tfidf_combined", "berturk_cased"):
            for idx_b, bar in enumerate(bars):
                v = bar.get_height()
                y_bump = 0.036 if (idx_b == 1 and m_key == "tfidf_combined") else 0.014
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + y_bump,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=5.9,
                    color=col,
                    fontweight="bold",
                )

    ax.axvline(2.5, color="#CBD5E0", linestyle="--", linewidth=0.9)
    ax.text(1.0, 0.96, r"Toxic Recall ($\uparrow$ better)", ha="center", va="top", fontsize=6.9, color="#2D3748", style="italic")
    ax.text(3.0, 0.96, r"Clean FPR ($\downarrow$)", ha="center", va="top", fontsize=6.9, color="#2D3748", style="italic")

    ax.set_xticks(x)
    ax.set_xticklabels([s[1] for s in slices], fontsize=7.0)
    ax.set_ylim(0.0, 1.03)
    ax.set_ylabel("Rate")
    ax.set_title("Tier 2 Diagnostic Failure Profile", pad=28)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True, framealpha=0.95, fontsize=6.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_subgroup_recall_fpr.png")
    plt.close(fig)


def main() -> None:
    make_fig1_pipeline()
    make_fig2_tier1_vs_tier2()
    make_fig3_xai_dissociation()
    make_fig4_subgroup_diagnostic()
    print("Generated 4 figures in", FIG_DIR)


if __name__ == "__main__":
    main()
