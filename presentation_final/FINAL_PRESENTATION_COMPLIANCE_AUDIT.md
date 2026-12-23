# Team 07 — Final Presentation Compliance & Redesign Audit

**Project:** Explainable Turkish Implicit Toxicity Detection (Team 07 – TOXICITY)  
**Target Deliverables:** `presentation_final/Team07_Final.pdf` & `presentation_final/Team07_Final.pptx`  
**Audited Sources:**
1. Official Assignment Specification: `NLP_Final_Presentation_Assignment_2026Fall.pdf` (CSE 484 / CSE 654, 2 pages)
2. Original Mid-Project Deliverable: `Team07_MidProject.pdf` (14 pages: 10 talk slides + 4 Project Card appendix slides)
3. Existing Root Final Presentation: `Team07_Final.pdf` (22 pages: 14 talk slides + 8 appendix slides `A1`–`A6`)
4. Repository Ground-Truth Artifacts: `docs/phase4_*.md`, `reports/final/verified_results.json`, `reports/human_gold/*.json`, `reports/tier2/xai/faithfulness_summary.json`

---

## 1. Executive Verdict

**Does the root `Team07_Final.pdf` satisfy the assignment, the two-part requirement, and conference-grade oral presentation standards? NO.**

In addition to structural/scientific gaps in the original root `Team07_Final.pdf` (no Part I / Part II division, outdated *"pending qualitative review"* claim on Slide 13, non-verbatim Slide 1 RQ, omitted mid-project discoveries/roadmap), an oral presentation review identified excessive visual density (dense boxed cards resembling report pages rather than projector slides). The redesigned deck in `presentation_final/` preserves every verified scientific invariant while simplifying visual hierarchy across **14 spoken slides** and **7 cleanly separated graded appendix pages (`A1`–`A6`, 21 pages total)**.

---

## 2. Requirement / Compliance / Evidence / Action Matrix

| Requirement | Source | Original Root `Team07_Final.pdf` | Redesigned Action in `presentation_final/Team07_Final.pdf` |
|---|---|---|---|
| **Two-part structure (`Part I: Mid-Project`, `Part II: Final Details`)** | Two-part presentation instruction | **Non-Compliant** — single final narrative; mid-project only on Appendix A3 (p. 19). | Visibly labeled badges on every spoken slide: shared Title/RQ on Slide 1, `PART I · MID-PROJECT` (Slides 2–5), and `PART II · FINAL DETAILS` (Slides 6–14). |
| **14 spoken slides ≤ 15 speaking-slide ceiling** | Assignment p. 1 | **Compliant** (14 spoken slides). | Preserved **14 spoken slides** (Slides 1–14) engineered for a 15-minute oral talk (~25–45 explanatory words per content slide, one dominant visual per slide). |
| **Oral visual simplification & hierarchy** | Conference oral design rework | **Dense / Report-like** — heavy multi-box grids, duplicate charts + tables, long prose paragraphs. | Replaced nested/heavy card walls with clean light canvas (`#FAFBFD`), direct value annotations on charts, concise labels, minimal hairlines, and large projector-readable fonts. Secondary category counts, MAP/F1@2 metrics, and TF-IDF grid moved cleanly to `A2a`/`A2b`. |
| **Title slide exact RQ, "NO" answer & Team/Lead** | Assignment p. 1 & `Team07_Proposal.pdf` | **Partial** — RQ paraphrased. | Restored **exact verbatim** proposal RQ, focal `NO` verdict noting aggregate improvements are concentrated in explicit attacks and no BERTurk advantage is demonstrated on implicit/sarcastic comparisons, Team 07 & Research Lead (`Ahmet Furkan Hazar`), and Part I → II map. |
| **Scientific precision on negative & XAI claims** | Scientific review gates | **Imprecise in drafts** — risked absolute explicit claims or conflating faithfulness with plausibility. | Slide 8 explicitly states aggregate improvements are concentrated in explicit attacks, CIs on implicit (`Δ=−0.0350`) and sarcastic (`Δ=−0.0809`) include zero, and warns not to interpret this as equivalence or TF-IDF superiority. Slide 11 unambiguously states Partition SHAP demonstrates intrinsic faithfulness (`+0.2949` Comp) while failing to beat random rationales on implicit (`−0.0793`) and sarcastic (`−0.0350`) human spans. |
| **Research Lead presentation of Ablations** | Assignment p. 1–2 | **Compliant** (p. 11). | Slide 9 displays `RESEARCH LEAD: AHMET FURKAN HAZAR` alongside clean aligned horizontal bars showing Tier 1 → Tier 2 ranking reversal (`Uncased 0.9679→0.5029`, `Cased 0.9654→0.5732`) plus concise checkpoint/diacritic confounder note. |
| **Up-to-date 40-case Qualitative Error Review** | Phase 4 final artifacts | **Outdated** (p. 13 listed review as pending). | Slide 13 presents the completed AI-assisted, reviewer-directed review (`15 sarcastic FN`, `9 implicit FN`, `5 explicit FN`, `11 hard-neg FP`, `5` implicit→sarcastic fixes, `40/40` defensible, `4` approved Turkish texts without IDs) with explicit fixed-quota non-prevalence disclaimer. |
| **Graded Appendix (`A1`–`A6`) with readable A4 & A5 separation** | Assignment p. 2 & Appendix redesign | **Combined A4+A5 on one cramped page**; lacked full dataset URLs & unified single A5 command. | Expanded to **7 crisp appendix pages (Slides 15–21)**: `A1` Abstract (133/150 words), `A2a` Full metrics + Tier 2 category counts + plausibility strata, `A2b` Hyperparams + compute + TF-IDF grid, `A3` Mid-project changes/reconciliations, **dedicated `A4` page** with full literature citations + complete unwrapped Overfit-GM (`Apache-2.0`) & Kaggle (`ODbL`) URLs, **dedicated `A5` page** with the single copyable frozen-artifact verification command separated from upstream retraining + pinned `uv.lock`/seeds, and `A6` Contributions & AI disclosure. |
