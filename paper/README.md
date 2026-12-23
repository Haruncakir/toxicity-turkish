# Overleaf Source Package — Team 07 Research Paper

This directory contains the complete, Overleaf-ready IEEE conference manuscript package for **Team 07 – TOXICITY: Explainable Turkish Implicit Toxicity Detection** (`CSE 484 / CSE 654 — Natural Language Processing, Fall 2026`).

Per project submission rules, **no local PDF compilation was performed**; compile and visually inspect the rendered PDF inside Overleaf before final submission.

---

## 1. Directory Contents

```text
paper/
├── main.tex                              # Primary IEEEtran manuscript (adapted from ../ieee_template.tex)
├── references.bib                        # Verified IEEEtran BibTeX bibliography (17 entries)
├── FACT_CHECK.md                         # Claim-by-claim evidence ledger linking all numbers to repo artifacts
├── README.md                             # This Overleaf guide and pre-submission checklist
└── figures/
    ├── generate_figures.py               # Reproducible Matplotlib generator reading frozen JSONs in ../reports/
    ├── fig1_pipeline_architecture.png    # Two-tier data + offset-aligned XAI pipeline (300 DPI)
    ├── fig2_tier1_vs_tier2_macro_f1.png  # Tier 1 vs. Tier 2 Macro-F1 & paired bootstrap CIs (300 DPI)
    ├── fig3_subgroup_recall_fpr.png      # Subgroup recall & hard-negative false positive profile (300 DPI)
    └── fig4_xai_faithfulness_vs_plausibility.png  # Faithfulness vs. human-rationale plausibility (300 DPI)
```

---

## 2. How to Upload and Compile on Overleaf

1. Create a new blank project on Overleaf (or upload a ZIP of the `paper/` folder contents).
2. Upload the following required compilation files preserving the relative `figures/` directory:
   - `main.tex`
   - `references.bib`
   - `figures/fig1_pipeline_architecture.png`
   - `figures/fig2_tier1_vs_tier2_macro_f1.png`
   - `figures/fig3_subgroup_recall_fpr.png`
   - `figures/fig4_xai_faithfulness_vs_plausibility.png`
3. Note: `FACT_CHECK.md`, `README.md`, and `figures/generate_figures.py` are documentation/reproducibility files and do not need to be compiled by LaTeX (though keeping `generate_figures.py` excluded or ignored does not hurt).
4. In Overleaf Menu:
   - **Compiler:** `pdfLaTeX` (TeX Live 2023 or newer, which includes `IEEEtran.cls`, `IEEEtran.bst`, `booktabs`, and `cite`).
   - **Main document:** `main.tex`.
5. Click **Recompile** and verify that Overleaf runs `pdflatex` + `bibtex` + `pdflatex` cleanly with zero undefined citations (`?`), zero missing figure warnings, and a total page count of **6–8 IEEE pages** including references.

---

## 3. Reproducing the Paper Figures

From the repository root, figures can be regenerated deterministically from the frozen JSON artifacts without GPU inference:

```bash
uv run python paper/figures/generate_figures.py
```

---

## 4. Author Pre-Submission Checklist (`[AUTHOR: ...]` Placeholders)

Before exporting the final PDF from Overleaf, resolve the explicit author placeholders in `paper/main.tex`:

- [ ] Confirm final author publication order (`Ahmet Furkan Hazar`, `Ahmet Harun Çakır`, `Orhun Gökdemir`, `Burak Kurtaran`).
- [ ] Replace `[AUTHOR: email, ORCID]` in all four `\IEEEauthorblockA` blocks with institutional email addresses and ORCIDs (or remove ORCID if not required).
- [ ] Replace `[AUTHOR: Confirm author publication order and funding/coursework acknowledgment for CSE 484 / CSE 654, Fall 2026.]` in `\thanks{...}` with the final funding/coursework note.
- [ ] Review `[AUTHOR: Review disclosure wording and confirm institutional compliance prior to submission.]` in Section *Acknowledgment and AI-Assistance Disclosure*.
- [ ] Verify final Overleaf rendered layout (page count 6–8 pages, float placements `[t]`, table column widths, and bibliography rendering).
