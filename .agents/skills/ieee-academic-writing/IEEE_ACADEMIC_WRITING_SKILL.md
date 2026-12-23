---
name: ieee-academic-writing
description: Plan, draft, revise, and critically review research manuscripts intended for IEEE conferences, journals, or transactions. Use when writing an IEEE paper, improving an academic manuscript, organizing technical contributions, reporting experiments, preparing figures and tables, or checking IEEE-oriented scholarly style.
---

# IEEE Academic Writing

## Purpose and scope

Write technically rigorous, readable, evidence-led research papers for IEEE venues. The goal is not merely fluent English: the manuscript must make a defensible technical contribution, explain how it was established, and let readers assess the strength and limits of the evidence.

This skill combines two distinct sources of guidance:

1. **Research-writing approach:** transferable practices observed in *StoryScope: Investigating idiosyncrasies in AI fiction* (Russell et al., COLM 2026; [arXiv:2604.03136](https://arxiv.org/abs/2604.03136)). The paper is a rhetorical and methodological exemplar, not an IEEE-format template. Its useful practices include a concrete problem-to-gap argument, an explicit hypothesis, a staged method, a carefully specified evaluation protocol, evidence-linked result sections, interpretable figures/tables, and supporting methodological detail in appendices.
2. **IEEE requirements:** current guidance from the [IEEE Author Center for Conferences](https://conferences.ieeeauthorcenter.ieee.org/), the [IEEE Author Center for Journals](https://journals.ieeeauthorcenter.ieee.org/), the [IEEE Editorial Style Manual](https://journals.ieeeauthorcenter.ieee.org/your-role-in-article-production/ieee-editorial-style-manual/), and the [IEEE Reference Guide](https://journals.ieeeauthorcenter.ieee.org/wp-content/uploads/sites/7/IEEE_Reference_Guide.pdf).

**Never transfer the COLM paper's layout, author-year citation style, wording, or venue-specific rules into an IEEE manuscript.** Transfer its reasoning and evidence discipline only. The target IEEE conference or publication's current author instructions and supplied template take precedence over general advice in this skill.

## Non-negotiable rules

- **Do not invent research.** Never fabricate experiments, measurements, datasets, participant counts, statistical tests, baselines, citations, author contributions, funding, ethics approval, or code/data availability.
- **Preserve provenance.** Every reported number must be traceable to a result file, experiment log, dataset, table, or author-supplied source. Keep units, denominators, split definitions, model versions, and evaluation conditions intact.
- **Separate evidence from interpretation.** Distinguish measured results, explanations supported by those results, hypotheses, and future-work speculation. Use cautious language when causal evidence is absent.
- **Do not overclaim novelty.** Do not write “first,” “state of the art,” “optimal,” “significant,” or “robust” unless the literature review or an appropriate analysis supports the exact claim.
- **Do not fabricate references.** Verify every cited work and all bibliographic metadata. When metadata are unavailable, leave a clear placeholder for the author rather than guessing.
- **Do not plagiarize the exemplar.** Do not copy its sentences, distinctive metaphors, examples, or section text. Abstract the structure of its argument and write original prose about the user's research.
- **Preserve author ownership.** Do not invent author names, affiliations, ORCIDs, acknowledgments, funding statements, or author contributions. Flag missing information.
- **Protect the project template.** Inspect the repository before editing. If an IEEE or venue-specific `.tex` template already exists (including a root-level `ieee_template.tex`), use it as the starting point. Do not replace it with a generic template, overwrite template macros, or change formatting merely to match the exemplar.
- **Follow the exact venue rules.** Page limits, abstract limits, section requirements, supplementary-material rules, anonymity, and AI-use policies can differ. Check the target conference/journal instructions before finalizing.

## Workflow

### 1. Inspect the research project before writing

Read the materials that define the work:

- Existing manuscript and LaTeX/Word template.
- Venue call for papers, author instructions, page limit, and submission checklist.
- `README`, architecture/design documents, experiment scripts, configuration files, data dictionaries, result logs, plots, and evaluation outputs.
- Existing bibliography (`.bib`, reference manager export, or reference list).
- Prior drafts, reviewer feedback, and author notes.

Do not assume that a variable, method, experiment, or result exists because it would make the paper read better. Use repository evidence. Avoid broad refactors when the task is manuscript writing.

If essential information is absent, proceed with the supported parts and mark unresolved items explicitly, for example `[AUTHOR: confirm test-set size]`. Ask a focused question only when the missing fact blocks meaningful progress.

### 2. Build an evidence ledger

Before drafting, create a compact internal ledger with one row per important claim:

| Claim to make | Supporting evidence | Exact value/condition | Citation or artifact | Status |
|---|---|---|---|---|
| Research problem exists | Source or prior work | Scope and date | Reference | Verified / needs check |
| Proposed method does X | Implementation or method description | Version and configuration | Code / paper section | Verified / needs check |
| Method improves Y | Evaluation output | Metric, split, baseline | Result file / table | Verified / needs check |
| Limitation applies | Study design or observed failure | Affected setting | Analysis / author confirmation | Verified / needs check |

Keep the ledger consistent with the manuscript. If a result changes, update every affected abstract sentence, table, figure, and conclusion. Never silently reconcile conflicting logs; report the discrepancy for author resolution.

### 3. Define the paper's narrative spine

Summarize the paper in one sentence, then answer these questions:

1. What concrete problem is being addressed, and why does it matter?
2. What do established approaches already do?
3. What precise limitation or unanswered question remains?
4. What research question or hypothesis follows from that gap?
5. What method or system is proposed?
6. What evidence is used to evaluate it?
7. What are the main findings, under which conditions?
8. What do the findings imply, and what do they not establish?

Use this chain to decide what belongs in the paper. Remove background material that does not support the problem, gap, method, evaluation, or interpretation.

The StoryScope paper demonstrates this progression: it opens with a real-world motivation, contrasts surface-level detection with discourse-level analysis, states a hypothesis, introduces a multi-stage pipeline, evaluates it on a defined corpus, and interprets the results in terms of the original question. Reuse that logic, not its subject matter or wording.

### 4. Create a venue-appropriate outline

Use the target venue's prescribed structure where one exists. Otherwise, consider this adaptable technical-paper structure:

1. Title
2. Abstract
3. Index Terms / Keywords
4. Introduction
5. Related Work and/or Background
6. Proposed Method / System Design
7. Experimental Setup / Implementation / Evaluation Methodology
8. Results
9. Discussion, Error Analysis, and Limitations (combine or separate as appropriate)
10. Conclusion
11. Acknowledgment (when applicable)
12. References
13. Appendices or supplementary material (when permitted)

Not every paper needs a separate section for every item. For example, a system paper may integrate implementation details into the design section, while a theoretical paper may need definitions, propositions, and proofs. Do not force this outline onto a venue template.

### 5. Draft the Introduction as an argument

Build the Introduction in a deliberate sequence:

- **Context:** establish the technical or practical setting and define the problem.
- **Importance:** explain why the problem matters, using concrete evidence rather than inflated language.
- **Prior approaches:** summarize the most relevant families of solutions and what they achieve.
- **Gap:** identify the exact shortcoming that remains. Avoid claiming that “no one has addressed” something unless that is demonstrably true.
- **Research objective:** state the question, hypothesis, or design objective explicitly.
- **Approach preview:** explain the core idea in a few sentences without duplicating the Method section.
- **Contributions:** list only distinct, verifiable contributions. Each item should describe an artifact, method, analysis, dataset, or empirical finding that the paper actually provides.
- **Organization:** include a brief paper roadmap only when useful or customary for the venue.

A contribution statement should be concrete. Prefer “We introduce a traceability procedure that links generated requirements to source-code locations” over “We provide a novel and powerful solution.” Avoid presenting routine implementation choices as research contributions.

### 6. Write Related Work as synthesis, not a bibliography dump

Organize prior work by problem, approach, assumption, or capability. For each theme:

- State the shared question or technical approach.
- Compare the relevant methods and their differences.
- Identify the assumptions, strengths, or limitations relevant to this paper.
- Explain how the current work relates to that line of research.

Cite primary sources for technical claims. Do not cite a paper merely because its title sounds relevant. Do not claim that a method is inferior based only on a different dataset, metric, or task. Explain comparison conditions.

Where the literature is unsettled, represent competing findings fairly. Do not cherry-pick papers that support the desired narrative.

### 7. Make the Method section reproducible

Explain the proposed method in the order a reader needs to understand or reproduce it. A useful pattern is:

1. **Overview:** a concise description of the complete system or method and its inputs/outputs.
2. **Rationale and foundations:** explain why the design is appropriate and connect it to established theory or prior methods.
3. **Stages or components:** describe each component's role, interface, inputs, outputs, and dependencies. Use a pipeline figure when it genuinely clarifies the design.
4. **Formalization:** define notation, assumptions, objective functions, algorithms, or equations where they add precision.
5. **Implementation details:** provide relevant versions, parameters, hardware/software environment, and configuration details.
6. **Data:** report source, collection period, inclusion/exclusion criteria, preprocessing, label construction, licensing/permissions, and relevant characteristics.
7. **Reproducibility details:** state any random seeds, split strategy, hyperparameter-selection procedure, repeated runs, and unavailable dependencies that materially affect replication.

For an LLM-assisted or annotation-heavy pipeline, also document the model and version, prompt or schema design, decoding/settings where relevant, number of runs, annotation protocol, validation procedure, and known sources of variability. Treat model-produced labels as measurements that require validation, not as unquestionable ground truth.

Give the rationale for important design choices. StoryScope is a useful example of staged explanation: structured intermediate representations are introduced before cross-source comparison and feature discovery; the paper explains why that decomposition is used and how the representations reduce reliance on surface wording. The transferable lesson is to explain both *what* each stage does and *why* the stage exists.

### 8. Specify the evaluation before reporting results

The Experimental Setup should define the basis on which claims will be judged. Include, as applicable:

- Research questions or hypotheses mapped to experiments.
- Dataset and sample counts, including units of analysis.
- Train/validation/test split, grouping unit, and leakage controls.
- Baselines and why they are appropriate.
- Metrics, definitions, averaging strategy, and class-imbalance considerations.
- Model architectures, software versions, hyperparameter ranges, and selection protocol.
- Hardware and runtime/cost information when relevant.
- Statistical procedures, confidence intervals, bootstrap unit, significance tests, and correction for multiple comparisons when applicable.
- Ablations, sensitivity analyses, robustness tests, and error analysis.
- Human-subject, annotation, privacy, and ethics details when applicable.

State the evaluation protocol precisely enough that a reader can distinguish a held-out test result from a validation result or a development-set observation. If samples are related (e.g., multiple examples generated from one prompt, patient, user, device, or source), split at the appropriate group level and explain why. Avoid leakage between training and test sets.

Do not bury essential protocol details in a footnote. Use appendices for extensive details only when the main text still contains enough information to understand the evaluation.

### 9. Present Results in evidence-led subsections

Organize Results around the research questions, hypotheses, or claims—not around the order in which scripts happened to run.

For each result subsection:

1. State the question being tested.
2. Identify the comparison and evaluation conditions.
3. Report the numerical result with the correct metric, units, denominator, and split.
4. Compare against the relevant baseline or reference point.
5. Report uncertainty or statistical evidence when available.
6. State the narrow conclusion supported by the result.

Prefer effect sizes and interpretable comparisons over long lists of raw scores. Report negative, mixed, or null findings where they are relevant. Explain when a result is not statistically distinguishable from another. Do not use “significant” to mean merely “large” or “important.”

When comparing multiple variants, define each variant before reporting its score. Make sure the text, tables, plots, and abstract agree exactly. If the strongest baseline outperforms the proposed method, say so directly and explain what the proposed method contributes beyond raw performance, if supported (e.g., interpretability, lower cost, lower resource use, transparency, or a different operating constraint).

StoryScope provides a useful reporting pattern: it distinguishes narrative-only, style-only, combined, and compact feature variants; reports multiple metrics; compares against external baselines; and then interprets the observed differences. Its specific numerical findings are not reusable evidence for another project.

### 10. Discuss what the results mean—and what they do not mean

The Discussion should interpret rather than repeat tables.

- Explain the likely mechanism behind the observed pattern, separating demonstrated explanations from plausible hypotheses.
- Relate findings to prior work and the original research question.
- Explain practical or theoretical implications at the level supported by the evidence.
- Discuss unexpected results, failure cases, and trade-offs.
- Explain where the method may not generalize.
- Avoid causal language when the study is observational or does not isolate causal effects.

Use qualified phrasing where appropriate: “the results suggest,” “under the evaluated settings,” “is associated with,” or “is consistent with.” Do not weaken a directly measured result unnecessarily, but do not extend it beyond the tested conditions.

### 11. State limitations and threats to validity explicitly

Do not omit limitations merely because the exemplar does not contain a standalone section titled “Limitations.” A credible IEEE manuscript should address relevant threats somewhere in the main text, even if the venue uses another heading.

Consider:

- **Internal validity:** implementation errors, confounding variables, data leakage, uncontrolled differences, or annotation noise.
- **Construct validity:** whether the operational metrics really measure the stated concept.
- **External validity:** whether the data, participants, devices, languages, organizations, models, or environments represent the intended deployment context.
- **Statistical validity:** sample size, uncertainty, multiple comparisons, unstable estimates, or class imbalance.
- **Reproducibility:** unavailable code/data, nondeterminism, proprietary systems, version drift, or incomplete configuration details.
- **Ethics and legal constraints:** privacy, consent, data ownership, licensing, security, and potential harms.

Be specific about the consequence of each limitation. Distinguish a limitation of the study from a limitation of the proposed method. Do not use generic statements such as “more research is needed” as a substitute for explaining the actual boundary of the evidence.

### 12. Write a focused Conclusion

The Conclusion should:

- Answer the research question or summarize whether the stated objective was achieved.
- Restate the actual contribution in precise terms.
- Include the one or two most important quantitative findings when central to the paper.
- Explain the implication without introducing unsupported generalizations.
- Identify realistic next steps only when they follow from the study's limitations or findings.

Do not introduce new experiments, citations, or claims in the Conclusion. Avoid copying the Abstract word for word.

### 13. Prepare the Abstract and Index Terms last

Write the Abstract after the body and results are stable. Unless the target venue specifies otherwise, use a single self-contained paragraph and comply with the venue's word limit; IEEE guidance commonly sets a maximum of 250 words, while some journal guidance specifies a 150–250-word range.

A strong abstract usually contains, in compact form:

1. Problem and motivation.
2. Specific gap or objective.
3. Proposed method or system.
4. Data/evaluation setting.
5. Main quantitative finding(s).
6. Main conclusion or implication.

Do not include references, footnotes, unexplained abbreviations, or equations unless the target venue explicitly permits them. Avoid vague claims such as “excellent results” or “high performance”; report the metric and conditions. Ensure that every abstract statement is supported in the main paper.

Choose the required number of Index Terms/Keywords from the target venue instructions. Prefer technically specific, discoverable terms and standard vocabulary. Define abbreviations as required.

### 14. Use figures, tables, and equations as part of the argument

**Figures**

- Include a figure only when it explains architecture, workflow, data, behavior, or results more effectively than prose.
- Mention each figure in the text and introduce it before or near its placement.
- Follow IEEE figure citation order. In IEEE text, refer to a figure as “Fig. 1,” including at the beginning of a sentence.
- Use a caption that explains what is shown, identifies important conditions or symbols, and can be understood without searching the main text.
- Ensure labels remain legible at final column/page width; define axes, units, colors, markers, and abbreviations.
- Do not use misleading axes, unnecessary 3-D effects, unexplained colors, or screenshots of plots when a clean vector figure is possible.

**Tables**

- Use tables for exact values and controlled comparisons; use figures for patterns, relationships, or system structure.
- Mention tables in numerical order and explain the important pattern in the text.
- Define abbreviations and report units, sample sizes, metric direction, and uncertainty where relevant.
- Keep column headings meaningful and comparable. Do not make readers infer which metric is better.
- Avoid duplicating every table value in prose. Highlight only the result needed for the argument.

**Equations and algorithms**

- Define every symbol at first use and maintain consistent notation throughout.
- Explain the role of each equation in the method; do not include mathematics solely for appearance.
- Number equations according to the template and venue instructions, and cite them consistently in the text.
- Verify dimensions, index ranges, boundary conditions, and assumptions.
- Use the target IEEE template's algorithm environment and formatting conventions where required.

The StoryScope paper illustrates complementary visual roles: a pipeline diagram communicates its three-stage process, a feature-space projection communicates cluster separation, and a confusion matrix communicates class-specific errors; its tables support exact metric comparisons and annotation-validation reporting. Choose visuals by the question they answer, not by imitation.

### 15. Apply IEEE style without overriding the template

Use the official venue template and consult the current [IEEE Editorial Style Manual](https://journals.ieeeauthorcenter.ieee.org/your-role-in-article-production/ieee-editorial-style-manual/) and [IEEE Reference Guide](https://journals.ieeeauthorcenter.ieee.org/wp-content/uploads/sites/7/IEEE_Reference_Guide.pdf).

General IEEE-oriented checks include:

- Use the target venue's required title capitalization, author block, abstract, index terms, headings, and funding footnote format.
- Use numbered in-text citations in square brackets (e.g., `[1]`) and number references in order of first appearance, subject to the target publication's instructions.
- Place citation numbers inside punctuation as specified by the IEEE Reference Guide.
- Reuse the same reference number when citing the same source again; do not create duplicate bibliography entries for one work.
- Use “Fig.” when referring to figures in text; follow the required “Fig. 1.” caption convention and table-caption convention in the IEEE style guide/template.
- Define acronyms at first use in the main text, unless the venue provides a different rule or the acronym is universally understood in the field.
- Use consistent SI units and standard technical nomenclature. Check capitalization, italicization, mathematical symbols, and abbreviations against the official style guide.
- Keep section numbering, column layout, margins, font sizes, bibliography style, and float placement under the control of the provided template and venue rules.

Do not mechanically convert an existing, correctly structured `.bib` file or reference list without checking all citations and bibliography entries. If a reference manager or IEEE BibTeX style is already configured, preserve it and verify the compiled output.

### 16. Handle AI assistance, ethics, and disclosures honestly

IEEE's published guidance states that AI-generated content in an article—including text, figures, images, and code—may need to be disclosed in the acknowledgments, with the AI system identified and the specific sections and level of use described. Guidance distinguishes substantive AI-generated content from routine editing/grammar enhancement; disclosure for editing-only use may be recommended rather than required. Requirements can vary by publication and may change.

Before submission:

- Check the latest policy of the specific IEEE conference, journal, or publication.
- Do not claim that no AI was used if AI-generated material was used.
- Do not invent a disclosure statement or claim a particular tool/version without author confirmation.
- Make any required disclosure accurate, specific, and consistent with the actual workflow.
- Do not upload confidential manuscripts, reviewer comments, personal data, or restricted research material to an AI service unless the authors and institution permit it.
- Include ethics approval, consent, data-use, licensing, and privacy information when applicable; never invent approval or consent.

### 17. Edit prose for clarity and technical precision

Use a restrained, direct, professional academic voice.

- Put one main idea in each paragraph. Begin with a sentence that states the paragraph's role or claim; follow with evidence, explanation, and a transition where useful.
- Prefer concrete nouns and verbs over inflated phrases.
- Prefer active voice when it clarifies who performed an action; use passive voice when the process or object is the focus.
- Keep terminology stable. Do not alternate among near-synonyms for a technical concept unless they have distinct meanings.
- Define a term once and use it consistently.
- Remove filler, repeated conclusions, excessive signposting, rhetorical questions, and promotional adjectives.
- Avoid informal or anthropomorphic headings. Use informative technical headings that tell the reader what the section contains.
- Avoid formulaic AI prose, repetitive sentence openings, generic claims (“In today's rapidly evolving world”), unnecessary em dashes, and fabricated precision.
- Preserve nuance and author intent when editing. Do not change the technical meaning merely to make a sentence smoother.

### 18. Final verification checklist

Before reporting the task as complete, verify the following.

**Research integrity**
- [ ] Every result and data point traces to a source artifact.
- [ ] No experiment, citation, method, author, funding source, or approval was invented.
- [ ] Claims are no broader than the evidence.
- [ ] Contradictory source records are surfaced rather than silently resolved.
- [ ] Limitations and relevant ethical considerations are addressed.

**Argument and structure**
- [ ] The problem, gap, objective, method, evaluation, findings, and implications form a coherent chain.
- [ ] Contributions are specific and verifiable.
- [ ] Related work is synthesized and motivates the gap.
- [ ] Method and experimental protocol are sufficiently reproducible.
- [ ] Results answer the stated research questions.
- [ ] Discussion interprets rather than repeats results.
- [ ] Abstract and Conclusion match the body and tables.

**IEEE and manuscript mechanics**
- [ ] The correct venue template and current author instructions were followed.
- [ ] Title, abstract length, index terms, page limit, headings, and required sections meet venue rules.
- [ ] Citations and reference entries are complete, accurate, and consistently numbered.
- [ ] Figures and tables are cited in numerical order and have clear captions.
- [ ] Equations, symbols, units, acronyms, and notation are consistent.
- [ ] No template instructions or placeholder text remain in the submission copy.
- [ ] AI-use, funding, ethics, and acknowledgment statements are accurate and compliant.

**Build and visual inspection (for LaTeX/Word projects)**
- [ ] Compile using the repository's existing build instructions and template.
- [ ] Resolve LaTeX errors and investigate all important warnings (especially citations, references, overfull boxes, and missing figures).
- [ ] Inspect the rendered PDF at normal reading size and at final column width for figures/tables.
- [ ] Check for clipping, overlapping floats, unreadable labels, broken glyphs, missing references, and unexpected page-limit violations.
- [ ] Confirm the final PDF corresponds to the latest source files.

## Expected agent behavior

When this skill is invoked:

1. Inspect the existing manuscript, project evidence, bibliography, and venue template before drafting.
2. State the intended edits briefly and keep unrelated project files untouched.
3. Build or update the evidence ledger before making substantive claims.
4. Draft in the existing template and preserve established terminology and author decisions.
5. Mark unsupported or author-dependent details with explicit placeholders; do not fill gaps by invention.
6. Run the relevant build and verification steps when tools are available.
7. Report which files changed, what sections were revised, what checks were run, and what author decisions remain unresolved.

## Recommended use

Invoke this skill for tasks such as:

- “Draft the Introduction from these research notes and references.”
- “Turn these experiment logs into an IEEE Results section.”
- “Review this paper for argument quality, reproducibility, and IEEE style.”
- “Rewrite this paragraph for clarity without changing its technical meaning.”
- “Check the figures, tables, citations, and claims before submission.”

Do not use this skill to manufacture a research contribution from incomplete evidence. When the evidence is insufficient, help the authors identify what must be measured, cited, or decided before the paper can make the claim.
