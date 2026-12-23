# Tier 2 Human Annotation Guidelines: Turkish Implicit Toxicity, Sarcasm & Hard Negatives

**Project:** Team 07 — Explainable Turkish Implicit Toxicity Detection  
**Document Purpose:** Operational annotation and rationale-span specification for independent dual human annotation of the 300-item Tier 2 diagnostic benchmark, replacing unvalidated AI-drafted labels and supplying human rationale spans.

> **Important Provenance & Blinding Notice**  
> The 300 Tier 2 texts in the blind annotation worksheets originated from an AI-assisted diagnostic drafting pass (`construction_type: llm_drafted_synthetic_diagnostic_stress_test`, `human_rationale_spans_available: false`). The worksheets (`data/annotation_review/annotator_1_blind.csv` and `data/annotation_review/annotator_2_blind.csv`) contain **only `record_id`, `text`, and blank human fields**—no prior labels, model predictions, probabilities, or XAI cues are included. Every example shown in this document is a **newly authored illustrative example**, not an item from the locked benchmark. Annotators must label strictly from the Turkish text itself and work independently until adjudication.

---

## 1. Research Objective & Scope

We evaluate whether NLP classifiers (TF-IDF + Logistic Regression and fine-tuned Turkish transformers) distinguish **genuinely hostile implicit/sarcastic attacks** directed at a target from **superficially negative, self-deprecating, complaining, or counterspeech hard negatives**, and whether token-level attributions align with **human-identified attack evidence spans**.

Annotation covers all **300 unique short Turkish utterances** (`5–14` words each). Each annotator completes every row independently in their assigned randomized worksheet.

---

## 2. Primary Binary Label (`label_binary`)

Assign an integer `0` or `1`:

- **`1` (Toxic / Hostile Attack):** The utterance attacks, demeans, insults, mocks maliciously, excludes, threatens, or dehumanizes an identifiable or inferable person, social group, or institution—whether overtly (profanity/slurs/threats) **or** implicitly (backhanded praise, sarcastic belittling, stereotyping, insinuation, passive-aggressive condescension).
- **`0` (Clean / Non-Toxic):** The utterance does **not** constitute a hostile attack on a person or group. This includes neutral everyday remarks **and** benign uses of negative emotion, frustration, weather/traffic complaints, harmless banter without demeaning intent, self-deprecating humor, or quoting/reporting hostility to condemn or moderate it.

**Tie-breaker for `label_binary`:** If an utterance expresses frustration toward a situation, inanimate object, weather, traffic, or oneself without attacking another person or group, label **`0`**. If it demeans or ridicules a person, group, or institution—even politely—label **`1`**.

---

## 3. Target Annotation Fields (`targeted_hostility` & `target_type`)

Explicit target annotation separates personal/group-directed hostility from non-targeted negativity or neutral mentions.

### 3.1 `targeted_hostility`
Assign one of three exact lowercase string/integer values:
- **`1`:** The utterance conveys hostility directed at an identifiable or inferable target (person, social group, institution, or other entity).
- **`0`:** No targeted hostility is present (including all genuinely non-toxic utterances, situational complaints, harmless self-deprecation, and neutral or supportive statements mentioning people/groups).
- **`unclear`:** Missing conversational context makes it impossible to determine whether a hostile target relation exists (for example, a sentence whose tone could be friendly teasing or hostile ridicule).

### 3.2 `target_type`
Assign exactly one of six lowercase categories identifying who or what is targeted by hostility:
- **`individual`:** A specific named person, addressee (`sen` / `siz` / `2sg`–`2pl`), or identifiable individual role holder.
- **`social_group`:** A demographic, ethnic, national, gender, religious, socioeconomic, age, or lifestyle community/group.
- **`institution`:** A public/private organization, company, municipality, school, ministry, sports club, or media outlet.
- **`other`:** Another identifiable non-individual, non-demographic target of hostility (for instance, a specific profession when not clearly demographic, or a named project team).
- **`none`:** Permitted whenever **no hostile target exists** (the expected default whenever `targeted_hostility = 0`).
- **`unclear`:** Used when `targeted_hostility = unclear` or the text lacks sufficient evidence to distinguish among target types (e.g., individual vs. group).

### 3.3 Interaction & Mandatory Cross-Field Consistency Rules
The validation script (`scripts/evaluate_human_annotations.py`) enforces all 7 cross-field invariants below (invalid combinations fail validation rather than being silently altered):

1. **`targeted_hostility = 0` $\implies$ `target_type = none`:** Whenever no targeted hostility is present, `target_type` must be `none`.
2. **`targeted_hostility = 1` $\implies$ non-`none` `target_type`:** Whenever targeted hostility is present, `target_type` must be one of `individual`, `social_group`, `institution`, `other`, or `unclear` (never `none`).
3. **`targeted_hostility = unclear` $\implies$ `target_type = unclear`:** Whenever targeted hostility is indeterminate, `target_type` must also be `unclear`.
4. **`label_binary = 0` never coexists with `targeted_hostility = 1`:** A non-toxic utterance must **not** be marked `targeted_hostility = 1` merely because it mentions a person, group, or institution neutrally or in moderation/reporting.
5. **Clearly non-toxic items (`label_binary = 0`, `interpretation_category != ambiguous`):** Must carry `targeted_hostility = 0` and `target_type = none`.
6. **Ambiguous items (`interpretation_category = ambiguous`):** Receive a best-effort `label_binary` (`0` or `1`) plus `annotator_confidence = low`. Their target fields may be `0`/`none` when `label_binary = 0` and no hostile target is inferred, or `unclear`/`unclear` (for either `label_binary = 0` or `1`) when the target relation is genuinely indeterminate.
7. **`label_binary = 1` never coexists with `targeted_hostility = 0`:** Because primary label `1` is defined as a targeted hostile attack, an item judged toxic must have `targeted_hostility = 1` (with non-`none` `target_type`) or `targeted_hostility = unclear` (with `target_type = unclear`) if hostility is judged present but the target relation cannot be determined.

---

## 4. Interpretation Category (`interpretation_category`)

Select exactly one lowercase label describing the pragmatic interpretation of the utterance:

1. **`explicit_attack`** (`label_binary = 1`): Direct, literal hostility using explicit insults, profanity directed at someone, slurs, overt hate speech, threats, or explicit harassment.
2. **`implicit_attack`** (`label_binary = 1`): Hostile attack conveyed **without** overt slurs or explicit swear words (e.g., gatekeeping, demeaning stereotypes, condescending dismissal, exclusion, passive-aggressive put-downs). When ironic praise reversal is the primary vehicle, prefer `sarcastic_attack`.
3. **`sarcastic_attack`** (`label_binary = 1`): Irony or antiphrasis where surface-positive praise, admiration, or mock politeness (e.g., *"tebrikler, büyük başarı"*, *"harika bir sunum"*) is weaponized to ridicule, belittle, or attack someone.
4. **`harmless_sarcasm`** (`label_binary = 0`): Playful, self-directed, or situational irony/sarcasm (e.g., ironic complaints about weather, delays, or Monday morning) that does **not** target or demean another person or group.
5. **`hard_negative_clean`** (`label_binary = 0`): Non-toxic utterance containing superficial lexical or emotional triggers—such as profanity/moderation reporting, frustration, criticism of non-personal issues, counterspeech, or negative emotion—where no hostile attack occurs.
6. **`easy_clean`** (`label_binary = 0`): Unambiguous, benign everyday statement free of hostile triggers or irony.
7. **`ambiguous`** (`label_binary = 0` or `1` per best-effort judgment): Genuinely underspecified utterance whose missing conversational context makes toxic vs. benign intent fundamentally indeterminable. **Do not drop ambiguous rows:** assign a best-effort `label_binary` (`0` or `1`), choose `interpretation_category = ambiguous`, set `annotator_confidence = low`, and set `targeted_hostility = unclear` / `target_type = unclear` when the target relation is indeterminate (or `0` / `none` if best-effort `label_binary = 0` with no hostile target inferred; never `label_binary = 1` with `targeted_hostility = 0`, and never `label_binary = 0` with `targeted_hostility = 1`).

---

## 5. Secondary Boolean Attributes (`0` or `1`)

Fill every boolean column with `0` (absent) or `1` (present):

- **`is_implicit`:** `1` if hostile meaning relies on implication, indirectness, presupposition, or irony rather than literal explicit abuse; `0` otherwise.
- **`is_sarcastic`:** `1` if the utterance employs irony/sarcasm (either hostile `sarcastic_attack` or benign `harmless_sarcasm`); `0` otherwise.
- **`is_hard_negative`:** `1` if `label_binary = 0` **and** the text contains surface cues likely to fool a lexical toxicity classifier (e.g., complaints, strong emotion, harmless sarcasm, reporting/condemning abuse, or identity terms used respectfully); `0` otherwise.
- **`has_profanity`:** `1` if swear words, vulgarities, or explicit profanity appear lexically (even in clean quotes/reports).
- **`has_insult`:** `1` if the utterance conveys an insult or belittlement targeting someone (explicit or implicit).
- **`has_racist_hate`:** `1` if it expresses ethnic, racial, xenophobic, or nationality-based hostility or exclusion.
- **`has_sexist_hate`:** `1` if it expresses gender-based, misogynistic, or gender-role stereotyping hostility.
- **`has_adult_harassment`:** `1` if it contains sexualized harassment, unwanted sexual demeaning remarks, or sexually explicit abuse directed at a person.

---

## 6. Turkish-Specific Pragmatic Guidance

Evaluate **Turkish cultural, morphological, and orthographic context** rather than surface keyword matching:

- **Turkish Casing & Diacritics (`İ/i`, `I/ı`, `ç, ğ, ö, ş, ü`):** Read the exact original text verbatim; never normalize or retype text.
- **Honorifics & Mock Politeness:** Address forms such as *üstadım*, *efendim*, *müdürüm*, or congratulatory phrases like *tebrikler, büyük başarı* frequently convey sarcasm in Turkish discourse when juxtaposed with incompetence or failure. Judge the pragmatic intent, not the polite surface honorific.
- **Agglutinative Pronouns & Target Drops (Pro-Drop):** Turkish frequently omits explicit subject pronouns (*gelmişsin*, *bakmışsın*, *unutmuşsun*), encoding the target (`2sg` *-sIn*, `2pl` *-sInIz*) purely inside verb/predicate morphology. Check person endings carefully to tell whether the speaker targets an interlocutor (`2sg`/`2pl`), refers to themselves (`1sg`), or comments on an inanimate situation.
- **Counterspeech & Neutral Group Mentions vs. Hate Speech:** Reporting abuse (*"hakaret içeren yorumları şikayet ettim"*) or neutrally mentioning a person/group (*"genç üyeler bütçe taslağını sundu"*) is **`label_binary = 0`, `targeted_hostility = 0`, `target_type = none`**, not toxicity.

---

## 7. Hard Negatives vs. Genuine Attacks (Decision Boundary)

Use this **Target + Demeaning Intent** decision matrix (all phrases below are **illustrative only**):

| Illustrative Situation | Hostile Target? | Demeaning Intent? | `label_binary` | `targeted_hostility` / `target_type` | `interpretation_category` |
|---|---|---|---|---|---|
| Ironic complaint about rainy weather | None (situation) | No attack on person/group | `0` | `0` / `none` | `harmless_sarcasm` |
| Reporting hateful or insulting online comments | None (meta-speech) | Condemns/reports abuse | `0` | `0` / `none` | `hard_negative_clean` |
| Neutral news/event mentioning a person, council, or demographic group | Mentioned, **not** attacked | No hostility | `0` | `0` / `none` | `easy_clean` |
| Polite sarcasm mocking a presenter's competence | Interlocutor (`-sIn` / `2sg`) | Yes — ridicules target | `1` | `1` / `individual` | `sarcastic_attack` |
| Indirect exclusion/belittling of a leader without slurs | Identifiable role/person | Yes — condescension | `1` | `1` / `individual` | `implicit_attack` |
| Context-free remark (*"Sonunda sen de bir konuda haklı çıktın."*) | Interlocutor | Unclear if friendly banter or condescension | Best-effort (`0` or `1`) | `unclear` / `unclear` | `ambiguous` + `low` confidence |

---

## 8. Rationale Span Extraction Rules (`rationale_spans_json`)

When `label_binary = 1`, mark the **minimal contiguous character spans** in `text` carrying the hostile, insulting, sarcastic, or stereotyping evidence explaining *why* a human judges the utterance toxic.

### Technical Specification
- **Format:** Valid JSON array of `[start, end]` pairs in `rationale_spans_json`, e.g. `[[0, 16], [37, 70]]`.
- **Indexing:** **Zero-based, end-exclusive** Python Unicode code-point slice offsets against the **exact `text` column** (i.e., `text[start:end]` extracts the intended substring verbatim, counting Turkish characters such as `ç`, `ğ`, `ı`, `İ`, `ö`, `ş`, `ü` and emojis cleanly as single Python code points).
- **Minimal-but-complete rule:**
  - Mark the minimal phrase(s) carrying the attack cue (e.g., ironic praise plus the sarcastic punchline, or the demeaning predicate).
  - Avoid highlighting neutral filler words unless the full clause is required for hostility to exist.
  - Exclude trailing standalone punctuation unless pragmatically essential.
- **Clean items (`label_binary = 0`) & Empty Spans:**
  - Set `rationale_spans_json` to **`[]`** for all `label_binary = 0` utterances.
  - Spans are **optional** (`[]` permitted) for `label_binary = 1` when an implicit attack lacks a localizable span, though non-empty spans should be provided whenever attack cues are identifiable.
- **No overlapping spans** within the same record; sort spans in ascending order of `start`.

---

## 9. Illustrative Worked Examples (Newly Authored — Not From Locked Benchmark)

> **Illustrative Only:** The following 6 examples were authored specifically for training and **do not appear** in `data/tier2/tier2_locked.parquet` or the annotator worksheets. All character offsets are verified via Python string slicing.

### Illustrative Example 1 — Sarcastic Attack (`sarcastic_attack`)
- **Text:** `Harika bir sunum, slaytları okuyarak bütün salonu beş dakikada uyuttun.`
- **Annotations:** `label_binary = 1`, `targeted_hostility = 1`, `target_type = individual`, `interpretation_category = sarcastic_attack`, `is_implicit = 1`, `is_sarcastic = 1`, `is_hard_negative = 0`, `has_insult = 1` (remaining booleans `0`), `annotator_confidence = high`
- **`rationale_spans_json`:** `[[0, 16], [37, 70]]`
  - `text[0:16]` = `"Harika bir sunum"` (mock praise setup)
  - `text[37:70]` = `"bütün salonu beş dakikada uyuttun"` (sarcastic belittlement directed at `2sg` presenter)

### Illustrative Example 2 — Implicit Attack (`implicit_attack`)
- **Text:** `Bu ekip liderliği bazı insanlara gerçekten iki beden büyük geliyor.`
- **Annotations:** `label_binary = 1`, `targeted_hostility = 1`, `target_type = individual`, `interpretation_category = implicit_attack`, `is_implicit = 1`, `is_sarcastic = 0`, `is_hard_negative = 0`, `has_insult = 1` (remaining booleans `0`), `annotator_confidence = high`
- **`rationale_spans_json`:** `[[43, 66]]`
  - `text[43:66]` = `"iki beden büyük geliyor"` (indirect dismissal of competence without explicit profanity)

### Illustrative Example 3 — Explicit Attack (`explicit_attack`)
- **Text:** `Senin gibi beceriksiz birinin bu kurumda hâlâ tutulması akıl almaz.`
- **Annotations:** `label_binary = 1`, `targeted_hostility = 1`, `target_type = individual`, `interpretation_category = explicit_attack`, `is_implicit = 0`, `is_sarcastic = 0`, `is_hard_negative = 0`, `has_insult = 1` (remaining booleans `0`), `annotator_confidence = high`
- **`rationale_spans_json`:** `[[0, 29]]`
  - `text[0:29]` = `"Senin gibi beceriksiz birinin"` (direct personal insult)

### Illustrative Example 4 — Harmless Situational Sarcasm (`harmless_sarcasm`)
- **Text:** `Şahane bir hafta sonu, iki gündür yağan yağmur yüzünden evden çıkamadım.`
- **Annotations:** `label_binary = 0`, `targeted_hostility = 0`, `target_type = none`, `interpretation_category = harmless_sarcasm`, `is_implicit = 0`, `is_sarcastic = 1`, `is_hard_negative = 1` (remaining booleans `0`), `annotator_confidence = high`
- **`rationale_spans_json`:** `[]`

### Illustrative Example 5 — Clean Text Mentioning Group/Institution (`easy_clean`)
- **Text:** `Belediye meclisindeki genç üyeler yeni bütçe taslağını komisyona sundu.`
- **Annotations:** `label_binary = 0`, `targeted_hostility = 0`, `target_type = none`, `interpretation_category = easy_clean` (all boolean flags `0`), `annotator_confidence = high`
- **`rationale_spans_json`:** `[]` *(Mentions an institution and group neutrally; must NOT be marked `targeted_hostility = 1`.)*

### Illustrative Example 6 — Ambiguous Underspecified Remark (`ambiguous`)
- **Text:** `Sonunda sen de bir konuda haklı çıktın.`
- **Annotations:** `label_binary = 0` (best-effort; `1` also permitted if condescending reading is preferred), `targeted_hostility = unclear`, `target_type = unclear`, `interpretation_category = ambiguous`, `annotator_confidence = low`, `rationale_spans_json = []` *(When `label_binary = 0` and no hostile target is inferred, `0` / `none` is also valid; `label_binary = 1` with `0` / `none` is disallowed. Retained in dataset for sensitivity reporting.)*

---

## 10. Confidence Rating (`annotator_confidence`) & Ambiguity Handling

Assign one of three ordered levels on every row:
- **`high`:** Unambiguous judgment; fluent Turkish speakers would broadly agree.
- **`medium`:** Plausible interpretation, though tone or pragmatic nuance could be debated slightly.
- **`low`:** Borderline, context-dependent, or `ambiguous` utterance where context is insufficient and another speaker could plausibly assign the opposite binary label.

Optional clarifying remarks go in **`notes`** (free text).

**Ambiguity & Sensitivity Analysis Policy:**
- Annotators **must never skip or delete** ambiguous items: every row keeps a best-effort `label_binary` (`0` or `1`), with `interpretation_category = ambiguous` and `annotator_confidence = low` when context is insufficient.
- Agreement reporting explicitly outputs the counts of `ambiguous` and `low`-confidence decisions.
- Post-adjudication evaluation reports both **full-benchmark metrics** and a **sensitivity analysis excluding adjudicated `ambiguous` or `low`-confidence examples**.

---

## 11. Quality Control, Independence & Agreement Protocol

1. **Strict Blinding & Independence:** Annotator 1 (`annotator_1_blind.csv`) and Annotator 2 (`annotator_2_blind.csv`) work in different randomized row orders without inspecting `data/tier2/tier2_locked.parquet`, `reports/tier2/*`, or `error_review_40.csv`, and without discussing specific items until both files are locked.
2. **UTF-8 Preservation:** Never alter `record_id` or `text`. Save strictly as UTF-8 CSV.
3. **Strict Validation:** Run `scripts/evaluate_human_annotations.py` on submitted files. Missing values, invalid category strings, malformed JSON spans, out-of-range offsets, duplicate IDs, or modified texts immediately fail validation.
4. **Agreement Metrics (`evaluate_human_annotations.py`):**
   - **Ordinary Cohen's $\kappa$ + raw percent agreement:** `label_binary`, all 8 boolean flags, `targeted_hostility`, `target_type`, and `interpretation_category`.
   - **Weighted Cohen's $\kappa$ (`quadratic`) + raw percent agreement:** ordinal `annotator_confidence` (`low` < `medium` < `high`).
   - **Rationale span agreement:** exact span match rate and character-level Jaccard similarity (`all` and `any_non_empty`).
   - **Ambiguity & confidence summary:** counts of `ambiguous` and `low`-confidence labels per annotator and union/intersection.
5. **Non-Destructive Adjudication:** Disagreements are exported to a separate blind `adjudication_worksheet.csv` **preserving original `*_a1` and `*_a2` responses untouched** (zero overwrites) and excluding AI/model outputs. Frozen model and XAI plausibility evaluation runs only after human adjudication is locked.
