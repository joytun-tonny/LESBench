# Changelog

## v2.0 (revised paper)

Data
- Ten Cochrane reviews instead of three. Added: CD013600 (convalescent plasma for COVID-19),
  CD005343 (neoadjuvant chemotherapy for ovarian cancer), CD004863 (erythropoiesis-stimulating
  agents in preterm infants), CD007798 (peripheral venous catheter removal), CD007131 (cardiac
  rehabilitation uptake), CD000323 (swallowing therapy after stroke) and CD003477 (music therapy for
  dementia). The e-cigarettes review (CD010216) now runs to pub11 (2026).
- 39 GRADE-rated versions, 223 outcome threads and 176 version-to-version transitions.
- Every state was transcribed from the official Cochrane PDF of each version and checked by hand
  against it. A downgrade is recorded under a GRADE domain only where a footnote states it.
- Transitions whose outcome was split, merged or re-scoped between versions carry a
  `comparability` label (14 transitions).
- Trial texts are matched to the version that shows them: a report is shown at a version only if it
  was published by that version's date, and a label that names a different paper at a later
  version has a text per version.

Items
- 1,409 items (v1.0: 539, of which 507 scored), all scored, from one set of deterministic templates
  that is the same for every review. The LLM-written items of v1.0 are retired. Item ids follow a
  new scheme (`task_type:thread:versions`); v1.0 ids are not kept.
- Abstention redesigned: 88 items, one per outcome and version where the review published no rating
  (no Summary of Findings row, or a row without a rating), each with its source in
  `abstention_cases.json`. The v1.0 abstention items are retired. Every question that asks for a
  tier offers "cannot be determined".
- Answer options balanced across positions; statement checks name the version and tier only.
- Answerability labels per item and setting (`answerability_v2.json`) and the item sets of the
  paper (`results/subsets/`): the 1,302 EIC items, the 967 with a trial report for every added
  study (the set on which all four settings are compared) and the 645 whose EIC inputs are complete.

Scoring
- New scorer (`scoring_v2.py`, policy LES-v2.0.2): every item has a structured gold answer; the
  answer is read after the last FINAL ANSWER label; both parts of two-part items are scored;
  hedged answers and answers that abstain where a tier is the answer fail. The GRADE domains named
  in a Change Explanation answer are scored separately as reason accuracy. 107 adversarial unit
  cases (v1.0: 43).

Settings and runs
- EIC context rebuilt (`eic_context_v2.py`): outcome terms expanded to trial vocabulary, excerpt
  windows ranked by outcome data, every added study shown, a shared budget of 42,000 characters per
  hop.
- EIC + Estimated GRADE (EIC+EG) is the name of the setting called ReGRADE in v1.0. Its GRADE rules
  are those of v1.0, frozen before the seven added reviews were built (`regrade_core.py`,
  `regrade_m11.py`); the domain votes were collected again with the new excerpts, at temperature 0,
  from three voter models that are not subject models (Gemini 3 Flash, Kimi K2.5, GLM-4.6).
- All four settings re-run under one protocol: four subject models, three runs per item,
  temperature 0 (GPT-5-mini at its fixed default), reasoning off (GPT-5-mini at minimal effort),
  at most 1,200 output tokens, through OpenRouter.

Files
- `qa_pairs.json` is replaced by `items_v2.json`; results are in `results/v2_*.json`,
  `results/eg_*.json` and `results/responses/`. The contamination audit covers all 1,409 items.

## v1.0 (first submission)

Three reviews (CD010216, CD002042, CD004366), 539 items. Git tag `v1.0`.
