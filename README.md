# LESBench

LESBench (Living Evidence Synthesis Benchmark) is a benchmark for one step of maintaining a living
systematic review: deciding, for each outcome, whether the GRADE certainty of the evidence should
change when the review is updated, and why. It is built from the complete version histories of
three Cochrane living reviews:

| id | Review | Cochrane ID | Versions with GRADE |
|---|---|---|---|
| `review1` | Electronic cigarettes for smoking cessation | CD010216 | 9 (2014-2025) |
| `review2` | Transfusion thresholds and other strategies for guiding red blood cell transfusion | CD002042 | 3 (2016-2025) |
| `review3` | Exercise for depression | CD004366 | 2 (2013, 2026) |

The benchmark has 539 items in five task categories (State Lookup, Change Detection, Change
Explanation, Stale-Claim Verification, Abstention), 507 of them scored by the hard gate.

## Settings

The paper evaluates four settings, which differ only in the context placed before each question:
Parametric (none), Gold Context (the published record the answer comes from), EIC (the prior state
and the new trial reports) and EIC + Estimated GRADE (EIC+EG: EIC plus the re-pooled estimate and a
tier estimated from it by GRADE rules). **EIC+EG is called ReGRADE (`regrade`) in file names, result
keys and code.**

## Categories and item formats

Every item has two labels:

- `category`: one of the five task categories above. All results are reported by category.
- `task_type`: the item's format (multiple choice, ordering, a statement to check, a short tier
  answer, and so on). The scorer uses it to decide how to read an answer. `data/taxonomy.json`
  maps each format to its category.

`scored` marks the 507 items the hard gate scores. The other 32 are kept for completeness: 31
free-text explanation items whose question named the answer, replaced by rewritten items, and one
item whose gold key contradicts itself.

## Contents

```
data/
  review1/ review2/ review3/
    qa_pairs.json              items (plus qa_pairs_additions.json)
    value-timelines.json       per outcome and version: tier, effect estimate, studies, participants,
                               and the per-domain downgrade levels
    eic_construction_data.json each hop's prior version and the studies added or removed
    review_context.json        population, intervention and comparison labels
    version-history.json       dated update events
    trials.json                study labels (with DOIs where collected)
  taxonomy.json                task type -> task category
  contamination_audit.json     per item and model: answer public before the training cutoff or not
  same_trial_relabels.json     trials that changed citation label between versions
  full_pool_item_ids.json, eic_matched_item_ids.json
  MANIFEST.json                sha256 of every data file
results/
  <setting>_responses.json     every model response, its final answer and hard-gate verdict
  regrade_state_cache.json     EIC+EG's estimated state per hop, with the domain votes
  regrade_hop_states.json      the state shown to the models next to the published tier
  final_results.json, statistical_analysis.json, baselines.json, failure_analysis.json
code/                          scorer, the four settings and the analysis
```

## What is not included

To respect the copyright of the reviews and the trial reports, the release contains no text
copied from them:

- **Trial reports.** The EIC and EIC+EG settings show models excerpts of the trials added in an
  update. The texts are not distributed. To run these settings, put each review's trial texts in
  `data/<review>/paper_texts.json` as `{"<study label>": "<full text>"}`, using the labels in
  `trials.json`. Without that file the context lists the added studies by name only.
- **GRADE footnotes.** Each Summary of Findings footnote is replaced by its per-domain levels, for
  example "Downgraded two levels for risk of bias. Downgraded one level for imprecision." The
  EIC+EG rules read the levels in exactly the same way as the original text.
- **Update descriptions.** `version-history.json` keeps each event's date and type, not the
  review authors' description of it.
- **Copied passages in model output.** Any run of eight or more words that a model copied from a
  review or trial report is replaced by `[...]` in the saved responses.

Because of these replacements, prompts rebuilt from this release differ slightly from the ones the
models saw, so their hashes will not match `prompt_sha256` in the results. All scores are computed
from the saved responses and reproduce exactly.

## Reproducing the paper's numbers

No API calls are needed. From `code/`:

```
python check_scorer.py           # data checksums, gold self-test, 43 scorer unit cases
python compute_final_results.py  # accuracy by setting, model and category
python baselines.py              # chance, copy-prior-tier and estimated-tier references
python export_hop_states.py      # EIC+EG's state per hop (from the saved votes)
python statistical_analysis.py   # bootstrap intervals and paired tests (a few minutes)
python failure_analysis.py       # error types of the failing EIC and EIC+EG responses
```

The analysis scripts rewrite the files in `results/`; their contents should not change.

## Running the settings

Requires Python 3.10 or later and `pip install -r requirements.txt`. All models are called through
OpenRouter. Copy `api_keys.local.json.example` to `api_keys.local.json` (or set
`OPENROUTER_API_KEY`). New runs are written to `runs/` and resume from their checkpoints.

```
python run_parametric_all3.py --all-items
python run_gold_context_all3.py --all-items
python run_eic_v1.py                                   # EIC
python run_regrade.py --condition regrade_v2 --sample ../data/full_pool_item_ids.json   # EIC+EG
```

`run_regrade.py` reuses the domain votes in `results/regrade_state_cache.json`, so it makes no
voting calls for the hops already resolved. The runners also collect ratings from an LLM judge
panel; these are not used for any reported result.

## Licence

Code: MIT (see `LICENSE`). Data: CC BY-NC 4.0 (see `DATA_LICENSE.md`). The benchmark is a research
resource for evaluating language models and must not be used to make clinical decisions.

## Citation

Anonymous. 2026. LESBench: Can language models reliably update evidence certainty in living
evidence synthesis? Under review.
