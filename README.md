# LESBench

**Paper:** [LESBench: Can Language Models Reliably Update Evidence Certainty in Living Evidence Synthesis?](https://arxiv.org/abs/2612.21062) (arXiv:2612.21062)

LESBench (Living Evidence Synthesis Benchmark) is a benchmark for one step of maintaining a living
systematic review: deciding, for each outcome, whether the GRADE certainty of the evidence should
change when the review is updated, and why. It is built from the complete version histories of ten
Cochrane reviews:

| id | Review | Cochrane ID | Versions with GRADE |
|---|---|---|---|
| `review1` | Electronic cigarettes for smoking cessation | CD010216 | 10 (2014-2026) |
| `review2` | Transfusion thresholds and other strategies for guiding red blood cell transfusion | CD002042 | 3 (2016-2025) |
| `review3` | Exercise for depression | CD004366 | 2 (2013, 2026) |
| `review4` | Convalescent plasma for people with COVID-19 | CD013600 | 4 (2021-2026) |
| `review5` | Neoadjuvant chemotherapy before surgery versus surgery followed by chemotherapy for initial treatment in advanced epithelial ovarian cancer | CD005343 | 5 (2019-2026) |
| `review6` | Early erythropoiesis-stimulating agents in preterm or low-birthweight infants | CD004863 | 3 (2017-2026) |
| `review7` | Clinically indicated removal versus routine removal of peripheral venous catheters | CD007798 | 5 (2010-2026) |
| `review8` | Interventions to promote patient utilisation of cardiac rehabilitation | CD007131 | 2 (2019, 2026) |
| `review9` | Swallowing therapy for dysphagia in acute and subacute stroke | CD000323 | 2 (2018, 2026) |
| `review10` | Music-based therapeutic interventions for people with dementia | CD003477 | 3 (2017-2025) |

The benchmark has 1,409 items in five task categories: State Lookup (508), Change Detection (108),
Change Explanation (176), Stale-Claim Verification (529) and Abstention (88). They come from 223
outcome threads and 176 version-to-version transitions. Every state was transcribed from the
official Cochrane PDF of each version and checked by hand against it.

This is version 2.0, the version of the revised paper. Version 1.0 (three reviews, 539 items), the
version of the first submission, is the git tag `v1.0`. See `CHANGELOG.md` for what changed.

## Settings

The paper evaluates four settings, which differ only in the context placed before each question:

- **Parametric**: no context.
- **Gold Context**: the published record the answer comes from.
- **EIC** (Evidence-Increment Context): the prior rating and the new trial reports, what a review
  team starts from at an update.
- **EIC + Estimated GRADE (EIC+EG)**: EIC plus the updated pooled estimate and a rating derived from
  it by GRADE rules, with a three-model vote on the domains the rules cannot decide. It is a
  reference setting, not a proposed method. In v1.0 file names it is called ReGRADE.

Four subject models (Claude Haiku 4.5, DeepSeek-V3.1, Qwen3-235B-A22B-2507, GPT-5-mini) answer every
item three times at temperature 0 (GPT-5-mini at its fixed default), through OpenRouter. EIC and
EIC+EG are asked on the 1,302 items of the nine reviews with update increments (CD000323 has no EIC
hop). The paper compares all four settings on the 967 of these whose added studies all have a trial
report (`results/subsets/text_complete.json`).

## Categories and item formats

Every item has two labels:

- `category`: one of the five task categories. All results are reported by category.
- `task_type`: the item's format (multiple choice, ordering, a statement to check, a short tier
  answer, and so on). `data/taxonomy.json` maps each format to its category.

Each item's `gold` holds the structured answer the scorer checks; `answer` is a readable version.
Every question that asks for a tier also offers "cannot be determined", which is the correct
answer only where the review published no rating.

## Contents

```
data/
  review1/ ... review10/
    items_v2.json              the items, with structured gold answers
    value-timelines.json       per outcome thread and version: tier, effect estimate, studies,
                               participants and the per-domain downgrade levels
    eic_construction_data.json each hop's prior version and the studies added or removed
    abstention_cases.json      every (outcome, version) where the review published no rating, and why
    answerability_v2.json      per item and setting: whether the setting's inputs are complete
    review_context.json        population, intervention and comparison labels
    version-history.json       dated update events
    trials.json                study labels with bibliographic details
  taxonomy.json                task type -> task category
  same_trial_relabels.json     trials listed under a different citation label in two versions
  contamination_audit.json     per item: the latest version date its answer depends on, against the
                               paper's split date and each model's training cutoff
  MANIFEST.json                sha256 of every data file
results/
  responses/<setting>/<model>/run<k>.jsonl   the scored answer of every item, model and run
  prompt_hashes/<setting>.json               sha256 of every prompt the models were sent
  run_config.json                            models, runs, token limit, prompt version
  v2_four_settings.json        the four settings on the item sets (the paper's main results)
  v2_final_results.json        Parametric and Gold Context on all 1,409 items
  baselines_v2.json            chance, majority and copy-the-prior-tier baselines
  eg_states_v2.json            EIC+EG's estimated state per hop, with the domain votes as levels
  eg_analysis_v2.json          EIC+EG: state accuracy and how answers follow the state
  paper_numbers_v2.json        further numbers of the paper (statistics, contamination split)
  subsets/                     the item sets and the results and baselines on each
code/                          scorer, item generator, validators, context builders, runner, analysis
```

## What is not included

To respect the copyright of the reviews and the trial reports, the release contains no text
copied from them:

- **Trial reports.** The EIC and EIC+EG settings show models excerpts of the trials added in an
  update. The texts are not distributed, and neither are the prompts that contain them; only each
  prompt's sha256 is (`results/prompt_hashes/`). To run these settings, put each review's trial texts
  in `data/<review>/paper_texts.json` as `{"<study label>": "<full text>"}`, using the labels in
  `trials.json`; where one label names a different paper at a later version, the key
  `"<study label> @pubN"` holds that version's text. Without the file the context lists the added
  studies by name only.
- **GRADE footnotes.** Each Summary of Findings footnote is replaced by its per-domain levels, for
  example "Downgraded two levels for risk of bias. Downgraded one level for imprecision." The
  EIC+EG rules read the levels in exactly the same way as the original text.
- **Update descriptions.** `version-history.json` keeps each event's date and type, not the
  review authors' description of it.
- **Copied passages in model output.** Any run of eight or more words that a model copied from a
  review or trial report is replaced by `[...]` in the saved responses. Runs that also occur in
  the released data (for example an outcome label repeated from the question) are kept. The
  replacement changes no score: every answer receives the same verdict before and after it.
- **EIC+EG vote logs.** The voters' answers quote the trial excerpts. `eg_states_v2.json` keeps
  each vote as the level it gave.

Prompts rebuilt from this release without the trial texts differ from the ones the models saw, so
their hashes will not match. All scores are computed from the saved responses and reproduce
exactly.

## Reproducing the paper's numbers

No API calls are needed. Requires Python 3.10 or later and `pip install -r requirements.txt`.
From `code/`:

```
python test_scoring_v2.py       # 107 adversarial scorer cases
python validate_items.py        # item checks V1-V12, every gold answer passes the scorer
python final_audit_v2.py        # items re-derived from the timelines and the question text
python baselines_v2.py          # chance, majority and prior-tier baselines (all items)
python v2_results.py            # Parametric and Gold Context on all items
python v2_four_settings.py      # the four settings on every item set (main results)
python eg_analysis_v2.py        # EIC+EG's states and how the answers follow them
python paper_numbers_v2.py      # statistics, abstention, contamination split
```

The baselines and results on a subset use the files in `results/subsets/`, for example
`python baselines_v2.py --items ../results/subsets/text_complete.json --out ../results/subsets/baselines_text_complete.json`
and then `python v2_results.py --items ../results/subsets/text_complete.json --baselines ../results/subsets/baselines_text_complete.json --out ../results/subsets/results_text_complete.json`.
The scripts rewrite the files in `results/`; their results should not change (only the provenance
fields, which name the files read, differ from the released copies).

The item sets (`eic_subsets.py`) and the answerability labels (`answerability.py`) depend on which
trial reports have a text, so they are released as data and rebuilt only with the trial texts.

## Running the settings

All models are called through OpenRouter. `build_run_package.py` writes a self-contained run package
(prompts, items, model configuration, scorer and a MANIFEST) to `laptop_run/`:

```
python build_run_package.py --settings parametric gold
python build_run_package.py --settings eic eic_eg --out ../laptop_eic   # needs the trial texts
```

In the package, copy `api_keys.local.json.example` to `api_keys.local.json` with your OpenRouter key
(or set `OPENROUTER_API_KEY`), then run `python run.py --pilot` and `python run.py`; `python score.py` scores the logs. Runs resume
from their checkpoints, and an answer whose prompt changed is asked again.

## Licence

Code: MIT (see `LICENSE`). Data: CC BY-NC 4.0 (see `DATA_LICENSE.md`). The benchmark is a research
resource for evaluating language models and must not be used to make clinical decisions.

## Citation

If you use LESBench, please cite [the paper](https://arxiv.org/abs/2612.21062):

```bibtex
@misc{tonny2026lesbench,
  title         = {{LESBench}: Can Language Models Reliably Update Evidence Certainty in Living Evidence Synthesis?},
  author        = {Tonny, Joytun and Rahman, Sajidur and Sayeedi, Md. Faiyaz Abdullah and Mukta, Saddam and Arefeen, Md Adnan and Sadeque, Farig and Shatabda, Swakkhar},
  year          = {2026},
  eprint        = {2612.21062},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.21062}
}
```

Please also cite the ten source reviews listed in `DATA_LICENSE.md`.
