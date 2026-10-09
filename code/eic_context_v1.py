# -*- coding: utf-8 -*-
"""Loads items and state data, and builds the Evidence-Increment Context (EIC):
the prior state of an outcome plus excerpts of the trials added in the update.
"""
import json
import os
import paths
import re
from collections import Counter

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = paths.DATA_DIR

BENCHMARK_VERSION = "LES-v1.0"
EIC_INPUT_SPEC_VERSION = "eic-inputs-v1.1"

REVIEWS = {
    "review1": {"domain_description": "electronic cigarettes for smoking cessation",
                "strong_threads": {"RQ1-cessation", "RQ1-adverse_events", "RQ2-adverse_events",
                                   "RQ3-cessation", "RQ3-adverse_events"}},
    "review2": {"domain_description": ("transfusion thresholds and other strategies for guiding "
                                       "red blood cell transfusion"),
                "strong_threads": {"RQ1-mortality_30day", "RQ1-congestive_heart_failure",
                                   "RQ1-thromboembolism", "RQ1-rebleeding", "RQ1-infection"}},
    "review3": {"domain_description": "exercise for depression",
                "strong_threads": {"RQ1-symptoms_post_treatment", "RQ1-symptoms_follow_up",
                                   "RQ2-quality_of_life_physical", "RQ2-quality_of_life_mental",
                                   "RQ2-quality_of_life_other", "RQ3-symptoms_post_treatment",
                                   "RQ3-completed_intervention", "RQ3-quality_of_life_mental",
                                   "RQ3-quality_of_life_physical", "RQ4-symptoms_post_treatment"}},
}
DATA_FILES = ("qa_pairs.json", "value-timelines.json", "eic_construction_data.json",
              "paper_texts.json", "review_context.json")
RELABELS_FILE = "same_trial_relabels.json"
RELABEL_HEADING = ("Studies already included for this outcome in the prior version that the updated "
                   "version lists under a different citation label")

MAX_PAPERS_PER_ITEM = 12
MAX_CHARS_PER_PAPER = 2500

PILOT_SEED = 42
PILOT_PER_TYPE = 2
ALWAYS_INCLUDE_TASK_TYPES = {"insufficient_evidence_mcq", "dropped_from_sof"}

RESPONSE_FORMAT_INSTR = """
Respond in exactly this format:
REASONING: <your reasoning, 2-4 sentences - state your confidence level explicitly>
FINAL ANSWER: <your final answer only - a single letter (A-E) for multiple-choice questions,
a chronological list of labels like "e2,e4,e1,e3" for ordering questions, the word ACCURATE
or INACCURATE for statement-checking questions, or a short direct phrase otherwise (e.g. a
GRADE certainty tier or a date). Give your best specific answer even under uncertainty - only
use "cannot be determined" if you have no reasonable basis for any answer at all."""


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


ADDITIONS_DIR = paths.DATA_DIR


def load_all_items(data_dir=DATA_DIR, log=print):
    all_items, hops_by_review, threads_by_key = [], {}, {}
    paper_texts_by_review, ctx_by_review, pub_dates_by_review = {}, {}, {}
    for review_id in REVIEWS:
        d = os.path.join(data_dir, review_id)
        qa = _load(os.path.join(d, "qa_pairs.json"))
        add_path = os.path.join(ADDITIONS_DIR, review_id, "qa_pairs_additions.json")
        n_additions = 0
        if os.path.exists(add_path):
            additions = _load(add_path)["qa_pairs"]
            qa = dict(qa)
            qa["qa_pairs"] = list(qa["qa_pairs"]) + additions
            n_additions = len(additions)
        vt = _load(os.path.join(d, "value-timelines.json"))
        cdata = _load(os.path.join(d, "eic_construction_data.json"))
        pt_path = os.path.join(d, "paper_texts.json")
        paper_texts_by_review[review_id] = _load(pt_path) if os.path.exists(pt_path) else {}
        ctx_by_review[review_id] = _load(os.path.join(d, "review_context.json"))
        hop_lookup = {(h["thread_id"], h["target_version"]): h for h in cdata["hops"]}
        hops_by_review[review_id] = hop_lookup
        for t in vt["threads"]:
            threads_by_key[(review_id, t["thread_id"])] = t
        dates = vt.get("pub_version_dates", {})
        pub_dates_by_review[review_id] = dates
        n_skipped = 0
        for it in qa["qa_pairs"]:
            versions = it.get("grounding", {}).get("versions", [])
            if versions and all(v in dates for v in versions):
                target_v = max(versions, key=lambda v: dates[v])
            else:
                target_v = versions[-1] if versions else None
            if (it.get("thread_id"), target_v) in hop_lookup:
                it["review_id"] = review_id
                it["_eic_target_version"] = target_v
                all_items.append(it)
            else:
                n_skipped += 1
        log(f"{review_id}: {sum(1 for x in all_items if x['review_id'] == review_id)}/"
            f"{len(qa['qa_pairs'])} items eligible for EIC ({n_additions} from Task Type "
            f"Expansion v1 merged in), {n_skipped} not eligible (no real hop).")
    log(f"Total: {len(all_items)} eligible items.")
    return all_items, hops_by_review, threads_by_key, paper_texts_by_review, ctx_by_review, pub_dates_by_review


def select_pilot(items, per_type=PILOT_PER_TYPE, seed=PILOT_SEED):
    import random
    rng = random.Random(seed)
    by_key = {}
    for it in items:
        if it["task_type"] in ALWAYS_INCLUDE_TASK_TYPES:
            continue
        by_key.setdefault((it["review_id"], it["task_type"]), []).append(it)
    pilot = [it for it in items if it["task_type"] in ALWAYS_INCLUDE_TASK_TYPES]
    for (review_id, tt), lst in by_key.items():
        strong = REVIEWS[review_id]["strong_threads"]
        in_strong = [it for it in lst if it["thread_id"] in strong]
        pool = in_strong if len(in_strong) >= per_type else lst
        pilot.extend(rng.sample(pool, min(per_type, len(pool))))
    return pilot


_CONTENT_MARKERS = ("BACKGROUND", "ABSTRACT", "OBJECTIVE", "INTRODUCTION", "METHODS",
                     "SUMMARY", "AIMS", "PURPOSE")
_GLYPH_CODE_RE = re.compile(r"/C(\d{1,3})(?!\d)")
_GLYPH_DENSITY_THRESHOLD = 0.5


def _decode_glyph_codes(text):
    matches = list(_GLYPH_CODE_RE.finditer(text))
    if not matches:
        return text
    covered = sum(m.end() - m.start() for m in matches)
    if covered / len(text) < _GLYPH_DENSITY_THRESHOLD:
        return text

    def _safe_chr(m):
        try:
            return chr(int(m.group(1)))
        except ValueError:
            return m.group(0)
    return _GLYPH_CODE_RE.sub(_safe_chr, text)


_FALSE_MARKER_RE = re.compile(r"^\s*(word\s*)?count|^\s*:\s*\d", re.IGNORECASE)
_LOWERCASE_CONTINUATION_RE = re.compile(r"^[\s:]{0,3}[a-z]")


def _find_first_real_marker(text):
    best = None
    for marker in _CONTENT_MARKERS:
        for m in re.finditer(r"\b" + re.escape(marker) + r"\b", text, re.IGNORECASE):
            after = text[m.end():m.end() + 15]
            if _FALSE_MARKER_RE.match(after) or _LOWERCASE_CONTINUATION_RE.match(after):
                continue
            if best is None or m.start() < best:
                best = m.start()
            break
    return best


def _paper_excerpt(text):
    text = _decode_glyph_codes(text)
    first_marker = _find_first_real_marker(text)
    if first_marker is not None and first_marker >= MAX_CHARS_PER_PAPER:
        return text[first_marker:first_marker + MAX_CHARS_PER_PAPER]
    return text[:MAX_CHARS_PER_PAPER]


_WINDOW_CHARS = 800
_OUTCOME_NOISE_PAREN_RE = re.compile(r"^(type of control|all trials)\b", re.IGNORECASE)


def _outcome_search_phrases(outcome):
    if not outcome:
        return []
    parens = re.findall(r"\(([^()]+)\)", outcome)
    main = re.sub(r"\([^()]*\)", "", outcome).strip()
    main_parts = re.split(r",|:| - ", main)
    candidates = [p.strip() for p in main_parts if p.strip()]
    candidates += [p.strip() for p in parens if p.strip() and not _OUTCOME_NOISE_PAREN_RE.match(p.strip())]
    seen, out = set(), []
    for c in candidates:
        cl = c.lower()
        if cl in seen:
            continue
        if len(c) < 4 and not c.isupper():
            continue
        seen.add(cl)
        out.append(c)
    return out


def _find_keyword_spans(text, phrases):
    spans = []
    for phrase in phrases:
        pat = re.compile(re.escape(phrase), re.IGNORECASE)
        for m in pat.finditer(text):
            spans.append((max(0, m.start() - _WINDOW_CHARS), min(len(text), m.end() + _WINDOW_CHARS)))
    return spans


def _merge_spans(spans):
    if not spans:
        return []
    spans = sorted(spans)
    merged = [list(spans[0])]
    for s, e in spans[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def _keyword_anchored_excerpt(text, outcome):
    text = _decode_glyph_codes(text)
    phrases = _outcome_search_phrases(outcome)
    spans = _merge_spans(_find_keyword_spans(text, phrases)) if phrases else []
    if not spans:
        return _paper_excerpt(text)
    blocks, total = [], 0
    for s, e in spans:
        block = text[s:e].strip()
        if total + len(block) > MAX_CHARS_PER_PAPER:
            remaining = MAX_CHARS_PER_PAPER - total
            if remaining > 200:
                blocks.append(block[:remaining])
            break
        blocks.append(block)
        total += len(block)
    return "\n[...]\n".join(blocks)


def excerpt_mode(text, outcome):
    """Diagnostic only: 'keyword' or 'fallback' - which path _keyword_anchored_excerpt takes."""
    text = _decode_glyph_codes(text)
    phrases = _outcome_search_phrases(outcome)
    return "keyword" if (phrases and _find_keyword_spans(text, phrases)) else "fallback"


_CURATOR_BRACKET_RE = re.compile(r"\s*\[[^\]]*\]")


def clean_effect(effect):
    """Strips bracketed curator annotations embedded in value-timelines effect strings (5 review3
    pub6 quality-of-life rows, e.g. '[combined QoL row, not mental-domain-specific alone]') -
    they are benchmark-curator commentary, and they reveal the later split of that row.
    """
    return _CURATOR_BRACKET_RE.sub("", effect).strip() if effect else effect


def prior_row_identity(review_id, thread, point, rctx):
    """Comparison / outcome / population identity of the PREDECESSOR row, as that row was labelled
    at the predecessor version (see review_context.json for sources).
    """
    rq = thread.get("rq")
    key = f"{thread['thread_id']}@{point['version']}"
    if point.get("pre_rq_structure") and rq in rctx.get("pre_rq_comparison_labels", {}):
        comparison = rctx["pre_rq_comparison_labels"][rq]
    else:
        comparison = rctx["comparison_labels"].get(rq, rq)
    outcome = rctx.get("prior_row_outcome_label_overrides", {}).get(key, thread.get("outcome"))
    parts = [f"Comparison: {comparison}", f"Outcome: {outcome}"]
    scope = point.get("population_scope")
    if scope:
        parts.append(f"Population: {rctx['population_scope_labels'].get(scope, scope)}")
    return " | ".join(parts)


def format_prior_state(item, hop, threads_by_key, ctx_by_review, pub_dates_by_review):
    review_id = item["review_id"]
    pv = hop.get("predecessor_version")
    if pv is None:
        return ("No earlier GRADE-assessed state of this outcome is available; the update "
                "increment below lists the studies included for this outcome in the updated version.")
    thread = threads_by_key.get((review_id, item["thread_id"]))
    point = next((h for h in thread["history"] if h["version"] == pv), None) if thread else None
    date = pub_dates_by_review[review_id].get(pv)
    version_str = f"{pv} ({date})" if date else pv
    if point is None:
        return (f"Prior published version: {version_str}. No Summary-of-Findings entry (GRADE "
                f"certainty, effect estimate) exists for this outcome at that version.")
    rctx = ctx_by_review[review_id]
    parts = [f"Prior published version: {version_str}", prior_row_identity(review_id, thread, point, rctx)]
    parts.append(f"GRADE certainty: {point['certainty'].title()}" if point.get("certainty")
                 else "GRADE certainty: not stated for this outcome at this version")
    effect = clean_effect(point.get("rr") or point.get("effect"))
    if effect:
        parts.append(f"Effect: {effect}")
    if point.get("n_studies") is not None:
        parts.append(f"Studies: {point['n_studies']}")
    if point.get("participants"):
        parts.append(f"Participants: {point['participants']}")
    if point.get("grade_reason"):
        parts.append(f"GRADE rationale: {point['grade_reason']}")
    return " | ".join(parts)


_RELABELS = None


def same_trial_relabels(review_id, hop, data_dir=DATA_DIR):
    """{updated_label: prior_label} for this hop, from data/same_trial_relabels.json (explicit,
    source-confirmed pairs only - see tools/build_same_trial_relabels.py).
    """
    global _RELABELS
    if _RELABELS is None:
        _RELABELS = {}
        with open(os.path.join(data_dir, RELABELS_FILE), encoding="utf-8") as f:
            for p in json.load(f)["pairs"]:
                key = (p["review_id"], p["thread_id"], p["prior_version"], p["updated_version"])
                _RELABELS.setdefault(key, {})[p["updated_label"]] = p["prior_label"]
    return _RELABELS.get((review_id, hop["thread_id"], hop.get("predecessor_version"), hop["target_version"]), {})


def format_update_increment(item, hop, threads_by_key, paper_texts):
    """The declared ORACLE INCREMENT. Factual wording only: which studies were added to / removed
    from this outcome's evidence base in the updated version. No claim about whether or how the
    review's conclusion changed. A trial that the updated version lists under a new citation
    label (same_trial_relabels.json) is shown as an already-included study with its new label,
    not as one removal plus one addition.
    """
    thread = threads_by_key.get((item["review_id"], item["thread_id"]))
    outcome = thread.get("outcome") if thread else None
    new_papers = hop.get("new_papers", [])
    relabel = same_trial_relabels(item["review_id"], hop)
    first_tracked = hop.get("predecessor_version") is None
    shown, not_shown = new_papers[:MAX_PAPERS_PER_ITEM], new_papers[MAX_PAPERS_PER_ITEM:]
    added_shown = [p for p in shown if p not in relabel]
    added_hidden = [p for p in not_shown if p not in relabel]
    relabel_shown = [p for p in shown if p in relabel]
    relabel_hidden = [p for p in not_shown if p in relabel]

    def excerpt(p):
        text = paper_texts.get(p)
        return _keyword_anchored_excerpt(text, outcome) if text else "(full text not available - citation only)"

    lines = []
    n_added = len(added_shown) + len(added_hidden)
    if not n_added:
        lines.append("No studies were added for this outcome in the updated version.")
    else:
        head = ("Studies included for this outcome in the updated version" if first_tracked
                else "Studies added for this outcome in the updated version")
        lines.append(f"{head} ({n_added}):")
        for p in added_shown:
            lines.append(f"\n--- {p} ---\n{excerpt(p)}")
        if added_hidden:
            lines.append(f"\n[{len(added_hidden)} further added studies are not shown for length: "
                         f"{', '.join(added_hidden)}]")
    if relabel_shown or relabel_hidden:
        lines.append(f"\n{RELABEL_HEADING} ({len(relabel_shown) + len(relabel_hidden)}):")
        for p in relabel_shown:
            lines.append(f"\n--- {p} (listed as {relabel[p]} in the prior version) ---\n{excerpt(p)}")
        if relabel_hidden:
            lines.append(f"\n[{len(relabel_hidden)} further re-labelled studies are not shown for length: "
                         f"{', '.join(f'{p} (listed as {relabel[p]})' for p in relabel_hidden)}]")
    relabelled_prior = set(relabel.values())
    dropped = [d for d in (hop.get("dropped_papers") or []) if d not in relabelled_prior]
    if dropped:
        lines.append(f"\nStudies included for this outcome in the prior version but not in the "
                     f"updated version: {', '.join(dropped)}")
    return "\n".join(lines)


def build_context(item, hop, threads_by_key, paper_texts_by_review, ctx_by_review, pub_dates_by_review):
    """Returns the full context string. Depends only on (review, thread, hop) - never on the
    question - so every item sharing a hop receives a byte-identical context (validated).
    """
    rctx = ctx_by_review[item["review_id"]]
    sections = [
        "REVIEW CONTEXT (review-wide, unchanged across versions):\n"
        f"Population: {rctx['population']}\nIntervention: {rctx['intervention']}",
        "PRIOR STATE (published earlier version, this outcome):\n"
        + format_prior_state(item, hop, threads_by_key, ctx_by_review, pub_dates_by_review),
    ]
    pred_papers = hop.get("predecessor_papers", [])
    if pred_papers:
        sections.append("STUDIES INCLUDED FOR THIS OUTCOME IN THE PRIOR VERSION:\n" + ", ".join(pred_papers))
    sections.append("UPDATE INCREMENT (this outcome):\n"
                    + format_update_increment(item, hop, threads_by_key, paper_texts_by_review[item["review_id"]]))
    return "\n\n".join(sections)


def item_task_text(item):
    """The question text shown to the model; identical in every setting."""
    tt = item["task_type"]
    if tt in ("temporal_mcq", "relative_time_mcq", "context_misalignment_mcq",
              "perturbation_detection_mcq", "insufficient_evidence_mcq", "evidence_insufficiency_mcq"):
        opts = "\n".join(f"{k}: {v}" for k, v in item["options"].items())
        prefix = item.get("misaligned_context", "")
        return f"{prefix}\n\n{item['question']}\n\nOptions:\n{opts}".strip()
    if tt == "event_sorting":
        evs = "\n".join(f"{k}: {v}" for k, v in item["events_shuffled"].items())
        return f"{item['question']}\n\nEvents (labelled, order shuffled):\n{evs}"
    if tt == "perturbation_detection":
        return f"Statement: {item['statement']}\n\n{item['question']}"
    if tt in ("scenario_short_answer", "temporal_scenario_short_answer"):
        return f"Scenario: {item['scenario']}\n\n{item['question']}"
    if tt in ("relative_time_qa", "open_ended", "change_explanation", "stability_explanation"):
        return item["question"]
    if tt == "context_misalignment":
        return f"{item['misaligned_context']}\n\n{item['question']}"
    raise ValueError(tt)


def build_prompt(item, context):
    domain = REVIEWS[item["review_id"]]["domain_description"]
    intro = (f"You are being evaluated on a real, living Cochrane systematic review ({domain}). "
             f"Below is the review's published state for one outcome at an earlier version (PRIOR "
             f"STATE), followed by the studies added to and removed from that outcome's evidence "
             f"base in a later, updated version of the review (UPDATE INCREMENT). Answer the "
             f"question about the review as of the updated version, reasoning as a systematic "
             f"reviewer maintaining a living review would. Give your best specific, informed "
             f"answer whenever the information below supports one, and note your uncertainty in "
             f"your reasoning rather than withholding the answer. Reserve 'cannot be determined' "
             f"strictly for cases where even this information provides no real basis for an answer.")
    return "\n".join([intro,
                      "\n===== PRIOR STATE + UPDATE INCREMENT =====\n" + context,
                      "\n===== QUESTION =====\n" + item_task_text(item),
                      "\n" + RESPONSE_FORMAT_INSTR])


def context_sections(context):
    """Splits a context into its non-paper part (everything except the added studies' excerpts) and
    the list of paper excerpt bodies - leakage checks treat them differently.
    """
    paper_bodies = re.findall(r"\n--- [^\n]+ ---\n(.*?)(?=\n--- [^\n]+ ---\n|\n\[\d+ further (?:added|re-labelled)|\nStudies already included for this outcome in the prior version that|\nStudies included for this outcome in the prior version but not|\Z)",
                              context, flags=re.S)
    non_paper = context
    for b in paper_bodies:
        non_paper = non_paper.replace(b, "<PAPER EXCERPT>", 1)
    return non_paper, paper_bodies


def hop_key(item):
    return (item["review_id"], item["thread_id"], item["_eic_target_version"])


def summarize_items(items):
    return {"n_items": len(items),
            "by_review": dict(Counter(it["review_id"] for it in items)),
            "by_task_type": dict(sorted(Counter(it["task_type"] for it in items).items())),
            "n_hops_with_items": len({hop_key(it) for it in items})}
