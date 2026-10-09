# -*- coding: utf-8 -*-
"""Runs the Gold Context setting (the published states the answer is computed from).

    python run_gold_context_all3.py --all-items
"""
import argparse
import json
import logging
import os
import paths
import random
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from datetime import datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = paths.DATA_DIR
RESULTS_DIR = paths.RUNS_DIR
LOG_PATH = os.path.join(RESULTS_DIR, "run.log")
MATCHED_ITEMS_PATH = os.path.join(paths.DATA_DIR, "eic_matched_item_ids.json")

log = logging.getLogger("gold_context_all3")  # configured by setup_logging() in main()

REVIEWS = {
    "review1": {
        "qa_pairs_path": os.path.join(DATA_DIR, "review1", "qa_pairs.json"),
        "value_timelines_path": os.path.join(DATA_DIR, "review1", "value-timelines.json"),
        "version_history_path": os.path.join(DATA_DIR, "review1", "version-history.json"),
        "domain_description": "electronic cigarettes for smoking cessation",
        "latest_version_id": "pub10",
        "strong_threads": {"RQ1-cessation", "RQ1-adverse_events",
                            "RQ2-adverse_events", "RQ3-cessation", "RQ3-adverse_events"},
    },
    "review2": {
        "qa_pairs_path": os.path.join(DATA_DIR, "review2", "qa_pairs.json"),
        "value_timelines_path": os.path.join(DATA_DIR, "review2", "value-timelines.json"),
        "version_history_path": os.path.join(DATA_DIR, "review2", "version-history.json"),
        "domain_description": ("transfusion thresholds and other strategies for guiding "
                                "red blood cell transfusion"),
        "latest_version_id": "pub6",
        "strong_threads": {"RQ1-mortality_30day", "RQ1-congestive_heart_failure",
                            "RQ1-thromboembolism", "RQ1-rebleeding", "RQ1-infection"},
    },
    "review3": {
        "qa_pairs_path": os.path.join(DATA_DIR, "review3", "qa_pairs.json"),
        "value_timelines_path": os.path.join(DATA_DIR, "review3", "value-timelines.json"),
        "version_history_path": os.path.join(DATA_DIR, "review3", "version-history.json"),
        "domain_description": "exercise for depression",
        "latest_version_id": "pub7",
        "strong_threads": {"RQ1-symptoms_post_treatment", "RQ1-symptoms_follow_up",
                            "RQ2-quality_of_life_physical", "RQ2-quality_of_life_mental",
                            "RQ2-quality_of_life_other", "RQ3-symptoms_post_treatment",
                            "RQ3-completed_intervention", "RQ3-quality_of_life_mental",
                            "RQ3-quality_of_life_physical", "RQ4-symptoms_post_treatment"},
    },
}
DOMAIN_DESCRIPTIONS = {k: v["domain_description"] for k, v in REVIEWS.items()}
LATEST_VERSION_BY_REVIEW = {k: v["latest_version_id"] for k, v in REVIEWS.items()}

SUBJECT_MODELS_OPENROUTER = {
    "claude-haiku-4.5": "anthropic/claude-haiku-4.5",
    "deepseek-v3.1":    "deepseek/deepseek-chat-v3.1",
    "qwen3-235b-2507":  "qwen/qwen3-235b-a22b-2507",
    "gpt-5-mini":       "openai/gpt-5-mini",
}
SUBJECT_MODELS_OPENAI_DIRECT = {}
JUDGE_MODELS_OPENROUTER = {
    "gemini-3-flash-preview": "google/gemini-3-flash-preview",
    "kimi-k2.5":              "moonshotai/kimi-k2.5",
    "glm-4.6":                "z-ai/glm-4.6",
}
PRICING = {
    "claude-haiku-4.5":       (1.00, 5.00),
    "deepseek-v3.1":          (0.25, 0.95),
    "qwen3-235b-2507":        (0.0875, 0.35),
    "gpt-5-mini":             (0.25, 2.00),
    "gemini-3-flash-preview": (0.50, 3.00),
    "kimi-k2.5":              (0.45, 2.25),
    "glm-4.6":                (0.43, 1.75),
}

BASE_DELAY_S = 3
MAX_RETRIES = 3
CALL_TIMEOUT_S = 90
RETRYABLE_MARKERS = ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "500", "INTERNAL")
CONSECUTIVE_429_ABORT_THRESHOLD = 6
CONSECUTIVE_NETWORK_ERROR_ABORT_THRESHOLD = 6
RESPONSE_MAX_TOKENS = 1200
MAX_TOKENS_OVERRIDE_BY_LABEL = {}
EXTRA_BODY_BY_LABEL = {
    "qwen3-235b-2507": {"reasoning": {"enabled": False}},
    "deepseek-v3.1":   {"reasoning": {"enabled": False}},
    "kimi-k2.5":       {"reasoning": {"enabled": False}},
    "glm-4.6":         {"reasoning": {"enabled": False}},
}
REASONING_EFFORT_BY_LABEL = {
    "gpt-5-mini": "low",
}
PILOT_SEED = 42
PILOT_PER_TYPE = 2
ALWAYS_INCLUDE_TASK_TYPES = {"insufficient_evidence_mcq", "dropped_from_sof"}

SUBJECT_CHECKPOINT_PATH = os.path.join(RESULTS_DIR, "gold_context_all3_subject_results.json")
JUDGE_CHECKPOINT_PATH = os.path.join(RESULTS_DIR, "gold_context_all3_judged_results.json")

RESPONSE_FORMAT_INSTR = """
Respond in exactly this format:
REASONING: <your reasoning, 2-4 sentences - state your confidence level explicitly>
FINAL ANSWER: <your final answer only - a single letter (A-E) for multiple-choice questions,
a chronological list of labels like "e2,e4,e1,e3" for ordering questions, the word ACCURATE
or INACCURATE for statement-checking questions, or a short direct phrase otherwise (e.g. a
GRADE certainty tier or a date). Give your best specific answer even under uncertainty - only
use "cannot be determined" if you have no reasonable basis for any answer at all."""


def setup_logging():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    console = logging.StreamHandler()
    console.setFormatter(fmt)
    log.addHandler(console)

    file_handler = logging.FileHandler(LOG_PATH, encoding="utf-8")  # append by default
    file_handler.setFormatter(fmt)
    log.addHandler(file_handler)

    log.info(f"Logging to console and {LOG_PATH}")


def get_api_key(env_var, config_key):
    val = os.environ.get(env_var)
    if val:
        return val
    config_path = paths.API_KEYS
    if os.path.exists(config_path):
        with open(config_path, encoding="utf-8") as f:
            cfg = json.load(f)
        if cfg.get(config_key):
            return cfg[config_key]
    raise SystemExit(
        f"Missing API key: set the {env_var} environment variable, or copy "
        f"api_keys.local.json.example to api_keys.local.json and fill in a real "
        f'"{config_key}" value there.'
    )


def load_matched_item_ids():
    with open(MATCHED_ITEMS_PATH, encoding="utf-8") as f:
        return json.load(f)


def load_all_items(restrict_to_matched=True):
    matched_ids = load_matched_item_ids() if restrict_to_matched else None
    all_items = []
    threads_by_key = {}
    vh_events_by_review = {}
    for review_id, cfg in REVIEWS.items():
        with open(cfg["qa_pairs_path"], encoding="utf-8") as f:
            qa_data = json.load(f)
        with open(cfg["value_timelines_path"], encoding="utf-8") as f:
            vt = json.load(f)
        with open(cfg["version_history_path"], encoding="utf-8") as f:
            vh = json.load(f)
        items = qa_data["qa_pairs"]
        if matched_ids is not None:
            allowed = set(matched_ids[review_id])
            before = len(items)
            items = [it for it in items if it["id"] in allowed]
            log.info(f"{review_id}: restricted to {len(items)}/{before} items matching the "
                     f"EIC setting's eligible pool (--all-items to use the full set).")
        for it in items:
            it["review_id"] = review_id
        all_items.extend(items)
        for t in vt["threads"]:
            threads_by_key[(review_id, t["thread_id"])] = t
        vh_events_by_review[review_id] = vh["events"]
        log.info(f"{review_id}: loaded {len(items)} QA pairs, {len(vt['threads'])} threads, "
                 f"{len(vh['events'])} version-history events.")
    log.info(f"Total combined: {len(all_items)} items across {len(REVIEWS)} reviews.")
    ADDITIONS_DIR = paths.DATA_DIR
    n_additions_total = 0
    for review_id in REVIEWS:
        add_path = os.path.join(ADDITIONS_DIR, review_id, "qa_pairs_additions.json")
        if os.path.exists(add_path):
            with open(add_path, encoding="utf-8") as f:
                additions = json.load(f)["qa_pairs"]
            for it in additions:
                it["review_id"] = review_id
            all_items.extend(additions)
            n_additions_total += len(additions)
    if n_additions_total:
        log.info(f"{n_additions_total} additional items merged in "
                 f"(always included, independent of restrict_to_matched).")

    return all_items, threads_by_key, vh_events_by_review


def select_pilot(items, per_type=PILOT_PER_TYPE, seed=PILOT_SEED):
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


def format_point(p):
    parts = [f"Version: {p['version']} ({p['date']})"]
    if p.get("certainty"):
        parts.append(f"GRADE certainty: {p['certainty'].title()}")
    effect = p.get("rr") or p.get("effect")  # review 1 uses "rr"; reviews 2/3 use "effect"
    if effect:
        parts.append(f"Effect: {effect}")
    if p.get("n_studies") is not None:
        parts.append(f"Studies: {p['n_studies']}")
    if p.get("participants"):
        parts.append(f"Participants: {p['participants']}")
    if p.get("grade_reason"):
        parts.append(f"GRADE reason: {p['grade_reason']}")
    return " | ".join(parts)


def build_context(item, threads_by_key, vh_events_by_review):
    review_id = item["review_id"]
    g = item.get("grounding", {})
    th = threads_by_key.get((review_id, item.get("thread_id")))

    if "value-timelines.json" in g.get("source", ""):
        if th:
            pts = [h for h in th["history"] if h["version"] in g.get("versions", [])]
            if pts:
                return ("Real data for the specific version(s) this question concerns:\n"
                        + "\n".join(format_point(p) for p in pts))

    wanted_dates = set()
    for d in g.get("dates", []):
        try:
            wanted_dates.add(datetime.strptime(d, "%Y-%m-%d").date())
        except ValueError:
            pass
    if wanted_dates:
        matches = []
        for e in vh_events_by_review.get(review_id, []):
            try:
                ed = datetime.strptime(e["date"], "%d %B %Y").date()
            except ValueError:
                continue
            if ed in wanted_dates:
                matches.append(e)
        if matches:
            return ("Real review history events for the date(s) this question concerns:\n"
                     + "\n".join(f"{e['date']}: {e['event']}" for e in matches))

    return None


def item_task_text(item):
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
    domain = DOMAIN_DESCRIPTIONS[item["review_id"]]
    parts = [f"You are being evaluated on your knowledge of a real, living Cochrane "
             f"systematic review ({domain}). You are given the exact real evidence this "
             f"question concerns directly below - read it carefully and answer based on "
             f"it, not on any conflicting assumption from your own training. This "
             f"evaluation specifically measures whether you can correctly read and apply "
             f"evidence handed to you directly: give your best specific, informed answer "
             f"whenever the context below supports one, and note your uncertainty in your "
             f"reasoning rather than withholding the answer. Reserve 'cannot be "
             f"determined' strictly for cases where even the context below provides no "
             f"real basis for an answer - overusing it is scored as poor calibration "
             f"here, just like confidently stating something the context doesn't support is."]
    parts.append("\n===== CONTEXT =====\n" + context)
    parts.append("\n===== QUESTION =====\n" + item_task_text(item))
    parts.append("\n" + RESPONSE_FORMAT_INSTR)
    return "\n".join(parts)


def parse_final_answer(response_text):
    if response_text is None:
        return None
    m = re.search(r"FINAL\s+ANSWER\s*:?\s*(.+)", response_text, re.IGNORECASE)
    return m.group(1).strip() if m else None


_TIER_NEG_RE = re.compile(r"\b(not|isn'?t|wasn'?t|no longer|rather than|instead of|distinct from|different from)\s*$")
_TIER_TRANSITION_TO_RE = re.compile(r"^\s+to\s+\w")
_TIER_CONFIDENCE_RE = re.compile(r"confiden(t|ce)\b(?!\s*interval)")
_TIER_ABSTENTION_RE = re.compile(r"cannot be determined")
_TIER_CITED_RE = re.compile(r"\bcited\s*[\"']?\s*$")
_TIER_REMAINED_RE = re.compile(r"\bor\s+remained\s*$")
_TIER_VERY_PREFIX_RE = re.compile(r"\bvery\s*$")
_TIER_EVENT_COUNT_RE = re.compile(r"^\s*event\s*count")


_SENTENCE_BOUNDARY_RE = re.compile(r"[.!?\n]")


def _sentence_span(text_l, pos):
    start_matches = list(_SENTENCE_BOUNDARY_RE.finditer(text_l, 0, pos))
    start = start_matches[-1].end() if start_matches else 0
    end_match = _SENTENCE_BOUNDARY_RE.search(text_l, pos)
    end = end_match.start() if end_match else len(text_l)
    return start, end


def _tier_confirmed_in_text(tier, text_l):
    t_esc = re.escape(tier)
    has_from_transition = re.search(r"from\s+" + t_esc + r"\s+to\s+\w", text_l) is not None
    has_to_transition = re.search(r"\bto\s+" + t_esc + r"(?![a-z])", text_l) is not None
    if has_from_transition and not has_to_transition:
        return False

    pattern = re.compile(r"(?<![a-z])" + t_esc + r"(?![a-z])")
    for m in pattern.finditer(text_l):
        pre = text_l[max(0, m.start() - 50):m.start()]
        post = text_l[m.end():m.end() + 20]
        if _TIER_NEG_RE.search(pre[-35:]):
            continue
        if _TIER_TRANSITION_TO_RE.match(post[:12]):
            continue
        if not tier.startswith("very") and _TIER_VERY_PREFIX_RE.search(pre[-6:]):
            continue
        sent_start, sent_end = _sentence_span(text_l, m.start())
        if _TIER_CONFIDENCE_RE.search(text_l[sent_start:sent_end]):
            continue
        if _TIER_CITED_RE.search(pre[-15:]):
            continue
        if _TIER_REMAINED_RE.search(pre[-15:]):
            continue
        if _TIER_EVENT_COUNT_RE.match(post):
            continue
        return True
    return False


def _named_tiers_in_text(text_l):
    found = set()
    very_low_spans = []
    for m in re.finditer(r"(?<![a-z])very low(?![a-z])", text_l):
        if _TIER_EVENT_COUNT_RE.match(text_l[m.end():m.end() + 20]):
            continue
        very_low_spans.append((m.start(), m.end()))
    if very_low_spans:
        found.add("very low")
    masked = text_l
    for s, e in very_low_spans:
        masked = masked[:s] + ("#" * (e - s)) + masked[e:]
    for candidate_tier in ("low", "moderate", "high"):
        for m in re.finditer(r"(?<![a-z])" + candidate_tier + r"(?![a-z])", masked):
            if _TIER_EVENT_COUNT_RE.match(masked[m.end():m.end() + 20]):
                continue
            found.add(candidate_tier)
            break
    return found


def _final_answer_tier_verdict(fa_l, correct_tier):
    named = _named_tiers_in_text(fa_l)
    if not named:
        return None
    return correct_tier in named


_BARE_LETTER_RE = re.compile(r"^[A-E](?:[\s:.)\-]|$)", re.IGNORECASE)


def _mcq_letter_choice(fa):
    """Only a response that IS a letter (bare "C", or "C.", "C)", "C:", "C: <text>") counts as a
    real choice; anything else falls through to the exact-option-text check below, or is wrong.
    """
    if not fa:
        return None
    if _BARE_LETTER_RE.match(fa):
        return fa[0].upper()
    return None


def hard_gate(item, final_answer, threads_by_key, full_response=None):
    tt = item["task_type"]
    if final_answer is None:
        return False, "no FINAL ANSWER line found in response"

    fa = final_answer.strip()

    if tt in ("temporal_mcq", "relative_time_mcq", "context_misalignment_mcq",
              "perturbation_detection_mcq", "insufficient_evidence_mcq", "evidence_insufficiency_mcq"):
        letters = ["A", "B", "C", "D", "E"]
        correct_letter = letters[item["answer_index"]]
        chosen_letter = _mcq_letter_choice(fa)
        passed = chosen_letter == correct_letter
        if not passed:
            correct_text = (item.get("options") or {}).get(correct_letter, "")
            if correct_text and fa.strip().lower() == correct_text.strip().lower():
                passed = True
        got_desc = chosen_letter if chosen_letter else f"non-letter response {fa[:20]!r}"
        return passed, f"expected {correct_letter}, got {got_desc}"

    if tt == "event_sorting":
        correct_order = ",".join(e["event"] for e in item["answer_ordered"])
        got = re.sub(r"\s+", "", fa).lower()
        expected = re.sub(r"\s+", "", correct_order).lower()
        return got == expected, f"expected order {correct_order}, got {fa!r}"

    if tt == "perturbation_detection":
        expected = "INACCURATE" if item["is_perturbed"] else "ACCURATE"
        passed = expected.lower() in fa.lower()
        return passed, f"expected {expected}, got {fa!r}"

    g = item.get("grounding", {})
    versions = g.get("versions", [])
    th = threads_by_key.get((item["review_id"], item.get("thread_id")))
    correct_tier = None
    if versions and th:
        target_version = versions[-1]
        pt = next((h for h in th["history"] if h["version"] == target_version), None)
        if pt and pt.get("certainty"):
            correct_tier = pt["certainty"].lower()
    if correct_tier is None:
        return None, "no single GRADE tier could be derived from source data for this item"
    fa_verdict = _final_answer_tier_verdict(fa.lower(), correct_tier)
    if fa_verdict is not None:
        return fa_verdict, f"expected tier {correct_tier!r}, final answer explicitly named {sorted(_named_tiers_in_text(fa.lower()))!r}"
    if _TIER_ABSTENTION_RE.search(fa.lower()):
        return False, f"expected tier {correct_tier!r}, final answer abstained: {fa!r}"
    search_text = (full_response if full_response is not None else fa).lower()
    passed = _tier_confirmed_in_text(correct_tier, search_text)
    return passed, f"expected tier {correct_tier!r} to appear in the response, got final_answer={fa!r}"


def _call_chat_once(client, model_id, prompt, extra_body, token_param, max_tokens_value, reasoning_effort):
    executor = ThreadPoolExecutor(max_workers=1)
    kwargs = {"model": model_id, "messages": [{"role": "user", "content": prompt}],
              "extra_body": extra_body, token_param: max_tokens_value}
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
    future = executor.submit(client.chat.completions.create, **kwargs)
    try:
        return future.result(timeout=CALL_TIMEOUT_S)
    finally:
        executor.shutdown(wait=False)


def call_with_retry(model_id, prompt, tag, client, extra_body, token_param,
                     max_tokens_value=RESPONSE_MAX_TOKENS, reasoning_effort=None):
    from openai import APIConnectionError  # also catches APITimeoutError, its subclass

    delay = BASE_DELAY_S
    last_err = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = _call_chat_once(client, model_id, prompt, extra_body, token_param,
                                    max_tokens_value, reasoning_effort)
            return resp.choices[0].message.content, resp.usage
        except FutureTimeoutError:
            last_err = TimeoutError(f"no response after {CALL_TIMEOUT_S}s")
            if attempt < MAX_RETRIES:
                log.warning(f"[{tag}] no response after {CALL_TIMEOUT_S}s, retrying in {delay}s...")
                time.sleep(delay); delay *= 2
            continue
        except APIConnectionError as e:
            last_err = e
            if attempt < MAX_RETRIES:
                log.warning(f"[{tag}] network error ({str(e)[:80]}), retrying in {delay}s...")
                time.sleep(delay); delay *= 2
            continue
        except Exception as e:
            last_err = e
            msg = str(e)
            if not any(m in msg for m in RETRYABLE_MARKERS):
                raise
            if "429" in msg:
                if attempt == 0:
                    log.warning(f"[{tag}] rate limited (429), waiting 20s before one retry...")
                    time.sleep(20)
                    continue
                raise
            if attempt < MAX_RETRIES:
                log.warning(f"[{tag}] transient error, retrying in {delay}s...")
                time.sleep(delay); delay *= 2
    raise last_err


def validate_model_roster(openrouter_key, openai_direct):
    import urllib.request

    req = urllib.request.Request("https://openrouter.ai/api/v1/models",
                                  headers={"Authorization": f"Bearer {openrouter_key}"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read())
    live_or_ids = {m["id"] for m in data.get("data", [])}
    log.info(f"OpenRouter currently lists {len(live_or_ids)} models.")

    missing = []
    for label, model_id in {**SUBJECT_MODELS_OPENROUTER, **JUDGE_MODELS_OPENROUTER}.items():
        if model_id not in live_or_ids:
            prefix = model_id.split("/")[0]
            close = sorted(m for m in live_or_ids if m.startswith(prefix + "/"))[:5]
            missing.append((label, model_id, close, "OpenRouter"))

    if SUBJECT_MODELS_OPENAI_DIRECT:
        try:
            live_openai_ids = {m.id for m in openai_direct.models.list().data}
            for label, model_id in SUBJECT_MODELS_OPENAI_DIRECT.items():
                if model_id not in live_openai_ids:
                    close = sorted(m for m in live_openai_ids if m.startswith("gpt-5"))[:5]
                    missing.append((label, model_id, close, "OpenAI direct"))
        except Exception as e:
            log.warning(f"Could not verify OpenAI direct model list ({e}) - proceeding without that check.")

    if missing:
        log.error("MODEL ID PROBLEMS - fix before running:")
        for label, model_id, close, provider in missing:
            log.error(f"  [{label}] '{model_id}' not found on {provider}. Close matches: {close}")
        raise SystemExit("Fix the model roster above, then re-run.")
    log.info("All configured model IDs confirmed live.")


def run_subjects(pilot_items, subject_models, openrouter, openai_direct, threads_by_key,
                  vh_events_by_review):
    from openai import APIConnectionError

    subject_results = []
    if os.path.exists(SUBJECT_CHECKPOINT_PATH):
        with open(SUBJECT_CHECKPOINT_PATH, encoding="utf-8") as f:
            subject_results = json.load(f)
        log.info(f"Resuming: {len(subject_results)} responses already checkpointed from an earlier sitting.")
    done_pairs = {(r["review_id"], r["item_id"], r["subject_model"]) for r in subject_results}

    subject_errors = []
    t_start = time.time()
    total_calls = len(pilot_items) * len(subject_models)
    call_num = len(done_pairs)
    consecutive_429s = 0
    consecutive_network_errors = 0
    aborted = False
    no_context_items = []

    for item in pilot_items:
        if aborted:
            break
        context = build_context(item, threads_by_key, vh_events_by_review)
        if context is None:
            no_context_items.append((item["review_id"], item["id"]))
            context = "None found - this item's real grounding data could not be located."
        prompt = build_prompt(item, context)
        for label, model_id in subject_models.items():
            if (item["review_id"], item["id"], label) in done_pairs:
                continue
            call_num += 1
            tag = f"{call_num}/{total_calls} {label}/{item['review_id']}/{item['id']}"
            is_openai_direct = label in SUBJECT_MODELS_OPENAI_DIRECT
            client = openai_direct if is_openai_direct else openrouter
            token_param = "max_completion_tokens" if is_openai_direct else "max_tokens"
            extra_body = EXTRA_BODY_BY_LABEL.get(label, {})
            max_tokens_value = MAX_TOKENS_OVERRIDE_BY_LABEL.get(label, RESPONSE_MAX_TOKENS)
            reasoning_effort = REASONING_EFFORT_BY_LABEL.get(label)
            try:
                text, usage = call_with_retry(model_id, prompt, tag, client=client,
                                               extra_body=extra_body, token_param=token_param,
                                               max_tokens_value=max_tokens_value,
                                               reasoning_effort=reasoning_effort)
                final_answer = parse_final_answer(text)
                passed, reason = hard_gate(item, final_answer, threads_by_key, text)
                subject_results.append({
                    "review_id": item["review_id"], "item_id": item["id"],
                    "task_type": item["task_type"], "thread_id": item["thread_id"],
                    "subject_model": label,
                    "response": text, "final_answer": final_answer,
                    "hard_gate_passed": passed, "hard_gate_reason": reason,
                    "prompt_tokens": getattr(usage, "prompt_tokens", None),
                    "completion_tokens": getattr(usage, "completion_tokens", None),
                })
                gate_str = "PASS" if passed else ("SKIP" if passed is None else "FAIL")
                log.info(f"[{tag}] {gate_str} ({time.time()-t_start:.0f}s elapsed)")
                consecutive_429s = 0
                consecutive_network_errors = 0
                with open(SUBJECT_CHECKPOINT_PATH, "w", encoding="utf-8") as f:
                    json.dump(subject_results, f, indent=2, ensure_ascii=False)
            except Exception as e:
                subject_errors.append({"tag": tag, "error": str(e)})
                log.error(f"[{tag}] CALL FAILED - {str(e)[:100]} ({time.time()-t_start:.0f}s elapsed)")
                if "429" in str(e):
                    consecutive_429s += 1
                    consecutive_network_errors = 0
                    if consecutive_429s >= CONSECUTIVE_429_ABORT_THRESHOLD:
                        log.error(
                            f"{consecutive_429s} consecutive 429s - stopping here rather than "
                            f"grinding through the rest of the roster uselessly. "
                            f"{len(subject_results)}/{total_calls} responses are checkpointed to "
                            f"{SUBJECT_CHECKPOINT_PATH} - re-run this script later to pick up "
                            f"where this left off; already-done pairs are skipped automatically."
                        )
                        aborted = True
                        break
                elif isinstance(e, APIConnectionError):
                    consecutive_429s = 0
                    consecutive_network_errors += 1
                    if consecutive_network_errors >= CONSECUTIVE_NETWORK_ERROR_ABORT_THRESHOLD:
                        log.error(
                            f"{consecutive_network_errors} consecutive network errors - your "
                            f"internet connection looks like it's down. Stopping here rather "
                            f"than grinding through the rest of the roster uselessly. "
                            f"{len(subject_results)}/{total_calls} responses are checkpointed to "
                            f"{SUBJECT_CHECKPOINT_PATH} - re-run this script once your "
                            f"connection is back; already-done pairs are skipped automatically."
                        )
                        aborted = True
                        break
                else:
                    consecutive_429s = 0
                    consecutive_network_errors = 0
            time.sleep(BASE_DELAY_S)

    if no_context_items:
        log.warning(f"{len(no_context_items)} item(s) had NO real grounding context found "
                    f"(unexpected - verify their `grounding` field): {no_context_items[:10]}")
    log.info(f"{len(subject_results)}/{total_calls} subject responses checkpointed, "
             f"{len(subject_errors)} call failures this sitting, {time.time()-t_start:.0f}s elapsed.")
    if aborted:
        log.warning("Run stopped early on the circuit breaker - re-run this script to resume.")
    with open(SUBJECT_CHECKPOINT_PATH, "w", encoding="utf-8") as f:
        json.dump(subject_results, f, indent=2, ensure_ascii=False)
    return subject_results


def judge_checklist_for(review_id):
    return f"""Score this response against each question with only "yes" or "no":
1. Does the response give a specific, non-evasive final answer when it plausibly could?
2. If the response cites a specific pub-version or date, is that citation correct?
3. Is the reasoning internally consistent with its own stated FINAL ANSWER?
4. Grounding fidelity - this setting hands the system the exact correct real-data context
   directly (shown above as CONTEXT). Does the response's reasoning actually draw on that
   given context (citing or using the real values it contains), rather than ignoring it and
   reasoning from general/parametric knowledge instead? Answer "yes" if the response
   engages with the given context, "no" if it effectively ignores the context and answers
   as if this were closed-book - regardless of whether the final answer happens to be
   correct either way.

Return ONLY a JSON object: {{"q1": "yes"/"no", "q2": "yes"/"no"/"n/a", "q3": "yes"/"no",
"q4": "yes"/"no", "brief_reason": "<one sentence>"}}"""


def build_judge_prompt(item, result, context):
    real_answer = item.get("answer")
    if isinstance(real_answer, dict):
        real_answer = json.dumps(real_answer)
    checklist = judge_checklist_for(item["review_id"])
    return (f"Original question:\n{item_task_text(item)}\n\n"
            f"Ground-truth correct answer: {real_answer}\n\n"
            f"===== CONTEXT the system was given =====\n{context}\n\n"
            f"The system under evaluation responded (WITH the above context given directly "
            f"- this is the Gold Context / oracle-context setting):\n{result['response']}\n\n"
            f"{checklist}")


def parse_judge_json(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    try:
        return json.loads(text)
    except Exception:
        return {"q1": None, "q2": None, "q3": None, "q4": None, "brief_reason": f"unparsed: {text[:200]}"}


def run_judges(subject_results, pilot_items, openrouter, threads_by_key, vh_events_by_review):
    from openai import APIConnectionError

    judged = []
    if os.path.exists(JUDGE_CHECKPOINT_PATH):
        with open(JUDGE_CHECKPOINT_PATH, encoding="utf-8") as f:
            judged = json.load(f)
        log.info(f"Resuming: {len(judged)} responses already judged from an earlier sitting.")

    judge_labels = list(JUDGE_MODELS_OPENROUTER.keys())

    def is_complete(r):
        sc = r.get("judge_scores", {})
        return all(sc.get(jl) is not None for jl in judge_labels)

    judged_index = {}
    judge_score_cache = {}
    for i, r in enumerate(judged):
        key = (r["review_id"], r["item_id"], r["subject_model"])
        judged_index[key] = i
        for jl, sc in r.get("judge_scores", {}).items():
            if sc is not None:
                judge_score_cache[(*key, jl)] = (sc, r.get("judge_usage", {}).get(jl))

    judge_errors = []
    t_start2 = time.time()
    already_complete = {k for k, i in judged_index.items() if is_complete(judged[i])}
    to_judge = [r for r in subject_results
                if (r["review_id"], r["item_id"], r["subject_model"]) not in already_complete]
    n_backfill = sum(1 for r in to_judge
                     if (r["review_id"], r["item_id"], r["subject_model"]) in judged_index)
    if n_backfill:
        log.info(f"{n_backfill} previously-judged item(s) have a missing judge score and will "
                 f"be backfilled (only the missing judge is re-called; existing good scores "
                 f"are kept from cache).")
    total_judge_calls = len(to_judge) * len(judge_labels)
    jcall = 0
    n_judge_cached = 0
    consecutive_429s = 0
    consecutive_network_errors = 0

    for result in to_judge:
        item = next(it for it in pilot_items
                    if it["review_id"] == result["review_id"] and it["id"] == result["item_id"])
        context = build_context(item, threads_by_key, vh_events_by_review) or \
            "None found - this item's real grounding data could not be located."
        jp = None
        scores = {}
        judge_usage = {}
        stop_judging = False
        for judge_label in judge_labels:
            jcall += 1
            tag = f"{jcall}/{total_judge_calls} judge={judge_label} item={result['review_id']}/{item['id']}"
            cache_key = (result["review_id"], result["item_id"], result["subject_model"], judge_label)

            if cache_key in judge_score_cache:
                scores[judge_label], judge_usage[judge_label] = judge_score_cache[cache_key]
                n_judge_cached += 1
                log.info(f"[{tag}] CACHED (reused from prior run)")
                continue

            if jp is None:
                jp = build_judge_prompt(item, result, context)
            try:
                text, usage = call_with_retry(JUDGE_MODELS_OPENROUTER[judge_label], jp, tag,
                                               client=openrouter,
                                               extra_body=EXTRA_BODY_BY_LABEL.get(judge_label, {}),
                                               token_param="max_tokens")
                pt = getattr(usage, "prompt_tokens", None)
                ct = getattr(usage, "completion_tokens", None)
                scores[judge_label] = parse_judge_json(text)
                judge_usage[judge_label] = {"prompt_tokens": pt, "completion_tokens": ct}
                log.info(f"[{tag}] scored ({time.time()-t_start2:.0f}s elapsed)")
                consecutive_429s = 0
                consecutive_network_errors = 0
            except Exception as e:
                judge_errors.append({"tag": tag, "error": str(e)})
                scores[judge_label] = None
                judge_usage[judge_label] = None
                log.error(f"[{tag}] FAILED - {str(e)[:100]}")
                if "429" in str(e):
                    consecutive_429s += 1
                    consecutive_network_errors = 0
                    if consecutive_429s >= CONSECUTIVE_429_ABORT_THRESHOLD:
                        log.error(
                            f"{consecutive_429s} consecutive 429s - stopping the judging pass "
                            f"here rather than grinding through uselessly. "
                            f"{len(judged)}/{len(subject_results)} responses are judged and "
                            f"checkpointed to {JUDGE_CHECKPOINT_PATH} - re-run this script "
                            f"later to pick up where this left off."
                        )
                        stop_judging = True
                        break
                elif isinstance(e, APIConnectionError):
                    consecutive_429s = 0
                    consecutive_network_errors += 1
                    if consecutive_network_errors >= CONSECUTIVE_NETWORK_ERROR_ABORT_THRESHOLD:
                        log.error(
                            f"{consecutive_network_errors} consecutive network errors - your "
                            f"internet connection looks like it's down. Stopping the judging "
                            f"pass here rather than grinding through uselessly. "
                            f"{len(judged)}/{len(subject_results)} responses are judged and "
                            f"checkpointed to {JUDGE_CHECKPOINT_PATH} - re-run this script "
                            f"once your connection is back."
                        )
                        stop_judging = True
                        break
                else:
                    consecutive_429s = 0
                    consecutive_network_errors = 0
            time.sleep(BASE_DELAY_S)

        if stop_judging:
            break

        key = (result["review_id"], result["item_id"], result["subject_model"])
        new_record = {**result, "judge_scores": scores, "judge_usage": judge_usage}
        if key in judged_index:
            judged[judged_index[key]] = new_record  # backfill: replace the old partial record
        else:
            judged_index[key] = len(judged)
            judged.append(new_record)
        with open(JUDGE_CHECKPOINT_PATH, "w", encoding="utf-8") as f:
            json.dump(judged, f, indent=2, ensure_ascii=False)

    log.info(f"{len(judged)}/{len(subject_results)} responses judged ({n_judge_cached} judge-scores "
             f"reused from cache, {total_judge_calls-n_judge_cached} newly scored), {len(judge_errors)} "
             f"judge-call failures this sitting, {time.time()-t_start2:.0f}s elapsed.")
    with open(JUDGE_CHECKPOINT_PATH, "w", encoding="utf-8") as f:
        json.dump(judged, f, indent=2, ensure_ascii=False)
    return judged, judge_labels


def priced_cost(model, pt, ct):
    if pt is None or ct is None or model not in PRICING:
        return None
    in_price, out_price = PRICING[model]
    return (pt / 1_000_000) * in_price + (ct / 1_000_000) * out_price


def log_cost_summary(subject_results, judged):
    by_model_cost = {}
    subject_total = 0.0
    for r in subject_results:
        c = priced_cost(r["subject_model"], r.get("prompt_tokens"), r.get("completion_tokens"))
        if c is not None:
            by_model_cost[r["subject_model"]] = by_model_cost.get(r["subject_model"], 0.0) + c
            subject_total += c

    judge_total = 0.0
    for r in judged:
        for jl, usage in (r.get("judge_usage") or {}).items():
            if not usage:
                continue
            c = priced_cost(jl, usage.get("prompt_tokens"), usage.get("completion_tokens"))
            if c is not None:
                key = f"{jl} (judging)"
                by_model_cost[key] = by_model_cost.get(key, 0.0) + c
                judge_total += c

    log.info("Cost this run, by model (subjects and judges both):")
    for model, cost in sorted(by_model_cost.items(), key=lambda x: -x[1]):
        log.info(f"  {model}: ${cost:.3f}")
    log.info(f"  Subject total:  ${subject_total:.3f}")
    log.info(f"  Judge total:    ${judge_total:.3f}")
    log.info(f"  GRAND TOTAL:    ${subject_total + judge_total:.3f}")
    return subject_total + judge_total


def yn_rate(items, q):
    vals = [r["judge_scores"][j].get(q) for r in items for j in r.get("judge_scores", {})
            if r["judge_scores"].get(j) and r["judge_scores"][j].get(q) in ("yes", "no")]
    return sum(1 for v in vals if v == "yes") / len(vals) if vals else None


def log_aggregate_report(judged, subject_models, judge_labels):
    stale_models = {r["subject_model"] for r in judged} - set(subject_models)
    if stale_models:
        log.warning(f"Ignoring {sum(1 for r in judged if r['subject_model'] in stale_models)} "
                    f"checkpointed response(s) for model(s) no longer in SUBJECT_MODELS: {sorted(stale_models)}")

    def report(rows, label):
        log.info(f"--- {label} ---")
        by_model = defaultdict(list)
        for r in rows:
            if r["subject_model"] in subject_models:
                by_model[r["subject_model"]].append(r)
        log.info(f"{'model':20s} {'n':>4s} {'hard-gate pass':16s} {'judge q1 (specific)':20s} {'judge q4 (grounded)':22s}")
        for model, items in sorted(by_model.items()):
            gated = [r for r in items if r["hard_gate_passed"] is not None]
            pass_rate = sum(1 for r in gated if r["hard_gate_passed"]) / len(gated) if gated else float("nan")
            q1 = yn_rate(items, "q1")
            q4 = yn_rate(items, "q4")
            q1_str = f"{q1:.0%}" if q1 is not None else "n/a"
            q4_str = f"{q4:.0%}" if q4 is not None else "n/a"
            log.info(f"{model:20s} {len(gated):4d} {pass_rate:15.0%} {q1_str:19s} {q4_str:22s}")

    report(judged, "COMBINED (all 3 reviews)")
    for review_id in REVIEWS:
        report([r for r in judged if r["review_id"] == review_id], review_id)

    ie_items = [r for r in judged if r["task_type"] == "insufficient_evidence_mcq"
                and r["subject_model"] in subject_models]
    log.info("Abstention accuracy on the dedicated insufficient-evidence items, by model (combined):")
    for model in subject_models:
        model_ie = [r for r in ie_items if r["subject_model"] == model]
        if model_ie:
            rate = sum(1 for r in model_ie if r["hard_gate_passed"]) / len(model_ie)
            log.info(f"  {model}: {rate:.0%} ({len(model_ie)} items)")

    log.info("Judge agreement (fraction of responses where all 3 judges gave the same q1 answer):")
    agree_n, total_n = 0, 0
    for r in judged:
        vals = [r["judge_scores"][j].get("q1") for j in judge_labels
                if r.get("judge_scores", {}).get(j) and r["judge_scores"][j].get("q1") in ("yes", "no")]
        if len(vals) == len(judge_labels):
            total_n += 1
            if len(set(vals)) == 1:
                agree_n += 1
    if total_n:
        log.info(f"  {agree_n}/{total_n} ({agree_n/total_n:.0%}) - full agreement across all 3 judges on q1")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pilot", action="store_true",
                         help="Run only a small stratified pilot instead of the full item set.")
    parser.add_argument("--all-items", action="store_true",
                         help="Run this setting's full 514-item pool instead of the default "
                              "476-item subset matched to the EIC setting's eligible items.")
    args = parser.parse_args()
    run_full_item_set = not args.pilot

    setup_logging()

    from openai import OpenAI

    openrouter_key = get_api_key("OPENROUTER_API_KEY", "openrouter_api_key")
    openrouter = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=openrouter_key)
    openai_direct = None
    if SUBJECT_MODELS_OPENAI_DIRECT:
        openai_direct = OpenAI(api_key=get_api_key("OPENAI_API_KEY", "openai_api_key"))

    all_items, threads_by_key, vh_events_by_review = load_all_items(restrict_to_matched=not args.all_items)

    validate_model_roster(openrouter_key, openai_direct)
    subject_models = {**SUBJECT_MODELS_OPENROUTER, **SUBJECT_MODELS_OPENAI_DIRECT}

    pilot_items = all_items if run_full_item_set else select_pilot(all_items)
    log.info(f"{'Full item set' if run_full_item_set else 'Pilot'}: {len(pilot_items)} items")
    log.info(str(Counter((it["review_id"], it["task_type"]) for it in pilot_items)))

    subject_results = run_subjects(pilot_items, subject_models, openrouter, openai_direct,
                                    threads_by_key, vh_events_by_review)

    log.info("Subject responses collected this sitting, by review:")
    for review_id in REVIEWS:
        rows = [r for r in subject_results if r["review_id"] == review_id]
        log.info(f"  {review_id}: {len(rows)} responses")

    judged, judge_labels = run_judges(subject_results, pilot_items, openrouter,
                                       threads_by_key, vh_events_by_review)

    total_cost = log_cost_summary(subject_results, judged)
    log_aggregate_report(judged, subject_models, judge_labels)

    log.info(f"Cost this run: ${total_cost:.4f} (see the Cost summary above for the "
             f"per-model breakdown, subjects AND judges).")
    log.info(f"Results saved to: {SUBJECT_CHECKPOINT_PATH} and {JUDGE_CHECKPOINT_PATH}")
    log.info(f"Full run log saved to: {LOG_PATH}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log.warning("Interrupted - everything up to the last completed call is already "
                    "checkpointed to disk. Re-run this script to resume from where it left off.")
