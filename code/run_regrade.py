# -*- coding: utf-8 -*-
"""Runs the ReGRADE setting: EIC context plus an estimated state resolved once per hop.

    python run_regrade.py --condition regrade_v2 --sample ../data/full_pool_item_ids.json
"""
import argparse
import hashlib
import json
import logging
import os
import paths
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eic_context_v1 as C
import scoring_v1 as S
import run_eic_v1 as R        # reused for: model rosters, PRICING, call_with_retry,
import regrade_core as RC
import regrade_m11 as M11

PACKAGE_DIR = C.PACKAGE_DIR
RESULTS_DIR = paths.RUNS_DIR
LOG_PATH = os.path.join(RESULTS_DIR, "regrade_run.log")
STATE_CACHE_PATH = os.path.join(RESULTS_DIR, "regrade_state_cache.json")
STATE_CACHE_V2_PATH = os.path.join(paths.RESULTS_DIR, "regrade_state_cache.json")
CACHE_PATH_BY_CONDITION = {"regrade": STATE_CACHE_PATH, "regrade_v2": STATE_CACHE_V2_PATH}


log = logging.getLogger("regrade")

DEGENERATE_RETRIES = 2


def is_degenerate(text):
    t = (text or "").strip()
    if len(t) < 40:
        return True
    lines = [l for l in t.split("\n") if l.strip()]
    return len(lines) > 15 and sum(len(l.strip()) <= 2 for l in lines) / len(lines) > 0.6


def setup_logging():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(), logging.FileHandler(LOG_PATH, encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.info(f"Logging to console and {LOG_PATH}")


def checkpoint_paths(condition):
    return (os.path.join(RESULTS_DIR, f"regrade_{condition}_subject_results.json"),
            os.path.join(RESULTS_DIR, f"regrade_{condition}_judged_results.json"))


RULE_CARD_TEXT = """GRADE RULE CARD (quoted practice, not invented thresholds - see GRADE_RULE_CARD_V1.md):
- Imprecision (binary outcomes): downgrade if total events across arms < 300, OR the confidence
  interval spans both a clinically-important benefit and a clinically-important harm.
- Imprecision (continuous outcomes): downgrade if the confidence interval crosses a stated
  Minimal Clinically Important Difference (MCID) on that outcome's own scale.
- Risk of bias, inconsistency, indirectness, publication bias: judge each using standard GRADE
  reasoning (risk-of-bias-weighted evidence share; whether heterogeneity is explained and whether
  it affects the clinical conclusion, not just the statistic; population/intervention/comparator/
  outcome match to the question; plausible missing-study bias) - use your own judgement, GRADE
  guidance, and the evidence given below.
- Tier = High minus the sum of downgrade levels (each 0, 1, or 2), floored at Very Low. A body of
  randomised trials starts at High."""


def b0_context(item, hop, threads_by_key, ctx_by_review, pub_dates_by_review):
    """B0 - copy-forward: the prior state only, no update increment at all."""
    rctx = ctx_by_review[item["review_id"]]
    return ("REVIEW CONTEXT (review-wide, unchanged across versions):\n"
            f"Population: {rctx['population']}\nIntervention: {rctx['intervention']}\n\n"
            "PRIOR STATE (published earlier version, this outcome) - this is ALL the "
            "information you have; no newer evidence is available to you:\n"
            + C.format_prior_state(item, hop, threads_by_key, ctx_by_review, pub_dates_by_review))


def b3plus_context(item, hop, threads_by_key, paper_texts_by_review, ctx_by_review, pub_dates_by_review):
    """B3+ - the kill test: EIC's own full context (prior state + update increment, unchanged) plus
    the frozen rule card, with the subject asked to judge each domain and compute the tier
    itself. The prompt's response-format instruction (added in build_prompt) tells it to do so.
    """
    base = C.build_context(item, hop, threads_by_key, paper_texts_by_review, ctx_by_review, pub_dates_by_review)
    return base + "\n\n" + RULE_CARD_TEXT


def _format_resolved_state(review_id, thread_id, target_version, threads_by_key, state):
    thread = threads_by_key[(review_id, thread_id)]
    rq = thread.get("rq")
    lines = [f"Outcome: {thread.get('outcome')}", f"As of version: {target_version}"]
    if state["status"] == "INSUFFICIENT_EVIDENCE":
        lines.append("Certainty: no GRADE tier could be determined - no earlier published tier "
                     "exists for this outcome, and no usable new evidence was found either.")
    elif state["predicted_tier"]:
        lines.append(f"GRADE certainty (estimated): {state['predicted_tier'].title()}")
        lines.append("Basis per domain: " +
                     "; ".join(f"{d}: -{l}" for d, l in sorted(state["domains_resolved"].items())))
    else:
        tset = state.get("tier_set") or []
        lines.append(f"GRADE certainty: unresolved - consistent with {', '.join(t.title() for t in tset)}"
                     if tset else "GRADE certainty: could not be resolved")
    lines.append(f"(Reasoning trace: {state.get('trace','')})")
    return "\n".join(lines)


def regrade_context(item, state_text, ctx_by_review):
    rctx = ctx_by_review[item["review_id"]]
    return ("REVIEW CONTEXT (review-wide, unchanged across versions):\n"
            f"Population: {rctx['population']}\nIntervention: {rctx['intervention']}\n\n"
            "ESTIMATED STATE (produced by a separate evidence-review process - treat this as the "
            "authoritative current state of the outcome; it already accounts for all available "
            "prior and new evidence):\n" + state_text)


def _derivation_line(state):
    m11 = state.get("domains_for_m11") or []
    if state["status"] == "INSUFFICIENT_EVIDENCE":
        if m11:
            return ("Derivation: an automated GRADE-assessment proxy (not the review authors) could "
                    "not reach a majority on the domains listed above.")
        return "Derivation: not resolvable from the evidence available."
    if not m11:
        return ("Derivation: computed deterministically from the review's own stated GRADE "
                "reasoning at the prior version and the change in the pooled estimate.")
    return (f"Derivation: {', '.join(m11)} judged by an automated GRADE-assessment proxy "
            f"(not the review authors); the remaining domains computed deterministically.")


def _parsed_votes(state, domain):
    return [M11.parse_m11_response(vv.get("raw")) for vv in ((state.get("m11_votes") or {}).get(domain) or {}).values()]


def _majority(state, domain):
    return M11.majority_vote([lvl for lvl, _, _ in _parsed_votes(state, domain)])


def pooled_rob_view(cache, threads_by_key, hops_by_review):
    """{hop_key: state} with risk of bias judged once per (review, comparison, version) instead of
    once per outcome.
    """
    def group(key):
        rid, tid, tv = key.split("|")
        return rid, threads_by_key[(rid, tid)].get("rq"), tv
    explicit = {}
    for key, st in cache.items():
        for lvl, cd, _ in _parsed_votes(st, "risk of bias"):
            if lvl is not None and not cd:
                explicit.setdefault(group(key), []).append(lvl)
    pooled = {}
    for g, vals in explicit.items():
        c = Counter(vals)
        top = max(c.values())
        pooled[g] = min(l for l, n in c.items() if n == top)
    view = {}
    for key, st in cache.items():
        g = group(key)
        if not (st.get("m11_votes") or {}).get("risk of bias") or g not in pooled \
                or _majority(st, "risk of bias") == pooled[g]:
            view[key] = st
            continue
        rid, tid, tv = key.split("|")
        core = RC.resolve_state(rid, tid, tv, threads_by_key, hops_by_review)
        if "risk of bias" not in core["domains_for_m11"]:
            view[key] = st
            continue
        levels = {d: (pooled[g] if d == "risk of bias" else _majority(st, d)) for d in core["domains_for_m11"]}
        final = RC.combine_with_m11(core, levels)
        final.update(domains_for_m11=core["domains_for_m11"], m11_votes=st["m11_votes"], path=core["path"],
                     m11_levels=levels,
                     trace=core["trace"] + f" | risk of bias judged once for {g[1]} at {tv} "
                                           f"(pooled across its outcomes): {levels}")
        view[key] = final
    return view


def _format_resolved_state_v2(review_id, thread_id, target_version, threads_by_key, hop, state):
    """The old sentence is kept only where it is literally true."""
    if state["status"] != "INSUFFICIENT_EVIDENCE":
        return _format_resolved_state(review_id, thread_id, target_version, threads_by_key, state)
    thread = threads_by_key[(review_id, thread_id)]
    pv = hop.get("predecessor_version") if hop else None
    prior = next((p for p in thread["history"] if p["version"] == pv), None) if pv else None
    has_prior = bool(prior and prior.get("certainty_stated"))
    n_new = len(hop.get("new_papers") or []) if hop else 0
    lines = [f"Outcome: {thread.get('outcome')}", f"As of version: {target_version}"]
    if not has_prior and n_new == 0:
        lines.append("Certainty: no GRADE tier could be determined - no earlier published tier "
                     "exists for this outcome, and no usable new evidence was found either.")
        return "\n".join(lines)
    levels = state.get("m11_levels") or {d: _majority(state, d) for d in (state.get("domains_for_m11") or [])}
    open_domains = [d for d, l in levels.items() if l is None]
    lines.append("GRADE certainty (estimated): not resolved - the automated re-assessment could not "
                 f"reach a majority judgement for: {', '.join(open_domains) or 'one or more domains'}.")
    tset = state.get("tier_set") or []
    if 0 < len(tset) < 4:
        lines.append(f"The domains that were resolved are consistent with: {', '.join(t.title() for t in tset)}.")
    if has_prior:
        lines.append("No updated estimate is offered; the prior published state above is the latest "
                     "published rating.")
    return "\n".join(lines)


def regrade_v2_context(item, hop, threads_by_key, paper_texts_by_review, ctx_by_review,
                       pub_dates_by_review, state_text, state):
    base = C.build_context(item, hop, threads_by_key, paper_texts_by_review, ctx_by_review, pub_dates_by_review)
    return (base + "\n\nESTIMATED UPDATED STATE (from a separate GRADE re-assessment of the prior "
            "state and update increment above; an informed estimate, not the review's published "
            "result):\n" + state_text + "\n" + _derivation_line(state))


RESPONSE_FORMAT_INSTR = C.RESPONSE_FORMAT_INSTR  # reuse EIC's exact instruction text, unchanged


def build_prompt(item, context, domain_judgement_mode=False):
    domain = C.REVIEWS[item["review_id"]]["domain_description"]
    extra = (" If asked to, judge each GRADE domain (risk of bias, inconsistency, indirectness, "
             "imprecision, publication bias) explicitly in your reasoning before giving the tier."
             if domain_judgement_mode else "")
    intro = (f"You are being evaluated on a real, living Cochrane systematic review ({domain}). "
             f"Below is information about the review's outcome. Answer the question about the "
             f"review as of the version named, reasoning as a systematic reviewer maintaining a "
             f"living review would.{extra} Give your best specific, informed answer whenever the "
             f"information below supports one, and note your uncertainty in your reasoning rather "
             f"than withholding the answer. Reserve 'cannot be determined' strictly for cases "
             f"where even this information provides no real basis for an answer.")
    return "\n".join([intro,
                      "\n===== CONTEXT =====\n" + context,
                      "\n===== QUESTION =====\n" + C.item_task_text(item),
                      "\n" + RESPONSE_FORMAT_INSTR])


def load_state_cache(path=STATE_CACHE_PATH):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def resolve_and_cache_state(review_id, thread_id, target_version, threads_by_key, hops_by_review,
                             cache, openrouter, paper_texts_by_review, ctx_by_review,
                             cache_path=STATE_CACHE_PATH):
    """M11' uses the 3 existing JUDGE models (gemini-3-flash-preview, kimi-k2.5, glm-4.6) as a real
    ensemble, one call each, majority vote - never any of the 4 SUBJECT models being evaluated.
    GRADE tier resolution is its own step, separate from the QA task (which keeps the regular
    4-subject/3-judge setup, untouched here). No --m11-model argument; not configurable per run.
    """
    key = f"{review_id}|{thread_id}|{target_version}"
    if key in cache:
        return cache[key]
    core = RC.resolve_state(review_id, thread_id, target_version, threads_by_key, hops_by_review)
    final = dict(core)
    if core["domains_for_m11"]:
        thread = threads_by_key[(review_id, thread_id)]
        hop = hops_by_review[review_id].get((thread_id, target_version))
        pred_v = hop.get("predecessor_version") if hop else None
        pred = next((p for p in thread["history"] if p["version"] == pred_v), None) if pred_v else None
        rctx = ctx_by_review.get(review_id, {})
        rq = thread.get("rq")
        comparison = rctx.get("comparison_labels", {}).get(rq) or rctx.get("pre_rq_comparison_labels", {}).get(rq)
        summary_lines = [f"Outcome: {thread.get('outcome')}"]
        if rctx.get("population") or rctx.get("intervention") or comparison:
            summary_lines.append(f"Review's own scope - population: {rctx.get('population', 'not stated')}; "
                                 f"intervention: {rctx.get('intervention', 'not stated')}; "
                                 f"comparison: {comparison or 'not stated'}.")
        if pred and pred.get("certainty_stated"):
            summary_lines.append(f"Prior version ({pred_v}): certainty {pred.get('certainty')}, "
                                 f"reasons: {pred.get('grade_reason')}")
        else:
            summary_lines.append("No earlier published tier exists for this outcome.")
        target = next((p for p in thread["history"] if p["version"] == target_version), None)
        if target:
            summary_lines.append(f"Current version ({target_version}) evidence: effect "
                                 f"{RC.strip_curator(target.get('rr') or target.get('effect'))}, "
                                 f"{target.get('n_studies')} studies, "
                                 f"{target.get('participants')} participants.")
        if hop is not None:
            fake_item = {"review_id": review_id, "thread_id": thread_id}
            paper_texts = paper_texts_by_review.get(review_id, {})
            summary_lines.append("New evidence for this outcome:\n" +
                                 C.format_update_increment(fake_item, hop, threads_by_key, paper_texts))
        summary = "\n".join(summary_lines)

        call_fns = {}
        for jl, model_id in R.JUDGE_MODELS_OPENROUTER.items():
            def make_call_fn(model_id=model_id, jl=jl):
                def call_fn(prompt):
                    text, usage = R.call_with_retry(model_id, prompt, f"M11'/{jl}/{key}", client=openrouter,
                                                    extra_body=R.EXTRA_BODY_BY_LABEL.get(jl, {}),
                                                    token_param="max_tokens")
                    usage_dict = {"prompt_tokens": getattr(usage, "prompt_tokens", None),
                                 "completion_tokens": getattr(usage, "completion_tokens", None)}
                    return text, usage_dict
                return call_fn
            call_fns[jl] = make_call_fn()

        resolved, raw_votes = M11.judge_domains(review_id, thread_id, target_version,
                                                 core["domains_for_m11"], summary, call_fns)
        final = RC.combine_with_m11(core, resolved)
        final["domains_for_m11"] = core["domains_for_m11"]
        final["m11_votes"] = raw_votes
        final["path"] = core["path"]
        final["trace"] = core["trace"] + f" | M11' resolved: {resolved}"
    cache[key] = final
    R.atomic_write_json(cache_path, cache)
    return final


def condition_context(condition, item, hop, D, state_cache, openrouter, v2_view=None):
    """(context, domain_judgement_mode) for one item under one condition - the single place both
    the subject loop and the resumed-judge path build context from.
    """
    hops_by_review, threads_by_key, paper_texts_by_review, ctx_by_review, pub_dates_by_review = D
    if condition == "b0":
        return b0_context(item, hop, threads_by_key, ctx_by_review, pub_dates_by_review), False
    if condition == "b3plus":
        return b3plus_context(item, hop, threads_by_key, paper_texts_by_review, ctx_by_review,
                              pub_dates_by_review), True
    rid, tid, tv = item["review_id"], item["thread_id"], item["_eic_target_version"]
    state = resolve_and_cache_state(rid, tid, tv, threads_by_key, hops_by_review, state_cache, openrouter,
                                    paper_texts_by_review, ctx_by_review,
                                    cache_path=CACHE_PATH_BY_CONDITION[condition])
    if condition == "regrade":
        state_text = _format_resolved_state(rid, tid, tv, threads_by_key, state)
        return regrade_context(item, state_text, ctx_by_review), False
    state = (v2_view or {}).get(f"{rid}|{tid}|{tv}", state)
    state_text = _format_resolved_state_v2(rid, tid, tv, threads_by_key, hop, state)
    return regrade_v2_context(item, hop, threads_by_key, paper_texts_by_review, ctx_by_review,
                              pub_dates_by_review, state_text, state), False


def run_condition(condition, items, subject_models, openrouter, openai_direct, D, pool_items=None):
    hops_by_review, threads_by_key, paper_texts_by_review, ctx_by_review, pub_dates_by_review = D
    subj_path, judge_path = checkpoint_paths(condition)
    state_cache = (load_state_cache(CACHE_PATH_BY_CONDITION[condition])
                   if condition in CACHE_PATH_BY_CONDITION else {})

    v2_view = None
    if condition == "regrade_v2":
        pool_hops = sorted({(it["review_id"], it["thread_id"], it["_eic_target_version"])
                            for it in (pool_items or items)})
        n_new = sum(f"{r}|{t}|{v}" not in state_cache for r, t, v in pool_hops)
        log.info(f"[{condition}] Resolving {len(pool_hops)} hops in the item pool before the run "
                 f"({n_new} not cached yet - M11' is called only for those).")
        for rid, tid, tv in pool_hops:
            resolve_and_cache_state(rid, tid, tv, threads_by_key, hops_by_review, state_cache, openrouter,
                                    paper_texts_by_review, ctx_by_review, cache_path=CACHE_PATH_BY_CONDITION[condition])
        v2_view = pooled_rob_view(state_cache, threads_by_key, hops_by_review)

    subject_results = []
    if os.path.exists(subj_path):
        subject_results = json.load(open(subj_path, encoding="utf-8"))
        log.info(f"[{condition}] Resuming: {len(subject_results)} subject responses already checkpointed.")
    row_index = {(r["review_id"], r["item_id"], r["subject_model"]): i for i, r in enumerate(subject_results)}
    context_by_item = {}
    total, call_num, t0 = len(items) * len(subject_models), 0, time.time()
    n_redo = Counter()

    for item in items:
        hop = hops_by_review[item["review_id"]].get((item["thread_id"], item["_eic_target_version"]))
        context, djm = condition_context(condition, item, hop, D, state_cache, openrouter, v2_view)
        prompt = build_prompt(item, context, domain_judgement_mode=djm)
        context_by_item[item["id"]] = context
        prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()

        for label, model_id in subject_models.items():
            key = (item["review_id"], item["id"], label)
            if key in row_index:
                old = subject_results[row_index[key]]
                if is_degenerate(old.get("response")):
                    n_redo["broken output"] += 1
                elif condition == "regrade_v2" and old.get("prompt_sha256") != prompt_sha:
                    n_redo["prompt changed"] += 1
                else:
                    continue
            call_num += 1
            tag = f"[{condition}] call {call_num} (pool {total}) {label}/{item['review_id']}/{item['id']}"
            direct = label in R.SUBJECT_MODELS_OPENAI_DIRECT
            try:
                for attempt in range(DEGENERATE_RETRIES + 1):
                    text, usage = R.call_with_retry(
                        model_id, prompt, tag, client=openai_direct if direct else openrouter,
                        extra_body=R.EXTRA_BODY_BY_LABEL.get(label, {}),
                        token_param="max_completion_tokens" if direct else "max_tokens",
                        reasoning_effort=R.REASONING_EFFORT_BY_LABEL.get(label))
                    if not is_degenerate(text):
                        break
                    log.warning(f"[{tag}] broken generation (attempt {attempt + 1}): {text[:40]!r}")
                else:
                    raise RuntimeError("broken generation after retries - left for the next run")
                sc = R.score(item, text, threads_by_key, pub_dates_by_review)
                new_row = {
                    "condition": condition, "benchmark_version": C.BENCHMARK_VERSION,
                    "review_id": item["review_id"], "item_id": item["id"],
                    "task_type": item["task_type"], "thread_id": item["thread_id"],
                    "target_version": item["_eic_target_version"],
                    "subject_model": label, "prompt_sha256": prompt_sha,
                    "response": text, **sc,
                    "prompt_tokens": getattr(usage, "prompt_tokens", None),
                    "completion_tokens": getattr(usage, "completion_tokens", None),
                }
                if key in row_index:
                    subject_results[row_index[key]] = new_row
                else:
                    row_index[key] = len(subject_results)
                    subject_results.append(new_row)
                g = sc["hard_gate_v1"]
                log.info(f"[{tag}] v1={'PASS' if g else ('n/a' if g is None else 'FAIL')} ({time.time()-t0:.0f}s)")
                R.atomic_write_json(subj_path, subject_results)
            except Exception as e:
                log.error(f"[{tag}] CALL FAILED - {str(e)[:150]}")
            time.sleep(R.BASE_DELAY_S)

    if n_redo:
        log.info(f"[{condition}] Checkpointed rows redone this sitting: {dict(n_redo)}")
    log.info(f"[{condition}] {len(subject_results)}/{total} subject responses saved.")
    R.atomic_write_json(subj_path, subject_results)

    judged = []
    if os.path.exists(judge_path):
        judged = json.load(open(judge_path, encoding="utf-8"))
        log.info(f"[{condition}] Resuming: {len(judged)} already judged.")
    labels = list(R.JUDGE_MODELS_OPENROUTER)
    index = {(r["review_id"], r["item_id"], r["subject_model"]): i for i, r in enumerate(judged)}
    response_now = {(r["review_id"], r["item_id"], r["subject_model"]): r.get("response") for r in subject_results}
    complete = {k for k, i in index.items()
                if all((judged[i].get("judge_scores") or {}).get(j) is not None for j in labels)
                and judged[i].get("response") == response_now.get(k)}
    items_by_key = {(it["review_id"], it["id"]): it for it in items}
    to_judge = [r for r in subject_results if (r["review_id"], r["item_id"], r["subject_model"]) not in complete]
    jtotal, jcall = len(to_judge) * len(labels), 0
    for result in to_judge:
        item = items_by_key.get((result["review_id"], result["item_id"]))
        if item is None:
            continue
        context = context_by_item.get(item["id"])
        if context is None:  # resumed run, item wasn't (re)visited above this sitting
            hop = hops_by_review[item["review_id"]].get((item["thread_id"], item["_eic_target_version"]))
            context = condition_context(condition, item, hop, D, state_cache, openrouter, v2_view)[0]
        scores, usage_by = {}, {}
        jp = None
        for jl in labels:
            jcall += 1
            tag = f"[{condition}] judge {jcall}/{jtotal} {jl}/{item['review_id']}/{item['id']}"
            jp = jp or R.build_judge_prompt(item, result, context)
            try:
                text, usage = R.call_with_retry(R.JUDGE_MODELS_OPENROUTER[jl], jp, tag, client=openrouter,
                                                extra_body=R.EXTRA_BODY_BY_LABEL.get(jl, {}), token_param="max_tokens")
                scores[jl] = R.parse_judge_json(text)
                usage_by[jl] = {"prompt_tokens": getattr(usage, "prompt_tokens", None),
                                "completion_tokens": getattr(usage, "completion_tokens", None)}
                log.info(f"[{tag}] scored")
            except Exception as e:
                scores[jl], usage_by[jl] = None, None
                log.error(f"[{tag}] FAILED - {str(e)[:150]}")
            time.sleep(R.BASE_DELAY_S)
        key = (result["review_id"], result["item_id"], result["subject_model"])
        rec = {**result, "judge_scores": scores, "judge_usage": usage_by}
        if key in index:
            judged[index[key]] = rec
        else:
            index[key] = len(judged)
            judged.append(rec)
        R.atomic_write_json(judge_path, judged)

    log.info(f"[{condition}] {len(judged)} judged responses saved.")
    return subject_results, judged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True, choices=["b0", "b3plus", "regrade", "regrade_v2"])
    ap.add_argument("--models", default="gpt-5-mini",
                    help="comma-separated subject model labels, or 'all' for the full 4-model roster")
    ap.add_argument("--sample", required=True, help="path to a JSON list of item_id strings to restrict to")
    args = ap.parse_args()

    setup_logging()
    R.verify_manifest()
    openrouter_key = R.get_api_key("OPENROUTER_API_KEY", "openrouter_api_key")
    from openai import OpenAI
    openrouter = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=openrouter_key)
    openai_direct = None
    wanted_labels = list(R.SUBJECT_MODELS_OPENAI_DIRECT) if args.models == "all" \
        else [m.strip() for m in args.models.split(",")]
    if any(m in R.SUBJECT_MODELS_OPENAI_DIRECT for m in wanted_labels):
        openai_key = R.get_api_key("OPENAI_API_KEY", "openai_api_key")
        openai_direct = OpenAI(api_key=openai_key)

    all_subject_models = {**R.SUBJECT_MODELS_OPENROUTER, **R.SUBJECT_MODELS_OPENAI_DIRECT}
    if args.models == "all":
        subject_models = all_subject_models
    else:
        wanted = [m.strip() for m in args.models.split(",")]
        subject_models = {k: v for k, v in all_subject_models.items() if k in wanted}
        missing = set(wanted) - set(subject_models)
        if missing:
            raise SystemExit(f"Unknown model label(s): {missing}. Known: {list(all_subject_models)}")

    items, hops_by_review, threads_by_key, paper_texts_by_review, ctx_by_review, pub_dates_by_review = \
        C.load_all_items(log=log.info)
    D = (hops_by_review, threads_by_key, paper_texts_by_review, ctx_by_review, pub_dates_by_review)

    wanted_keys = set(json.load(open(args.sample, encoding="utf-8")))
    sample_items = [it for it in items if f"{it['review_id']}|{it['id']}" in wanted_keys]
    found_keys = {f"{it['review_id']}|{it['id']}" for it in sample_items}
    missing_keys = wanted_keys - found_keys
    if missing_keys:
        log.warning(f"{len(missing_keys)} sample keys not found in the loaded item pool "
                   f"(first 5: {sorted(missing_keys)[:5]})")
    log.info(f"Running condition={args.condition} models={list(subject_models)} "
             f"on {len(sample_items)}/{len(wanted_keys)} requested items.")

    run_condition(args.condition, sample_items, subject_models, openrouter, openai_direct, D, pool_items=items)


if __name__ == "__main__":
    main()
