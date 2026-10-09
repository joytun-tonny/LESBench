# -*- coding: utf-8 -*-
"""Runs the EIC setting: every subject model answers every item; responses are then
scored by the hard gate. Re-running resumes from the checkpoints in runs/.

    python run_eic_v1.py
"""
import argparse
import hashlib
import json
import logging
import os
import paths
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError

import eic_context_v1 as C
import scoring_v1 as S

PACKAGE_DIR = C.PACKAGE_DIR
RESULTS_DIR = paths.RUNS_DIR
LOG_PATH = os.path.join(RESULTS_DIR, "run.log")
SUBJECT_CHECKPOINT_PATH = os.path.join(RESULTS_DIR, "eic_v1_subject_results.json")
JUDGE_CHECKPOINT_PATH = os.path.join(RESULTS_DIR, "eic_v1_judged_results.json")
MANIFEST_PATH = paths.MANIFEST

log = logging.getLogger("eic_v1")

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
EXTRA_BODY_BY_LABEL = {
    "qwen3-235b-2507": {"reasoning": {"enabled": False}},
    "deepseek-v3.1":   {"reasoning": {"enabled": False}},
    "kimi-k2.5":       {"reasoning": {"enabled": False}},
    "glm-4.6":         {"reasoning": {"enabled": False}},
}
REASONING_EFFORT_BY_LABEL = {"gpt-5-mini": "low"}


def setup_logging():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(), logging.FileHandler(LOG_PATH, encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.info(f"Logging to console and {LOG_PATH}")


def atomic_write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # Windows: file briefly locked by an editor/AV scanner
            time.sleep(0.5 * (attempt + 1))
    os.replace(tmp, path)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest():
    """Refuses to run if any data file differs from data/MANIFEST.json."""
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        manifest = json.load(f)
    bad = []
    for rel, expected in manifest["files"].items():
        path = os.path.join(paths.ROOT, rel)
        if not os.path.exists(path):
            bad.append(f"MISSING {rel}")
        elif sha256_file(path) != expected:
            bad.append(f"CHANGED {rel}")
    if bad:
        raise SystemExit("Data does not match MANIFEST.json (benchmark version "
                         f"{manifest.get('benchmark_version')}):\n  " + "\n  ".join(bad) +
                         "\nRe-copy the package; do not edit data files.")
    return manifest


def get_api_key(env_var, config_key):
    val = os.environ.get(env_var)
    if val:
        return val
    config_path = paths.API_KEYS
    if os.path.exists(config_path):
        with open(config_path, encoding="utf-8") as f:
            cfg = json.load(f)
        if cfg.get(config_key) and "REPLACE-ME" not in cfg[config_key]:
            return cfg[config_key]
    raise SystemExit(f"Missing API key: set {env_var}, or copy api_keys.local.json.example -> "
                     f"api_keys.local.json and fill in \"{config_key}\".")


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
    from openai import APIConnectionError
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
        live_or_ids = {m["id"] for m in json.loads(resp.read()).get("data", [])}
    missing = [(l, m) for l, m in {**SUBJECT_MODELS_OPENROUTER, **JUDGE_MODELS_OPENROUTER}.items()
               if m not in live_or_ids]
    if SUBJECT_MODELS_OPENAI_DIRECT:
        try:
            live_openai = {m.id for m in openai_direct.models.list().data}
            missing += [(l, m) for l, m in SUBJECT_MODELS_OPENAI_DIRECT.items() if m not in live_openai]
        except Exception as e:
            log.warning(f"Could not verify OpenAI direct model list ({e}) - proceeding without that check.")
    if missing:
        raise SystemExit(f"Model IDs not found live: {missing} - fix before running.")
    log.info("All configured model IDs confirmed live.")


def score(item, response_text, threads_by_key, pub_dates_by_review):
    fa = S.parse_final_answer(response_text)
    v1, v1_reason = S.hard_gate_v1(item, fa, threads_by_key, pub_dates_by_review[item["review_id"]])
    lg, lg_reason = S.hard_gate_legacy(item, fa, threads_by_key, response_text)
    return {"final_answer": fa,
            "hard_gate_v1": v1, "hard_gate_v1_reason": v1_reason,
            "hard_gate_legacy": lg, "hard_gate_legacy_reason": lg_reason,
            "scoring_policy": S.SCORING_POLICY_VERSION}


def run_subjects(items, subject_models, openrouter, openai_direct, D):
    from openai import APIConnectionError
    hops_by_review, threads_by_key, paper_texts_by_review, ctx_by_review, pub_dates_by_review = D
    subject_results = []
    if os.path.exists(SUBJECT_CHECKPOINT_PATH):
        with open(SUBJECT_CHECKPOINT_PATH, encoding="utf-8") as f:
            subject_results = json.load(f)
        log.info(f"Resuming: {len(subject_results)} responses already checkpointed.")
    done = {(r["review_id"], r["item_id"], r["subject_model"]) for r in subject_results}
    errors, t0 = [], time.time()
    total, call_num = len(items) * len(subject_models), len(done)
    c429 = cnet = 0
    aborted = False
    for item in items:
        if aborted:
            break
        hop = hops_by_review[item["review_id"]][(item["thread_id"], item["_eic_target_version"])]
        context = C.build_context(item, hop, threads_by_key, paper_texts_by_review, ctx_by_review, pub_dates_by_review)
        prompt = C.build_prompt(item, context)
        prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        for label, model_id in subject_models.items():
            if (item["review_id"], item["id"], label) in done:
                continue
            call_num += 1
            tag = f"{call_num}/{total} {label}/{item['review_id']}/{item['id']}"
            direct = label in SUBJECT_MODELS_OPENAI_DIRECT
            try:
                text, usage = call_with_retry(
                    model_id, prompt, tag, client=openai_direct if direct else openrouter,
                    extra_body=EXTRA_BODY_BY_LABEL.get(label, {}),
                    token_param="max_completion_tokens" if direct else "max_tokens",
                    reasoning_effort=REASONING_EFFORT_BY_LABEL.get(label))
                sc = score(item, text, threads_by_key, pub_dates_by_review)
                subject_results.append({
                    "benchmark_version": C.BENCHMARK_VERSION, "input_spec": C.EIC_INPUT_SPEC_VERSION,
                    "review_id": item["review_id"], "item_id": item["id"],
                    "task_type": item["task_type"], "thread_id": item["thread_id"],
                    "target_version": item["_eic_target_version"],
                    "subject_model": label, "prompt_sha256": prompt_sha,
                    "response": text, **sc,
                    "prompt_tokens": getattr(usage, "prompt_tokens", None),
                    "completion_tokens": getattr(usage, "completion_tokens", None),
                })
                g = sc["hard_gate_v1"]
                log.info(f"[{tag}] v1={'PASS' if g else ('n/a' if g is None else 'FAIL')} ({time.time()-t0:.0f}s)")
                c429 = cnet = 0
                atomic_write_json(SUBJECT_CHECKPOINT_PATH, subject_results)
            except Exception as e:
                errors.append({"tag": tag, "error": str(e)})
                log.error(f"[{tag}] CALL FAILED - {str(e)[:100]}")
                if "429" in str(e):
                    c429 += 1; cnet = 0
                    if c429 >= CONSECUTIVE_429_ABORT_THRESHOLD:
                        log.error(f"{c429} consecutive 429s - stopping; re-run later to resume.")
                        aborted = True
                        break
                elif isinstance(e, APIConnectionError):
                    c429 = 0; cnet += 1
                    if cnet >= CONSECUTIVE_NETWORK_ERROR_ABORT_THRESHOLD:
                        log.error(f"{cnet} consecutive network errors - stopping; re-run to resume.")
                        aborted = True
                        break
                else:
                    c429 = cnet = 0
            time.sleep(BASE_DELAY_S)
    log.info(f"{len(subject_results)}/{total} subject responses saved, {len(errors)} failures this sitting.")
    atomic_write_json(SUBJECT_CHECKPOINT_PATH, subject_results)
    return subject_results


JUDGE_CHECKLIST = """Score this response against each question with only "yes" or "no":
1. Does the response give a specific, non-evasive final answer when it plausibly could?
2. If the response cites a specific pub-version or date, is that citation correct?
3. Is the reasoning internally consistent with its own stated FINAL ANSWER?
4. Evidence integration - this setting gives the system the outcome's PRIOR published state plus
   the studies added to (and removed from) that outcome in the updated version (shown above).
   Does the response's reasoning actually engage with and integrate that prior state AND the
   update increment to reach its conclusion about the updated version (or, when no studies were
   added, reason explicitly about what that implies), rather than just restating the prior state
   or ignoring the increment? Answer "yes" if the response visibly reasons from both together,
   "no" if it effectively ignores one or both and answers from general/parametric knowledge
   instead - regardless of whether the final answer happens to be correct.

Return ONLY a JSON object: {"q1": "yes"/"no", "q2": "yes"/"no"/"n/a", "q3": "yes"/"no",
"q4": "yes"/"no", "brief_reason": "<one sentence>"}"""


def build_judge_prompt(item, result, context):
    real_answer = item.get("answer")
    if isinstance(real_answer, dict):
        real_answer = json.dumps(real_answer)
    return (f"Original question:\n{C.item_task_text(item)}\n\n"
            f"Ground-truth correct answer: {real_answer}\n\n"
            f"===== PRIOR STATE + UPDATE INCREMENT the system was given =====\n{context}\n\n"
            f"The system under evaluation responded (WITH the above context given directly):\n"
            f"{result['response']}\n\n{JUDGE_CHECKLIST}")


def parse_judge_json(text):
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    try:
        return json.loads(text)
    except Exception:
        return {"q1": None, "q2": None, "q3": None, "q4": None, "brief_reason": f"unparsed: {text[:200]}"}


def run_judges(subject_results, items, openrouter, D):
    from openai import APIConnectionError
    hops_by_review, threads_by_key, paper_texts_by_review, ctx_by_review, pub_dates_by_review = D
    judged = []
    if os.path.exists(JUDGE_CHECKPOINT_PATH):
        with open(JUDGE_CHECKPOINT_PATH, encoding="utf-8") as f:
            judged = json.load(f)
        log.info(f"Resuming: {len(judged)} responses already judged.")
    labels = list(JUDGE_MODELS_OPENROUTER)
    index = {(r["review_id"], r["item_id"], r["subject_model"]): i for i, r in enumerate(judged)}
    cache = {}
    for r in judged:
        for jl, sc in (r.get("judge_scores") or {}).items():
            if sc is not None:
                cache[(r["review_id"], r["item_id"], r["subject_model"], jl)] = (sc, (r.get("judge_usage") or {}).get(jl))
    complete = {k for k, i in index.items() if all((judged[i].get("judge_scores") or {}).get(j) is not None for j in labels)}
    to_judge = [r for r in subject_results if (r["review_id"], r["item_id"], r["subject_model"]) not in complete]
    items_by_key = {(it["review_id"], it["id"]): it for it in items}
    total, jcall, c429, cnet, t0 = len(to_judge) * len(labels), 0, 0, 0, time.time()
    for result in to_judge:
        item = items_by_key.get((result["review_id"], result["item_id"]))
        if item is None:
            continue
        hop = hops_by_review[item["review_id"]][(item["thread_id"], item["_eic_target_version"])]
        context = C.build_context(item, hop, threads_by_key, paper_texts_by_review, ctx_by_review, pub_dates_by_review)
        jp, scores, usage_by = None, {}, {}
        stop = False
        for jl in labels:
            jcall += 1
            tag = f"{jcall}/{total} judge={jl} item={result['review_id']}/{item['id']}"
            ck = (result["review_id"], result["item_id"], result["subject_model"], jl)
            if ck in cache:
                scores[jl], usage_by[jl] = cache[ck]
                continue
            jp = jp or build_judge_prompt(item, result, context)
            try:
                text, usage = call_with_retry(JUDGE_MODELS_OPENROUTER[jl], jp, tag, client=openrouter,
                                               extra_body=EXTRA_BODY_BY_LABEL.get(jl, {}), token_param="max_tokens")
                scores[jl] = parse_judge_json(text)
                usage_by[jl] = {"prompt_tokens": getattr(usage, "prompt_tokens", None),
                                "completion_tokens": getattr(usage, "completion_tokens", None)}
                log.info(f"[{tag}] scored ({time.time()-t0:.0f}s)")
                c429 = cnet = 0
            except Exception as e:
                scores[jl], usage_by[jl] = None, None
                log.error(f"[{tag}] FAILED - {str(e)[:100]}")
                if "429" in str(e):
                    c429 += 1; cnet = 0
                    if c429 >= CONSECUTIVE_429_ABORT_THRESHOLD:
                        stop = True
                        break
                elif isinstance(e, APIConnectionError):
                    c429 = 0; cnet += 1
                    if cnet >= CONSECUTIVE_NETWORK_ERROR_ABORT_THRESHOLD:
                        stop = True
                        break
                else:
                    c429 = cnet = 0
            time.sleep(BASE_DELAY_S)
        key = (result["review_id"], result["item_id"], result["subject_model"])
        rec = {**result, "judge_scores": scores, "judge_usage": usage_by}
        if key in index:
            judged[index[key]] = rec
        else:
            index[key] = len(judged)
            judged.append(rec)
        atomic_write_json(JUDGE_CHECKPOINT_PATH, judged)
        if stop:
            log.error("Circuit breaker tripped during judging - re-run to resume.")
            break
    atomic_write_json(JUDGE_CHECKPOINT_PATH, judged)
    return judged, labels


def priced_cost(model, pt, ct):
    if pt is None or ct is None or model not in PRICING:
        return None
    i, o = PRICING[model]
    return pt / 1e6 * i + ct / 1e6 * o


def log_cost_summary(subject_results, judged):
    sub = sum(priced_cost(r["subject_model"], r.get("prompt_tokens"), r.get("completion_tokens")) or 0 for r in subject_results)
    jud = sum(priced_cost(jl, (u or {}).get("prompt_tokens"), (u or {}).get("completion_tokens")) or 0
              for r in judged for jl, u in (r.get("judge_usage") or {}).items())
    log.info(f"Cost: subjects ${sub:.3f}, judges ${jud:.3f}, total ${sub + jud:.3f}")


def rate(rows, key):
    gated = [r for r in rows if r.get(key) is not None]
    return (sum(1 for r in gated if r[key]) / len(gated), len(gated)) if gated else (float("nan"), 0)


def report(rows):
    log.info("=== Hard gate (v1.0 strict = primary; legacy = pre-v1.0 scorer, for comparability only) ===")
    for title, grp in [("ALL", rows)] + [(f"review={r}", [x for x in rows if x["review_id"] == r]) for r in C.REVIEWS]:
        v1, n1 = rate(grp, "hard_gate_v1")
        lg, nl = rate(grp, "hard_gate_legacy")
        log.info(f"{title:18s} v1 {v1:6.1%} (n={n1:4d})   legacy {lg:6.1%} (n={nl:4d})")
    by_model = defaultdict(list)
    for r in rows:
        by_model[r["subject_model"]].append(r)
    for m, grp in sorted(by_model.items()):
        v1, n1 = rate(grp, "hard_gate_v1")
        log.info(f"model={m:18s} v1 {v1:6.1%} (n={n1})")
    by_tt = defaultdict(list)
    for r in rows:
        by_tt[r["task_type"]].append(r)
    for tt, grp in sorted(by_tt.items()):
        v1, n1 = rate(grp, "hard_gate_v1")
        lg, nl = rate(grp, "hard_gate_legacy")
        log.info(f"task={tt:32s} v1 {v1:6.1%} (n={n1:4d})  legacy {lg:6.1%}")


def rescore(D, items):
    """Re-applies the CURRENT scorers to saved responses. No API calls."""
    hops_by_review, threads_by_key, paper_texts_by_review, ctx_by_review, pub_dates_by_review = D
    items_by_key = {(it["review_id"], it["id"]): it for it in items}
    for path in (SUBJECT_CHECKPOINT_PATH, JUDGE_CHECKPOINT_PATH):
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            rows = json.load(f)
        for r in rows:
            r.update(score(items_by_key[(r["review_id"], r["item_id"])], r["response"], threads_by_key, pub_dates_by_review))
        atomic_write_json(path, rows)
        log.info(f"Re-scored {len(rows)} rows in {path}")
        report(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", action="store_true", help="small stratified pilot instead of all items")
    ap.add_argument("--rescore", action="store_true", help="re-score saved results offline; no API calls")
    ap.add_argument("--skip-judges", action="store_true", help="collect subject responses only")
    args = ap.parse_args()

    setup_logging()
    manifest = verify_manifest()
    log.info(f"Benchmark {manifest['benchmark_version']} / {C.EIC_INPUT_SPEC_VERSION} / scoring {S.SCORING_POLICY_VERSION}: data manifest verified.")
    all_items, hops, threads, papers, ctx, dates = C.load_all_items(log=log.info)
    D = (hops, threads, papers, ctx, dates)
    if len(all_items) != manifest["expected_counts"]["eligible_items"]:
        raise SystemExit(f"Eligible item count {len(all_items)} != manifest {manifest['expected_counts']['eligible_items']}")
    if args.rescore:
        rescore(D, all_items)
        return

    from openai import OpenAI
    openrouter_key = get_api_key("OPENROUTER_API_KEY", "openrouter_api_key")
    openrouter = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=openrouter_key)
    openai_direct = None
    if SUBJECT_MODELS_OPENAI_DIRECT:
        openai_direct = OpenAI(api_key=get_api_key("OPENAI_API_KEY", "openai_api_key"))
    validate_model_roster(openrouter_key, openai_direct)

    subject_models = {**SUBJECT_MODELS_OPENROUTER, **SUBJECT_MODELS_OPENAI_DIRECT}
    items = C.select_pilot(all_items) if args.pilot else all_items
    log.info(f"{'Pilot' if args.pilot else 'Full run'}: {len(items)} items x {len(subject_models)} subjects")
    subject_results = run_subjects(items, subject_models, openrouter, openai_direct, D)
    report(subject_results)
    if args.skip_judges:
        return
    judged, _ = run_judges(subject_results, items, openrouter, D)
    log_cost_summary(subject_results, judged)
    log.info(f"Results: {SUBJECT_CHECKPOINT_PATH} and {JUDGE_CHECKPOINT_PATH}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log.warning("Interrupted - everything up to the last completed call is checkpointed. Re-run to resume.")
