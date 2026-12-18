"""The released model answers: run configuration, prompt hashes and one answer per item and run.

results/run_config.json            models, runs per item, token limit, prompt version, attempts per item
results/prompt_hashes/<setting>.json   {item uid: sha256 of the prompt the models were sent}
results/responses/<setting>/<model>/run<k>.jsonl
    one record per item: the answer that is scored (the last finished answer to the current prompt),
    with 'attempts' = the number of finished answers to that prompt in the original log, and the
    status, token usage, provider and model version returned by the API. Copied passages of eight or
    more words from a review or a trial report are replaced by '[...]' (see README).

The prompts themselves are not released (they contain trial-report excerpts); their hashes let a
user who rebuilds them with build_run_package.py check that they match.
"""
import hashlib
import json
import os
from collections import defaultdict

import paths
import scoring_v2 as S

RES = paths.RESULTS_DIR
CFG = json.load(open(os.path.join(RES, "run_config.json"), encoding="utf-8"))
MAX_ATTEMPTS = CFG["max_attempts"]
SETTINGS = tuple(CFG["settings"])
CATS = ["state_lookup", "change_detection", "change_explanation", "stale_claim_verification", "abstention"]
V1_REVIEWS = {"review1", "review2", "review3"}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def verify_package():
    """Every data file matches data/MANIFEST.json."""
    man = json.load(open(paths.MANIFEST, encoding="utf-8"))
    bad = [k for k, h in man["files"].items() if sha(os.path.join(paths.ROOT, k)) != h]
    if bad:
        raise SystemExit(f"data files differ from data/MANIFEST.json: {bad}")


def prompt_hashes(s):
    return json.load(open(os.path.join(RES, "prompt_hashes", f"{s}.json"), encoding="utf-8"))


def log_path(s, m, k):
    return os.path.join(RES, "responses", s, m, f"run{k}.jsonl")


def read(s, m, k):
    """{uid: record} of one released answer file ({} if the file is missing)."""
    p = log_path(s, m, k)
    out = {}
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                out[r["item_uid"]] = r
    return out


def load_items():
    """Every item of data/review*/items_v2.json, with its 'uid' (review id / item id)."""
    items = []
    for rid in sorted((d for d in os.listdir(paths.DATA_DIR) if d.startswith("review")), key=lambda d: int(d[6:])):
        for it in json.load(open(os.path.join(paths.DATA_DIR, rid, "items_v2.json"), encoding="utf-8"))["items"]:
            items.append(dict(it, uid=f"{it['review_id']}/{it['id']}"))
    return items


def cost_of(r):
    u = r.get("usage") or {}
    if u.get("cost_usd") is not None:
        return float(u["cost_usd"])
    pin, pout = CFG["models"][r["model"]]["price_per_m"]
    return ((u.get("prompt_tokens") or 0) * pin + (u.get("completion_tokens") or 0) * pout) / 1e6


def summarise(items, recs):
    """Accuracy overall, per category and for the v1 / new reviews; reason accuracy; abstention."""
    acc, reason, abst, false_abst = defaultdict(list), [], [], []
    missing = 0
    for it in items:
        r = recs.get(it["uid"])
        if r is None:
            missing += 1
            res = {"passed": False, "reason_passed": None, "abstained": False}
        else:
            res = S.score(it, r.get("response") or "")
        for k in ("overall", it["category"], "v1 reviews" if it["review_id"] in V1_REVIEWS else "new reviews"):
            acc[k].append(res["passed"])
        if res.get("reason_passed") is not None:
            reason.append(res["reason_passed"])
        abst.append(bool(res["abstained"]))
        if it["gold"].get("tier") not in (None, S.CBD):
            false_abst.append(bool(res["abstained"]))
    pct = lambda xs: round(100 * sum(xs) / len(xs), 1) if xs else None
    return {"n": len(items), "missing": missing, "accuracy": {k: pct(v) for k, v in acc.items()},
            "n_by": {k: len(v) for k, v in acc.items()}, "reason_accuracy": pct(reason), "n_reason": len(reason),
            "abstention_rate": pct(abst), "false_abstention_rate": pct(false_abst)}
