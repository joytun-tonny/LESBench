"""Scores the run logs with the frozen v2 hard gate (scoring_v2.py, deterministic, no judges) and
checks the health of the run.

    python score.py --pilot      # runs/pilot -> results/pilot_scores.json (+ go / no-go for the full run)
    python score.py              # runs/full  -> results/full_scores.json
    python score.py --selftest   # the gold answers as responses: every item must pass

Accuracy per (setting, model, run), overall and per category, and the mean, min and max over runs.
Every item counts in every setting: an item with no answer in the log counts as wrong (D1).
Health: answers without a FINAL ANSWER line, cut at the token limit, empty; reasoning tokens
(GPT-5-mini must stay near 'minimal'); providers OpenRouter routed to; cost.
"""
import argparse
import json
import os
from collections import Counter, defaultdict
from statistics import mean

import scoring_v2 as S
from run import HERE, CFG, SETTINGS, read_log, cost_of, verify_package

CATS = ["state_lookup", "change_detection", "change_explanation", "stale_claim_verification", "abstention"]
V1_REVIEWS = {"review1", "review2", "review3"}


def load_items():
    return json.load(open(os.path.join(HERE, "data", "items.json"), encoding="utf-8"))["items"]


def setting_uids(s):
    """The items asked under setting s (EIC: only reviews with update increments)."""
    with open(os.path.join(HERE, "prompts", f"{s}.jsonl"), encoding="utf-8") as f:
        return {json.loads(line)["item_uid"] for line in f}


def summarise(items, recs):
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


def health(recs_all, label):
    rs = list(recs_all)
    if not rs:
        return {}
    no_fa = sum(1 for r in rs if S.final_answer(r.get("response") or "") is None)
    ct = [r["usage"]["completion_tokens"] for r in rs if (r.get("usage") or {}).get("completion_tokens") is not None]
    rt = [r["usage"]["reasoning_tokens"] for r in rs if (r.get("usage") or {}).get("reasoning_tokens") is not None]
    return {"answers": len(rs), "status": dict(Counter(r["status"] for r in rs)), "no_final_answer": no_fa,
            "completion_tokens_mean": round(mean(ct), 1) if ct else None, "completion_tokens_max": max(ct) if ct else None,
            "reasoning_tokens_mean": round(mean(rt), 1) if rt else None, "reasoning_tokens_max": max(rt) if rt else None,
            "providers": dict(Counter(r.get("provider") for r in rs)),
            "models_returned": dict(Counter(r.get("model_returned") for r in rs)),
            "cost_usd": round(sum(cost_of(r) for r in rs), 4)}


def selftest(items):
    bad = [it["uid"] for it in items if not S.score(it, f"REASONING: gold.\nFINAL ANSWER: {it['answer']}")["passed"]]
    print(f"selftest: {len(items) - len(bad)}/{len(items)} gold answers pass" + (f"; failing: {bad[:5]}" if bad else ""))
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    verify_package()
    items = load_items()
    if a.selftest:
        raise SystemExit(selftest(items))
    if a.pilot:
        pilot = set(json.load(open(os.path.join(HERE, "data", "pilot_uids.json"), encoding="utf-8")))
        items = [it for it in items if it["uid"] in pilot]
    root = os.path.join(HERE, "runs", "pilot" if a.pilot else "full")
    all_items = items
    out, problems, notes = {}, [], []
    print(f"{'setting':10} {'model':17} runs overall " + " ".join(f"{c[:9]:>9}" for c in CATS) + "  reason  missing")
    for s in SETTINGS:
        s_uids = setting_uids(s)
        items = [it for it in all_items if it["uid"] in s_uids]
        uids = {it["uid"] for it in items}
        for m in CFG["models"]:
            runs, allrecs = {}, []
            for k in range(1, CFG["runs"] + 1):
                p = os.path.join(root, s, m, f"run{k}.jsonl")
                if not os.path.exists(p):
                    continue
                recs = read_log(p)
                stray = set(recs) - uids
                if stray:
                    raise SystemExit(f"{p}: answers for items outside this item set: {sorted(stray)[:3]}")
                runs[str(k)] = summarise(items, recs)
                allrecs += recs.values()
            if not runs:
                continue
            h = health(allrecs, m)

            def agg(key, sub=None):
                v = [r[key][sub] if sub else r[key] for r in runs.values()]
                v = [x for x in v if x is not None]
                return {"mean": round(mean(v), 1), "min": min(v), "max": max(v)} if v else None
            res = {"runs": runs, "health": h, "accuracy": {c: agg("accuracy", c) for c in ["overall"] + CATS + ["v1 reviews", "new reviews"]},
                   "reason_accuracy": agg("reason_accuracy"), "abstention_rate": agg("abstention_rate"),
                   "false_abstention_rate": agg("false_abstention_rate"), "missing_total": sum(r["missing"] for r in runs.values())}
            out[f"{s}/{m}"] = res
            f = lambda x: f"{x['mean']:5.1f}" if x else "    -"
            print(f"{s:10} {m:17} {len(runs):4} {f(res['accuracy']['overall'])}  "
                  + " ".join(f"{f(res['accuracy'][c]):>9}" for c in CATS) + f"  {f(res['reason_accuracy']):>6}  {res['missing_total']:7}")
            n = h["answers"]
            if res["missing_total"]:
                problems.append(f"{s}/{m}: {res['missing_total']} answers missing (run.py again to finish)")
            if h["no_final_answer"] > 0.02 * n:
                problems.append(f"{s}/{m}: {h['no_final_answer']}/{n} answers have no FINAL ANSWER line")
            if h["status"].get("truncated", 0) + h["status"].get("empty", 0) > 0.01 * n:
                problems.append(f"{s}/{m}: truncated {h['status'].get('truncated', 0)}, empty {h['status'].get('empty', 0)} of {n}")
            if m == "gpt-5-mini" and (h["reasoning_tokens_mean"] or 0) > 300:
                problems.append(f"{s}/{m}: reasoning tokens mean {h['reasoning_tokens_mean']} (expected small at 'minimal')")
            if any(v != CFG["models"][m]["id"] for v in h["models_returned"]):
                notes.append(f"{s}/{m}: OpenRouter reports the model as {list(h['models_returned'])} "
                             f"(requested {CFG['models'][m]['id']}); a dated name of the same model is normal")
    print()
    for k, r in out.items():
        h = r["health"]
        print(f"{k:28} answers {h['answers']:5}  status {h['status']}  noFA {h['no_final_answer']}  tokens mean {h['completion_tokens_mean']} "
              f"max {h['completion_tokens_max']}  reasoning {h['reasoning_tokens_mean']}  cost ${h['cost_usd']}  providers {h['providers']}")
    cost = sum(r["health"]["cost_usd"] for r in out.values())
    print(f"\ntotal cost in runs/{'pilot' if a.pilot else 'full'}: ~USD {cost:.2f}")
    if a.pilot and out:
        n_pilot = len(all_items)
        per_answer = cost / max(1, sum(r["health"]["answers"] for r in out.values()))
        full = per_answer * sum(len(setting_uids(s)) for s in SETTINGS) * len(CFG["models"]) * CFG["runs"]
        print(f"projected cost of the full run: ~USD {full:.2f} (from the pilot's cost per answer; {n_pilot} pilot items)")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    dst = os.path.join(HERE, "results", "pilot_scores.json" if a.pilot else "full_scores.json")
    json.dump({"scoring_policy": S.SCORING_POLICY_VERSION, "prompt_version": CFG["prompt_version"],
               "n_items": {s: len(setting_uids(s)) for s in SETTINGS},
               "results": out, "problems": problems, "notes": notes}, open(dst, "w", encoding="utf-8"), indent=1)
    print("written:", dst)
    for n in notes:
        print("NOTE:", n)
    if problems:
        print("\nPROBLEMS (do not start the full run until these are understood):")
        for p in problems:
            print("  -", p)
    elif a.pilot:
        print("\nPILOT OK: no format, truncation, reasoning or model problems. The full run can start: python run.py")


if __name__ == "__main__":
    main()
