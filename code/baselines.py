"""Model-free references scored by the same hard gate: chance, copying the prior tier,
and answering from ReGRADE's resolved tier.
"""
import json
import math
import os
import sys
from collections import defaultdict

import paths

HERE = paths.RESULTS_DIR
import eic_context_v1 as C  # noqa: E402
import scoring_v1 as S  # noqa: E402

TAXONOMY = os.path.join(paths.DATA_DIR, "taxonomy.json")
HOP_STATES = os.path.join(paths.RESULTS_DIR, "regrade_hop_states.json")
TIER_MCQ = ("temporal_mcq", "relative_time_mcq", "context_misalignment_mcq",
            "insufficient_evidence_mcq", "evidence_insufficiency_mcq")
TIER_TEXT = ("scenario_short_answer", "temporal_scenario_short_answer", "relative_time_qa")
CHANGE = ("change_explanation", "stability_explanation")
CANNOT = "cannot be determined"


def gate(it, fa, threads, dates):
    return S.hard_gate_v1(it, fa, threads, dates[it["review_id"]])[0]


def chance(it, threads, dates):
    tt = it["task_type"]
    if tt in S.MCQ_TYPES:
        return 1.0 / len(it["options"])
    if tt == "event_sorting":
        return 1.0 / math.factorial(len(it["answer_ordered"]))
    if tt in ("perturbation_detection",) + CHANGE:
        return 0.5
    if tt == "context_misalignment":
        current = it["answer"].strip().lower().startswith("yes")
        return 0.5 if current else 0.5 * 0.25
    return 0.25  # free-text tier


def answer_with_tier(it, tier, prior_tier, threads, dates):
    """Score of answering this item from a single believed tier at the target version (None = no
    tier to give). prior_tier is the preceding version's tier, for did-it-change questions.
    """
    tt = it["task_type"]
    if tt in TIER_MCQ:
        opts = it["options"]
        want = tier if tier else CANNOT
        pick = next((k for k, v in opts.items() if v.strip().lower() == want
                     or (want == CANNOT and v.strip().lower().startswith(CANNOT))), None)
        return float(gate(it, pick, threads, dates)) if pick else chance(it, threads, dates)
    if tt in TIER_TEXT:
        return float(gate(it, tier.title(), threads, dates)) if tier else chance(it, threads, dates)
    if tt in CHANGE:
        if tier is None or prior_tier is None:
            return float(gate(it, "No", threads, dates)) if tier is None and prior_tier else chance(it, threads, dates)
        return float(gate(it, "No" if tier == prior_tier else "Yes", threads, dates))
    if tt == "context_misalignment":
        return float(gate(it, "Yes, still current", threads, dates))
    return chance(it, threads, dates)


def main():
    items, hops, threads, _, _, dates = C.load_all_items(log=lambda *a, **k: None)
    tax = json.load(open(TAXONOMY, encoding="utf-8"))["categories"]
    cat_of = {m: c for c, v in tax.items() for m in v["members"]}
    states = {(h["review_id"], h["thread_id"], h["target_version"]): h
              for h in json.load(open(HOP_STATES, encoding="utf-8"))}
    scores = {"prior_state": {}, "chance": {}, "regrade_state": {}}
    for it in items:
        if S.hard_gate_v1(it, "x", threads, dates[it["review_id"]])[0] is None:
            continue
        k = (it["review_id"], it["id"])
        hop = hops[it["review_id"]][(it["thread_id"], it["_eic_target_version"])]
        pv = hop.get("predecessor_version")
        prior = S._tier_at(threads, it["review_id"], it["thread_id"], pv)
        st = states[(it["review_id"], it["thread_id"], it["_eic_target_version"])]
        scores["chance"][k] = chance(it, threads, dates)
        scores["prior_state"][k] = answer_with_tier(it, prior, prior, threads, dates)
        scores["regrade_state"][k] = answer_with_tier(it, st.get("predicted_tier"), prior, threads, dates)
        scores.setdefault("_cat", {})[k] = cat_of[it["task_type"]]
        scores.setdefault("_tt", {})[k] = it["task_type"]
    out = {}
    for b in ("chance", "prior_state", "regrade_state"):
        d = scores[b]
        res = {"overall": {"acc": round(100 * sum(d.values()) / len(d), 1), "n_items": len(d)},
               "by_category": {}, "by_task_type": {}}
        for grp, key in (("by_category", "_cat"), ("by_task_type", "_tt")):
            g = defaultdict(list)
            for k, v in d.items():
                g[scores[key][k]].append(v)
            res[grp] = {c: {"acc": round(100 * sum(v) / len(v), 1), "n_items": len(v)} for c, v in g.items()}
        out[b] = res
    with open(os.path.join(HERE, "baselines.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    for b, r in out.items():
        print(b, r["overall"], {c: v["acc"] for c, v in r["by_category"].items()})


if __name__ == "__main__":
    main()
