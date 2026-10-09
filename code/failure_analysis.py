"""Error types of the failing EIC and EIC+EG responses (Appendix G). No API calls.

Every failing response gets one type, read with the scorer's own answer parsers:
  inertia            keeps a prior tier that has changed, calls a changed tier unchanged, or
                     accepts an outdated tier as current
  spurious_change    reports a change, or a stale claim, where there was none
  wrong_tier         a tier published for the outcome at another version, or the right
                     changed/unchanged verdict with the wrong direction
  unsupported_tier   a tier never published for the outcome at any version
  hedged             two or more tiers in one answer
  missed_abstention  a tier where the answer is "cannot be determined"
  over_abstention    "cannot be determined" (or "not resolved") where a tier exists
  statement_check    the wrong ACCURATE/INACCURATE verdict, or the wrong statement chosen
  ordering           a wrong chronological order
  format_other       an empty answer, or only one part of a two-part answer
The EIC+EG setting is called ReGRADE in the result files; its failures are also split by whether
the estimated tier for their hop was right.
"""
import json
import os
import re
from collections import Counter, defaultdict

import paths
import eic_context_v1 as C
import scoring_v1 as S
import statistical_analysis as A

OUT = os.path.join(paths.RESULTS_DIR, "failure_analysis.json")
HOP_STATES = os.path.join(paths.RESULTS_DIR, "regrade_hop_states.json")
TIER_MCQ = ("temporal_mcq", "relative_time_mcq", "context_misalignment_mcq",
            "insufficient_evidence_mcq", "evidence_insufficiency_mcq")
TWO_VERSION = ("temporal_scenario_short_answer", "change_explanation", "stability_explanation",
               "relative_time_qa")
TYPES = ["inertia", "spurious_change", "wrong_tier", "unsupported_tier", "hedged",
         "missed_abstention", "over_abstention", "statement_check", "ordering", "format_other"]
SETTINGS = {"EIC": "EIC", "EIC+EG": "ReGRADE"}  # printed name -> key in the result files
# an estimated-state deferral repeated as the answer ("not resolved", "no GRADE certainty assigned")
NOT_RESOLVED_RE = re.compile(r"\bnot (?:yet )?(?:resolved|established|assigned)\b|"
                             r"\bno grade (?:certainty|rating)\b|\bunresolved\b")


def tier_of(text):
    t = (text or "").strip().lower()
    return t if t in S.TIERS else None


def classify(it, fa, threads, dates, hop_prior):
    rid, tt = it["review_id"], it["task_type"]
    if not fa or not fa.strip():
        return "format_other"
    tv = S.target_version_of(it, dates[rid])
    target = S._tier_at(threads, rid, it.get("thread_id"), tv)
    th = threads.get((rid, it.get("thread_id")))
    ever = {h["certainty"].lower() for h in (th or {}).get("history", []) if h.get("certainty")}
    earlier = [v for v in it["grounding"]["versions"] if v != tv]
    prior = (S._tier_at(threads, rid, it.get("thread_id"), earlier[0]) if earlier and tt in TWO_VERSION
             else hop_prior)
    abstained = bool(S._ABSTAIN_RE.search(S._norm(fa)) or NOT_RESOLVED_RE.search(S._norm(fa)))

    def from_tier(x):
        if prior and x == prior and prior != target:
            return "inertia"
        return "wrong_tier" if x in ever else "unsupported_tier"

    if tt in TIER_MCQ:
        gold = it["options"]["ABCDE"[int(it["answer_index"])]].strip().lower()
        letter = S._mcq_letter_choice(fa)
        if letter and letter in it["options"]:
            chosen = it["options"][letter].strip().lower()
        else:
            chosen = "cannot" if abstained else (tier_of(fa) or "")
        if gold.startswith("cannot"):
            return "missed_abstention" if not chosen.startswith("cannot") else "format_other"
        if chosen.startswith("cannot"):
            return "over_abstention"
        x = tier_of(chosen)
        return from_tier(x) if x else "format_other"
    if tt == "perturbation_detection_mcq":
        if S._mcq_letter_choice(fa):
            return "statement_check"
        return "over_abstention" if abstained else "format_other"
    if tt == "event_sorting":
        return "ordering"
    if tt == "perturbation_detection":
        if S.perturbation_verdict(fa):
            return "statement_check"
        return "over_abstention" if abstained else "format_other"
    if tt == "context_misalignment":
        gold_current = it["answer"].strip().lower().startswith("yes")
        verdict = S.staleness_verdict(fa)
        aff = S.affirmed_tiers(fa)
        if verdict is None and abstained and not aff:
            return "over_abstention"
        if gold_current:
            return "spurious_change" if verdict == "stale" else ("hedged" if S.is_hedged(fa) else "format_other")
        if verdict == "current":
            return "inertia"
        if S.is_hedged(fa) or len(aff) > 1:
            return "hedged"
        if len(aff) == 1:
            return from_tier(next(iter(aff)))
        return "format_other"
    # free-text tier answers and explanations
    aff = S.affirmed_tiers(fa)
    if S.is_hedged(fa) or len(aff) > 1:
        return "hedged"
    if len(aff) == 1:
        return from_tier(next(iter(aff)))
    if abstained:
        return "over_abstention"
    if tt in ("temporal_scenario_short_answer", "change_explanation", "stability_explanation") and earlier:
        gold = "unchanged" if prior == target else "changed"
        got = S.change_verdict(fa, yes_no_question=tt in ("change_explanation", "stability_explanation"))
        if got == "unchanged" and gold == "changed":
            return "inertia"
        if got == "changed" and gold == "unchanged":
            return "spurious_change"
        if got == gold:
            return "wrong_tier"  # right verdict, wrong direction
    return "format_other"


def main():
    items, hops, threads, _, _, dates = C.load_all_items(log=lambda *a, **k: None)
    by_key = {(i["review_id"], i["id"]): i for i in items}
    states = {(h["review_id"], h["thread_id"], h["target_version"]): h for h in A.load(HOP_STATES)}
    tax = A.load(A.TAXONOMY)["categories"]
    cat_of = {m: c for c, v in tax.items() for m in v["members"]}
    out = {}
    for name, key in SETTINGS.items():
        types, by_cat, by_model, by_prior = Counter(), defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
        state_split = defaultdict(Counter)
        copies = Counter()
        n_scored = n_fail = 0
        for r in A.load(A.SRC[key]):
            k = (r["review_id"], r["item_id"])
            if k not in by_key or r["hard_gate_v1"] is None:
                continue
            it = by_key[k]
            hop = hops[it["review_id"]][(it["thread_id"], it["_eic_target_version"])]
            hop_prior = S._tier_at(threads, it["review_id"], it["thread_id"], hop.get("predecessor_version"))
            side = "prior tier" if hop_prior else "no prior tier"
            st = states[(r["review_id"], r["thread_id"], r["target_version"])]
            grp = ("right" if st["outcome"] == "correct" else
                   "deferred" if st["outcome"].startswith("deferred") else "wrong")
            n_scored += 1
            by_prior[side]["responses"] += 1
            state_split[grp]["responses"] += 1
            if r["hard_gate_v1"]:
                continue
            n_fail += 1
            e = classify(it, r.get("final_answer"), threads, dates, hop_prior)
            types[e] += 1
            by_cat[cat_of[it["task_type"]]][e] += 1
            by_model[r["subject_model"]][e] += 1
            by_prior[side]["failures"] += 1
            by_prior[side][e] += 1
            state_split[grp]["failures"] += 1
            state_split[grp][e] += 1
            x = S.affirmed_tiers(r.get("final_answer") or "")
            if grp == "wrong" and len(x) == 1:
                copies["names the estimated tier" if next(iter(x)) == st["predicted_tier"] else "names another tier"] += 1
        d = {"scored_responses": n_scored, "failures": n_fail,
             "by_type": {t: types[t] for t in TYPES},
             "share_of_failures": {t: round(100 * types[t] / n_fail, 1) for t in TYPES},
             "by_category": {c: dict(v) for c, v in by_cat.items()},
             "by_model": {m: dict(v) for m, v in by_model.items()},
             "by_prior_tier": {s: dict(v) for s, v in by_prior.items()}}
        if name == "EIC+EG":
            d["by_estimated_state"] = {g: dict(v) for g, v in state_split.items()}
            d["wrong_state_single_tier_answers"] = dict(copies)
        out[name] = d
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    for name, d in out.items():
        print(f"{name}: {d['failures']} of {d['scored_responses']} responses fail")
        for t in TYPES:
            print(f"  {t:18s} {d['by_type'][t]:5d}  {d['share_of_failures'][t]:5.1f}%")
    print("EIC+EG, failing single-tier answers on wrong-state hops:", out["EIC+EG"]["wrong_state_single_tier_answers"])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
