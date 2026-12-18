"""T1.8: automatic answerability labels per (item, setting), design D9. Answers R1.Q1 together with
the expert validation in Phase 5 (T5.3).

The label is `inputs_complete`: the setting supplies everything needed to derive the gold answer.
It is computed from the inputs only, never from the target. It is NOT a claim that a reviewer
would reach the published rating (assessment practice can change); that is what the expert
sample measures.

  parametric    no inputs: False for every item (answers come from what the model learned)
  gold_context  the published states of the item's grounding versions, including 'no SoF row'
                where that is the state: True for every item
  eic           prior state + increment for the item's hop. True when:
                  - the item asks only about the hop's prior and/or target version, and
                  - the target version has a SoF row (a missing row is not visible in the inputs), and
                  - the prior state is a rated row or there is none (first appearance), and
                  - every added study shown has outcome data in its excerpt (none added is fine), and
                  - no added study is cut for length (more than MAX_PAPERS_PER_ITEM)
                Items spanning other versions (ordering, stale claims citing an older version, a
                two-part or relative-time item whose earlier version is not the hop's prior) are
                False: their answer needs states the EIC inputs do not contain.
  eic_eg        as eic; the re-pooled estimate adds no study-level data, so the same rule applies.

Writes data/<review>/answerability_v2.json and analysis/answerability_summary.json.
"""
import json
import os
from collections import Counter, defaultdict

import paths
import eic_context_v2 as V2

SETTINGS = ("parametric", "gold_context", "eic", "eic_eg")


def eic_label(item, hop, thread, texts):
    reasons = []
    pts = {h["version"]: h for h in thread["history"]}
    tv, pv = hop["target_version"], hop.get("predecessor_version")
    vs = set(item["grounding"]["versions"])
    if not vs <= {tv, pv}:
        reasons.append("item needs versions outside the hop: " + ",".join(sorted(vs - {tv, pv} if pv else vs - {tv})))
    tpt = pts.get(tv, {})
    ppt = pts.get(pv, {}) if pv else {}
    prior_rated = bool(ppt.get("certainty")) and ppt.get("certainty_stated") is not False
    case = tpt.get("abstention_case")
    if case:
        # No rated prior and no studies: the inputs hold no evidence at all, so 'cannot be
        # determined' follows from them. A rated prior with no studies (an outcome dropped from the
        # SoF) points to carrying the prior forward instead: the missing row is not visible.
        if prior_rated or hop.get("new_papers"):
            reasons.append("target version has no SoF row (not visible in the inputs)")
        return not reasons and set(item["grounding"]["versions"]) <= {tv, pv}, reasons
    if pv and not prior_rated:
        reasons.append("prior version has no rated row")
    if hop.get("study_list_unknown"):
        reasons.append("study list not derivable (narrative SoF row without a pooled analysis)")
    new = hop.get("new_papers") or []
    if len(new) > V2.MAX_PAPERS_PER_ITEM:
        reasons.append(f"{len(new) - V2.MAX_PAPERS_PER_ITEM} added studies cut for length")
    outcome = thread["outcome"]
    no_text = [p for p in new[:V2.MAX_PAPERS_PER_ITEM] if not V2.paper_text(texts, p, tv)]
    shown = new[:V2.MAX_PAPERS_PER_ITEM]
    budget = max(V2.MIN_CHARS_PER_PAPER, min(V2.MAX_CHARS_PER_PAPER, V2.TOTAL_EXCERPT_BUDGET // max(1, len(shown))))
    no_data = [p for p in shown
               if V2.paper_text(texts, p, tv)
               and not V2.has_outcome_data(V2.excerpt(V2.paper_text(texts, p, tv), outcome, budget), outcome)]
    if no_text:
        reasons.append("no text for: " + ", ".join(no_text))
    if no_data:
        reasons.append("no outcome data in excerpt of: " + ", ".join(no_data))
    return not reasons, reasons


def main():
    items, hops, threads, texts, ctx, dates = V2.load_v2()
    by_review = defaultdict(dict)
    summary = defaultdict(Counter)
    reasons_count = Counter()
    for it in items:
        rid = it["review_id"]
        hop = hops[rid][(it["thread_id"], it["target_version"])]
        if ctx[rid].get("eic_excluded"):     # decision O8: the review is not run under EIC / EIC+EG
            ok, why = False, ["review excluded from EIC and EIC+EG: " + ctx[rid]["eic_excluded"]]
        else:
            ok, why = eic_label(it, hop, threads[(rid, it["thread_id"])], texts[rid])
        lab = {"parametric": False, "gold_context": True, "eic": ok, "eic_eg": ok, "eic_reasons": why}
        by_review[rid][it["id"]] = lab
        summary[it["category"]]["items"] += 1
        summary[it["category"]]["eic_inputs_complete"] += ok
        for w in why:
            reasons_count[w.split(":")[0]] += 1
    for rid, labs in by_review.items():
        with open(os.path.join(paths.DATA_DIR, rid, "answerability_v2.json"), "w", encoding="utf-8") as f:
            json.dump({"review_id": rid, "settings": SETTINGS, "labels": labs}, f, indent=1, ensure_ascii=False)
    tot = Counter()
    for c in summary.values():
        tot.update(c)
    out = {"by_category": {k: dict(v) for k, v in summary.items()}, "total": dict(tot),
           "eic_reasons": dict(reasons_count.most_common())}
    with open(os.path.join(os.path.dirname(paths.DATA_DIR), "analysis", "answerability_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
