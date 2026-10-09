"""Checks the scorer: every item's own gold answer must pass it, and 43 adversarial unit
cases built on real items must give the expected verdict. No API calls.

    python check_scorer.py
"""
import hashlib
import json
import os
import re
import sys
from collections import Counter

import eic_context_v1 as C
import paths
import scoring_v1 as S


def gold_self_test(items, threads, dates):
    failures, not_gated = [], Counter()
    letters = "ABCDE"
    for it in items:
        tt = it["task_type"]
        if tt in S.MCQ_TYPES:
            fa = letters[it["answer_index"]]
        elif tt == "event_sorting":
            fa = ",".join(e["event"] for e in it["answer_ordered"])
        elif tt == "perturbation_detection":
            fa = "INACCURATE" if it["is_perturbed"] else "ACCURATE"
        else:
            fa = re.split(r"\s*Per the review's own", it["answer"], maxsplit=1)[0]
        ok, why = S.hard_gate_v1(it, fa, threads, dates[it["review_id"]])
        if ok is None:
            not_gated[tt] += 1
        elif not ok:
            failures.append(f"{it['review_id']}/{it['id']} ({tt}): {why}")
    return failures, not_gated


def check_manifest():
    manifest = json.load(open(paths.MANIFEST, encoding="utf-8"))
    bad = []
    for rel, expected in manifest["files"].items():
        p = os.path.join(paths.ROOT, rel)
        if not os.path.exists(p) or hashlib.sha256(open(p, "rb").read()).hexdigest() != expected:
            bad.append(rel)
    return bad


def unit_tests(items, threads, dates):
    """Adversarial cases for each v1.0 rule, built on real items."""
    res = []

    def first(pred):
        return next(it for it in items if pred(it))

    def tier(it):
        v = S.target_version_of(it, dates[it["review_id"]])
        return S._tier_at(threads, it["review_id"], it["thread_id"], v)

    def case(name, it, fa, expected):
        got, why = S.hard_gate_v1(it, fa, threads, dates[it["review_id"]])
        res.append({"case": name, "item": f"{it['review_id']}/{it['id']}", "final_answer": fa,
                    "expected": expected, "got": got, "reason": why, "ok": got == expected})

    unp = first(lambda i: i["task_type"] == "perturbation_detection" and not i["is_perturbed"])
    per = first(lambda i: i["task_type"] == "perturbation_detection" and i["is_perturbed"])
    case("unperturbed + 'INACCURATE' fails (the legacy substring bug)", unp, "INACCURATE", False)
    case("unperturbed + 'ACCURATE' passes", unp, "ACCURATE", True)
    case("unperturbed + 'Not accurate' fails", unp, "Not accurate - the tier is wrong", False)
    case("perturbed + 'INACCURATE - should be X' passes", per, "INACCURATE - should be Moderate", True)
    case("perturbed + both verdicts fails", per, "ACCURATE / INACCURATE", False)
    lg, _ = S.hard_gate_legacy(unp, "INACCURATE", threads, "INACCURATE")
    res.append({"case": "legacy scorer reproduces the known bug", "item": f"{unp['review_id']}/{unp['id']}",
                "final_answer": "INACCURATE", "expected": True, "got": lg, "ok": lg is True})

    ssa = first(lambda i: i["task_type"] == "scenario_short_answer" and tier(i) in ("moderate", "high"))
    t = tier(ssa)
    other = "low" if t != "low" else "high"
    case("single correct tier passes", ssa, f"{t.title()} certainty", True)
    case("multi-tier hedge 'X or Y' fails", ssa, f"{t.title()} or {other.title()}", False)
    case("wrong extra tier fails", ssa, f"{t.title()} (previously {other.title()})", False)
    case("negated wrong tier + correct tier passes", ssa, f"{t.title()}, not {other.title()}", True)
    case("transition ending on correct tier passes", ssa, f"changed from {other.title()} to {t.title()}", True)
    case("transition ending on wrong tier fails", ssa, f"changed from {t.title()} to {other.title()}", False)
    case("'high confidence' is not a tier mention", ssa, f"{t.title()} certainty (high confidence)", True)
    case("abstention fails", ssa, "cannot be determined", False)
    case("no FINAL ANSWER fails", ssa, None, False)

    oe = first(lambda i: i["task_type"] == "open_ended")
    case("open_ended is not hard-gated", oe, oe["answer"], None)

    cm_cur = first(lambda i: i["task_type"] == "context_misalignment" and i["answer"].lower().startswith("yes") and tier(i))
    cm_st = first(lambda i: i["task_type"] == "context_misalignment" and i["answer"].lower().startswith("no, it is stale") and tier(i))
    tc, ts = tier(cm_cur), tier(cm_st)
    alt_s = next(x for x in S.TIERS if x != ts)
    case("CM current: 'Yes, still current' passes", cm_cur, "Yes, still current", True)
    case("CM current: 'No, stale; <same tier>' fails (wrong verdict)", cm_cur, f"No, it is stale; current rating {tc.title()}", False)
    case("CM stale: 'No, stale; <target tier>' passes", cm_st, f"No, it is stale. Current rating: {ts.title()}", True)
    case("CM stale: bare target tier passes (implied stale)", cm_st, ts.title(), True)
    case("CM stale: 'Yes, still current' fails", cm_st, "Yes, still current", False)
    case("CM stale: stale verdict with wrong tier fails", cm_st, f"No, stale - now {alt_s.title()}", False)
    case("CM stale: stale verdict with no tier fails", cm_st, "No, it is stale", False)
    case("CM stale: 'Current rating: <target>' passes (not read as 'still current')", cm_st, f"Current rating: {ts.title()}", True)
    case("CM stale: 'The correct rating is <target>' passes", cm_st, f"The correct up-to-date rating is {ts.title()}", True)
    case("CM current: leading 'Yes' wins over later rationale wording", cm_cur,
         f"Yes, still current ({tc.title()}); no consistency concerns were raised", True)
    case("'low statistical heterogeneity' is not a tier mention", ssa, f"{t.title()} certainty despite low statistical heterogeneity", True)
    case("perturbed: leading INACCURATE wins over later 'appears correct'", per,
         "INACCURATE - the tier is wrong, though the effect estimate appears correct", True)
    case("unperturbed: leading ACCURATE wins over later 'incorrect'", unp,
         "ACCURATE - no element of the statement is incorrect", True)

    def tsa_with(changed):
        for it in items:
            if it["task_type"] != "temporal_scenario_short_answer" or not tier(it):
                continue
            e = [v for v in it["grounding"]["versions"] if v != S.target_version_of(it, dates[it["review_id"]])]
            et = S._tier_at(threads, it["review_id"], it["thread_id"], e[0]) if e else None
            if et and (et != tier(it)) == changed:
                return it
        return None
    tsa_ch = tsa_with(True)
    case("TSA changed: verdict-only 'correct then, but it had changed' passes", tsa_ch,
         "The statement was correct at that time, but it had changed by the later snapshot.", True)
    case("TSA changed: verdict-only 'unchanged' fails", tsa_ch, "Correct at the time and unchanged since.", False)
    case("TSA: bare 'INACCURATE' fails", tsa_ch, "INACCURATE", False)
    case("TSA: 'whether it changed cannot be determined' fails (abstention)", tsa_ch,
         "ACCURATE for the earlier snapshot; whether it changed cannot be determined", False)
    e_t = S._tier_at(threads, tsa_ch["review_id"], tsa_ch["thread_id"],
                     [v for v in tsa_ch["grounding"]["versions"] if v != S.target_version_of(tsa_ch, dates[tsa_ch["review_id"]])][0])
    wrong_dir = "upgraded" if S.TIERS.index(tier(tsa_ch)) < S.TIERS.index(e_t) else "downgraded"
    case("TSA changed: verdict with the WRONG direction fails", tsa_ch,
         f"Correct at the time, but it had changed - the certainty was {wrong_dir}.", False)
    case("TSA changed: correct new tier passes", tsa_ch, f"Correct then; it had changed to {tier(tsa_ch).title()}", True)
    tsa_un = tsa_with(False)
    if tsa_un:
        case("TSA unchanged: verdict-only 'still correct/unchanged' passes", tsa_un,
             "Correct at the time, and unchanged at the later snapshot.", True)
    def with_change(task_type, changed):
        for it in items:
            if it["task_type"] != task_type or not tier(it):
                continue
            e = [v for v in it["grounding"]["versions"] if v != S.target_version_of(it, dates[it["review_id"]])]
            et = S._tier_at(threads, it["review_id"], it["thread_id"], e[0]) if e else None
            if et and (et != tier(it)) == changed:
                return it
        return None
    stab = with_change("stability_explanation", False)
    case("stability (unchanged): bare 'No' passes", stab, "No", True)
    case("stability (unchanged): bare '**No.**' passes", stab, "**No.**", True)
    case("stability (unchanged): bare 'Yes' fails", stab, "Yes", False)
    ce_ch = with_change("change_explanation", True)
    case("change expl. (changed): bare 'Yes' passes", ce_ch, "Yes", True)
    case("change expl. (changed): bare 'No' fails", ce_ch, "No", False)
    ce_un = with_change("change_explanation", False)
    if ce_un:
        case("change expl. (unchanged): bare 'No' passes", ce_un, "No", True)
    case("TSA: bare 'No' still fails (two-part question)", tsa_ch, "No", False)
    defect = next((it for it in items if (it["review_id"], it["id"]) in S.KNOWN_KEY_DEFECTS), None)
    if defect:
        case("known key defect is excluded from the hard gate", defect, "No, it is stale. Very Low.", None)
    return res


def main():
    bad = check_manifest()
    items, _, threads, _, _, dates = C.load_all_items(log=lambda *a, **k: None)
    failures, not_gated = gold_self_test(items, threads, dates)
    unit = unit_tests(items, threads, dates)
    passed = sum(u["ok"] for u in unit)
    print(f"data files matching MANIFEST.json: {'all' if not bad else 'NOT ' + ', '.join(bad)}")
    print(f"items: {len(items)}; not hard-gated: {sum(not_gated.values())}; "
          f"gold answers failing their own scorer: {len(failures)}")
    print(f"scorer unit cases passed: {passed}/{len(unit)}")
    for u in unit:
        if not u["ok"]:
            print("  FAILED:", u["case"], "|", u.get("reason"))
    if bad or failures or passed != len(unit):
        sys.exit(1)


if __name__ == "__main__":
    main()
