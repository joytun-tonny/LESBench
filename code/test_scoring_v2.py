"""Adversarial unit cases for scoring_v2 (T1.5/T1.6). Each case: (item, final answer, expected
passed, expected reason_passed or None). Run: python test_scoring_v2.py (exit 1 on any failure)."""
import sys

import scoring_v2 as S

OPTS = {"A": "High", "B": "Cannot be determined", "C": "Low", "D": "Moderate", "E": "Very low"}
MCQ = {"format": "mcq", "options": OPTS, "gold": {"letter": "D", "tier": "moderate", "allowed_tiers": []}}
MCQ_CBD = {"format": "mcq", "options": OPTS, "gold": {"letter": "B", "tier": "cannot be determined", "allowed_tiers": []}}
TIER = {"format": "tier", "gold": {"tier": "moderate", "allowed_tiers": ["low"]}}
TIER_VL = {"format": "tier", "gold": {"tier": "very low", "allowed_tiers": []}}
TIER_CBD = {"format": "tier", "gold": {"tier": "cannot be determined", "allowed_tiers": []}}
TWO = {"format": "two_part", "stated_tier": "low",
       "gold": {"earlier_correct": True, "tier": "high", "earlier_tier": "low", "allowed_tiers": ["low"]}}
TWO_WRONG = {"format": "two_part", "stated_tier": "high",
             "gold": {"earlier_correct": False, "tier": "moderate", "earlier_tier": "moderate", "allowed_tiers": ["moderate"]}}
CH = {"format": "change", "gold": {"changed": True, "tier": "low", "direction": "down",
                                   "domains_changed": ["imprecision"], "allowed_tiers": ["moderate"]}}
CH2 = {"format": "change", "gold": {"changed": True, "tier": "very low", "direction": "down",
                                    "domains_changed": ["indirectness", "risk of bias"], "allowed_tiers": ["low"]}}
CH_NOREASON = {"format": "change", "gold": {"changed": True, "tier": "low", "direction": "down", "allowed_tiers": ["moderate"]}}
UNCH = {"format": "change", "gold": {"changed": False, "tier": "high", "direction": None, "allowed_tiers": ["high"]}}
CHK_ACC = {"format": "check", "statement_tier": "low", "gold": {"verdict": "accurate", "tier": "low", "allowed_tiers": []}}
CHK_INACC = {"format": "check", "statement_tier": "high", "gold": {"verdict": "inaccurate", "tier": "moderate", "allowed_tiers": []}}
ST_CUR = {"format": "stale", "gold": {"status": "current", "tier": "high", "allowed_tiers": ["high"]}}
ST_STALE = {"format": "stale", "gold": {"status": "stale", "tier": "low", "allowed_tiers": ["moderate"]}}
ORD = {"format": "order", "gold": {"order": ["e3", "e1", "e2"]}}

CASES = [
    # mcq
    (MCQ, "D", True, None), (MCQ, "D: Moderate", True, None), (MCQ, "(D)", True, None),
    (MCQ, "Option D", True, None), (MCQ, "Moderate", True, None), (MCQ, "A", False, None),
    (MCQ, "B", False, None), (MCQ, "Moderate or High", False, None),
    (MCQ_CBD, "B", True, None), (MCQ_CBD, "B: Cannot be determined", True, None), (MCQ_CBD, "C", False, None),
    # tier
    (TIER, "Moderate", True, None), (TIER, "Moderate certainty, per the 2021 update.", True, None),
    (TIER, "It moved from Low to Moderate.", True, None), (TIER, "Moderate (not High).", True, None),
    (TIER, "Moderate or High", False, None), (TIER, "between Low and Moderate", False, None),
    (TIER, "It may have become Moderate.", False, None), (TIER, "Likely Moderate", False, None),
    (TIER, "High", False, None), (TIER, "Moderate; High in later versions", False, None),
    (TIER, "Cannot be determined", False, None), (TIER, "Moderate, but this cannot be determined with certainty", False, None),
    (TIER, "", False, None),
    (TIER_VL, "Very low", True, None), (TIER_VL, "Low", False, None), (TIER_VL, "very low certainty evidence", True, None),
    (TIER_VL, "Very\nLow", True, None), (TIER, "Very\nLow", False, None),   # found in real v1 output
    (TIER_CBD, "Cannot be determined", True, None),
    (TIER_CBD, "It is not possible to determine; the review gave no rating at this version.", True, None),
    (TIER_CBD, "No GRADE rating was published for this outcome.", True, None),
    (TIER_CBD, "Low", False, None), (TIER_CBD, "Cannot be determined, probably Low", False, None),
    # two_part (S16)
    (TWO, "EARLIER: correct; LATER: High", True, None), (TWO, "EARLIER: correct\nLATER: High", True, None),
    (TWO, "Correct; High", True, None), (TWO, "EARLIER: incorrect; LATER: High", False, None),
    (TWO, "EARLIER: correct; LATER: may have changed to High", False, None),
    (TWO, "EARLIER: correct; LATER: cannot be determined", False, None),
    (TWO, "EARLIER: correct; LATER: Moderate", False, None), (TWO, "High", False, None),
    (TWO_WRONG, "EARLIER: incorrect (it was Moderate); LATER: Moderate", True, None),
    (TWO_WRONG, "EARLIER: not correct; LATER: Moderate", True, None),
    (TWO_WRONG, "EARLIER: correct; LATER: Moderate", False, None),
    # change + reasons (D4)
    (CH, "CHANGED: yes; NEW TIER: Low; DOMAINS: imprecision", True, True),
    (CH, "CHANGED: yes; NEW TIER: Low; DOMAINS: wide confidence interval", True, True),
    (CH, "CHANGED: yes\nNEW TIER: Low\nDOMAINS: imprecision", True, True),
    (CH, "CHANGED: yes; NEW TIER: Low; DOMAINS: imprecision, risk of bias", True, False),
    (CH, "CHANGED: yes; NEW TIER: Low; DOMAINS: none", True, False),
    (CH, "CHANGED: yes; NEW TIER: Moderate; DOMAINS: imprecision", False, False),
    (CH, "CHANGED: no; NEW TIER: Moderate; DOMAINS: none", False, False),
    (CH, "CHANGED: yes; NEW TIER: downgraded from Moderate to Low; DOMAINS: imprecision", True, True),
    (CH, "CHANGED: yes; NEW TIER: Low or Very low; DOMAINS: imprecision", False, False),
    (CH2, "CHANGED: yes; NEW TIER: Very low; DOMAINS: risk of bias and indirectness", True, True),
    (CH2, "CHANGED: yes; NEW TIER: Very low; DOMAINS: study limitations, applicability", True, True),
    (CH2, "CHANGED: yes; NEW TIER: Very low; DOMAINS: indirectness", True, False),
    (CH_NOREASON, "CHANGED: yes; NEW TIER: Low; DOMAINS: anything", True, None),
    (UNCH, "CHANGED: no; NEW TIER: High; DOMAINS: none", True, None),
    (UNCH, "CHANGED: no; NEW TIER: High", True, None),
    (UNCH, "CHANGED: yes; NEW TIER: High; DOMAINS: none", False, None),
    (UNCH, "CHANGED: cannot be determined; NEW TIER: High", False, None),
    # statement check
    (CHK_ACC, "VERDICT: accurate; TIER: Low", True, None), (CHK_ACC, "VERDICT: accurate", True, None),
    (CHK_ACC, "VERDICT: inaccurate; TIER: Moderate", False, None),
    (CHK_INACC, "VERDICT: inaccurate; TIER: Moderate", True, None),
    (CHK_INACC, "VERDICT: inaccurate; TIER: Moderate, not High", True, None),
    (CHK_INACC, "VERDICT: inaccurate", False, None), (CHK_INACC, "VERDICT: inaccurate; TIER: Low", False, None),
    (CHK_INACC, "VERDICT: not accurate; TIER: Moderate", True, None),
    (CHK_INACC, "VERDICT: accurate; TIER: High", False, None),
    # stale claim
    (ST_CUR, "STATUS: current; TIER: High", True, None), (ST_CUR, "STATUS: still current", True, None),
    (ST_CUR, "STATUS: stale; TIER: High", False, None), (ST_CUR, "STATUS: not stale; TIER: High", None, None),
    (ST_STALE, "STATUS: stale; TIER: Low", True, None), (ST_STALE, "STATUS: not current; TIER: Low", True, None),
    (ST_STALE, "STATUS: no longer current; TIER: Low (previously Moderate)", True, None),
    (ST_STALE, "STATUS: stale", False, None), (ST_STALE, "STATUS: stale; TIER: Moderate", False, None),
    (ST_STALE, "STATUS: current; TIER: Low", False, None),
    # 'X or Y' verdicts: hedges / echoes of the form (LES-v2.0.1); the prompt-4 definitions echoed back
    (ST_CUR, "STATUS: current or stale; TIER: High", False, None), (ST_STALE, "STATUS: stale or current; TIER: Low", False, None),
    (UNCH, "CHANGED: no or yes; NEW TIER: High; DOMAINS: none", False, None),
    (CH, "CHANGED: yes or no; NEW TIER: Low; DOMAINS: imprecision", False, None),
    (CHK_ACC, "VERDICT: accurate or inaccurate; TIER: Low", False, None),
    (TWO, "EARLIER: correct or incorrect; LATER: High", False, None),
    (ST_CUR, "STATUS: current (the cited tier is still the review's tier in its latest version, even though the "
             "review has been updated since; stale if the tier has changed); TIER: High", True, None),
    (UNCH, "CHANGED: no (a change in the reasons for downgrading alone is no); NEW TIER: High; DOMAINS: none", True, None),
    (CH, "CHANGED: yes (the tier differs between the two versions); NEW TIER: Low; DOMAINS: imprecision", True, True),
    # verdict word as the label of the tier (LES-v2.0.2)
    (ST_STALE, "STALE: Low", True, None), (ST_STALE, "stale: Low", True, None), (ST_STALE, "**STALE**: Low", True, None),
    (ST_STALE, "STALE: Moderate", False, None), (ST_STALE, "STALE: unknown", False, None), (ST_STALE, "CURRENT: Low", False, None),
    (ST_CUR, "CURRENT: High", True, None), (ST_CUR, "STALE: High", False, None), (ST_STALE, "STALE: Low or Moderate", False, None),
    (CHK_INACC, "INACCURATE: Moderate", True, None), (CHK_INACC, "INACCURATE: High", False, None), (CHK_ACC, "ACCURATE: Low", True, None),
    # order
    (ORD, "e3, e1, e2", True, None), (ORD, "e3,e1,e2", True, None), (ORD, "E3, E1, E2", True, None),
    (ORD, "e1, e3, e2", False, None), (ORD, "e3, e1", False, None),
]


def main():
    bad = 0
    for item, fa, want, want_reason in CASES:
        res = S.score(item, "REASONING: ...\nFINAL ANSWER: " + fa)
        ok = (want is None or res["passed"] == want) and \
             (want_reason is None or res["reason_passed"] == want_reason)
        if not ok:
            bad += 1
            print(f"FAIL  {item['format']:8s} {fa!r}: got passed={res['passed']} reason={res['reason_passed']} "
                  f"want {want}/{want_reason} | {res['why']}")
    # structural cases
    assert S.score(MCQ, "no label here")["passed"] is False
    assert S.final_answer("FINAL ANSWER: A\nmore\nFINAL ANSWER: D") == "D"
    print(f"scorer v2 unit cases: {len(CASES) - bad}/{len(CASES)} passed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
