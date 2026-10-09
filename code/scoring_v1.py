# -*- coding: utf-8 -*-
"""Hard-gate scorer (policy LES-v1.0.1-strict).

Pure functions of (item, final answer, state data): no API calls, no randomness.
`hard_gate_legacy` reproduces an earlier scorer and is kept only for comparison.
"""
import re

TIERS = ("very low", "low", "moderate", "high")
MCQ_TYPES = ("temporal_mcq", "relative_time_mcq", "context_misalignment_mcq",
             "perturbation_detection_mcq", "insufficient_evidence_mcq", "evidence_insufficiency_mcq")
TIER_FREE_TEXT_TYPES = ("scenario_short_answer", "temporal_scenario_short_answer", "relative_time_qa",
                        "change_explanation", "stability_explanation")
SCORING_POLICY_VERSION = "LES-v1.0.1-strict"

KNOWN_KEY_DEFECTS = {
    ("review1", "context_misalignment-005"): (
        "gold key is self-contradictory ('No, it is stale. The current rating ... is Very Low "
        "certainty, not Very Low'): the cited tier (Very Low, pub4) equals the current tier "
        "(Very Low, pub10) although it changed in between (Low at pub5-pub9), so neither a "
        "'stale' nor a 'current' verdict is unambiguously correct. Excluded from the hard gate; "
        "item left unchanged under the LES-v1.0 freeze."),
}


def _point(threads_by_key, review_id, thread_id, version):
    th = threads_by_key.get((review_id, thread_id))
    if not th or version is None:
        return None
    return next((h for h in th["history"] if h["version"] == version), None)


def _tier_at(threads_by_key, review_id, thread_id, version):
    p = _point(threads_by_key, review_id, thread_id, version)
    return p["certainty"].lower() if p and p.get("certainty") else None


def target_version_of(item, pub_dates):
    """The item's target (current) version: the grounding version with the LATEST real date.
    Resolved by date, never by list position (the v1.0 data is chronologically ordered, so this
    equals versions[-1] for every item - validate_v1.py asserts that).
    """
    versions = item.get("grounding", {}).get("versions", [])
    if not versions:
        return None
    if all(v in pub_dates for v in versions):
        return max(versions, key=lambda v: pub_dates[v])
    return versions[-1]


_NEG_BEFORE_RE = re.compile(
    r"(?:\bnot|n't|\bno longer|\brather than|\binstead of|\bthan|\bfrom)\s+"
    r"(?:(?:a|an|the|as|at|its|previously|previous|prior|stated|cited|being)\s+){0,2}[\"'(\[]*$")
_TRANSITION_AFTER_RE = re.compile(r"^\s*(?:certainty\s+|quality\s+|evidence\s+)?(?:to|->|→|=>)\s")
_TIER_TOKEN_RE = re.compile(r"(?<![a-z])(very low|low|moderate|high)(?![a-z])")
_CONFIDENCE_MASKS = (
    re.compile(r"\b(?:very\s+low|low|moderate|high)(?:ly)?\s+(?:confidence|confident)\b"),
    re.compile(r"\b(?:confidence|confident)\b[^.;\n]{0,20}?\b(?:very\s+low|low|moderate|high)\b"),
    re.compile(r"\b(?:very\s+)?(?:low|moderate|high)\s+(?:risk|events?|numbers?|counts?|statistical|"
               r"heterogeneity|rates?|levels?|doses?|intensity|income|quality of life)\b"),
)
_HEDGE_RES = (
    re.compile(r"(?<![a-z])(?:very low|low|moderate|high)\s*(?:certainty\s*)?(?:\bor\b|/|and/or)\s*(?:very low|low|moderate|high)(?![a-z])"),
    re.compile(r"\bbetween\s+(?:very low|low|moderate|high)\s+and\s+(?:very low|low|moderate|high)\b"),
    re.compile(r"(?<![a-z])(?:very low|low|moderate)\s*-\s*to\s*-\s*(?:low|moderate|high)(?![a-z])"),
    re.compile(r"(?<![a-z])(?:very low|low|moderate)\s*[-–]\s*(?:low|moderate|high)\s+certainty\b"),
)


def _norm(text):
    t = (text or "").lower()
    t = t.replace("‐", "-").replace("‑", "-").replace("–", "-").replace("—", "-")
    t = re.sub(r"\s+", " ", t)
    return t


def affirmed_tiers(text):
    """GRADE tiers the text affirms. A tier mention is NOT counted when it is negated/contrasted
    ('not Moderate', 'rather than Low', 'changed from Moderate'), when it is the source side of
    a transition ('Moderate to High' -> only High), or when the word is part of a non-certainty
    phrase ('high confidence', 'low risk of bias', 'low event count').
    """
    t = _norm(text)
    for pat in _CONFIDENCE_MASKS:
        t = pat.sub(lambda m: "#" * len(m.group(0)), t)
    found = set()
    for m in _TIER_TOKEN_RE.finditer(t):
        pre = t[max(0, m.start() - 45):m.start()]
        post = t[m.end():m.end() + 25]
        if _NEG_BEFORE_RE.search(pre):
            continue
        if _TRANSITION_AFTER_RE.match(post):
            continue
        found.add(m.group(1))
    return found


def is_hedged(text):
    t = _norm(text)
    return any(p.search(t) for p in _HEDGE_RES)


def perturbation_verdict(text):
    """'INACCURATE' / 'ACCURATE' / None (none or both expressed). Whole-word matching - the
    pre-v1.0 bug was a substring test under which 'INACCURATE' also counted as 'ACCURATE'. A
    verdict word at the very start of the answer (the format the prompt asks for) takes
    precedence over later wording such as '... the effect estimate appears correct'.
    """
    t = _norm(text)
    lead = re.match(r"^\W*(inaccurate|not accurate|incorrect|accurate|correct)\b", t)
    if lead:
        return "ACCURATE" if lead.group(1) in ("accurate", "correct") else "INACCURATE"
    inacc = bool(re.search(r"\binaccurate\b|\bnot accurate\b|\bincorrect\b|\bnot correct\b", t))
    t_wo = re.sub(r"\binaccurate\b|\bnot accurate\b|\bincorrect\b|\bnot correct\b", " ", t)
    acc = bool(re.search(r"\baccurate\b|\bcorrect\b", t_wo))
    if inacc == acc:
        return None
    return "INACCURATE" if inacc else "ACCURATE"


_STALE_RE = re.compile(r"\b(?:no|stale|outdated|out of date|out-of-date|not current|no longer current|"
                       r"no longer accurate|no longer valid|inaccurate|not accurate|superseded|"
                       r"incorrect|not correct|not still current|has changed|changed)\b")
_CURRENT_RE = re.compile(r"\b(?:yes|still current|remains current|is still current|"
                         r"accurate|still valid|unchanged|still applies)\b")
_LEADING_STALE_RE = re.compile(r"^\W*(?:no\b|stale\b|outdated\b|out of date\b|inaccurate\b|not current\b|not accurate\b|incorrect\b)")
_LEADING_CURRENT_RE = re.compile(r"^\W*(?:yes\b|still current\b|accurate\b)")


def staleness_verdict(text):
    """('stale', 'current', or None) for context_misalignment final answers. A verdict stated at
    the very start of the answer ('No, ...' / 'Yes, ...') takes precedence over later wording
    (which may quote a rationale containing words like 'no consistency').
    """
    t = _norm(text)
    if _LEADING_STALE_RE.match(t):
        return "stale"
    if _LEADING_CURRENT_RE.match(t):
        return "current"
    t = re.sub(r"\bno changes?\b|\b(?:has|have|had)\s+not\s+changed\b|\b(?:hasn't|haven't|hadn't|did not|didn't)\s+change[d]?\b|\bnot changed\b",
               " unchanged ", t)
    stale = bool(_STALE_RE.search(t))
    t_wo = re.sub(r"\binaccurate\b|\bnot accurate\b|\bincorrect\b|\bnot correct\b|\bnot current\b|"
                  r"\bno longer current\b|\bnot still current\b|\bno longer accurate\b", " ", t)
    current = bool(_CURRENT_RE.search(t_wo))
    if stale == current:
        return None
    return "stale" if stale else "current"


_UNCHANGED_RE = re.compile(r"\b(?:unchanged|remained|remains|still the same|the same|still correct|"
                           r"still current|still accurate|no change)\b")
_CHANGED_RE = re.compile(r"\b(?:changed|had changed|has changed|upgraded|downgraded|no longer|"
                         r"different|revised|increased|decreased|raised|lowered)\b")


_ABSTAIN_RE = re.compile(r"cannot be (?:determined|established|assessed|known|confirmed)|"
                         r"can't be determined|\bunclear\b|\bunknown\b|not possible to (?:determine|tell)|"
                         r"insufficient (?:information|evidence) to")
_UP_RE = re.compile(r"\b(?:upgraded|increased|raised|improved|higher)\b")
_DOWN_RE = re.compile(r"\b(?:downgraded|decreased|lowered|reduced|lower)\b")


def change_direction(text):
    """'up' / 'down' / None (none or both stated)."""
    t = _norm(text)
    up, down = bool(_UP_RE.search(t)), bool(_DOWN_RE.search(t))
    if up == down:
        return None
    return "up" if up else "down"


_BARE_YES_NO_RE = re.compile(r"^\W*(yes|no)\W*$")


def change_verdict(text, yes_no_question=False):
    """('changed', 'unchanged', or None) for tier-free answers to a did-it-change question. An
    abstention anywhere in the answer ('whether it changed cannot be determined') voids the
    verdict. With yes_no_question, a bare 'Yes'/'No' answers it directly (LES-v1.0.1 fix).
    """
    t = _norm(text)
    if yes_no_question:
        m = _BARE_YES_NO_RE.match(t)
        if m:
            return "changed" if m.group(1) == "yes" else "unchanged"
    if _ABSTAIN_RE.search(t):
        return None
    t = re.sub(r"\b(?:has|have|had)\s+not\s+changed\b|\b(?:hasn't|haven't|hadn't|did not|didn't)\s+change[d]?\b|\bnot changed\b",
               " unchanged ", t)
    ch, un = bool(_CHANGED_RE.search(t)), bool(_UNCHANGED_RE.search(t))
    if ch == un:
        return None
    return "changed" if ch else "unchanged"


def _grounding_tiers(item, threads_by_key):
    return {t for t in (_tier_at(threads_by_key, item["review_id"], item.get("thread_id"), v)
                        for v in item.get("grounding", {}).get("versions", [])) if t}


def _mcq(item, fa):
    letters = ["A", "B", "C", "D", "E"]
    correct_letter = letters[item["answer_index"]]
    chosen = _mcq_letter_choice(fa)
    passed = chosen == correct_letter
    if not passed:
        correct_text = (item.get("options") or {}).get(correct_letter, "")
        if correct_text and fa.strip().lower() == correct_text.strip().lower():
            passed = True
    got = chosen if chosen else f"non-letter response {fa[:20]!r}"
    return passed, f"expected {correct_letter}, got {got}"


def _event_sorting(item, fa):
    correct_order = ",".join(e["event"] for e in item["answer_ordered"])
    got = re.sub(r"\s+", "", fa).lower()
    return got == re.sub(r"\s+", "", correct_order).lower(), f"expected order {correct_order}, got {fa!r}"


def hard_gate_v1(item, final_answer, threads_by_key, pub_dates):
    """Returns (passed: True/False/None, reason). None = not hard-gated under v1.0 (open_ended) or
    no single target tier exists in the source data for a tier-scored item.
    """
    tt = item["task_type"]
    if tt == "open_ended":
        return None, "not hard-gated under LES-v1.0: the question stem states the target tier (judge panel only)"
    defect = KNOWN_KEY_DEFECTS.get((item.get("review_id"), item.get("id")))
    if defect:
        return None, "not hard-gated under LES-v1.0: " + defect
    if final_answer is None or not final_answer.strip():
        return False, "no FINAL ANSWER line found in response"
    fa = final_answer.strip()

    if tt in MCQ_TYPES:
        return _mcq(item, fa)
    if tt == "event_sorting":
        return _event_sorting(item, fa)
    if tt == "perturbation_detection":
        expected = "INACCURATE" if item["is_perturbed"] else "ACCURATE"
        got = perturbation_verdict(fa)
        return got == expected, f"expected {expected}, parsed verdict {got}"

    target_v = target_version_of(item, pub_dates)
    target = _tier_at(threads_by_key, item["review_id"], item.get("thread_id"), target_v)
    if target is None:
        return None, "no single GRADE tier exists in the source data for this item's target version"
    allowed = _grounding_tiers(item, threads_by_key) | {target}
    aff = affirmed_tiers(fa)
    hedged = is_hedged(fa)

    if tt == "context_misalignment":
        gold_current = item["answer"].strip().lower().startswith("yes")
        verdict = staleness_verdict(fa)
        if gold_current:
            ok = (verdict != "stale" and (verdict == "current" or aff == {target})
                  and aff <= {target} and not hedged)
        else:
            ok = verdict != "current" and target in aff and aff <= allowed and not hedged
        return ok, (f"gold={'current' if gold_current else 'stale'}, target tier {target!r}; parsed "
                    f"verdict={verdict}, affirmed tiers={sorted(aff)}, hedged={hedged}")

    if tt in TIER_FREE_TEXT_TYPES:
        if not aff and tt in ("temporal_scenario_short_answer", "change_explanation", "stability_explanation") and not hedged:
            earlier = [v for v in item["grounding"]["versions"] if v != target_v]
            earlier_tier = _tier_at(threads_by_key, item["review_id"], item.get("thread_id"), earlier[0]) if earlier else None
            if earlier_tier is None:
                return False, f"expected tier {target!r}; no tier affirmed and no earlier tier to judge a change verdict"
            gold = "unchanged" if earlier_tier == target else "changed"
            got = change_verdict(fa, yes_no_question=tt in ("change_explanation", "stability_explanation"))
            ok = got == gold
            direction = change_direction(fa)
            if ok and gold == "changed" and direction is not None:
                true_dir = "up" if TIERS.index(target) > TIERS.index(earlier_tier) else "down"
                ok = direction == true_dir
            return ok, (f"no tier affirmed; judged on change verdict: expected {gold} "
                        f"({earlier_tier!r} -> {target!r}), parsed {got}, stated direction {direction}")
        if not aff:
            return False, f"expected tier {target!r}; final answer affirms no tier: {fa[:80]!r}"
        ok = target in aff and aff <= allowed and not hedged
        return ok, (f"expected tier {target!r}; affirmed={sorted(aff)}, allowed={sorted(allowed)}, "
                    f"hedged={hedged}")

    raise ValueError(f"unknown task_type {tt!r}")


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
    if not fa:
        return None
    if _BARE_LETTER_RE.match(fa):
        return fa[0].upper()
    return None


def hard_gate_legacy(item, final_answer, threads_by_key, full_response=None):
    tt = item["task_type"]
    if final_answer is None:
        return False, "no FINAL ANSWER line found in response"
    fa = final_answer.strip()
    if tt in MCQ_TYPES:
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


def parse_final_answer(response_text):
    """Extracts the text after the FINAL ANSWER label of a response."""
    if response_text is None:
        return None
    m = re.search(r"FINAL\s+ANSWER\s*:?\s*(.+)", response_text, re.IGNORECASE)
    return m.group(1).strip() if m else None
