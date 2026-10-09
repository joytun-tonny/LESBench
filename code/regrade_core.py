# -*- coding: utf-8 -*-
"""Deterministic GRADE rules of the ReGRADE setting (paper, Appendix C)."""
import re

DOMAINS = ["risk of bias", "inconsistency", "indirectness", "imprecision", "publication bias"]
TIER_NUM = {"very low": 0, "low": 1, "moderate": 2, "high": 3}
NUM_TIER = {v: k for k, v in TIER_NUM.items()}
BRACKET_RE = re.compile(r"\s*\[[^\]]*\]")

PATTERNS = [
    r"(not\s+downgraded|downgraded)([^.;]{{0,60}}?)(?:due to|for)\s+(?:\w+\s+)?{dom}",
    r"(a further)([^.;]{{0,30}}?)(?:due to|for)\s+(?:\w+\s+)?{dom}",
    r"(and)([^.;]{{0,10}}?)(?:due to|for)\s+(?:\w+\s+)?{dom}",
]
DESCRIPTIVE = {
    "risk of bias": [r"risk of bias", r"blinding", r"allocation concealment", r"random sequence",
                     r"selective reporting", r"incomplete outcome"],
    "inconsistency": [r"inconsisten", r"heterogeneity", r"\bI2\b", r"I²"],
    "indirectness": [r"indirect", r"older adults", r"population was limited"],
    "imprecision": [r"imprecis", r"confidence interval", r"\bMCID\b", r"clinical significance",
                    r"few events", r"small sample"],
    "publication bias": [r"publication bias", r"funnel"],
}


def _count(span):
    if re.search(r"\btwo\b|\btwice\b", span, re.IGNORECASE):
        return 2
    if re.search(r"\bone\b|\bonce\b", span, re.IGNORECASE):
        return 1
    return None


def parse_levels(reason, tier=None):
    """Returns (levels_dict, basis). basis in {'stated','high_identity','none'}."""
    out = {}
    if not reason:
        reason = ""
    for dom in DOMAINS:
        for i, tmpl in enumerate(PATTERNS):
            for m in re.finditer(tmpl.format(dom=re.escape(dom)), reason, re.IGNORECASE):
                if re.match(r"not", m.group(1), re.IGNORECASE):
                    out.setdefault(dom, 0)
                    continue
                lvl = _count(m.group(0))
                if lvl is None and i == 0:
                    lvl = 1
                if lvl:
                    out[dom] = max(out.get(dom, 0), lvl)
    for sent in re.split(r"(?<=[.])\s+", reason):
        if not re.search(r"\bdowngraded\b", sent, re.IGNORECASE):
            continue
        if re.search(r"\bnot\s+downgraded\b", sent, re.IGNORECASE):
            continue
        hits = [d for d, kws in DESCRIPTIVE.items() if any(re.search(k, sent, re.IGNORECASE) for k in kws)]
        if len(hits) == 1 and hits[0] not in out:
            out[hits[0]] = _count(sent) or 1
    if any(v > 0 for v in out.values()):
        return out, "stated"
    if (tier or "").strip().lower() == "high":
        return {d: 0 for d in DOMAINS}, "high_identity"
    if out:
        return out, "stated"
    return {}, "none"


def reproduce(reason, stated_tier):
    """(status, predicted_tier_num, levels, basis). status:
    NO_DOMAIN_STRUCTURE|REPRODUCED|MISMATCH.
    """
    levels, basis = parse_levels(reason, stated_tier)
    if basis == "none":
        return "NO_DOMAIN_STRUCTURE", None, {}, basis
    predicted = max(0, 3 - sum(levels.values()))
    tier_n = TIER_NUM.get((stated_tier or "").strip().lower())
    if tier_n is None:
        return "NO_DOMAIN_STRUCTURE", predicted, levels, basis
    return ("REPRODUCED" if predicted == tier_n else "MISMATCH"), predicted, levels, basis


def strip_curator(effect):
    return BRACKET_RE.sub("", effect).strip() if effect else effect


def parse_ci(effect):
    """(kind, lo, hi) with kind in {'ratio','diff'}, or None when not computable."""
    if not effect:
        return None
    e = strip_curator(effect)
    m = re.match(r"^\s*(?:(?:RR|OR)\s+)?([\d.]+)\s*\(\s*([\d.]+)\s*-\s*([\d.]+)\s*\)", e)
    if m:
        return ("ratio", float(m.group(2)), float(m.group(3)))
    m = re.match(r"^\s*(?:RR|OR)\s+[\d.]+\s*\(95% CI:\s*([\d.]+)\s*to\s*([\d.]+)\s*\)", e)
    if m:
        return ("ratio", float(m.group(1)), float(m.group(2)))
    m = re.search(r"\(95% CI:\s*(-?[\d.]+)\s*to\s*(-?[\d.]+)\s*\)", e)
    if m:
        lo, hi = float(m.group(1)), float(m.group(2))
        return None if lo == hi else ("diff", lo, hi)
    m = re.search(r"\(95% CI:\s*([\d.]+)\s*(lower|higher)?\s*to\s*([\d.]+)\s*(lower|higher)?\s*\)", e)
    if m:
        def signed(v, w):
            v = float(v)
            return -v if (w or "").lower() == "lower" else v
        lo, hi = signed(m.group(1), m.group(2)), signed(m.group(3), m.group(4))
        lo, hi = min(lo, hi), max(lo, hi)
        return None if lo == hi else ("diff", lo, hi)
    m = re.search(r"\(\s*([\d.]+)\s*(lower|higher)?\s*to\s*([\d.]+)\s*(lower|higher)?\s*\)", e)
    if m and re.match(r"^\s*[\d.]+\s*(lower|higher)", e):
        def signed(v, w):
            v = float(v)
            return -v if (w or "").lower() == "lower" else v
        lo, hi = signed(m.group(1), m.group(2)), signed(m.group(3), m.group(4))
        lo, hi = min(lo, hi), max(lo, hi)
        return None if lo == hi else ("diff", lo, hi)
    return None


def crosses_null(ci):
    if ci is None:
        return None
    kind, lo, hi = ci
    null = 1.0 if kind == "ratio" else 0.0
    return lo <= null <= hi


APPRECIABLE_BENEFIT_RATIO = 0.75
APPRECIABLE_HARM_RATIO = 1.25


def imprecision_grade_default(ci):
    """0/1/2 for a ratio CI under the GRADE default thresholds; None if not a ratio CI."""
    if ci is None or ci[0] != "ratio":
        return None
    _, lo, hi = ci
    if lo <= APPRECIABLE_BENEFIT_RATIO and hi >= APPRECIABLE_HARM_RATIO:
        return 2
    return 1 if lo <= 1.0 <= hi else 0


def tier_set_bound(prior_n, imp_level):
    """Spec 6.3's own bound heuristic: an unresolved domain moves at most one level per hop."""
    lo = max(0, prior_n - 1)
    hi = min(3, prior_n + (1 if imp_level >= 1 else 0))
    return [NUM_TIER[n] for n in range(lo, hi + 1)]


PUBLICATION_BIAS_MIN_STUDIES = 10


def publication_bias_not_applicable(n_studies):
    """True when there are too few studies for a publication-bias judgment to be supportable at all
    (GRADE guidance's own rough guide) - in that case the correct value is 0 (not assessed, no
    downgrade), computed here, never asked of M11'.
    """
    return n_studies is not None and n_studies < PUBLICATION_BIAS_MIN_STUDIES


INCONSISTENCY_MIN_STUDIES = 2


def inconsistency_not_applicable(n_studies):
    return n_studies is not None and n_studies < INCONSISTENCY_MIN_STUDIES


def resolve_state(review_id, thread_id, target_version, threads_by_key, hops_by_review):
    """Main entry point. Returns a dict: status: 'UNCHANGED' | 'PROPOSED_CHANGE' |
    'HUMAN_REVIEW_REQUIRED' | 'INSUFFICIENT_EVIDENCE' predicted_tier: str or None tier_set:
    list[str] domains_resolved: {domain: level}   (deterministic only) domains_for_m11:
    list[str]          (domains this core could NOT resolve - needs M11') path:
    'reproduce_revise' | 'grade_from_scratch' trace: short human-readable reasoning, for
    logging/audit
    """
    thread = threads_by_key[(review_id, thread_id)]
    hist_by_v = {p["version"]: p for p in thread["history"]}
    target = hist_by_v.get(target_version)
    hop = hops_by_review[review_id].get((thread_id, target_version))
    pred_v = hop.get("predecessor_version") if hop else None
    pred = hist_by_v.get(pred_v) if pred_v else None
    pred_tier_stated = bool(pred and pred.get("certainty_stated"))

    if pred_tier_stated:
        return _reproduce_revise(pred, target, hop, thread)
    return _grade_from_scratch(target, hop, thread)


def _reproduce_revise(pred, target, hop, thread):
    status, _, levels, basis = reproduce(pred.get("grade_reason"), pred.get("certainty"))
    prior_tier = pred["certainty"].strip().lower()
    prior_n = TIER_NUM[prior_tier]
    if status != "REPRODUCED":
        domains_resolved, domains_for_m11 = {}, DOMAINS[:]
        n_studies = target.get("n_studies") if target else None
        if publication_bias_not_applicable(n_studies):
            domains_for_m11.remove("publication bias")
            domains_resolved["publication bias"] = 0
        if inconsistency_not_applicable(n_studies):
            domains_for_m11.remove("inconsistency")
            domains_resolved["inconsistency"] = 0
        return {"status": "HUMAN_REVIEW_REQUIRED", "predicted_tier": None,
                "tier_set": tier_set_bound(prior_n, 1),
                "domains_resolved": domains_resolved, "domains_for_m11": domains_for_m11,
                "path": "reproduce_revise",
                "trace": f"prior tier not reproducible from its own stated reasons (status={status})"}
    imp = levels.get("imprecision", 0)
    ea = strip_curator(pred.get("rr") or pred.get("effect"))
    eb = strip_curator(target.get("rr") or target.get("effect")) if target else None
    touched = (ea != eb) or (target and pred.get("n_studies") != target.get("n_studies")) or \
              (target and pred.get("participants") is not None and target.get("participants") is not None
               and pred["participants"] != target["participants"])
    if not touched:
        return {"status": "UNCHANGED", "predicted_tier": prior_tier, "tier_set": [prior_tier],
                "domains_resolved": levels, "domains_for_m11": [],
                "path": "reproduce_revise", "trace": "no evidence change detected; carried forward"}
    ca, cb = crosses_null(parse_ci(ea)), crosses_null(parse_ci(eb))
    if ca is None or cb is None:
        return {"status": "HUMAN_REVIEW_REQUIRED", "predicted_tier": None,
                "tier_set": tier_set_bound(prior_n, imp),
                "domains_resolved": {d: l for d, l in levels.items() if d != "imprecision"},
                "domains_for_m11": ["imprecision"],
                "path": "reproduce_revise", "trace": "CI not computable at one or both versions"}
    new_levels = dict(levels)
    gp, gt = imprecision_grade_default(parse_ci(ea)), imprecision_grade_default(parse_ci(eb))
    if gp is not None and gt is not None:
        new_levels["imprecision"] = max(0, min(2, imp + (gt - gp)))
        trace = (f"GRADE-default imprecision level {gp}->{gt}; review's own imprecision "
                 f"{imp}->{new_levels['imprecision']}")
    elif ca == cb:
        trace = "null-crossing status unchanged; imprecision carried forward"
    elif (not ca) and cb:
        new_levels["imprecision"] = imp + 1
        trace = "a null-crossing appeared; imprecision +1"
    elif ca and (not cb) and imp >= 1:
        new_levels["imprecision"] = imp - 1
        trace = "a null-crossing disappeared; imprecision -1"
    else:
        trace = "null-crossing disappeared but no prior imprecision downgrade to remove"
    predicted_n = max(0, min(3, 3 - sum(new_levels.values())))
    predicted = NUM_TIER[predicted_n]
    status = "UNCHANGED" if predicted == prior_tier else "PROPOSED_CHANGE"
    return {"status": status, "predicted_tier": predicted, "tier_set": [predicted],
            "domains_resolved": new_levels, "domains_for_m11": [],
            "path": "reproduce_revise", "trace": trace}


def _grade_from_scratch(target, hop, thread):
    """No prior tier exists - every domain starts unresolved except imprecision, which can still be
    crossing-checked directly against the TARGET's own effect/CI (no 'revision' involved, just
    the same deterministic test applied once).
    """
    if target is None or not (hop or {}).get("new_papers"):
        return {"status": "INSUFFICIENT_EVIDENCE", "predicted_tier": None, "tier_set": list(TIER_NUM),
                "domains_resolved": {}, "domains_for_m11": [],
                "path": "grade_from_scratch", "trace": "no prior tier and no new evidence for this outcome"}
    eb = strip_curator(target.get("rr") or target.get("effect"))
    cb = crosses_null(parse_ci(eb))
    domains_resolved = {}
    domains_for_m11 = ["risk of bias", "inconsistency", "indirectness", "publication bias"]
    if publication_bias_not_applicable(target.get("n_studies")):
        domains_for_m11.remove("publication bias")
        domains_resolved["publication bias"] = 0
    if inconsistency_not_applicable(target.get("n_studies")):
        domains_for_m11.remove("inconsistency")
        domains_resolved["inconsistency"] = 0
    if cb is None:
        domains_for_m11 = domains_for_m11 + ["imprecision"]
        trace = "no prior tier; target CI not computable either -> imprecision needs M11'"
    else:
        domains_for_m11 = domains_for_m11
        trace = f"no prior tier; graded from scratch; target CI {'crosses' if cb else 'does not cross'} the null"
    return {"status": "HUMAN_REVIEW_REQUIRED", "predicted_tier": None,
            "tier_set": list(TIER_NUM),
            "domains_resolved": domains_resolved, "domains_for_m11": domains_for_m11,
            "path": "grade_from_scratch", "trace": trace,
            "imprecision_crosses_null": cb,
            "imprecision_level": imprecision_grade_default(parse_ci(eb))}


def combine_with_m11(core_result, m11_levels):
    """After the runner calls M11' for core_result['domains_for_m11'], combine into a final tier.
    m11_levels: {domain: int_level_or_None}. A None level (M11' said cannot_determine) keeps the
    cell at HUMAN_REVIEW_REQUIRED / INSUFFICIENT_EVIDENCE rather than guessing.
    """
    if any(v is None for v in m11_levels.values()):
        return {"status": "INSUFFICIENT_EVIDENCE", "predicted_tier": None,
                "tier_set": core_result["tier_set"]}
    levels = dict(core_result["domains_resolved"])
    if core_result["path"] == "grade_from_scratch" and "imprecision" not in levels and \
            "imprecision" not in m11_levels and core_result.get("imprecision_crosses_null") is not None:
        gl = core_result.get("imprecision_level")
        levels["imprecision"] = gl if gl is not None else (1 if core_result["imprecision_crosses_null"] else 0)
    levels.update(m11_levels)
    predicted_n = max(0, min(3, 3 - sum(levels.values())))
    return {"status": "PROPOSED_CHANGE", "predicted_tier": NUM_TIER[predicted_n],
            "tier_set": [NUM_TIER[predicted_n]], "domains_resolved": levels}
