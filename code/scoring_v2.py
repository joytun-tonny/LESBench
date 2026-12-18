"""T1.5/T1.6: the v2 hard gate. Scores a response against an item's structured `gold`
(written by generate_items.py), never against the human-readable answer text.

    score(item, response_text) -> {"passed": bool, "reason_passed": bool|None, "abstained": bool,
                                   "why": str}

Rules per format (the question states each final-answer form):
  mcq       the chosen letter equals the gold letter (or the answer is exactly the gold option text)
  tier      gold tier: the answer affirms the gold tier, no tier outside the item's allowed set,
            is not hedged and does not abstain. Gold 'cannot be determined': the answer abstains
            and affirms no tier.
  two_part  EARLIER verdict (correct/incorrect) right AND LATER passes the tier rule (S16)
  change    CHANGED verdict right AND NEW TIER passes the tier rule. Reasons (D4) are scored
            separately, only where gold lists `domains_changed`: the set of GRADE domains named in
            DOMAINS must equal it exactly.
  check     VERDICT right; TIER required when the verdict is 'inaccurate', and if given must pass
            the tier rule
  stale     STATUS right; TIER required when the status is 'stale', and if given must pass
  order     the labels, in order, equal the gold order

Abstention is recognised everywhere ("cannot be determined", "not possible to determine", ...).
An answer that abstains on a tier field fails unless gold is 'cannot be determined'. Hedges
include 'X or Y' (also in a verdict field: 'current or stale', 'yes or no'), 'between X and Y', and 'may have', 'likely', 'possibly', 'probably' next to a
tier (S16).
"""
import re

import scoring_v1 as S1

SCORING_POLICY_VERSION = "LES-v2.0.2"   # 2.0.1: an 'X or Y' verdict is a hedge (no verdict);
#   2.0.2: 'STALE: <tier>' / 'INACCURATE: <tier>' (verdict word as the tier's label) is read as verdict + tier
TIERS = ("very low", "low", "moderate", "high")
CBD = "cannot be determined"

_ABSTAIN_RE = re.compile(
    r"cannot\s+(?:be\s+)?(?:determined|established|assessed|known|confirmed|determine|tell|say)|"
    r"can't\s+(?:be\s+)?determined?|could\s+not\s+be\s+determined|not\s+possible\s+to\s+(?:determine|tell|say)|"
    r"unable\s+to\s+(?:determine|tell|say)|insufficient\s+(?:information|evidence|data)\b|"
    r"\bno\s+(?:grade\s+)?(?:certainty\s+)?(?:rating|tier)\s+(?:was\s+)?(?:given|stated|reported|published)|"
    r"\bnot\s+(?:rated|graded)\b|\bindeterminate\b|\bundetermined\b")
_SOFT_HEDGE_RE = re.compile(
    r"\b(?:may|might|could)\s+(?:have\s+)?(?:be(?:en)?\s+|become\s+|changed?\s+to\s+|moved?\s+to\s+)|"
    r"\b(?:likely|probably|possibly|presumably|perhaps|unclear\s+whether|uncertain\s+whether)\b")
_LABEL_RE = re.compile(r"\b(EARLIER|LATER|CHANGED|NEW\s+TIER|DOMAINS|VERDICT|TIER|STATUS)\s*:", re.I)
DOMAIN_SYNONYMS = {
    "risk of bias": (r"risk\s+of\s+bias", r"study\s+limitations?", r"\bbias\b(?!\s*\))", r"blinding",
                     r"allocation\s+concealment"),
    "inconsistency": (r"inconsisten", r"heterogeneity"),
    "indirectness": (r"indirect", r"applicability", r"generali[sz]ab"),
    "imprecision": (r"imprecis", r"\bprecision\b", r"wide\s+confidence", r"confidence\s+interval",
                    r"optimal\s+information\s+size", r"sample\s+size", r"few\s+events"),
    "publication bias": (r"publication\s+bias", r"reporting\s+bias", r"small[-\s]study\s+effects?"),
}


# ------------------------------------------------------------------------------------- parsing
def final_answer(response):
    """Text after the LAST 'FINAL ANSWER' label, all lines joined (structured answers may span
    lines). None when there is no label."""
    if not response:
        return None
    ms = list(re.finditer(r"FINAL\s+ANSWER\s*:?", response, re.I))
    if not ms:
        return None
    tail = response[ms[-1].end():].strip()
    tail = re.sub(r"(?i)\bvery\s*\n\s*low\b", "Very low", tail)   # a tier split across lines
    tail = re.sub(r"\s*\n\s*", "; ", tail)
    return tail[:600].strip() or None


def fields(fa):
    """{'EARLIER': ..., 'LATER': ..., ...} from a structured answer; missing labels are absent."""
    out = {}
    ms = list(_LABEL_RE.finditer(fa))
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(fa)
        key = re.sub(r"\s+", " ", m.group(1).upper())
        out[key] = fa[m.end():end].strip(" ;,.\t")
    return out


def abstains(text):
    return bool(_ABSTAIN_RE.search(S1._norm(text or "")))


def hedged(text):
    t = S1._norm(text or "")
    if S1.is_hedged(t):
        return True
    m = _SOFT_HEDGE_RE.search(t)
    return bool(m and S1._TIER_TOKEN_RE.search(t[m.start():m.end() + 60]))


def tier_ok(text, gold, allowed):
    """The tier rule. `allowed`: tiers the item itself names (earlier versions, the claim), which
    an answer may mention alongside the gold tier ('moved from Moderate to High')."""
    if text is None or not text.strip():
        return False, "no tier given"
    aff = S1.affirmed_tiers(text)
    if gold == CBD:
        ok = abstains(text) and not aff
        return ok, f"gold cannot be determined; abstained={abstains(text)}, affirmed={sorted(aff)}"
    if abstains(text):
        return False, "abstained where a tier is gold"
    if hedged(text):
        return False, "hedged"
    ok = gold in aff and aff <= (set(allowed) | {gold})
    return ok, f"gold {gold!r}, affirmed {sorted(aff)}, allowed {sorted(set(allowed) | {gold})}"


def yes_no(text, yes_words, no_words):
    t = S1._norm(text or "")
    # 'X or Y' with one word from each side is a hedge or an echo of the form ('current or stale',
    # 'yes or no'): no verdict (LES-v2.0.1; before, the leading word won)
    alt = lambda ws: "|".join(re.escape(w) for w in sorted(ws, key=len, reverse=True))
    y, n = alt(yes_words), alt(no_words)
    if re.search(rf"\b(?:{y})\s+or\s+(?:{n})\b", t) or re.search(rf"\b(?:{n})\s+or\s+(?:{y})\b", t):
        return None
    lead = re.match(r"^\W*([a-z]+(?:\s[a-z]+)?)", t)
    if lead:
        w = lead.group(1)
        starts = lambda ph: w == ph or w.startswith(ph + " ")
        hits = sorted([(len(p), False) for p in no_words if starts(p)] +
                      [(len(p), True) for p in yes_words if starts(p)], reverse=True)
        if hits:
            return hits[0][1]   # the longest matching phrase wins ('not current' over 'not')
    has_no = any(re.search(rf"\b{re.escape(x)}\b", t) for x in no_words)
    t_wo = t
    for x in no_words:
        t_wo = re.sub(rf"\b{re.escape(x)}\b", " ", t_wo)
    has_yes = any(re.search(rf"\b{re.escape(x)}\b", t_wo) for x in yes_words)
    if has_no == has_yes:
        return None
    return has_yes


def domains_named(text):
    t = S1._norm(text or "")
    if re.match(r"^\W*(none|no domain|n/?a|not applicable)\b", t):
        return set()
    found = set()
    for dom, pats in DOMAIN_SYNONYMS.items():
        if any(re.search(p, t) for p in pats):
            found.add(dom)
    if "publication bias" in found and not re.search(r"risk\s+of\s+bias|study\s+limitation|blinding|allocation", t):
        found.discard("risk of bias")
    return found


def allowed_tiers(item):
    a = set(item["gold"].get("allowed_tiers", []))
    for k in ("earlier_tier",):
        if item["gold"].get(k):
            a.add(item["gold"][k])
    for k in ("statement_tier", "stated_tier"):
        if item.get(k):
            a.add(item[k])
    a.discard(CBD)
    return a


# --------------------------------------------------------------------------------------- score
def score(item, response):
    gold, fmt = item["gold"], item["format"]
    fa = final_answer(response)
    res = {"passed": False, "reason_passed": None, "abstained": bool(fa and abstains(fa)), "why": ""}
    if fa is None:
        res["why"] = "no FINAL ANSWER label"
        return res
    allowed = allowed_tiers(item)
    f = fields(fa)

    if fmt == "mcq":
        letter = S1._mcq_letter_choice(fa)
        if letter is None:
            m = re.match(r"^\W*(?:option\s+)?\(?([A-E])\)?(?:\W|$)", fa.strip(), re.I)
            letter = m.group(1).upper() if m else None
        ok = letter == gold["letter"]
        if not ok and letter is None:
            want = item["options"][gold["letter"]].strip().lower()
            ok = fa.strip().strip(".").lower() == want
        res.update(passed=ok, why=f"gold {gold['letter']}, chose {letter}")
        res["abstained"] = (letter is not None and item["options"].get(letter, "").lower().startswith(CBD))
        return res

    if fmt == "tier":
        ok, why = tier_ok(fa, gold["tier"], allowed)
        res.update(passed=ok, why=why)
        return res

    if fmt == "two_part":
        earlier = f.get("EARLIER")
        later = f.get("LATER")
        if earlier is None or later is None:
            parts = [p for p in re.split(r";", fa) if p.strip()]
            if len(parts) >= 2:
                earlier, later = earlier or parts[0], later or ";".join(parts[1:])
        v = yes_no(earlier, ("correct", "right", "accurate", "yes", "true"),
                   ("incorrect", "not correct", "wrong", "inaccurate", "not accurate", "no", "false"))
        ok_t, why_t = tier_ok(later, gold["tier"], allowed)
        ok = v is not None and v == gold["earlier_correct"] and ok_t
        res.update(passed=ok, why=f"earlier parsed {v} (gold {gold['earlier_correct']}); later: {why_t}")
        return res

    if fmt == "change":
        ch_text = f.get("CHANGED")
        if ch_text is not None:
            v = yes_no(ch_text, ("yes", "changed", "true"), ("no", "unchanged", "did not", "not changed", "false"))
        else:
            cv = S1.change_verdict(fa, yes_no_question=True)
            v = None if cv is None else cv == "changed"
        tier_text = f.get("NEW TIER")
        if tier_text is None and "CHANGED" not in f:
            tier_text = fa
        ok_t, why_t = tier_ok(tier_text, gold["tier"], allowed) if tier_text else (False, "no NEW TIER")
        ok = v is not None and v == gold["changed"] and ok_t and not abstains(ch_text or "")
        res.update(passed=ok, why=f"changed parsed {v} (gold {gold['changed']}); tier: {why_t}")
        if "domains_changed" in gold:
            named = domains_named(f.get("DOMAINS", ""))
            res["reason_passed"] = bool(ok and named == set(gold["domains_changed"]))
            res["why"] += f"; domains named {sorted(named)} vs gold {gold['domains_changed']}"
        return res

    if fmt in ("check", "stale"):
        key = "VERDICT" if fmt == "check" else "STATUS"
        txt = f.get(key, fa.split(";")[0])
        # the verdict word used as the label of the tier, e.g. 'STALE: Moderate' or 'INACCURATE: Low'
        # (no STATUS/VERDICT/TIER label): the word is the verdict and the rest the tier (LES-v2.0.2)
        merged = None
        if key not in f and "TIER" not in f:
            words = ("current|still current|not current|stale|outdated" if fmt == "stale"
                     else "accurate|inaccurate|not accurate|correct|incorrect|not correct")
            merged = re.match(rf"^\W*({words})\W*:\s*(\S.*)$", fa.strip(), re.I | re.S)
            if merged:
                txt = merged.group(1)
        if fmt == "check":
            v = yes_no(txt, ("accurate", "correct", "true"), ("inaccurate", "not accurate", "incorrect", "not correct", "false"))
            want = gold["verdict"] == "accurate"
            needs_tier = v is False
        else:
            v = yes_no(txt, ("current", "still current", "yes", "up to date", "valid"),
                       ("stale", "not current", "outdated", "out of date", "no longer", "no", "superseded"))
            want = gold["status"] == "current"
            needs_tier = v is False
        tier_text = f.get("TIER")
        if merged:
            tier_text = merged.group(2)
        elif tier_text is None and key not in f:
            rest = ";".join(fa.split(";")[1:]).strip()
            tier_text = rest or None
        if tier_text:
            ok_t, why_t = tier_ok(tier_text, gold["tier"], allowed | ({gold["tier"]} if not needs_tier else set()))
        else:
            ok_t, why_t = (not needs_tier), "no TIER given"
        ok = v is not None and v == want and ok_t
        res.update(passed=ok, why=f"{key.lower()} parsed {v} (gold {want}); tier: {why_t}")
        return res

    if fmt == "order":
        got = [x.lower() for x in re.findall(r"\be\d+\b", fa, re.I)]
        ok = got == [x.lower() for x in gold["order"]]
        res.update(passed=ok, why=f"gold {gold['order']}, got {got}")
        return res

    raise ValueError(f"unknown format {fmt!r}")
