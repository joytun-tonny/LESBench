"""T1.7: EIC context v2. Same structure and rules as eic_context_v1 (prior state, studies in the
prior version, update increment, relabelled trials, dropped trials), with three changes:

1. Excerpts are anchored on the OUTCOME'S DATA, not on the outcome label words alone: outcome
   terms are expanded with the vocabulary trial reports use (e.g. cessation -> abstinence, quit;
   quality of life -> SF-36), windows around them are ranked by how much numeric outcome data
   they hold (event counts, percentages, effect estimates, confidence intervals, p values), and
   the abstract's opening is always included. Budget per paper: MAX_CHARS_PER_PAPER.
2. Rule D12: when the population changed between the two versions, the context says so.
3. v2 items: the prompt shows the item's own question (which already carries its answer form).

`has_outcome_data(text, outcome)` is the detector used for the coverage measurement (T1.7) and
for the automatic answerability labels (T1.8).
"""
import json
import os
import re

import paths
import eic_context_v1 as V1

MAX_CHARS_PER_PAPER = 3500
MAX_PAPERS_PER_ITEM = 40          # every added study is shown (v1 cut at 12)
TOTAL_EXCERPT_BUDGET = 42000      # shared by the studies of one hop
MIN_CHARS_PER_PAPER = 1200
ABSTRACT_CHARS = 900
WINDOW = 350

OUTCOME_TERMS = [  # (pattern on the outcome label, terms used in trial reports)
    (r"cessation|abstinen", r"cessation|abstinen\w*|abstain\w*|quit\w*|stopped smoking|smoking status|"
                            r"co[- ]?(?:verified|validated|confirmed)|exhaled carbon monoxide"),
    (r"serious adverse", r"serious adverse|\bSAEs?\b|serious (?:side|harm)|hospitali[sz]"),
    (r"adverse", r"adverse (?:event|effect|reaction)s?|\bAEs?\b|side[- ]effects?|harms?"),
    (r"transfusion|exposed", r"transfus\w*|red (?:blood )?cell units?|\bRBC\b"),
    (r"mortality|death", r"mortality|deaths?|died|survival"),
    (r"myocardial", r"myocardial infarction|\bMI\b|heart attack"),
    (r"heart failure", r"heart failure|\bCHF\b|pulmonary oedema|pulmonary edema|fluid overload"),
    (r"stroke|cerebrovascular|\bcva\b", r"stroke|cerebrovascular|\bCVA\b|\bTIA\b"),
    (r"thrombo|embol", r"thrombo\w*|embol\w*|\bDVT\b|\bPE\b"),
    (r"rebleed", r"re-?bleed\w*|haemorrhage|hemorrhage|bleeding"),
    (r"pneumonia", r"pneumonia|respiratory infection"),
    (r"infection", r"infections?|sepsis|septic|pneumonia|wound infection"),
    (r"neurolog|unfavourable", r"Glasgow Outcome|\bGOS\b|\bGOS-E\b|modified Rankin|\bmRS\b|neurolog\w* outcome|"
                               r"functional outcome|disability"),
    (r"mods|organ dysfunction", r"organ dysfunction|\bMODS\b|\bNMODS\b|PELOD"),
    (r"depress|symptom", r"depress\w*|HAM-?D|Hamilton|\bBDI\b|Beck Depression|MADRS|CES-D|\bPHQ"),
    (r"complet|acceptab", r"complet\w*|drop-?outs?|attrition|withdr[ae]w\w*|adherence|retention|lost to follow"),
    (r"quality of life", r"quality of life|\bQoL\b|SF-?36|SF-?12|WHOQOL|EQ-5D|mental component|physical component"),
]
DATA_RE = re.compile(
    r"\b\d{1,5}\s*/\s*\d{1,5}\b|\b\d{1,3}(?:\.\d+)?\s*%|\b(?:RR|OR|HR|MD|SMD|risk ratio|odds ratio|"
    r"hazard ratio|mean difference)\b|95\s*%\s*(?:CI|confidence)|\bCI\b|\bp\s*[<=>]\s*0?\.\d+|"
    r"\b\d+\.\d+\s*\(\s*-?\d+\.\d+\s*(?:to|-|,)\s*-?\d+\.\d+\s*\)|\(\s*SD\b|±|"
    r"\b\d{1,5}\s*\(\s*\d{1,3}(?:\.\d+)?\s*%?\s*\)", re.I)   # last: 'n (%)' as in results tables


def outcome_terms(outcome):
    pats = [terms for key, terms in OUTCOME_TERMS if re.search(key, outcome or "", re.I)]
    if not pats:
        pats = [re.escape(p) for p in V1._outcome_search_phrases(outcome)] or [r"$^"]
    return re.compile("|".join(f"(?:{p})" for p in pats), re.I)


def _windows(text, outcome):
    """(start, end, data_hits) around each outcome-term mention."""
    pat = outcome_terms(outcome)
    out = []
    for m in pat.finditer(text):
        s, e = max(0, m.start() - WINDOW), min(len(text), m.end() + WINDOW)
        out.append((s, e, len(DATA_RE.findall(text[s:e]))))
    return out


def has_outcome_data(text, outcome, min_hits=2):
    """True if some outcome-term mention has at least `min_hits` numeric-result patterns within
    WINDOW characters. Heuristic: validated against expert labels in Phase 5 (T5.3)."""
    if not text:
        return False
    return any(h >= min_hits for _, _, h in _windows(text, outcome))


def excerpt(text, outcome, budget=MAX_CHARS_PER_PAPER):
    text = V1._decode_glyph_codes(text)
    start = V1._find_first_real_marker(text) or 0
    blocks = [(start, min(len(text), start + ABSTRACT_CHARS))]
    used = blocks[0][1] - blocks[0][0]
    wins = sorted(_windows(text, outcome), key=lambda w: (-w[2], w[0]))
    for s, e, h in wins:
        if h == 0 or used >= budget:
            break
        hit = next((i for i, (bs, be) in enumerate(blocks) if not (e <= bs or s >= be)), None)
        if hit is not None:
            # overlapping: extend that block to cover the window, within budget
            bs, be = blocks[hit]
            ns, ne = min(bs, s), max(be, e)
            extra = (bs - ns) + (ne - be)
            if extra > budget - used:
                continue
            blocks[hit] = (ns, ne)
            used += extra
            continue
        take = min(e - s, budget - used)
        if take < 150:
            break
        blocks.append((s, s + take))
        used += take
    blocks.sort()
    return "\n[...]\n".join(text[s:e].strip() for s, e in blocks)


def format_prior_state(item, hop, threads_by_key, ctx_by_review, pub_dates_by_review):
    s = V1.format_prior_state(item, hop, threads_by_key, ctx_by_review, pub_dates_by_review)
    th = threads_by_key.get((item["review_id"], item["thread_id"]))
    pv, tv = hop.get("predecessor_version"), hop["target_version"]
    if th and pv:
        pts = {h["version"]: h for h in th["history"]}
        p, t = pts.get(pv, {}), pts.get(tv, {})
        if p.get("population_scope") and t.get("population_scope") and p["population_scope"] != t["population_scope"]:
            lab = ctx_by_review[item["review_id"]].get("population_scope_labels", {})
            s += (f"\nNote: the updated version reports this outcome for a different population: "
                  f"{lab.get(t['population_scope'], t['population_scope'])} (prior version: "
                  f"{lab.get(p['population_scope'], p['population_scope'])}).")
        elif t.get("comparability") == "scope_changed" and t.get("comparability_note"):
            # D12: the EIC context states every scope change (definition, comparison or population),
            # never the target tier
            s += (f"\nNote: the updated version reports this outcome with a changed scope: "
                  f"{t['comparability_note']}.")
    return s


_RELABELS_MULTI = None


def same_trial_relabels_multi(review_id, hop):
    """{updated_label: [prior_label, ...]} for this hop from data/same_trial_relabels.json. Several prior
    labels can map to one updated label (e.g. two strata 'X 1997A' and 'X 1997B' merged into one trial)."""
    global _RELABELS_MULTI
    if _RELABELS_MULTI is None:
        _RELABELS_MULTI = {}
        with open(os.path.join(paths.DATA_DIR, "same_trial_relabels.json"), encoding="utf-8") as f:
            for p in json.load(f)["pairs"]:
                key = (p["review_id"], p["thread_id"], p["prior_version"], p["updated_version"])
                _RELABELS_MULTI.setdefault(key, {}).setdefault(p["updated_label"], []).append(p["prior_label"])
    return _RELABELS_MULTI.get((review_id, hop["thread_id"], hop.get("predecessor_version"), hop["target_version"]), {})


def paper_text(paper_texts, label, version=None):
    """The text a label denotes at `version`. A suffix swap between two papers (CD003477 Raglio
    2010a/b at pub4) is stored per version as '<label> @<version>' (ingest_trial_texts.py)."""
    if version and f"{label} @{version}" in paper_texts:
        return paper_texts[f"{label} @{version}"] or None   # '' = that version's paper has no text:
    return paper_texts.get(label)                           # never fall back to the other paper


def format_update_increment(item, hop, threads_by_key, paper_texts):
    th = threads_by_key.get((item["review_id"], item["thread_id"]))
    outcome = th.get("outcome") if th else None
    new_papers = hop.get("new_papers", [])
    relabel_all = same_trial_relabels_multi(item["review_id"], hop)   # {updated: [prior, ...]}
    relabel = {k: " and ".join(v) for k, v in relabel_all.items()}
    first = hop.get("predecessor_version") is None
    shown, hidden = new_papers[:MAX_PAPERS_PER_ITEM], new_papers[MAX_PAPERS_PER_ITEM:]
    budget = max(MIN_CHARS_PER_PAPER, min(MAX_CHARS_PER_PAPER, TOTAL_EXCERPT_BUDGET // max(1, len(shown))))
    tv = hop.get("target_version")
    ex = lambda p: (excerpt(paper_text(paper_texts, p, tv), outcome, budget) if paper_text(paper_texts, p, tv)
                    else "(full text not available - citation only)")
    lines = []
    added = [p for p in shown if p not in relabel]
    added_hidden = [p for p in hidden if p not in relabel]
    n = len(added) + len(added_hidden)
    if not n:
        lines.append("No studies were added for this outcome in the updated version.")
    else:
        head = ("Studies included for this outcome in the updated version" if first
                else "Studies added for this outcome in the updated version")
        lines.append(f"{head} ({n}):")
        lines += [f"\n--- {p} ---\n{ex(p)}" for p in added]
        if added_hidden:
            lines.append(f"\n[{len(added_hidden)} further added studies are not shown for length: {', '.join(added_hidden)}]")
    rel = [p for p in new_papers if p in relabel]
    if rel:
        lines.append(f"\n{V1.RELABEL_HEADING} ({len(rel)}):")
        lines += [f"\n--- {p} (listed as {relabel[p]} in the prior version) ---\n{ex(p)}" for p in rel[:MAX_PAPERS_PER_ITEM]]
    dropped = [d for d in (hop.get("dropped_papers") or []) if d not in {p for v in relabel_all.values() for p in v}]
    if dropped:
        lines.append(f"\nStudies included for this outcome in the prior version but not in the updated version: {', '.join(dropped)}")
    return "\n".join(lines)


def build_context(item, hop, threads_by_key, paper_texts_by_review, ctx_by_review, pub_dates_by_review):
    rctx = ctx_by_review[item["review_id"]]
    sections = [
        "REVIEW CONTEXT (review-wide, unchanged across versions):\n"
        f"Population: {rctx['population']}\nIntervention: {rctx['intervention']}",
        "PRIOR STATE (published earlier version, this outcome):\n"
        + format_prior_state(item, hop, threads_by_key, ctx_by_review, pub_dates_by_review),
    ]
    if hop.get("predecessor_papers"):
        sections.append("STUDIES INCLUDED FOR THIS OUTCOME IN THE PRIOR VERSION:\n" + ", ".join(hop["predecessor_papers"]))
    sections.append("UPDATE INCREMENT (this outcome):\n"
                    + format_update_increment(item, hop, threads_by_key, paper_texts_by_review[item["review_id"]]))
    return "\n\n".join(sections)


def load_v2(data_dir=None):
    """v2 items with everything needed to build their EIC context."""
    data_dir = data_dir or paths.DATA_DIR
    items, hops, threads, texts, ctx, dates = [], {}, {}, {}, {}, {}
    for rid in sorted(os.listdir(data_dir)):
        d = os.path.join(data_dir, rid)
        if not os.path.isfile(os.path.join(d, "items_v2.json")):
            continue
        ld = lambda n: json.load(open(os.path.join(d, n), encoding="utf-8"))
        vt = ld("value-timelines.json")
        items += ld("items_v2.json")["items"]
        hops[rid] = {(h["thread_id"], h["target_version"]): h for h in ld("eic_construction_data.json")["hops"]}
        for t in vt["threads"]:
            threads[(rid, t["thread_id"])] = t
        texts[rid] = ld("paper_texts.json") if os.path.exists(os.path.join(d, "paper_texts.json")) else {}
        ctx[rid] = ld("review_context.json")
        dates[rid] = vt["pub_version_dates"]
    return items, hops, threads, texts, ctx, dates
