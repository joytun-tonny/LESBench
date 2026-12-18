"""Prompts and inference configuration of the v2 runs (Parametric and Gold Context; EIC and
EIC+EG are added when the trial texts are in, decision O13). The single source the run package is
built from (build_run_package.py -> LESBench-v2/laptop_run/, whose run.py makes the API calls).

    python run_v2.py --setting gold --dry-run     # write the prompts and a cost estimate (no API call)

Inference protocol (D7): the four v1 subject models through OpenRouter; reasoning off for every model
that allows it; GPT-5-mini at reasoning effort 'minimal' (its lowest; leaving the parameter out means
'medium' and produced empty answers in v1, see ../gpt5mini_reasoning_parity); temperature 0 for every
model except GPT-5-mini, whose API accepts only its fixed default; three runs per item.
"""
import argparse
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict

import paths
import generate_items as G
import eic_context_v2 as EIC

PROMPT_VERSION = "lesbench-v2-prompt-4"   # 2: per-version row labels, item wording fixes (pilot 1); 3: same-comparison note (pilot 2);
#   4: CHANGED / DOMAINS / current defined by the tier, same-finding note across scope changes (full run 1)

MODELS = {   # label -> (OpenRouter id, extra request body, send temperature 0?)
    "claude-haiku-4.5": ("anthropic/claude-haiku-4.5", {}, True),
    "deepseek-v3.1": ("deepseek/deepseek-chat-v3.1", {"reasoning": {"enabled": False}}, True),
    # DeepInfra excluded for Qwen: in the pilot (2026-11-26) 12 of its 33 Qwen answers degenerated
    # into repeated 'The' (6 of them to the token limit); 0 of 87 from Parasail and Venice did.
    "qwen3-235b-2507": ("qwen/qwen3-235b-a22b-2507", {"reasoning": {"enabled": False},
                                                     "provider": {"ignore": ["DeepInfra"]}}, True),
    "gpt-5-mini": ("openai/gpt-5-mini", {"reasoning": {"effort": "minimal"}}, False),
}
PRICE_PER_M = {"claude-haiku-4.5": (1.00, 5.00), "deepseek-v3.1": (0.25, 0.95),
               "qwen3-235b-2507": (0.0875, 0.35), "gpt-5-mini": (0.25, 2.00)}   # USD per 1M in/out (v1)
MAX_TOKENS = 1200
PILOT_N = 20
PILOT_SEED = 42

# ------------------------------------------------------------------------------- prompt templates
INTRO = {
    "parametric": ("You are answering a question about a real, published Cochrane systematic review: "
                   "'{title}'. No documents are provided; answer from what you know. If the answer "
                   "cannot be determined, say so."),
    "gold": ("You are answering a question about a real, published Cochrane systematic review: "
             "'{title}'. Below is the published record of this finding at the version(s) of the review "
             "the question concerns, taken from the review's Summary of Findings tables. Answer from this "
             "record. If the answer cannot be determined, say so."),
    # EIC: the same abstention sentence as the other settings (the v1 EIC prompt asked for a specific
    # answer wherever one was supported, which discouraged abstention; v2 keeps the settings parallel)
    "eic": ("You are answering a question about a real, published Cochrane systematic review: "
            "'{title}'. Below is the review's published state of this finding at an earlier version "
            "(PRIOR STATE), followed by the studies added to or removed from this outcome in the "
            "updated version the question concerns, with excerpts from their trial reports (UPDATE "
            "INCREMENT). The updated version's own rating is not shown. Answer as a systematic reviewer "
            "updating the review would, from this information. If the answer cannot be determined, say so."),
    # EIC+EG: EIC's inputs plus an estimated updated rating (eg_v2); the same abstention sentence
    "eic_eg": ("You are answering a question about a real, published Cochrane systematic review: "
               "'{title}'. Below is the review's published state of this finding at an earlier version "
               "(PRIOR STATE), followed by the studies added to or removed from this outcome in the "
               "updated version the question concerns, with excerpts from their trial reports (UPDATE "
               "INCREMENT), and an estimated updated rating from a separate GRADE re-assessment (ESTIMATED "
               "UPDATED STATE). The updated version's own rating is not shown. Answer as a systematic "
               "reviewer updating the review would, from this information. If the answer cannot be "
               "determined, say so."),
}
SETTING_HEADER = {"gold": "===== PUBLISHED RECORD =====", "eic": "===== PRIOR STATE AND UPDATE INCREMENT =====",
                  "eic_eg": "===== PRIOR STATE, UPDATE INCREMENT AND ESTIMATED STATE ====="}
RESPONSE_FORMAT = ("Respond in exactly this format:\n"
                   "REASONING: <your reasoning, 2-4 sentences>\n"
                   "FINAL ANSWER: <your answer, in the form the question asks for>")
UNNAMED_PHRASE = "a reason the review does not attribute to a single GRADE domain"


def template_digest():
    return hashlib.sha256(json.dumps({"v": PROMPT_VERSION, "intro": INTRO, "fmt": RESPONSE_FORMAT,
                                      "unnamed": UNNAMED_PHRASE,
                                      "headers": SETTING_HEADER}, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------------------------------- items
def review_ids():
    return sorted((r for r in os.listdir(paths.DATA_DIR) if os.path.isfile(os.path.join(paths.DATA_DIR, r, "items_v2.json"))),
                  key=lambda r: int(re.sub(r"\D", "", r)))


def load_items():
    items, files = [], {}
    for rid in review_ids():
        p = os.path.join(paths.DATA_DIR, rid, "items_v2.json")
        files[f"data/{rid}/items_v2.json"] = sha256_file(p)
        items += json.load(open(p, encoding="utf-8"))["items"]
    return items, files


def uid(it):
    """Unique key of an item. Item ids are unique within a review only (the same thread id, e.g.
    'RQ1-adverse_events', occurs in several reviews), so the review id is part of the key."""
    return f"{it['review_id']}/{it['id']}"


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


# ---------------------------------------------------------------------------- Gold Context record
_reviews = {}


def review(rid):
    if rid not in _reviews:
        _reviews[rid] = G.Review(rid)
    return _reviews[rid]


def state_line(p, label=None):
    """One version's published state, from value-timelines.json. Internal notes (source notes,
    abstention notes, correction notes) are never shown. `label`: the row's own description, given
    when the versions shown describe the row differently (population or comparison wording)."""
    head = f"{p['version']} update ({G.fmt_date(p['date'])})" + (f", row '{label}'" if label else "") + ": "
    case = p.get("abstention_case")
    tier = G.tier_of(p)
    if case or tier is None:
        if case and case["kind"] == "row_without_tier":
            return head + "the Summary of Findings row for this comparison and outcome gives no GRADE certainty rating."
        if case or p.get("no_sof_row"):
            return head + ("the Summary of Findings tables of this version have no row for this comparison and "
                           "outcome, so no GRADE certainty rating was published for it.")
        return head + "no GRADE certainty rating was published for this comparison and outcome."
    parts = [f"GRADE certainty {G.title(tier)}"]
    eff = p.get("effect") or p.get("rr")
    if eff and str(eff).strip().lower() not in ("no data", "not estimable"):
        parts.append(f"effect estimate {eff}")
    if p.get("n_studies") is not None:
        parts.append(f"{p['n_studies']} {'study' if p['n_studies'] == 1 else 'studies'}")
    if p.get("participants"):
        parts.append(f"{p['participants']} participants")
    r = p.get("grade_reason")
    if r:
        if "not given per domain" in r:
            r = "Downgrade reasons are not stated per GRADE domain in this version."
        r = r.replace("for unnamed domain", "for " + UNNAMED_PHRASE)
        parts.append(r.rstrip("."))
    return head + "; ".join(parts) + "."


def gold_context(item):
    rv = review(item["review_id"])
    th = next(t for t in rv.vt["threads"] if t["thread_id"] == item["thread_id"])
    hist = {h["version"]: h for h in th["history"]}
    vs = item["grounding"]["versions"]
    missing = [v for v in vs if v not in hist]
    if missing:
        raise SystemExit(f"{item['id']}: versions {missing} not in the thread history")
    pts = [hist[v] for v in vs]
    descs = [rv.describe(th, p) for p in pts]
    if len(set(descs)) == 1:
        lines = [descs[0]] + [state_line(p) for p in pts]
    else:      # e.g. the population narrowed between versions: each version carries its own row label
        lines = [f"Outcome: {th['outcome']}"] + [state_line(p, d) for p, d in zip(pts, descs)]
    notes = [p["comparability_note"] for p in pts[1:] if p.get("comparability") == "scope_changed" and p.get("comparability_note")]
    lines += [f"Note: {n.rstrip('.')}." for n in notes]
    # wording of the comparison changed but the review's row did not (D12 'same' at every step shown;
    # e.g. review1 'Nicotine EC versus placebo EC' -> 'Nicotine EC vs non-nicotine EC'): say so, or a
    # reader takes the earlier version for another comparison (pilot 2)
    worded = len({rv.describe(th, p, population=False) for p in pts}) > 1
    if worded and all(p.get("comparability") in (None, "same") for p in pts[1:]):
        lines.append("Note: the review words this comparison differently across these versions; it is the same "
                     "comparison and outcome (the same Summary of Findings row, tracked across versions).")
    return "\n".join(lines)


_eic_data = None


def eic_context(item):
    """The EIC context of an item: prior state + update increment of its hop (eic_context_v2)."""
    global _eic_data
    if _eic_data is None:
        _eic_data = EIC.load_v2()
    _, hops, threads, texts, ctx, dates = _eic_data
    hop = hops[item["review_id"]][(item["thread_id"], item["target_version"])]
    c = EIC.build_context(item, hop, threads, texts, ctx, dates)
    # trial texts carry no-break spaces, soft hyphens and zero-width characters from the PDFs
    c = c.replace("\u00a0", " ").translate(dict.fromkeys(map(ord, "\u00ad\u200b\u200c\u200d\u2060\ufeff"), None))
    return "".join(ch for ch in c if ch in "\n\t" or ord(ch) >= 32)


def in_setting(item, setting):
    """EIC needs the review's update increments: reviews marked eic_excluded (CD000323, O8) are not
    asked under EIC or EIC+EG."""
    if setting in ("parametric", "gold"):
        return True
    return not review(item["review_id"]).ctx.get("eic_excluded")


def build_prompt(item, setting):
    title = review(item["review_id"]).name
    parts = [INTRO[setting].format(title=title)]
    if setting == "gold":
        parts.append(SETTING_HEADER["gold"] + "\n" + gold_context(item))
    elif setting == "eic":
        parts.append(SETTING_HEADER["eic"] + "\n" + eic_context(item))
    elif setting == "eic_eg":
        import eg_v2
        parts.append(SETTING_HEADER["eic_eg"] + "\n" + eic_context(item) + "\n\n"
                     + eg_v2.clean(eg_v2.estimate_block(item)))
    parts.append("===== QUESTION =====\n" + item["question"])
    parts.append(RESPONSE_FORMAT)
    return "\n\n".join(parts)


# ------------------------------------------------------------------------------------- selection
def pilot_items(items, n=PILOT_N, seed=PILOT_SEED):
    """n items, stratified: every category, as many reviews as possible, both MCQ and free text."""
    rng = random.Random(seed)
    by = defaultdict(list)
    for it in items:
        by[(it["category"], it["format"])].append(it)
    keys = sorted(by)
    chosen, seen_reviews = [], Counter()
    while len(chosen) < n:
        progressed = False
        for k in keys:
            pool = [i for i in by[k] if i not in chosen]
            if not pool or len(chosen) >= n:
                continue
            least = min(seen_reviews[i["review_id"]] for i in pool)
            pick = rng.choice([i for i in pool if seen_reviews[i["review_id"]] == least])
            chosen.append(pick)
            seen_reviews[pick["review_id"]] += 1
            progressed = True
        if not progressed:
            break
    return chosen


# ------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=sorted(INTRO))
    ap.add_argument("--pilot", action="store_true", help=f"the {PILOT_N} pilot items only")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true", required=True,
                    help="required: this module never calls an API (runs: laptop_run/run.py)")
    a = ap.parse_args()
    items, _ = load_items()
    if a.pilot:
        items = pilot_items(items)
    root = os.path.join(paths.RUNS_DIR, "v2_pilot" if a.pilot else "v2")
    os.makedirs(root, exist_ok=True)
    prompts = {uid(it): build_prompt(it, a.setting) for it in items}
    out = os.path.join(root, f"prompts_{a.setting}.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps({"item_uid": uid(it), "prompt": prompts[uid(it)]}, ensure_ascii=False) + "\n")
    chars = sum(len(p) for p in prompts.values())
    est_in = chars / 3.6
    print(f"{len(items)} items, setting {a.setting}: {chars:,} prompt characters (~{est_in:,.0f} tokens per run)")
    tot = 0.0
    for m in MODELS:
        pin, pout = PRICE_PER_M[m]
        c = a.runs * (est_in * pin + len(items) * 250 * pout) / 1e6
        tot += c
        print(f"  {m}: ~USD {c:.2f} for {a.runs} run(s) (assuming ~250 output tokens per answer)")
    print(f"  total ~USD {tot:.2f}; prompts written to {out}")


if __name__ == "__main__":
    main()
