"""EIC + Estimated GRADE (EIC+EG) for v2: the estimated state of every hop, in two stages.

    python eg_v2.py plan                     # vote prompts -> used by build_run_package.py --profile votes
    python eg_v2.py states --votes DIR       # votes (copied back from the laptop) -> results/eg_states_v2.json

Stage A (laptop, network): three voter models (Gemini 3 Flash, Kimi K2.5, GLM-4.6; never a subject model)
judge each GRADE domain the deterministic rules could not resolve; one vote per voter, domain and
state. Stage B (PC, no network): the votes are combined into each hop's estimated state; the subject
prompts of the EIC+EG setting show it after the EIC context (run_v2.build_prompt).

Ported from the v1 pipeline (run_regrade.py: resolve_and_cache_state, pooled_rob_view,
_format_resolved_state(_v2), _derivation_line, regrade_v2_context) with the logic unchanged:
  - rules: regrade_core.py and the vote prompts and majority rule: regrade_m11.py, both frozen (D8;
    sha256 in analysis/frozen_rules.json, checked here before anything is built);
  - a domain is resolved only when at least two of the three voters give the same level; an
    unparseable vote counts as no vote (never guessed);
  - risk of bias is judged once per (review, comparison, version) and pooled across its outcomes
    (the view the v1 subjects saw);
  - like v1, the rules read the target version's re-pooled estimate (effect and CI, studies,
    participants), never its rating; the voters see the same evidence block as in v1.
What is new in v2: the update increment is the v2 EIC excerpt (eic_context_v2, version-aware texts),
votes run at temperature 0 (protocol D7), and votes come from the checkpointed laptop runner.
"""
import argparse
import hashlib
import json
import os
from collections import Counter

import paths
import eic_context_v2 as V2
import regrade_core as RC
import regrade_m11 as M11

VOTERS = {   # label -> (OpenRouter id, extra body, send temperature 0?)  (v1: run_eic_v1.JUDGE_MODELS_OPENROUTER)
    "gemini-3-flash-preview": ("google/gemini-3-flash-preview", {}, True),
    "kimi-k2.5": ("moonshotai/kimi-k2.5", {"reasoning": {"enabled": False}}, True),
    "glm-4.6": ("z-ai/glm-4.6", {"reasoning": {"enabled": False}}, True),
}
VOTER_PRICE_PER_M = {"gemini-3-flash-preview": (0.50, 3.00), "kimi-k2.5": (0.45, 2.25), "glm-4.6": (0.43, 1.75)}
VOTER_MAX_TOKENS = 1200
STATES = os.environ.get("LESBENCH_EG_STATES") or os.path.join(paths.RESULTS_DIR, "eg_states_v2.json")   # env: tests only
FROZEN = os.path.join(paths.ROOT, "analysis", "frozen_rules.json")
ESTIMATE_HEADING = ("ESTIMATED UPDATED STATE (from a separate GRADE re-assessment of the prior state and "
                    "update increment above; an informed estimate, not the review's published result):")


def check_frozen():
    fr = json.load(open(FROZEN, encoding="utf-8"))["files"]
    for f in ("code/regrade_core.py", "code/regrade_m11.py"):
        h = hashlib.sha256(open(os.path.join(paths.ROOT, f), "rb").read()).hexdigest()
        if h != fr[f]:
            raise SystemExit(f"{f} differs from its frozen sha256 (D8): the EIC+EG rules must not change")


_data = None


def data():
    global _data
    if _data is None:
        _data = V2.load_v2()
    return _data


def hop_keys(items=None):
    """Every hop an EIC+EG item asks about (reviews with update increments only)."""
    import run_v2 as R
    items = items if items is not None else data()[0]
    return sorted({f"{i['review_id']}|{i['thread_id']}|{i['target_version']}" for i in items if R.in_setting(i, "eic")})


def core(key):
    rid, tid, tv = key.split("|")
    _, hops, threads, _, _, _ = data()
    return RC.resolve_state(rid, tid, tv, threads, hops)


def voter_evidence(key):
    """The evidence block every voter sees for this state (v1 resolve_and_cache_state, unchanged
    apart from the v2 update increment)."""
    rid, tid, tv = key.split("|")
    _, hops, threads, texts, ctx, _ = data()
    thread = threads[(rid, tid)]
    hop = hops[rid].get((tid, tv))
    pred_v = hop.get("predecessor_version") if hop else None
    pred = next((p for p in thread["history"] if p["version"] == pred_v), None) if pred_v else None
    rctx = ctx.get(rid, {})
    rq = thread.get("rq")
    comparison = rctx.get("comparison_labels", {}).get(rq) or rctx.get("pre_rq_comparison_labels", {}).get(rq)
    lines = [f"Outcome: {thread.get('outcome')}"]
    if rctx.get("population") or rctx.get("intervention") or comparison:
        lines.append(f"Review's own scope - population: {rctx.get('population', 'not stated')}; "
                     f"intervention: {rctx.get('intervention', 'not stated')}; comparison: {comparison or 'not stated'}.")
    if pred and pred.get("certainty_stated"):
        lines.append(f"Prior version ({pred_v}): certainty {pred.get('certainty')}, reasons: {pred.get('grade_reason')}")
    else:
        lines.append("No earlier published tier exists for this outcome.")
    target = next((p for p in thread["history"] if p["version"] == tv), None)
    if target:
        lines.append(f"Current version ({tv}) evidence: effect {RC.strip_curator(target.get('rr') or target.get('effect'))}, "
                     f"{target.get('n_studies')} studies, {target.get('participants')} participants.")
    if hop is not None:
        fake_item = {"review_id": rid, "thread_id": tid}
        lines.append("New evidence for this outcome:\n" + V2.format_update_increment(fake_item, hop, threads, texts.get(rid, {})))
    return "\n".join(lines)


def vote_requests(keys=None):
    """{request id 'review|thread|version|domain': prompt} for every domain the rules leave open."""
    check_frozen()
    out = {}
    for key in keys or hop_keys():
        c = core(key)
        if not c["domains_for_m11"]:
            continue
        rid, tid, tv = key.split("|")
        ev = clean(voter_evidence(key))
        for d in c["domains_for_m11"]:
            out[f"{key}|{d}"] = M11.build_domain_prompt(d, rid, tid, tv, ev)
    return out


def clean(text):
    """Report texts carry no-break spaces, soft hyphens and zero-width characters from the PDFs."""
    text = text.replace("\u00a0", " ").translate(dict.fromkeys(map(ord, "\u00ad\u200b\u200c\u200d\u2060\ufeff"), None))
    return "".join(ch for ch in text if ch in "\n\t" or ord(ch) >= 32)


# --------------------------------------------------------------------------- votes -> states
def read_votes(root):
    """{request id: {voter: response text}} from the vote run's logs (last finished record per id,
    current prompt only)."""
    reqs = vote_requests()
    sha = {k: hashlib.sha256(p.encode("utf-8")).hexdigest() for k, p in reqs.items()}
    votes = {k: {} for k in reqs}
    for voter in VOTERS:
        p = os.path.join(root, "eg_votes", voter, "run1.jsonl")
        if not os.path.exists(p):
            raise SystemExit(f"no vote log for {voter}: {p}")
        for line in open(p, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("status") in ("ok", "truncated", "empty") and r["item_uid"] in reqs and r["prompt_sha256"] == sha[r["item_uid"]]:
                votes[r["item_uid"]][voter] = r.get("response") or ""
    missing = [(k, v) for k in reqs for v in VOTERS if v not in votes[k]]
    if missing:
        raise SystemExit(f"{len(missing)} votes missing (run the vote package again), e.g. {missing[:3]}")
    return votes


def states_from_votes(votes):
    """{hop key: state}: rules + majority votes, then risk of bias pooled per (review, comparison,
    version) (v1 pooled_rob_view)."""
    raw = {}
    for key in hop_keys():
        c = core(key)
        st = dict(c)
        if c["domains_for_m11"]:
            vv = {d: {v: votes[f"{key}|{d}"][v] for v in VOTERS} for d in c["domains_for_m11"]}
            levels = {d: M11.majority_vote([M11.parse_m11_response(t)[0] for t in vv[d].values()]) for d in vv}
            st = RC.combine_with_m11(c, levels)
            st.update(domains_for_m11=c["domains_for_m11"], m11_levels=levels, path=c["path"],
                      votes={d: {v: M11.parse_m11_response(t)[:2] for v, t in x.items()} for d, x in vv.items()},
                      trace=c["trace"] + f" | M11' resolved: {levels}")
        raw[key] = st
    return pooled_rob_view(raw)


def pooled_rob_view(states):
    _, hops, threads, _, _, _ = data()

    def group(key):
        rid, tid, tv = key.split("|")
        return rid, threads[(rid, tid)].get("rq"), tv
    explicit = {}
    for key, st in states.items():
        for lvl, cd in (st.get("votes") or {}).get("risk of bias", {}).values():
            if lvl is not None and not cd:
                explicit.setdefault(group(key), []).append(lvl)
    pooled = {}
    for g, vals in explicit.items():
        c = Counter(vals)
        top = max(c.values())
        pooled[g] = min(l for l, n in c.items() if n == top)
    view = {}
    for key, st in states.items():
        g = group(key)
        if "risk of bias" not in (st.get("votes") or {}) or g not in pooled or \
                (st.get("m11_levels") or {}).get("risk of bias") == pooled[g]:
            view[key] = st
            continue
        c = core(key)
        levels = {d: (pooled[g] if d == "risk of bias" else st["m11_levels"][d]) for d in c["domains_for_m11"]}
        final = RC.combine_with_m11(c, levels)
        final.update(domains_for_m11=c["domains_for_m11"], m11_levels=levels, votes=st["votes"], path=c["path"],
                     trace=c["trace"] + f" | risk of bias judged once for {g[1]} at {g[2]} (pooled across its outcomes): {levels}")
        view[key] = final
    return view


# ------------------------------------------------------------------------------ state -> prompt
def _state_lines(key, hop, state):
    """v1 _format_resolved_state_v2 (and _format_resolved_state for resolved states), unchanged."""
    rid, tid, tv = key.split("|")
    _, _, threads, _, _, _ = data()
    thread = threads[(rid, tid)]
    lines = [f"Outcome: {thread.get('outcome')}", f"As of version: {tv}"]
    if state["status"] != "INSUFFICIENT_EVIDENCE":
        if state["predicted_tier"]:
            lines.append(f"GRADE certainty (estimated): {state['predicted_tier'].title()}")
            lines.append("Basis per domain: " + "; ".join(f"{d}: -{l}" for d, l in sorted(state["domains_resolved"].items())))
        else:
            tset = state.get("tier_set") or []
            lines.append(f"GRADE certainty: unresolved - consistent with {', '.join(t.title() for t in tset)}"
                         if tset else "GRADE certainty: could not be resolved")
        lines.append(f"(Reasoning trace: {state.get('trace', '')})")
        return lines
    pv = hop.get("predecessor_version") if hop else None
    prior = next((p for p in thread["history"] if p["version"] == pv), None) if pv else None
    has_prior = bool(prior and prior.get("certainty_stated"))
    n_new = len(hop.get("new_papers") or []) if hop else 0
    if not has_prior and n_new == 0:
        lines.append("Certainty: no GRADE tier could be determined - no earlier published tier exists for this "
                     "outcome, and no usable new evidence was found either.")
        return lines
    levels = state.get("m11_levels") or {}
    open_domains = [d for d, l in levels.items() if l is None]
    lines.append("GRADE certainty (estimated): not resolved - the automated re-assessment could not reach a "
                 f"majority judgement for: {', '.join(open_domains) or 'one or more domains'}.")
    tset = state.get("tier_set") or []
    if 0 < len(tset) < 4:
        lines.append(f"The domains that were resolved are consistent with: {', '.join(t.title() for t in tset)}.")
    if has_prior:
        lines.append("No updated estimate is offered; the prior published state above is the latest published rating.")
    return lines


def _derivation(state):
    m11 = state.get("domains_for_m11") or []
    if state["status"] == "INSUFFICIENT_EVIDENCE":
        if m11:
            return ("Derivation: an automated GRADE-assessment proxy (not the review authors) could not reach a "
                    "majority on the domains listed above.")
        return "Derivation: not resolvable from the evidence available."
    if not m11:
        return ("Derivation: computed deterministically from the review's own stated GRADE reasoning at the "
                "prior version and the change in the pooled estimate.")
    return (f"Derivation: {', '.join(m11)} judged by an automated GRADE-assessment proxy (not the review "
            f"authors); the remaining domains computed deterministically.")


_states = None


def estimate_block(item):
    """The text EIC+EG adds after the EIC context (v1 regrade_v2_context)."""
    global _states
    if _states is None:
        if not os.path.exists(STATES):
            raise SystemExit(f"{STATES} not found: collect the votes and run 'python eg_v2.py states --votes DIR' first")
        _states = json.load(open(STATES, encoding="utf-8"))["states"]
    key = f"{item['review_id']}|{item['thread_id']}|{item['target_version']}"
    hop = data()[1][item["review_id"]].get((item["thread_id"], item["target_version"]))
    st = _states[key]
    return ESTIMATE_HEADING + "\n" + "\n".join(_state_lines(key, hop, st)) + "\n" + _derivation(st)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "states"])
    ap.add_argument("--votes", help="the vote run's runs/full folder, copied back from the laptop")
    a = ap.parse_args()
    check_frozen()
    if a.cmd == "plan":
        reqs = vote_requests()
        keys = hop_keys()
        chars = sum(len(p) for p in reqs.values())
        print(f"{len(keys)} EIC+EG states; {sum(1 for k in keys if core(k)['domains_for_m11'])} need votes; "
              f"{len(reqs)} domain questions x {len(VOTERS)} voters = {len(reqs) * len(VOTERS)} calls; "
              f"{chars:,} prompt characters per voter")
        tot = 0.0
        for v, (pin, pout) in VOTER_PRICE_PER_M.items():
            c = (chars / 3.6 * pin + len(reqs) * 120 * pout) / 1e6
            tot += c
            print(f"  {v}: ~USD {c:.2f}")
        print(f"  total ~USD {tot:.2f} (v1 voters used ~120 output tokens per vote)")
        return
    if not a.votes:
        raise SystemExit("--votes DIR is required")
    states = states_from_votes(read_votes(a.votes))
    c = Counter(s["status"] for s in states.values())
    out = {"built": __import__("time").strftime("%Y-%m-%d %H:%M:%S"), "votes_folder": os.path.abspath(a.votes),
           "frozen_rules": json.load(open(FROZEN, encoding="utf-8"))["files"], "status_counts": dict(c), "states": states}
    os.makedirs(os.path.dirname(STATES), exist_ok=True)
    json.dump(out, open(STATES, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{len(states)} states written to {STATES}: {dict(c)}")


if __name__ == "__main__":
    main()
