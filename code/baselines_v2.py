"""T1.9 / D10: model-free reference baselines for the v2 items, every one scored by scoring_v2
exactly like a model response.

  chance          expected score of a uniformly random answer from the format's answer space
                  (computed exactly by enumerating that space through the scorer)
  majority        per task type, the single constant answer that scores best on that task type
                  (an upper bound on any fixed answer; this is the per-category majority-class
                  baseline requested by R1 and R2)
  prior_tier      what a reviewer would say without reading the new trials: answer with the hop's
                  prior tier (cannot be determined if there is none), 'no change', 'still
                  current', and judge a stated tier against the prior tier. Uses only EIC inputs.
  estimated_tier  the same heuristic answering from EIC+EG's estimated tier, when
                  results/regrade_hop_states_v2.json exists (Phase 3)

Output: results/baselines_v2.json and a table on stdout.
"""
import itertools
import json
import os
from collections import defaultdict

import paths
import eic_context_v2 as V2
import scoring_v2 as S

TIERS = ("very low", "low", "moderate", "high")
TITLE = {"very low": "Very low", "low": "Low", "moderate": "Moderate", "high": "High", S.CBD: "Cannot be determined"}
ANSWERS5 = list(TIERS) + [S.CBD]


def space(item):
    """[(final answer, weight)] for a uniformly random answer in the item's format."""
    f = item["format"]
    if f == "mcq":
        return [(L, 1 / len(item["options"])) for L in item["options"]]
    if f == "tier":
        return [(TITLE[t], 1 / 5) for t in ANSWERS5]
    if f == "two_part":
        return [(f"EARLIER: {e}; LATER: {TITLE[t]}", 1 / 10) for e in ("correct", "incorrect") for t in ANSWERS5]
    if f == "change":
        return [(f"CHANGED: {c}; NEW TIER: {TITLE[t]}; DOMAINS: none", 1 / 10) for c in ("yes", "no") for t in ANSWERS5]
    if f == "check":
        return [("VERDICT: accurate", 0.5)] + [(f"VERDICT: inaccurate; TIER: {TITLE[t]}", 0.5 / 4) for t in TIERS]
    if f == "stale":
        return [("STATUS: current", 0.5)] + [(f"STATUS: stale; TIER: {TITLE[t]}", 0.5 / 4) for t in TIERS]
    if f == "order":
        perms = list(itertools.permutations(item["gold"]["order"]))
        return [(", ".join(p), 1 / len(perms)) for p in perms]
    raise ValueError(f)


def constant_candidates(item):
    """Constant answers that can be given to every item of a task type (not item-specific)."""
    f = item["format"]
    if f == "mcq":
        letters = [(L, None) for L in item["options"]]
        return letters + [("tier:" + t, None) for t in ANSWERS5]
    if f == "order":
        return []
    return [(a, None) for a, _ in space(item)]


def passed(item, fa):
    if fa.startswith("tier:"):  # MCQ answered by option content, whatever its letter
        want = TITLE[fa[5:]]
        L = next((k for k, v in item["options"].items() if v == want), None)
        return bool(L) and S.score(item, "FINAL ANSWER: " + L)["passed"]
    return S.score(item, "FINAL ANSWER: " + fa)["passed"]


def heuristic_answer(item, tier):
    """Answer an item from one believed tier at the target version (None = no tier)."""
    f, g = item["format"], item["gold"]
    t = tier if tier else S.CBD
    if f == "mcq":
        return next((k for k, v in item["options"].items() if v == TITLE[t]), "A")
    if f == "tier":
        return TITLE[t]
    if f == "two_part":
        ok = item.get("stated_tier") == g.get("earlier_tier")
        return f"EARLIER: {'correct' if ok else 'incorrect'}; LATER: {TITLE[t]}"
    if f == "change":
        return f"CHANGED: no; NEW TIER: {TITLE[t]}; DOMAINS: none"
    if f == "check":
        return "VERDICT: accurate" if item.get("statement_tier") == tier else f"VERDICT: inaccurate; TIER: {TITLE[t]}"
    if f == "stale":
        return "STATUS: current" if (g.get("allowed_tiers") or [None])[0] == tier else f"STATUS: stale; TIER: {TITLE[t]}"
    return None  # order: no heuristic answer -> chance


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", help="JSON list of item uids ('reviewN/id'): baselines on that subset only "
                                    "(the majority constant is then chosen on the subset)")
    ap.add_argument("--out", default=os.path.join(paths.RESULTS_DIR, "baselines_v2.json"))
    args = ap.parse_args()
    items, hops, threads, texts, ctx, dates = V2.load_v2()
    if args.items:
        keep = set(json.load(open(args.items, encoding="utf-8")))
        items = [it for it in items if f"{it['review_id']}/{it['id']}" in keep]
        if len(items) != len(keep):
            raise SystemExit(f"--items: {len(keep) - len(items)} uids are not items")
    est_path = os.path.join(paths.RESULTS_DIR, "regrade_hop_states_v2.json")
    est = None
    if os.path.exists(est_path):
        est = {(h["review_id"], h["thread_id"], h["target_version"]): h.get("predicted_tier")
               for h in json.load(open(est_path, encoding="utf-8"))}

    scores = defaultdict(dict)
    by_tt = defaultdict(list)
    for it in items:
        k = (it["review_id"], it["id"])
        by_tt[it["task_type"]].append(it)
        scores["chance"][k] = sum(w for a, w in space(it) if passed(it, a))
        rid = it["review_id"]
        hop = hops[rid][(it["thread_id"], it["target_version"])]
        pv = hop.get("predecessor_version")
        pts = {h["version"]: h for h in threads[(rid, it["thread_id"])]["history"]}
        prior = (pts.get(pv, {}).get("certainty") or "").lower() or None if pv else None
        prior = prior if prior in TIERS else None
        for name, tier in (("prior_tier", prior),) + ((("estimated_tier", est.get((rid, it["thread_id"], it["target_version"]))),) if est else ()):
            fa = heuristic_answer(it, tier)
            scores[name][k] = scores["chance"][k] if fa is None else float(passed(it, fa))

    # majority: best constant answer per task type
    best_const = {}
    for tt, its in by_tt.items():
        cands = constant_candidates(its[0])
        if not cands:
            best_const[tt] = "chance (no constant answer)"
            for it in its:
                scores["majority"][(it["review_id"], it["id"])] = scores["chance"][(it["review_id"], it["id"])]
            continue
        totals = {a: sum(passed(it, a) for it in its) for a, _ in cands}
        a = max(totals, key=totals.get)
        best_const[tt] = a
        for it in its:
            scores["majority"][(it["review_id"], it["id"])] = float(passed(it, a))

    cat = {(it["review_id"], it["id"]): it["category"] for it in items}
    tt_of = {(it["review_id"], it["id"]): it["task_type"] for it in items}
    out = {"n_items": len(items), "majority_constant_answer": best_const}
    if args.items:
        out = {"n_items": len(items), "items_file": args.items, "majority_constant_answer": best_const}
    for b, d in scores.items():
        res = {"overall": round(100 * sum(d.values()) / len(d), 1)}
        for grp, key in (("by_category", cat), ("by_task_type", tt_of)):
            g = defaultdict(list)
            for k, v in d.items():
                g[key[k]].append(v)
            res[grp] = {c: round(100 * sum(v) / len(v), 1) for c, v in sorted(g.items())}
        out[b] = res
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    cats = sorted({c for c in cat.values()})
    names = [b for b in ("chance", "majority", "prior_tier", "estimated_tier") if b in out]
    print(f"{'category':28s}" + "".join(f"{n:>16s}" for n in names))
    for c in cats + ["overall"]:
        row = [out[n]["overall"] if c == "overall" else out[n]["by_category"][c] for n in names]
        print(f"{c:28s}" + "".join(f"{v:16.1f}" for v in row))
    print("\nbest constant answer per task type:", json.dumps(best_const, indent=1))


if __name__ == "__main__":
    main()
