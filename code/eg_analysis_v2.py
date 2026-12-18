"""EIC+EG analyses (v1 Findings 4-6 on v2), from the run logs and results/eg_states_v2.json.

    python eg_analysis_v2.py          # -> results/eg_analysis_v2.json

  - the estimated state against the published tier, per hop (resolved / deferred, correct, too
    high / too low, by resolution path);
  - answers when the hop's estimated tier is right vs wrong; share of failures on a wrong tier;
  - answers that state the estimated tier where it is wrong (copying);
  - the estimated tier used directly as the answer (no model), scored like a model;
  - per-model gain of EIC+EG over EIC, and EIC+EG / EIC against the prior-tier heuristic, paired by
    item, with 95% bootstrap intervals over items and hops (B = 10,000, fixed seed).
Reads answers with v2_four_settings.read_setting (same checks and rules).
"""
import json
import os
from collections import Counter, defaultdict

import numpy as np

import paths
import run_v2
import eic_context_v2 as V2
import baselines_v2 as BL
import v2_four_settings as F4
import scoring_v2 as S

TIERS = BL.TIERS
ORDER = {t: i for i, t in enumerate(TIERS)}


def main():
    items, _ = run_v2.load_items()
    by = {run_v2.uid(it): it for it in items}
    sets = {n: json.load(open(os.path.join(paths.RESULTS_DIR, "subsets", f"{n}.json"), encoding="utf-8"))
            for n in ("eic_all", "text_complete", "inputs_complete")}
    U = sets["eic_all"]
    its = [by[u] for u in U]
    _, hops, threads, _, _, _ = V2.load_v2()
    states = json.load(open(os.path.join(paths.RESULTS_DIR, "eg_states_v2.json"), encoding="utf-8"))["states"]

    def published(rid, tid, tv):
        pts = {h["version"]: h for h in threads[(rid, tid)]["history"]}
        h = pts.get(tv, {})
        t = (h.get("certainty") or "").lower()
        return t if t in TIERS and h.get("certainty_stated") is not False and not h.get("abstention_case") else None

    # ---- the estimated state per hop
    hop_rows = []
    for key, st in states.items():
        rid, tid, tv = key.split("|")
        pub, est = published(rid, tid, tv), st["predicted_tier"]
        hop_rows.append({"key": key, "published": pub, "estimated": est, "status": st["status"], "path": st["path"]})
    with_pub = [h for h in hop_rows if h["published"]]
    resolved = [h for h in with_pub if h["estimated"]]
    by_path = defaultdict(Counter)
    for h in resolved:
        d = ORDER[h["estimated"]] - ORDER[h["published"]]
        by_path[h["path"]]["n"] += 1
        by_path[h["path"]]["correct" if d == 0 else ("too high" if d > 0 else "too low")] += 1
    no_pub = [h for h in hop_rows if not h["published"]]
    state_summary = {"hops": len(hop_rows), "with_published_tier": len(with_pub),
                     "deferred_where_published": len(with_pub) - len(resolved), "resolved": len(resolved),
                     "correct": sum(h["estimated"] == h["published"] for h in resolved),
                     "too_high": sum(ORDER[h["estimated"]] > ORDER[h["published"]] for h in resolved),
                     "too_low": sum(ORDER[h["estimated"]] < ORDER[h["published"]] for h in resolved),
                     "by_path": {p: dict(c) for p, c in by_path.items()},
                     "without_published_tier": len(no_pub),
                     "deferred_where_none_published": sum(not h["estimated"] for h in no_pub)}

    # ---- per item: is the hop's estimated tier right? (none published: right if deferred)
    est = {u: states[f"{it['review_id']}|{it['thread_id']}|{it['target_version']}"]["predicted_tier"] for u, it in zip(U, its)}
    pub = {u: published(it["review_id"], it["thread_id"], it["target_version"]) for u, it in zip(U, its)}
    right = np.array([est[u] == pub[u] for u in U])

    P, TIER, models = {}, {}, None
    for s in ("eic", "eic_eg"):
        logs, ms, nr, probs, *_ = F4.read_setting(s, items)
        if probs:
            raise SystemExit(f"{s}: {probs[:3]}")
        models = ms
        P[s] = np.zeros((len(U), len(ms), nr))
        TIER[s] = np.empty((len(U), len(ms), nr), dtype=object)
        for (m, k), recs in logs.items():
            for i, u in enumerate(U):
                r = recs[u]
                P[s][i, ms.index(m), k - 1] = S.score(by[u], r.get("response") or "")["passed"]
                TIER[s][i, ms.index(m), k - 1] = F4.stated_tier(by[u], S.final_answer(r.get("response")))

    # heuristics per item
    H = {"prior_tier": np.zeros(len(U)), "estimated_tier": np.zeros(len(U))}
    for i, it in enumerate(its):
        hop = hops[it["review_id"]][(it["thread_id"], it["target_version"])]
        pv = hop.get("predecessor_version")
        pts = {h["version"]: h for h in threads[(it["review_id"], it["thread_id"])]["history"]}
        pr = (pts.get(pv, {}).get("certainty") or "").lower() if pv else None
        for name, tier in (("prior_tier", pr if pr in TIERS else None), ("estimated_tier", est[U[i]])):
            fa = BL.heuristic_answer(it, tier)
            H[name][i] = sum(w for a, w in BL.space(it) if BL.passed(it, a)) if fa is None else float(BL.passed(it, fa))

    rng = np.random.default_rng(20261126)

    def ci(vals, mask, level):
        key = (lambda it: run_v2.uid(it)) if level == "items" else (lambda it: (it["review_id"], it["thread_id"], it["target_version"]))
        g = defaultdict(list)
        for i in np.where(mask)[0]:
            g[key(its[i])].append(i)
        cl = [np.array(v) for v in g.values()]
        sv = np.array([vals[c].sum() for c in cl])
        cv = np.array([len(c) for c in cl], float)
        est_ = []
        for _ in range(10):
            W = np.stack([np.bincount(r, minlength=len(cl)) for r in rng.integers(0, len(cl), size=(1000, len(cl)))])
            est_.append((W @ sv) / (W @ cv))
        v = np.sort(np.concatenate(est_)) * 100
        return [round(float(v[250]), 1), round(float(v[9749]), 1)]

    pct = lambda x: round(100 * float(np.mean(x)), 1)
    tierq = np.array([it["format"] in ("mcq", "tier", "change", "two_part") for it in its])
    out = {"states": state_summary, "sets": {}}
    for n, us in sets.items():
        mask = np.array([u in set(us) for u in U])
        X, E = P["eic_eg"], P["eic"]
        res = {"n_items": int(mask.sum()),
               "eic_eg": pct(X[mask]), "eic": pct(E[mask]),
               "heuristic_prior_tier": pct(H["prior_tier"][mask]), "heuristic_estimated_tier": pct(H["estimated_tier"][mask]),
               "items_on_a_right_estimate": pct(right[mask]),
               "pass_when_estimate_right": pct(X[mask & right]), "pass_when_estimate_wrong": pct(X[mask & ~right]),
               "eic_pass_when_estimate_right": pct(E[mask & right]), "eic_pass_when_estimate_wrong": pct(E[mask & ~right]),
               "share_of_eic_eg_failures_on_a_wrong_estimate": round(100 * float((1 - X[mask & ~right]).sum() / max(1, (1 - X[mask]).sum())), 1)}
        mw = mask & ~right & tierq & np.array([est[u] is not None for u in U])
        if mw.any():
            T = TIER["eic_eg"][mw]
            e = np.array([est[U[i]] for i in np.where(mw)[0]], dtype=object)[:, None, None]
            res["wrong_estimate_answers_stating_it"] = {"n_items": int(mw.sum()), "pct": pct(T == e),
                                                       "eic_answers_stating_it": pct(TIER["eic"][mw] == e)}
        diffs = {"eic_eg - eic": X.mean(axis=(1, 2)) - E.mean(axis=(1, 2)),
                 "eic_eg - prior_tier heuristic": X.mean(axis=(1, 2)) - H["prior_tier"],
                 "eic_eg - estimated_tier heuristic": X.mean(axis=(1, 2)) - H["estimated_tier"]}
        for j, m in enumerate(models):
            diffs[f"eic_eg - eic/{m}"] = X[:, j, :].mean(axis=1) - E[:, j, :].mean(axis=1)
        res["paired"] = {k: {"diff": pct(v[mask]), "items": ci(v, mask, "items"), "hops": ci(v, mask, "hops")} for k, v in diffs.items()}
        res["model_spread"] = {s: round(max(pct(P[s][mask][:, j, :]) for j in range(len(models))) -
                                        min(pct(P[s][mask][:, j, :]) for j in range(len(models))), 1) for s in P}
        out["sets"][n] = res
    json.dump(out, open(os.path.join(paths.RESULTS_DIR, "eg_analysis_v2.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
