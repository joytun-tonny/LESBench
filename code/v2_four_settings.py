"""Four-setting v2 results (Parametric, Gold Context, EIC, EIC+EG) on the common item sets.

    python v2_four_settings.py                      # every setting whose runs exist
    python v2_four_settings.py --out FILE

Release: the answers are read from results/responses/ (release_logs.py), one per item and run, the
answer that was scored. The rules are those of v2_results.py, which stays the source of the
Parametric/Gold numbers on all 1,409 items:
  - every package is unchanged (MANIFEST), its scorer and degenerate.py are byte-identical to code/,
    its items are byte-identical to laptop_run's, and its model configuration equals laptop_run's;
  - per (setting, model, run) an item's answer is the LAST finished record with the current prompt;
    a missing answer, or a broken one with attempts left, makes the results INCOMPLETE.
Item sets (results/subsets/, from the inputs only): eic_all (1,302), text_complete, inputs_complete,
and not_inputs_complete = eic_all - inputs_complete.

Reported per set: accuracy per setting, model and category; Change Explanation on changed and
unchanged transitions and balanced; reason accuracy; 95% bootstrap intervals (items, hops,
threads; B=10,000, fixed seed) for every setting and for the paired differences; abstention and false
abstention (every question with a rating except the orderings); the answerability-credited EIC score (a 'cannot be determined' counts as correct where
the EIC inputs are not complete); answers that repeat the prior tier where the tier changed.
Writes results/v2_four_settings.json.
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

import paths
import run_v2
import eic_context_v2 as V2
from degenerate import degenerate

import release_logs as R  # noqa: E402  (the released answers, run configuration and MAX_ATTEMPTS)
import scoring_v2 as S   # noqa: E402
import scoring_v1 as S1  # noqa: E402

B, SEED = 10000, 20261126
FINISHED = ("ok", "truncated", "empty")
SOURCES = {"parametric": "laptop_run", "gold": "laptop_run", "eic": "laptop_eic", "eic_eg": "laptop_eic_eg"}
RUNS = {"laptop_run": os.path.join(paths.ROOT, "runs", "full")}
SETS = ("eic_all", "text_complete", "inputs_complete", "not_inputs_complete")
TIERS = ("very low", "low", "moderate", "high")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def read_setting(s, items):
    """The released answers of setting s (release_logs.py): one record per item and run, the answer
    that is scored. Same checks as on the original logs: every item of the setting is answered, each
    answer is a finished answer to the current prompt (its hash), and no broken answer had attempts
    left (run.py asks a broken answer again, up to MAX_ATTEMPTS times)."""
    R.verify_package()
    prompts = R.prompt_hashes(s)
    want = {run_v2.uid(it) for it in items if run_v2.in_setting(it, s)}
    if set(prompts) != want:
        raise SystemExit(f"results/prompt_hashes/{s}.json does not cover exactly the {s} items")
    models = list(R.CFG["models"])
    logs, problems, info = {}, [], {}
    for m in models:
        for k in range(1, R.CFG["runs"] + 1):
            p = R.log_path(s, m, k)
            if not os.path.exists(p):
                problems.append(f"{s}/{m}/run{k}: no log")
                continue
            cur = R.read(s, m, k)
            for u, r in cur.items():
                if (r.get("setting"), r.get("model"), r.get("run")) != (s, m, k):
                    raise SystemExit(f"{p}: a record of another file")
                if u not in prompts:
                    raise SystemExit(f"{p}: unknown item {u}")
                if r.get("status") not in FINISHED or r["prompt_sha256"] != prompts[u]:
                    raise SystemExit(f"{p}: {u} is not a finished answer to the current prompt")
            miss = want - set(cur)
            if miss:
                problems.append(f"{s}/{m}/run{k}: {len(miss)} items without an answer")
            for u, r in cur.items():
                if degenerate(r.get("response")) and r["attempts"] < R.MAX_ATTEMPTS:
                    problems.append(f"{s}/{m}/run{k}: {u} broken with attempts left")
            logs[(m, k)] = cur
            info[f"{s}/{m}/run{k}"] = dict(answered=len(cur), file_sha256=sha(p))
    return logs, models, R.CFG["runs"], problems, info, {"source": "results/responses (released answers)"}


def stated_tier(item, fa):
    """The single tier an answer states for the target version (None: none, several, or abstained)."""
    if not fa:
        return None
    f, fmt = S.fields(fa), item["format"]
    if fmt == "mcq":
        letter = S1._mcq_letter_choice(fa)
        text = item["options"].get(letter, "") if letter else fa
    elif fmt == "change":
        text = f.get("NEW TIER", "")
    elif fmt == "two_part":
        text = f.get("LATER", "")
    elif fmt == "tier":
        text = fa
    else:
        return None
    if S.abstains(text):
        return None
    aff = S1.affirmed_tiers(text)
    return next(iter(aff)) if len(aff) == 1 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="+", default=None)
    ap.add_argument("--out", default=os.path.join(paths.RESULTS_DIR, "v2_four_settings.json"))
    a = ap.parse_args()
    items, _ = run_v2.load_items()
    by = {run_v2.uid(it): it for it in items}
    settings = a.settings or [s for s in SOURCES if os.path.isdir(os.path.join(paths.RESULTS_DIR, "responses", s))]

    # item sets
    sets = {n: json.load(open(os.path.join(paths.RESULTS_DIR, "subsets", f"{n}.json"), encoding="utf-8"))
            for n in SETS[:3]}
    sets["not_inputs_complete"] = sorted(set(sets["eic_all"]) - set(sets["inputs_complete"]))
    U = sets["eic_all"]
    idx = {u: i for i, u in enumerate(U)}
    its = [by[u] for u in U]

    # prior tier of each item's hop, and whether the EIC inputs are complete (answerability)
    _, hops, threads, _, _, _ = V2.load_v2()
    prior = {}
    for u, it in zip(U, its):
        hop = hops[it["review_id"]][(it["thread_id"], it["target_version"])]
        pv = hop.get("predecessor_version")
        pts = {h["version"]: h for h in threads[(it["review_id"], it["thread_id"])]["history"]}
        t = (pts.get(pv, {}).get("certainty") or "").lower() if pv else ""
        prior[u] = t if t in TIERS else None
    complete = set(sets["inputs_complete"])

    # answers -> matrices (items in U x models x runs)
    status, problems, provenance, P, ABST, TIER, REASON = "COMPLETE", [], {}, {}, {}, {}, {}
    models = nruns = None
    for s in settings:
        logs, ms, nr, probs, info, prov = read_setting(s, items)
        models, nruns = ms, nr
        problems += probs
        provenance[s] = dict(prov, logs=info)
        P[s] = np.zeros((len(U), len(ms), nr), dtype=np.int8)
        ABST[s] = np.zeros_like(P[s])
        REASON[s] = np.zeros_like(P[s])
        TIER[s] = np.empty((len(U), len(ms), nr), dtype=object)
        for (m, k), recs in logs.items():
            j = ms.index(m)
            for u in U:
                r = recs.get(u)
                if r is None:
                    continue
                res = S.score(by[u], r.get("response") or "")
                P[s][idx[u], j, k - 1] = res["passed"]
                ABST[s][idx[u], j, k - 1] = res["abstained"]
                REASON[s][idx[u], j, k - 1] = bool(res.get("reason_passed"))
                TIER[s][idx[u], j, k - 1] = stated_tier(by[u], S.final_answer(r.get("response")))
    if problems:
        status = "INCOMPLETE"
    pct = lambda x: round(100 * float(x), 1) if np.size(x) else None

    rng = np.random.default_rng(SEED)

    def boot(stats, mask):
        """stats: name -> per-item (sum, count) arrays over U; 95% intervals for items, hops, threads."""
        out = {}
        sel = np.where(mask)[0]
        for level, key in (("items", lambda it: run_v2.uid(it)),
                           ("hops", lambda it: (it["review_id"], it["thread_id"], it["target_version"])),
                           ("threads", lambda it: (it["review_id"], it["thread_id"]))):
            groups = defaultdict(list)
            for i in sel:
                groups[key(its[i])].append(i)
            cl = [np.array(v) for v in groups.values()]
            C = len(cl)
            agg = {n: (np.array([sv[c].sum() for c in cl], float), np.array([cv[c].sum() for c in cl], float))
                   for n, (sv, cv) in stats.items()}
            acc = {n: [] for n in stats}
            for start in range(0, B, 1000):
                nb = min(1000, B - start)
                W = np.stack([np.bincount(row, minlength=C) for row in rng.integers(0, C, size=(nb, C))]).astype(float)
                for n, (sv, cv) in agg.items():
                    acc[n].append((W @ sv) / (W @ cv))
            out[level] = {}
            for n, ch in acc.items():
                v = np.sort(np.concatenate(ch)) * 100
                out[level][n] = [round(float(v[int(0.025 * B)]), 1), round(float(v[int(0.975 * B) - 1]), 1)]
        return out

    cats = sorted({it["category"] for it in its})
    ce = np.array([it["task_type"] == "change_explanation" for it in its])
    chg = ce & np.array([bool(it["gold"].get("changed")) for it in its])
    unc = ce & ~chg
    gold_cbd = np.array([it["gold"].get("tier") == S.CBD or (it["format"] == "mcq" and
                         it["options"].get(it["gold"].get("letter"), "").lower().startswith(S.CBD)) for it in its])
    has_tier_q = np.array([it["format"] in ("mcq", "tier", "change", "two_part") for it in its])
    not_order = np.array([it["format"] != "order" for it in its])
    gold_tier = [it["gold"].get("tier") if it["format"] != "mcq" else
                 it["options"].get(it["gold"].get("letter"), "").lower() for it in its]
    moved = np.array([prior[u] is not None and gt in TIERS and gt != prior[u] for u, gt in zip(U, gold_tier)])
    incomplete = np.array([u not in complete for u in U])

    results = {}
    pairs = [(x, y) for x, y in (("eic", "parametric"), ("gold", "eic"), ("eic_eg", "eic"), ("gold", "eic_eg"),
                                 ("eic_eg", "parametric")) if x in P and y in P]
    for name in SETS:
        mask = np.array([u in set(sets[name]) for u in U])
        n = int(mask.sum())
        R_ = {"n_items": n, "by_category_n": dict(Counter(its[i]["category"] for i in np.where(mask)[0])),
              "by_review_n": dict(Counter(its[i]["review_id"] for i in np.where(mask)[0])), "settings": {}}
        stats = {}
        for s in P:
            X = P[s][mask]
            st = {"pooled": pct(X.mean()),
                  "models": {m: {"mean": pct(X[:, j, :].mean()), "runs": [pct(X[:, j, k].mean()) for k in range(nruns)]}
                             for j, m in enumerate(models)},
                  "by_category": {c: pct(P[s][mask & np.array([it["category"] == c for it in its])].mean()) for c in cats},
                  "by_review": {r: pct(P[s][mask & np.array([it["review_id"] == r for it in its])].mean())
                                for r in sorted({it["review_id"] for it in its}, key=lambda r: int(r[6:]))
                                if (mask & np.array([it["review_id"] == r for it in its])).any()},
                  "run_agreement": {m: pct((X[:, j, :].min(axis=1) == X[:, j, :].max(axis=1)).mean()) for j, m in enumerate(models)}}
            mc, mu = mask & chg, mask & unc
            st["change_explanation"] = {"changed": pct(P[s][mc].mean()), "unchanged": pct(P[s][mu].mean()),
                                        "balanced": pct((P[s][mc].mean() + P[s][mu].mean()) / 2) if mc.any() and mu.any() else None,
                                        "n_changed": int(mc.sum()), "n_unchanged": int(mu.sum()),
                                        "reason_accuracy_changed": pct(REASON[s][mc].mean())}
            ma, mt = mask & gold_cbd, mask & ~gold_cbd & not_order    # false abstention: every rated question but orderings
            st["abstention"] = {"abstains_where_gold_is_cbd": pct(ABST[s][ma].mean()), "n_gold_cbd": int(ma.sum()),
                                "false_abstention": pct(ABST[s][mt].mean()), "n_rated_questions": int(mt.sum()),
                                "by_model": {m: [pct(ABST[s][ma][:, j, :].mean()), pct(ABST[s][mt][:, j, :].mean())]
                                             for j, m in enumerate(models)}}
            mm = mask & moved & has_tier_q
            if mm.any():
                T = TIER[s][mm]
                pr = np.array([prior[U[i]] for i in np.where(mm)[0]], dtype=object)[:, None, None]
                st["tier_moved"] = {"n_items": int(mm.sum()), "accuracy": pct(P[s][mm].mean()),
                                    "answers_repeating_prior_tier": pct((T == pr).mean()),
                                    "answers_abstaining": pct(ABST[s][mm].mean())}
            if s in ("eic", "eic_eg"):
                credited = P[s].astype(bool) | (ABST[s].astype(bool) & incomplete[:, None, None])
                st["answerability_credited"] = pct(credited[mask].mean())
                mi = mask & incomplete & has_tier_q & ~gold_cbd
                if mi.any():
                    hp = mi & np.array([prior[u] is not None for u in U])      # repeating needs a prior tier
                    T = TIER[s][hp]
                    pr = np.array([prior[U[i]] for i in np.where(hp)[0]], dtype=object)[:, None, None]
                    st["inputs_incomplete_behaviour"] = {"n_items": int(mi.sum()), "abstains": pct(ABST[s][mi].mean()),
                                                         "correct": pct(P[s][mi].mean()), "n_with_prior_tier": int(hp.sum()),
                                                         "repeats_prior_tier_where_one_exists": pct((T == pr).mean()) if hp.any() else None,
                                                         "abstains_where_prior_exists": pct(ABST[s][hp].mean()) if hp.any() else None}
            R_["settings"][s] = st
            n_mr = len(models) * nruns
            stats[s] = (P[s].sum(axis=(1, 2)).astype(float), np.full(len(U), n_mr, float))
            for j, m in enumerate(models):
                stats[f"{s}/{m}"] = (P[s][:, j, :].sum(axis=1).astype(float), np.full(len(U), nruns, float))
        for x, y in pairs:
            d = (P[x].astype(int) - P[y].astype(int))
            stats[f"{x} - {y}"] = (d.sum(axis=(1, 2)).astype(float), np.full(len(U), len(models) * nruns, float))
            R_[f"diff {x} - {y}"] = pct(d[mask].mean())
        R_["ci95"] = boot(stats, mask)
        bl = os.path.join(paths.RESULTS_DIR, "subsets", f"baselines_{name}.json")
        R_["baselines"] = json.load(open(bl, encoding="utf-8")) if os.path.exists(bl) else None
        results[name] = R_

    out = {"status": status, "problems": problems, "settings": settings, "models": models, "runs_per_item": nruns,
           "scoring_policy": S.SCORING_POLICY_VERSION,
           "item_sets": {n: len(v) for n, v in sets.items()}, "provenance": provenance, "results": results}
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
    print("status", status, "| problems", problems[:5])
    print("written:", a.out)


if __name__ == "__main__":
    main()
