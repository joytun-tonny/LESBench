"""Final v2 results (Parametric and Gold Context) from the released answers (results/responses/).

    python v2_results.py                       # -> results/v2_final_results.json
    python v2_results.py --items F --baselines B --out F   # on a subset (results/subsets/)

Every number the paper reports for these two settings comes from the file this writes; the
tables are made from it by make_tables_v2.py. Nothing is typed by hand.

Checks before anything is scored (any failure stops the script):
  - the run package is unchanged (its MANIFEST), its scorer is byte-identical to code/scoring_v2.py,
    and its items are the items in data/review*/items_v2.json (same uids, questions, gold, answers);
  - every log line belongs to the file it is in (setting, model, run) and to a known item.
Then, per (setting, model, run), the answer of an item is the LAST finished record whose prompt hash
is the current prompt's (run.py re-asks an item whose prompt changed and appends the new answer).
An item with no such record counts as wrong (D1) and makes the results INCOMPLETE. A broken
generation (degenerate.py) is asked again by run.py, up to run.MAX_ATTEMPTS answers per item and run
with the current prompt; one still broken with attempts left makes the results INCOMPLETE (run
run.py again); one still broken after the last attempt is scored as it is (wrong) and listed.

Reported: accuracy per setting, model, run and category (score.py's summarise, so the laptop's
score.py and this file give the same numbers); the mean, min and max over the three runs; the pooled
value over models and runs; run-to-run agreement; per review, task type, v1 and new reviews; the
model-free baselines; 95% bootstrap intervals resampling items, hops and threads (B=10,000, fixed
seed); Gold - Parametric paired by item, model and run, with an exact McNemar test on the
(item, model) majority answers (correct in at least 2 of the 3 runs).
"""
import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from statistics import mean

import numpy as np

import paths
import run_v2
from degenerate import degenerate

import release_logs as R  # noqa: E402  (the released answers, run configuration, MANIFEST check)
SC = R                     # (summarise, CATS, V1_REVIEWS: the run package's score.py)
import scoring_v2 as S  # noqa: E402

B = 10000
SEED = 20261126
SETTINGS = ("parametric", "gold")
MODELS = list(R.CFG["models"])
CATS = SC.CATS
FINISHED = ("ok", "truncated", "empty")


def rel(p):
    try:
        return os.path.relpath(p, paths.ROOT).replace("\\", "/")
    except ValueError:          # another drive (a test folder): keep the full path
        return os.path.abspath(p)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def check_inputs():
    """The items of data/ (checked against data/MANIFEST.json) and the released prompt hashes."""
    R.verify_package()
    items = R.load_items()
    prompts = {s: R.prompt_hashes(s) for s in SETTINGS}
    for s in SETTINGS:
        if set(prompts[s]) != {it["uid"] for it in items}:
            raise SystemExit(f"results/prompt_hashes/{s}.json does not cover exactly the items")
    return items, prompts


def read_logs(root, items, prompts, all_uids=None):
    """{(setting, model, run): {uid: record}} from the released answers (one per item and run, the
    answer that is scored), plus counts; attempts = finished answers to the current prompt."""
    uids = {it["uid"] for it in items}
    all_uids = all_uids or uids
    logs, info, attempts = {}, {}, Counter()
    for s in SETTINGS:
        for m in MODELS:
            for k in range(1, R.CFG["runs"] + 1):
                p = R.log_path(s, m, k)
                c = Counter()
                recs = {}
                for u, r in R.read(s, m, k).items():
                    if (r.get("setting"), r.get("model"), r.get("run")) != (s, m, k):
                        raise SystemExit(f"{p}: a record of {r.get('setting')}/{r.get('model')}/run{r.get('run')}")
                    if u not in all_uids:
                        raise SystemExit(f"{p}: unknown item {u}")
                    if u not in uids:
                        continue                                  # outside the subset
                    if r.get("status") not in FINISHED or r["prompt_sha256"] != prompts[s][u]:
                        raise SystemExit(f"{p}: {u} is not a finished answer to the current prompt")
                    recs[u] = r
                    attempts[(s, m, k, u)] = r["attempts"]
                c["items answered"] = len(recs)
                c["items missing"] = len(uids) - len(recs)
                logs[(s, m, k)] = recs
                info[f"{s}/{m}/run{k}"] = dict(c, file_present=os.path.exists(p),
                                                file_sha256=sha(p) if os.path.exists(p) else None)
    return logs, info, attempts


def health(recs):
    rs = list(recs)
    ct = [(r.get("usage") or {}).get("completion_tokens") for r in rs]
    ct = [x for x in ct if x is not None]
    rt = [(r.get("usage") or {}).get("reasoning_tokens") or 0 for r in rs]
    cap = R.CFG["max_tokens"]
    return {"answers": len(rs), "status": dict(Counter(r["status"] for r in rs)),
            "no_final_answer": sum(S.final_answer(r.get("response") or "") is None for r in rs),
            "within_50_tokens_of_cap": sum(x >= cap - 50 for x in ct),
            "completion_tokens_mean": round(mean(ct), 1) if ct else None, "completion_tokens_max": max(ct) if ct else None,
            "reasoning_tokens_max": max(rt) if rt else None,
            "providers": dict(Counter(str(r.get("provider")) for r in rs)),
            "models_returned": dict(Counter(str(r.get("model_returned")) for r in rs)),
            "cost_usd": round(sum(R.cost_of(r) for r in rs), 4)}


def mcnemar(a_only, b_only):
    n, k = a_only + b_only, min(a_only, b_only)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def bootstrap(P, clusters, rng):
    """P[setting]: (items, models, runs) 0/1. clusters: list of item-index arrays. Returns the 95%
    intervals of every statistic, all from the same resampled clusters."""
    C = len(clusters)
    n_mr = P["gold"].shape[1] * P["gold"].shape[2]
    stats = {}                                 # name -> (per-cluster sums, per-cluster counts)

    def add(name, values, cnt):               # values: per-item sums; cnt: per-item counts
        stats[name] = (np.array([values[c].sum() for c in clusters], dtype=float),
                       np.array([cnt[c].sum() for c in clusters], dtype=float))
    n_items = P["gold"].shape[0]
    for s in SETTINGS:
        add(f"{s}", P[s].sum(axis=(1, 2)), np.full(n_items, n_mr))
        for j, m in enumerate(MODELS):
            add(f"{s}/{m}", P[s][:, j, :].sum(axis=1), np.full(n_items, P[s].shape[2]))
    d = P["gold"] - P["parametric"]
    add("gold - parametric", d.sum(axis=(1, 2)), np.full(n_items, n_mr))
    for j, m in enumerate(MODELS):
        add(f"gold - parametric/{m}", d[:, j, :].sum(axis=1), np.full(n_items, P["gold"].shape[2]))
    out = {k: [] for k in stats}
    for start in range(0, B, 1000):
        nb = min(1000, B - start)
        draws = rng.integers(0, C, size=(nb, C))
        W = np.stack([np.bincount(row, minlength=C) for row in draws]).astype(float)
        for k, (sv, cv) in stats.items():
            out[k].append((W @ sv) / (W @ cv))
    res = {}
    for k, chunks in out.items():
        v = np.sort(np.concatenate(chunks)) * 100
        res[k] = [round(float(v[int(0.025 * B)]), 1), round(float(v[int(0.975 * B) - 1]), 1)]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(paths.RESULTS_DIR, "runs", "full"))
    ap.add_argument("--out", default=os.path.join(paths.RESULTS_DIR, "v2_final_results.json"))
    ap.add_argument("--pilot", action="store_true", help="the pilot items only (testing on the pilot logs)")
    ap.add_argument("--items", help="JSON list of item uids: results on that subset only (results/subsets/)")
    ap.add_argument("--baselines", default=os.path.join(paths.RESULTS_DIR, "baselines_v2.json"),
                    help="baselines file computed on the same items (baselines_v2.py --items)")
    a = ap.parse_args()
    items, prompts = check_inputs()
    all_uids = {it["uid"] for it in items}
    if a.pilot:
        raise SystemExit("--pilot: the pilot logs are not part of the release")
        items = [it for it in items if it["uid"] in keep]
        prompts = {s: {u: h for u, h in v.items() if u in keep} for s, v in prompts.items()}
    if a.items:
        keep = set(json.load(open(a.items, encoding="utf-8")))
        if not keep <= {it["uid"] for it in items}:
            raise SystemExit("--items: uids that are not items")
        items = [it for it in items if it["uid"] in keep]
        prompts = {s: {u: h for u, h in v.items() if u in keep} for s, v in prompts.items()}
        bl = json.load(open(a.baselines, encoding="utf-8"))
        if bl.get("n_items") != len(items) or os.path.basename(bl.get("items_file") or "") != os.path.basename(a.items):
            raise SystemExit("--baselines was not computed on the --items subset")
    logs, info, attempts = read_logs(a.runs, items, prompts, all_uids if a.items else None)
    nruns = R.CFG["runs"]
    idx = {it["uid"]: i for i, it in enumerate(items)}

    # score every answer once
    P = {s: np.zeros((len(items), len(MODELS), nruns), dtype=np.int8) for s in SETTINGS}
    broken, per_run, hl = [], {}, {}
    for (s, m, k), recs in logs.items():
        for u, r in recs.items():
            if S.score(items[idx[u]], r.get("response") or "")["passed"]:
                P[s][idx[u], MODELS.index(m), k - 1] = 1
            why = degenerate(r.get("response"))
            if why:
                n_att = attempts[(s, m, k, u)]
                broken.append({"setting": s, "model": m, "run": k, "item_uid": u, "why": why, "attempts": n_att,
                               "gave_up": n_att >= R.MAX_ATTEMPTS,
                               "provider": r.get("provider"), "start": (r.get("response") or "")[:80]})
        if recs:
            per_run[f"{s}/{m}/run{k}"] = SC.summarise(items, recs)
    for s in SETTINGS:
        for m in MODELS:
            allr = [r for k in range(1, nruns + 1) for r in logs[(s, m, k)].values()]
            if allr:
                hl[f"{s}/{m}"] = health(allr)
    missing = {k: v["items missing"] for k, v in info.items() if v["items missing"]}
    complete = not missing and all(b_["gave_up"] for b_ in broken)

    # cross-check: the matrix and score.py's summarise give the same accuracy for every run
    for (s, m, k), recs in logs.items():
        if recs:
            col = P[s][:, MODELS.index(m), k - 1]
            for c in ["overall"] + CATS:
                mk = np.array([c == "overall" or it["category"] == c for it in items])
                mine = round(100 * col[mk].mean(), 1)
                theirs = per_run[f"{s}/{m}/run{k}"]["accuracy"][c]
                if mine != theirs:
                    raise SystemExit(f"{s}/{m}/run{k} {c}: matrix {mine} vs summarise {theirs}")

    pct = lambda x: round(100 * float(x), 1)

    groups = {"overall": lambda it: True}
    groups.update({c: (lambda c: lambda it: it["category"] == c)(c) for c in CATS})
    groups["v1 reviews"] = lambda it: it["review_id"] in SC.V1_REVIEWS
    groups["new reviews"] = lambda it: it["review_id"] not in SC.V1_REVIEWS
    for rid in sorted({it["review_id"] for it in items}, key=lambda r: int(r[6:])):
        groups[rid] = (lambda rid: lambda it: it["review_id"] == rid)(rid)
    for tt in sorted({it["task_type"] for it in items}):
        groups["task:" + tt] = (lambda tt: lambda it: it["task_type"] == tt)(tt)
    masks = {g: np.array([f(it) for it in items]) for g, f in groups.items()}

    settings = {}
    for s in SETTINGS:
        st = {"by_group": {}, "n_items": {g: int(mk.sum()) for g, mk in masks.items()}}
        for g, mk in masks.items():
            sub = P[s][mk]
            cell = {"pooled": pct(sub.mean())}
            for j, m in enumerate(MODELS):
                runs = [pct(sub[:, j, k].mean()) for k in range(nruns)]
                # mean: exact (all runs have the same items), not the mean of the rounded run values
                cell[m] = {"mean": pct(sub[:, j, :].mean()), "min": min(runs), "max": max(runs), "runs": runs}
            st["by_group"][g] = cell
        # Change Explanation keeps the natural mix of transitions (most ratings do not change), so it is
        # also reported as balanced accuracy: the mean of accuracy on changed and on unchanged
        # transitions (D3). Any constant answer scores at most 50 on it.
        ce = np.array([it["task_type"] == "change_explanation" for it in items])
        chg = np.array([it["task_type"] == "change_explanation" and bool(it["gold"].get("changed")) for it in items])
        unc = ce & ~chg
        bal = {}
        for j, m in enumerate(MODELS):
            a_c, a_u = P[s][chg, j, :].mean(), P[s][unc, j, :].mean()
            bal[m] = {"changed": pct(a_c), "unchanged": pct(a_u), "balanced": pct((a_c + a_u) / 2)}
        a_c, a_u = P[s][chg].mean(), P[s][unc].mean()
        bal["pooled"] = {"changed": pct(a_c), "unchanged": pct(a_u), "balanced": pct((a_c + a_u) / 2)}
        st["change_explanation_balanced"] = dict(bal, n_changed=int(chg.sum()), n_unchanged=int(unc.sum()))
        st["run_agreement"] = {m: pct((P[s][:, j, :].min(axis=1) == P[s][:, j, :].max(axis=1)).mean())
                               for j, m in enumerate(MODELS)}
        settings[s] = st

    # paired Gold - Parametric
    paired = {}
    maj = {s: (P[s].sum(axis=2) * 2 > nruns).astype(int) for s in SETTINGS}
    for j, m in list(enumerate(MODELS)) + [(None, "pooled")]:
        g = maj["gold"] if j is None else maj["gold"][:, [j]]
        p = maj["parametric"] if j is None else maj["parametric"][:, [j]]
        go, po = int(((g == 1) & (p == 0)).sum()), int(((g == 0) & (p == 1)).sum())
        d = (P["gold"] - P["parametric"]) if j is None else (P["gold"][:, [j]] - P["parametric"][:, [j]])
        paired[m] = {"diff_pts": pct(d.mean()), "gold_only_majority": go, "parametric_only_majority": po,
                     "mcnemar_exact_p_majority": mcnemar(go, po)}

    # bootstrap over items, hops and threads
    def clusters_by(key):
        d = defaultdict(list)
        for i, it in enumerate(items):
            d[key(it)].append(i)
        return [np.array(v) for v in d.values()]
    cl = {"items": clusters_by(lambda it: it["uid"]),
          "hops": clusters_by(lambda it: (it["review_id"], it["thread_id"], it["target_version"])),
          "threads": clusters_by(lambda it: (it["review_id"], it["thread_id"]))}
    rng = np.random.default_rng(SEED)
    ci = {name: dict(bootstrap(P, c, rng), n_clusters=len(c)) for name, c in cl.items()}

    out = {
        "status": ("PILOT ONLY: " if a.pilot else "") + ("COMPLETE" if complete else "INCOMPLETE"),
        "scoring_policy": S.SCORING_POLICY_VERSION, "prompt_version": R.CFG["prompt_version"],
        "models": MODELS, "runs_per_item": nruns, "n_items": len(items),
        "provenance": {"answers": "results/responses (released answers)", "manifest_sha256": sha(paths.MANIFEST),
                       "scorer_sha256": sha(os.path.join(paths.ROOT, "code", "scoring_v2.py")),
                       "degenerate_rule_sha256": sha(os.path.join(paths.ROOT, "code", "degenerate.py")),
                       "bootstrap": {"B": B, "seed": SEED}, "logs": info},
        "missing_answers": missing, "broken_generations": broken,
        "settings": settings, "per_run_summary": per_run, "health": hl,
        "gold_minus_parametric": paired, "ci95": ci,
        "baselines": json.load(open(a.baselines, encoding="utf-8")),
    }
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)

    # report
    print(f"{out['status']}: {len(items)} items x {len(MODELS)} models x {nruns} runs x {len(SETTINGS)} settings")
    for k, v in info.items():
        extra = {x: y for x, y in v.items() if x not in ("items answered", "file_sha256", "file_present") and y}
        if extra or not v["file_present"]:
            print(f"  {k}: {extra if v['file_present'] else 'no log file'}")
    print(f"  broken generations: {len(broken)}")
    for b_ in broken[:20]:
        print(f"    {b_['setting']}/{b_['model']}/run{b_['run']} {b_['item_uid']} [{b_['provider']}] {b_['why']} "
              f"(attempt {b_['attempts']} of {R.MAX_ATTEMPTS}{', given up: scored as it is' if b_['gave_up'] else ', run run.py again'})")
    print(f"\n{'':28}" + "".join(f"{c[:10]:>11}" for c in ["overall"] + CATS) + "   agree")
    for s in SETTINGS:
        for m in MODELS + ["pooled"]:
            row = []
            for c in ["overall"] + CATS:
                v = settings[s]["by_group"][c][m]
                row.append(f"{(v if m == 'pooled' else v['mean']):10.1f}")
            ag = settings[s]["run_agreement"].get(m)
            print(f"{s + ' / ' + m:28}" + " ".join(row) + (f"  {ag:6.1f}" if ag is not None else ""))
    print("\nGold - Parametric:", {m: v["diff_pts"] for m, v in paired.items()},
          " item CI", ci["items"]["gold - parametric"], " thread CI", ci["threads"]["gold - parametric"])
    for k, h in hl.items():
        print(f"  {k:28} noFA {h['no_final_answer']} near-cap {h['within_50_tokens_of_cap']} status {h['status']} "
              f"cost ${h['cost_usd']} providers {h['providers']}")
    print("written:", a.out)


if __name__ == "__main__":
    main()
