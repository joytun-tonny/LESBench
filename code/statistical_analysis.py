"""Bootstrap intervals (items, hops, threads), paired tests and the contamination split."""
import json
import math
import os
import random
from collections import defaultdict

import paths

HERE = paths.RESULTS_DIR
SRC = {
    "Parametric": os.path.join(paths.RESULTS_DIR, "parametric_responses.json"),
    "Gold Context": os.path.join(paths.RESULTS_DIR, "gold_context_responses.json"),
    "EIC": os.path.join(paths.RESULTS_DIR, "eic_responses.json"),
    "ReGRADE": os.path.join(paths.RESULTS_DIR, "regrade_responses.json"),
}
AUDIT = os.path.join(paths.DATA_DIR, "contamination_audit.json")
TAXONOMY = os.path.join(paths.DATA_DIR, "taxonomy.json")
NOT_APPLICABLE = {"Gold Context": {"evidence_insufficiency_mcq"}}
B = 10000
SEED = 20261003


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def scored(setting, rows, pool):
    """{(review, item): {model: 0/1}} over hard-gated, applicable responses within pool."""
    out = defaultdict(dict)
    for r in rows:
        k = (r["review_id"], r["item_id"])
        if k not in pool or r["hard_gate_v1"] is None or r["task_type"] in NOT_APPLICABLE.get(setting, ()):
            continue
        out[k][r["subject_model"]] = 1 if r["hard_gate_v1"] else 0
    return out


def acc(d, items):
    p = n = 0
    for k in items:
        for v in d.get(k, {}).values():
            p += v; n += 1
    return 100.0 * p / n if n else float("nan"), n


def boot_ci(d, items, rng):
    items = list(items)
    stats = []
    for _ in range(B):
        sample = [items[rng.randrange(len(items))] for _ in items]
        stats.append(acc(d, sample)[0])
    stats.sort()
    return round(stats[int(0.025 * B)], 1), round(stats[int(0.975 * B) - 1], 1)


def paired(a, b, items, rng):
    """a - b on response pairs present in both (same item, same model)."""
    pairs = defaultdict(list)
    for k in items:
        for m, va in a.get(k, {}).items():
            if m in b.get(k, {}):
                pairs[k].append((va, b[k][m]))
    keys = [k for k in items if pairs[k]]

    def diff(ks):
        s = n = 0
        for k in ks:
            for va, vb in pairs[k]:
                s += va - vb; n += 1
        return 100.0 * s / n

    obs = diff(keys)
    bs = sorted(diff([keys[rng.randrange(len(keys))] for _ in keys]) for _ in range(B))
    a_only = sum(1 for k in keys for va, vb in pairs[k] if va == 1 and vb == 0)
    b_only = sum(1 for k in keys for va, vb in pairs[k] if va == 0 and vb == 1)
    n = a_only + b_only
    k = min(a_only, b_only)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return {"diff_pts": round(obs, 1), "ci95": [round(bs[int(0.025 * B)], 1), round(bs[int(0.975 * B) - 1], 1)],
            "a_only_correct": a_only, "b_only_correct": b_only, "mcnemar_exact_p": p,
            "n_pairs": sum(len(pairs[k]) for k in keys)}


def paired_clustered(a, b, groups, rng):
    """a - b on paired responses, bootstrap over clusters (each a list of item keys)."""
    def diff(gs):
        s = n = 0
        for g in gs:
            for k in g:
                for m, va in a.get(k, {}).items():
                    if m in b.get(k, {}):
                        s += va - b[k][m]; n += 1
        return 100.0 * s / n
    bs = sorted(diff([groups[rng.randrange(len(groups))] for _ in groups]) for _ in range(B))
    return {"diff_pts": round(diff(groups), 1), "ci95": [round(bs[int(0.025 * B)], 1), round(bs[int(0.975 * B) - 1], 1)]}


def load_items():
    import sys
    import eic_context_v1 as C
    return C.load_all_items(log=lambda *a, **k: None)[0]


def main():
    rng = random.Random(SEED)
    tax = load(TAXONOMY)["categories"]
    cat_of = {m: c for c, v in tax.items() for m in v["members"]}
    rows = {s: load(p) for s, p in SRC.items()}
    pool = {(r["review_id"], r["item_id"]) for r in rows["EIC"]}
    tt_of = {(r["review_id"], r["item_id"]): r["task_type"] for r in rows["EIC"]}
    out = {"bootstrap_resamples": B, "seed": SEED, "full_pool": {}, "contamination": {}}

    S = {s: scored(s, rows[s], pool) for s in ("Parametric", "Gold Context", "EIC", "ReGRADE")}
    items = sorted(pool)
    for s, d in S.items():
        a, n = acc(d, items)
        lo, hi = boot_ci(d, items, rng)
        out["full_pool"][s] = {"acc": round(a, 1), "n": n, "ci95": [lo, hi], "by_category": {}}
        for c in tax:
            ci_items = [k for k in items if cat_of[tt_of[k]] == c]
            a, n = acc(d, ci_items)
            if n:
                out["full_pool"][s]["by_category"][c] = {"acc": round(a, 1), "n": n, "ci95": list(boot_ci(d, ci_items, rng))}
    out["full_pool"]["paired"] = {
        "EIC - Parametric": paired(S["EIC"], S["Parametric"], items, rng),
        "Gold Context - EIC": paired(S["Gold Context"], S["EIC"], items, rng),
        "ReGRADE - EIC": paired(S["ReGRADE"], S["EIC"], items, rng),
        "ReGRADE - Parametric": paired(S["ReGRADE"], S["Parametric"], items, rng),
        "Gold Context - ReGRADE": paired(S["Gold Context"], S["ReGRADE"], items, rng),
    }
    ce_change = [k for k in items if tt_of[k] == "change_explanation"]
    out["full_pool"]["paired"]["EIC - Parametric (change_explanation only)"] = paired(S["EIC"], S["Parametric"], ce_change, rng)

    audit = {(i["review_id"], i["item_id"]): i["public_before_cutoff"] for i in load(AUDIT)["items"]}
    for s, d in S.items():
        res = {}
        for label in ("YES", "NO"):
            p = n = 0
            for k, lab in audit.items():
                for m, v in d.get(k, {}).items():
                    if lab.get(m) == label:
                        p += v; n += 1
            res["public_before_cutoff" if label == "YES" else "after_cutoff"] = {"acc": round(100.0 * p / n, 1), "n": n}
        out["contamination"][s] = res

    out["full_pool"]["paired_by_model"] = {}
    for m in ("gpt-5-mini", "claude-haiku-4.5", "deepseek-v3.1", "qwen3-235b-2507"):
        only = lambda d: {k: {m: v[m]} for k, v in d.items() if m in v}
        out["full_pool"]["paired_by_model"][m] = {
            "ReGRADE - EIC": paired(only(S["ReGRADE"]), only(S["EIC"]), items, rng),
            "ReGRADE - Parametric": paired(only(S["ReGRADE"]), only(S["Parametric"]), items, rng),
        }

    hop_of = {(r["review_id"], r["item_id"]): (r["review_id"], r["thread_id"], r["target_version"])
              for r in rows["EIC"]}
    for level, key in (("hop", lambda k: hop_of[k]), ("thread", lambda k: hop_of[k][:2])):
        groups = defaultdict(list)
        for k in items:
            groups[key(k)].append(k)
        groups = list(groups.values())
        res = {"n_clusters": len(groups)}
        for s, d in S.items():
            stats = sorted(acc(d, [k for g in (groups[rng.randrange(len(groups))] for _ in groups) for k in g])[0]
                           for _ in range(B))
            res[s] = {"acc": round(acc(d, items)[0], 1),
                      "ci95": [round(stats[int(0.025 * B)], 1), round(stats[int(0.975 * B) - 1], 1)]}
        for a, b in (("EIC", "Parametric"), ("Gold Context", "EIC"), ("ReGRADE", "EIC"),
                     ("ReGRADE", "Parametric"), ("Gold Context", "ReGRADE")):
            res[f"{a} - {b}"] = paired_clustered(S[a], S[b], groups, rng)
        out["full_pool"][f"{level}_clustered"] = res

    taxi = {(it["review_id"], it["id"]): it for it in load_items()}
    real_change = [k for k in ce_change if taxi[k]["answer_requires"]["changed"]]
    out["full_pool"]["paired"]["EIC - Parametric (change_explanation, real tier change only)"] = paired(S["EIC"], S["Parametric"], real_change, rng)
    out["full_pool"]["paired"]["ReGRADE - EIC (change_explanation, real tier change only)"] = paired(S["ReGRADE"], S["EIC"], real_change, rng)
    out["full_pool"]["change_explanation_real_change"] = {s: {"acc": round(acc(d, real_change)[0], 1), "n": acc(d, real_change)[1]}
                                                          for s, d in S.items()}

    with open(os.path.join(HERE, "statistical_analysis.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "full_pool"}, indent=1))
    print(json.dumps({s: {k: v for k, v in out["full_pool"][s].items() if k != "by_category"} if s != "paired" else out["full_pool"][s] for s in out["full_pool"]}, indent=1))


if __name__ == "__main__":
    main()
