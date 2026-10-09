"""Accuracy per setting, model, category and task type from the saved responses."""
import json
import os
from collections import defaultdict

POLICY = "LES-v1.0.1-strict"
import paths

HERE = paths.RESULTS_DIR
SRC = {
    "Parametric": os.path.join(paths.RESULTS_DIR, "parametric_responses.json"),
    "Gold Context": os.path.join(paths.RESULTS_DIR, "gold_context_responses.json"),
    "EIC": os.path.join(paths.RESULTS_DIR, "eic_responses.json"),
    "ReGRADE": os.path.join(paths.RESULTS_DIR, "regrade_responses.json"),
}
TAXONOMY = os.path.join(paths.DATA_DIR, "taxonomy.json")
NOT_APPLICABLE = {"Gold Context": {"evidence_insufficiency_mcq"}}
MODELS = ["gpt-5-mini", "claude-haiku-4.5", "deepseek-v3.1", "qwen3-235b-2507"]
CATS = ["state_lookup", "change_detection", "change_explanation", "stale_claim_verification", "abstention"]


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def cell(pf):
    p, f = pf
    n = p + f
    return {"pass": p, "n_scored": n, "acc": round(100.0 * p / n, 1) if n else None}


def main():
    tax = load(TAXONOMY)["categories"]
    cat_of = {m: c for c, v in tax.items() for m in v["members"]}
    rows = {s: load(p) for s, p in SRC.items()}

    pool = {(r["review_id"], r["item_id"]) for r in rows["EIC"]}
    assert len(pool) == 539, len(pool)
    for s in ("Parametric", "Gold Context", "ReGRADE"):
        have = {(r["review_id"], r["item_id"]) for r in rows[s]}
        assert pool <= have, (s, len(pool - have))
    for s in rows:
        stale = {r.get("scoring_policy") for r in rows[s] if (r["review_id"], r["item_id"]) in pool} - {POLICY}
        assert not stale, f"{s}: rows not rescored under {POLICY} (found {stale})"

    item_cat, item_tt = {}, {}
    out = {"pool_items": len(pool), "policy": f"{POLICY} hard gate; unscored excluded",
           "not_applicable": {k: sorted(v) for k, v in NOT_APPLICABLE.items()},
           "sources": {s: os.path.relpath(p, paths.ROOT) for s, p in SRC.items()}, "settings": {}}
    for s, R in rows.items():
        R = [r for r in R if (r["review_id"], r["item_id"]) in pool]
        assert len(R) == 539 * 4, (s, len(R))
        acc = defaultdict(lambda: [0, 0])
        unscored = defaultdict(int)
        for r in R:
            c, tt, m, g = cat_of[r["task_type"]], r["task_type"], r["subject_model"], r["hard_gate_v1"]
            item_cat[(r["review_id"], r["item_id"])] = c
            item_tt[(r["review_id"], r["item_id"])] = tt
            if g is None or tt in NOT_APPLICABLE.get(s, ()):
                unscored[tt] += 1
                continue
            for k in (("cat", c, m), ("cat", c, "pooled"), ("tt", tt, m), ("tt", tt, "pooled"),
                      ("all", "overall", m), ("all", "overall", "pooled")):
                acc[k][0 if g else 1] += 1
        S = {"by_category": {}, "by_task_type": {}, "overall": {}, "unscored_responses": dict(unscored)}
        for (kind, key, m), pf in acc.items():
            tgt = {"cat": S["by_category"], "tt": S["by_task_type"], "all": S["overall"]}[kind]
            tgt.setdefault(key, {})[m] = cell(pf)
        S["overall"] = S["overall"]["overall"]
        S["macro_avg"] = {}
        for m in MODELS + ["pooled"]:
            v = [S["by_category"][c][m]["acc"] for c in CATS if c in S["by_category"]]
            S["macro_avg"][m] = round(sum(v) / len(v), 1)
        out["settings"][s] = S

    out["items_per_category"] = {c: sum(1 for v in item_cat.values() if v == c) for c in CATS}
    out["hard_gated_items_per_category"] = {
        c: out["settings"]["EIC"]["by_category"][c]["pooled"]["n_scored"] // 4 for c in CATS}

    with open(os.path.join(HERE, "final_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)

    for s, S in out["settings"].items():
        print(f"== {s}: overall {S['overall']['pooled']['acc']} ({S['overall']['pooled']['pass']}/{S['overall']['pooled']['n_scored']}), macro {S['macro_avg']['pooled']}, unscored {S['unscored_responses']}")
        for c in CATS:
            print(f"   {c:26s} " + "  ".join(f"{m[:10]:>10s} {S['by_category'][c][m]['acc']:5.1f}" for m in MODELS + ['pooled']))
    print("items per category:", out["items_per_category"], "hard-gated:", out["hard_gated_items_per_category"])


if __name__ == "__main__":
    main()
