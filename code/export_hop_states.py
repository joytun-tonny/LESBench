# -*- coding: utf-8 -*-
"""Writes each hop's ReGRADE state as shown to the models, with the published tier."""
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eic_context_v1 as C
import run_regrade as RG
import paths

TIERS = ["very low", "low", "moderate", "high"]


def main():
    items, hops_by_review, threads_by_key, *_ = C.load_all_items(log=lambda *a, **k: None)
    cache = RG.load_state_cache(RG.CACHE_PATH_BY_CONDITION["regrade_v2"])
    view = RG.pooled_rob_view(cache, threads_by_key, hops_by_review)
    hops = sorted({(it["review_id"], it["thread_id"], it["_eic_target_version"]) for it in items})
    out = []
    for rid, tid, tv in hops:
        st = view[f"{rid}|{tid}|{tv}"]
        target = next((p for p in threads_by_key[(rid, tid)]["history"] if p["version"] == tv), None)
        gold = target["certainty"].strip().lower() if target and str(target.get("certainty_stated")) == "True" else None
        pred = (st.get("predicted_tier") or "").lower() or None
        deferred = st["status"] == "INSUFFICIENT_EVIDENCE"
        if gold is None:
            outcome = "deferred, no tier published" if deferred else "resolved, no tier published"
        elif deferred:
            outcome = "deferred"
        elif pred == gold:
            outcome = "correct"
        else:
            outcome = "over" if TIERS.index(pred) > TIERS.index(gold) else "under"
        out.append({"review_id": rid, "thread_id": tid, "target_version": tv, "path": st.get("path"),
                    "status": st["status"], "predicted_tier": pred, "published_tier": gold, "outcome": outcome})
    path = os.path.join(paths.RESULTS_DIR, "regrade_hop_states.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {path}: {len(out)} hops")
    for p in ("reproduce_revise", "grade_from_scratch"):
        print(f"  {p:20s}", dict(Counter(h["outcome"] for h in out if h["path"] == p)))


if __name__ == "__main__":
    main()
