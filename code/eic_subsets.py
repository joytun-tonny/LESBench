"""The item sets on which all four settings are compared (computed from data/<review>/answerability_v2.json,
i.e. from the inputs only, never from model answers):

  eic_all          every item EIC and EIC+EG are run on (all reviews except CD000323, decision O8)
  text_complete    eic_all items whose hop shows no added study without a trial text (the studies of
                   the update increment all have a text, or the hop adds none)
  inputs_complete  eic_all items labelled answerable from the EIC inputs (answerability.py, design D9):
                   text_complete, and every shown study has outcome data in its excerpt, the item asks
                   only about the hop's two versions, the prior is rated, the study list is known

Writes results/subsets/<name>.json (sorted item uids, as run_v2.uid) and analysis/EIC_SUBSETS.md.
"""
import collections
import glob
import json
import os

import paths
import run_v2

OUT_DIR = os.path.join(paths.RESULTS_DIR, "subsets")
REPORT = os.path.join(paths.RESULTS_DIR, "subsets", "EIC_SUBSETS.md")


def main():
    items, _ = run_v2.load_items()
    by_key = {(it["review_id"], it["id"]): it for it in items}
    lab = {}
    for f in glob.glob(os.path.join(paths.DATA_DIR, "review*", "answerability_v2.json")):
        d = json.load(open(f, encoding="utf-8"))
        for iid, v in d["labels"].items():
            lab[(d["review_id"], iid)] = v
    if set(lab) != set(by_key):
        raise SystemExit(f"answerability labels and items differ: {len(set(lab) ^ set(by_key))} items")
    sets = {"eic_all": [], "text_complete": [], "inputs_complete": []}
    for k, v in lab.items():
        it = by_key[k]
        if not run_v2.in_setting(it, "eic"):
            if not any(r.startswith("review excluded") for r in v["eic_reasons"]):
                raise SystemExit(f"{k}: outside EIC but not labelled excluded")
            continue
        u = run_v2.uid(it)
        sets["eic_all"].append(u)
        if not any(r.startswith("no text for") or "cut for length" in r for r in v["eic_reasons"]):
            sets["text_complete"].append(u)
        if v["eic"]:
            sets["inputs_complete"].append(u)
    assert set(sets["inputs_complete"]) <= set(sets["text_complete"]) <= set(sets["eic_all"])
    os.makedirs(OUT_DIR, exist_ok=True)
    for name, uids in sets.items():
        json.dump(sorted(uids), open(os.path.join(OUT_DIR, name + ".json"), "w", encoding="utf-8"), indent=0)

    by_uid = {run_v2.uid(it): it for it in items}
    cats = sorted({it["category"] for it in items})
    rids = sorted({it["review_id"] for it in items}, key=lambda r: int(r[6:]))
    L = ["# Item sets for the four-setting comparison", "",
         f"From the inputs only (answerability_v2.json). All items: {len(items)}.", "",
         "| Set | " + " | ".join(cats) + " | total |", "|---|" + "---|" * (len(cats) + 1)]
    for name, uids in sets.items():
        c = collections.Counter(by_uid[u]["category"] for u in uids)
        L.append(f"| {name} | " + " | ".join(str(c[x]) for x in cats) + f" | {len(uids)} |")
    L += ["", "| Set | " + " | ".join(rids) + " |", "|---|" + "---|" * len(rids)]
    for name, uids in sets.items():
        c = collections.Counter(by_uid[u]["review_id"] for u in uids)
        L.append(f"| {name} | " + " | ".join(str(c[x]) for x in rids) + " |")
    reasons = collections.Counter()
    for u in sets["text_complete"]:
        it = by_uid[u]
        for r in lab[(it["review_id"], it["id"])]["eic_reasons"]:
            reasons[r.split(":")[0]] += 1
    L += ["", "Why text_complete items are not inputs_complete (an item can have several reasons):", ""]
    L += [f"- {r}: {n}" for r, n in reasons.most_common()]
    open(REPORT, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
