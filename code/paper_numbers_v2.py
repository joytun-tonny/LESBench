"""Every v2 number the revised manuscript states, and its LaTeX tables, from the data and results files.

    python paper_numbers_v2.py --tables ../../Manuscript_v2_draft/tables

Writes results/paper_numbers_v2.json and, with --tables, stats_table.tex, main_table.tex,
models_table.tex, reviews_table.tex and perreview_table.tex. Nothing is typed by hand.
Sources: data/review*/items_v2.json, value-timelines.json, review_context.json (benchmark statistics);
results/v2_final_results.json (Parametric and Gold on all 1,409 items); results/v2_four_settings.json
and results/eg_analysis_v2.json (four settings on the common item sets); the Parametric/Gold run logs
(abstention without context and the contamination split, scored by scoring_v2).
"""
import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np

import paths
import run_v2
import v2_four_settings as F4
import scoring_v2 as S

CATS = ["state_lookup", "change_detection", "change_explanation", "stale_claim_verification", "abstention"]
CAT_NAME = {"state_lookup": "State Lookup", "change_detection": "Change Detection", "change_explanation": "Change Explanation",
            "stale_claim_verification": "Stale-Claim Verif.", "abstention": "Abstention"}
MODEL_NAME = {"claude-haiku-4.5": "Claude Haiku 4.5", "deepseek-v3.1": "DeepSeek-V3.1", "qwen3-235b-2507": "Qwen3-235B",
              "gpt-5-mini": "GPT-5-mini"}
SET_NAME = {"parametric": "Parametric", "gold": "Gold Context", "eic": "EIC", "eic_eg": "EIC+EG"}
CUTOFF = "2025-10-15"     # release of Claude Haiku 4.5, the last of the four subject models
TIERS = ("very low", "low", "moderate", "high")


def ld(rid, fn):
    return json.load(open(os.path.join(paths.DATA_DIR, rid, fn), encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables")
    a = ap.parse_args()
    items, _ = run_v2.load_items()
    by = {run_v2.uid(it): it for it in items}
    rids = sorted({it["review_id"] for it in items}, key=lambda r: int(r[6:]))

    # ---- benchmark statistics per review
    stats = {}
    for rid in rids:
        vt = ld(rid, "value-timelines.json")
        its = [it for it in items if it["review_id"] == rid]
        ce = [it for it in its if it["task_type"] == "change_explanation"]
        graded = sorted({h["version"] for t in vt["threads"] for h in t["history"] if h.get("certainty")},
                        key=lambda v: vt["pub_version_dates"][v])
        dates = [vt["pub_version_dates"][v] for v in graded]
        stats[rid] = {"cochrane_id": vt["cochrane_id"], "title": vt["review"], "graded_versions": len(graded),
                      "span": f"{dates[0][:4]}--{dates[-1][:2] and dates[-1][2:4]}" if dates else "",
                      "first": dates[0], "last": dates[-1],
                      "threads": len(vt["threads"]), "transitions": len(ce),
                      "changed": sum(bool(it["gold"].get("changed")) for it in ce),
                      "up": sum(it["gold"].get("direction") == "up" for it in ce),
                      "down": sum(it["gold"].get("direction") == "down" for it in ce),
                      "scope_changed": sum(it.get("comparability") == "scope_changed" for it in ce),
                      "items": len(its), "by_category": dict(Counter(it["category"] for it in its)),
                      "eic": any(run_v2.in_setting(it, "eic") for it in its)}
    tot = {k: sum(s[k] for s in stats.values()) for k in ("graded_versions", "threads", "transitions", "changed", "up", "down",
                                                       "scope_changed", "items")}
    tot["by_category"] = dict(Counter(it["category"] for it in items))
    tot["reviews_with_change"] = sum(s["changed"] > 0 for s in stats.values())
    tot["reviews_with_down"] = sum(s["down"] > 0 for s in stats.values())
    tot["max_changes_one_review"] = max(s["changed"] for s in stats.values())

    # ---- Parametric and Gold on all items: abstention and contamination split
    P, A, models = {}, {}, None
    for s in ("parametric", "gold"):
        logs, ms, nr, probs, *_ = F4.read_setting(s, items)
        if probs:
            raise SystemExit(f"{s}: {probs[:3]}")
        models = ms
        U = [run_v2.uid(it) for it in items]
        P[s] = np.zeros((len(U), len(ms), nr)); A[s] = np.zeros_like(P[s])
        for (m, k), recs in logs.items():
            for i, u in enumerate(U):
                res = S.score(by[u], recs[u].get("response") or "")
                P[s][i, ms.index(m), k - 1] = res["passed"]; A[s][i, ms.index(m), k - 1] = res["abstained"]
    U = [run_v2.uid(it) for it in items]
    gold_cbd = np.array([it["gold"].get("tier") == S.CBD or (it["format"] == "mcq" and it["options"].get(it["gold"].get("letter"), "").lower().startswith(S.CBD)) for it in items])
    tierq = np.array([it["format"] != "order" for it in items])   # rated questions: all but the orderings
    pct = lambda x: round(100 * float(np.mean(x)), 1)
    abst = {s: {"pooled": [pct(A[s][gold_cbd]), pct(A[s][~gold_cbd & tierq])],
                "by_model": {m: [pct(A[s][gold_cbd][:, j]), pct(A[s][~gold_cbd & tierq][:, j])] for j, m in enumerate(models)},
                "n_no_rating": int(gold_cbd.sum()), "n_rated_tier_questions": int((~gold_cbd & tierq).sum())} for s in P}
    vdate = {}
    for rid in rids:
        vdate[rid] = ld(rid, "value-timelines.json")["pub_version_dates"]
    sl = np.array([it["category"] == "state_lookup" for it in items])
    after = np.array([vdate[it["review_id"]][it["target_version"]] >= CUTOFF for it in items])
    contamination = {"cutoff": CUTOFF, "n_before": int((sl & ~after).sum()), "n_after": int((sl & after).sum()),
                     "parametric_before": pct(P["parametric"][sl & ~after]), "parametric_after": pct(P["parametric"][sl & after]),
                     "gold_before": pct(P["gold"][sl & ~after]), "gold_after": pct(P["gold"][sl & after]),
                     "gold_state_lookup": pct(P["gold"][sl])}

    # ---- EIC is mainly revision: items with and without a prior tier, per item set
    import eic_context_v2 as V2
    _, hops, threads, _, _, _ = V2.load_v2()

    def has_prior(it):
        hop = hops[it["review_id"]][(it["thread_id"], it["target_version"])]
        pv = hop.get("predecessor_version")
        pts = {h["version"]: h for h in threads[(it["review_id"], it["thread_id"])]["history"]}
        return bool(pv) and (pts.get(pv, {}).get("certainty") or "").lower() in TIERS
    item_acc = {}
    for s in ("eic", "eic_eg"):
        logs, ms, nr, probs, *_ = F4.read_setting(s, items)
        if probs:
            raise SystemExit(f"{s}: {probs[:3]}")
        item_acc[s] = {u: float(np.mean([S.score(by[u], logs[(m, k)][u].get("response") or "")["passed"]
                                         for m in ms for k in range(1, nr + 1)])) for u in logs[(ms[0], 1)]}
    prior_split = {}
    for n in ("eic_all", "text_complete", "inputs_complete"):
        us = json.load(open(os.path.join(paths.RESULTS_DIR, "subsets", f"{n}.json"), encoding="utf-8"))
        wp = [u for u in us if has_prior(by[u])]
        nop = [u for u in us if not has_prior(by[u])]
        hop_of = lambda u: (by[u]["review_id"], by[u]["thread_id"], by[u]["target_version"])
        prior_split[n] = {"with_prior": {"items": len(wp), "share": round(100 * len(wp) / len(us)), "hops": len({hop_of(u) for u in wp}),
                                         **{s: pct([item_acc[s][u] for u in wp]) for s in item_acc}},
                          "no_prior": {"items": len(nop), "hops": len({hop_of(u) for u in nop}),
                                       **{s: pct([item_acc[s][u] for u in nop]) for s in item_acc}}}

    F = json.load(open(os.path.join(paths.RESULTS_DIR, "v2_four_settings.json"), encoding="utf-8"))
    E = json.load(open(os.path.join(paths.RESULTS_DIR, "eg_analysis_v2.json"), encoding="utf-8"))
    V = json.load(open(os.path.join(paths.RESULTS_DIR, "v2_final_results.json"), encoding="utf-8"))
    out = {"stats": stats, "total": tot, "abstention_all_items": abst, "contamination": contamination, "prior_split": prior_split,
           "all_items": {s: V["settings"][s]["by_group"]["overall"]["pooled"] for s in ("parametric", "gold")},
           "baselines_all_items": {b: V["baselines"][b]["overall"] for b in ("chance", "majority", "prior_tier")}}
    json.dump(out, open(os.path.join(paths.RESULTS_DIR, "paper_numbers_v2.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps({"total": tot, "abstention": abst, "contamination": contamination}, indent=1))

    if not a.tables:
        return
    os.makedirs(a.tables, exist_ok=True)
    W = lambda fn, txt: open(os.path.join(a.tables, fn), "w", encoding="utf-8", newline="\n").write(txt)
    f1 = lambda x: "--" if x is None else f"{x:.1f}"

    # stats table (main text): totals per review, compact
    lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r"\textbf{Review} & \textbf{Ver.} & \textbf{Thr.} & \textbf{Trans.} & \textbf{Up} & \textbf{Down} & \textbf{Items} & \textbf{EIC} \\", r"\midrule"]
    for rid in rids:
        s = stats[rid]
        lines.append(f"{s['cochrane_id']} & {s['graded_versions']} & {s['threads']} & {s['transitions']} & {s['up']} & {s['down']} & {s['items']:,} & {'yes' if s['eic'] else 'no'} \\\\")
    lines += [r"\midrule", f"Total & {tot['graded_versions']} & {tot['threads']} & {tot['transitions']} & {tot['up']} & {tot['down']} & {tot['items']:,} & \\\\",
              r"\bottomrule", r"\end{tabular}"]
    W("stats_table.tex", "\n".join(lines) + "\n")

    # reviews table (appendix): titles and span
    lines = [r"\begin{tabular}{p{0.11\textwidth}p{0.52\textwidth}lrr}", r"\toprule",
             r"\textbf{Cochrane ID} & \textbf{Review} & \textbf{Span} & \textbf{Changes} & \textbf{Scope chg.} \\", r"\midrule"]
    for rid in rids:
        s = stats[rid]
        lines.append(f"{s['cochrane_id']} & {s['title'].replace('&', chr(92) + '&')} & {s['first'][:4]}--{s['last'][:4]} & {s['changed']} & {s['scope_changed']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    W("reviews_table.tex", "\n".join(lines) + "\n")

    # main table: categories x settings on the common set, with baselines
    R = F["results"]["text_complete"]
    BLf = R["baselines"]
    est = E["sets"]["text_complete"]
    cols = ["parametric", "eic", "eic_eg", "gold"]
    lines = [r"\begin{tabular}{lr" + "r" * 4 + "|rrr}", r"\toprule",
             r"\textbf{Category} & \textbf{n} & \textbf{Param.} & \textbf{EIC} & \textbf{EIC+EG} & \textbf{Gold} & \textbf{Chance} & \textbf{Majority} & \textbf{Prior tier} \\",
             r"\midrule"]
    for c in CATS:
        lines.append(f"{CAT_NAME[c]} & {R['by_category_n'][c]} & " + " & ".join(f1(R['settings'][s]['by_category'][c]) for s in cols)
                     + " & " + " & ".join(f1(BLf[b]['by_category'][c]) for b in ("chance", "majority", "prior_tier")) + r" \\")
    lines.append(r"\quad CE balanced & " + f"{R['settings']['eic']['change_explanation']['n_changed']}+{R['settings']['eic']['change_explanation']['n_unchanged']} & "
                 + " & ".join(f1(R['settings'][s]['change_explanation']['balanced']) for s in cols) + r" & -- & -- & 50.0 \\")
    lines += [r"\midrule", f"\\textbf{{Overall}} & {R['n_items']} & " + " & ".join(f"\\textbf{{{f1(R['settings'][s]['pooled'])}}}" for s in cols)
              + " & " + " & ".join(f1(BLf[b]['overall']) for b in ("chance", "majority", "prior_tier")) + r" \\",
              r"\quad 95\% CI (hops) & & " + " & ".join(f"{R['ci95']['hops'][s][0]:.1f}--{R['ci95']['hops'][s][1]:.1f}" for s in cols) + r" & & & \\",
              r"\bottomrule", r"\end{tabular}"]
    W("main_table.tex", "\n".join(lines) + "\n")

    # models table: model x setting on the common set (mean over runs, min-max)
    lines = [r"\begin{tabular}{l" + "r" * 4 + "}", r"\toprule",
             r"\textbf{Model} & \textbf{Param.} & \textbf{EIC} & \textbf{EIC+EG} & \textbf{Gold} \\", r"\midrule"]
    for m in F["models"]:
        cells = []
        for s in cols:
            v = R["settings"][s]["models"][m]
            cells.append(f"{v['mean']:.1f} ({min(v['runs']):.1f}--{max(v['runs']):.1f})")
        lines.append(f"{MODEL_NAME[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    W("models_table.tex", "\n".join(lines) + "\n")

    # per-review table (appendix): Parametric and Gold on all items; four settings on the common set
    V_by = V["settings"]
    lines = [r"\begin{tabular}{lrrr|rrrrr}", r"\toprule",
             r" & \multicolumn{3}{c|}{\textbf{All items}} & \multicolumn{5}{c}{\textbf{Common set}} \\",
             r"\textbf{Review} & \textbf{n} & \textbf{Param.} & \textbf{Gold} & \textbf{n} & \textbf{Param.} & \textbf{EIC} & \textbf{EIC+EG} & \textbf{Gold} \\", r"\midrule"]
    for rid in rids:
        n_all = V_by["parametric"]["n_items"][rid]
        n_c = R["by_review_n"].get(rid, 0)
        c = [f1(R["settings"][s]["by_review"].get(rid)) if n_c else "--" for s in cols]
        lines.append(f"{stats[rid]['cochrane_id']} & {n_all} & {f1(V_by['parametric']['by_group'][rid]['pooled'])} & {f1(V_by['gold']['by_group'][rid]['pooled'])} & {n_c} & " + " & ".join(c) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    W("perreview_table.tex", "\n".join(lines) + "\n")
    print("tables written to", a.tables)


if __name__ == "__main__":
    main()
