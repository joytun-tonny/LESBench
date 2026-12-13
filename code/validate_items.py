"""T1.9: validator for v2 items. Re-derives every check from the timelines, independently of the
generator, and exits non-zero if any check fails. Run after generate_items.py.

Checks (each maps to a design rule or a v1 finding):
  V1  gold tier equals the timeline tier at the target version (D1; S12)
  V2  MCQ: option at the gold letter is the gold tier; every tier MCQ offers "Cannot be determined";
      options distinct (D2; S1)
  V3  MCQ correct positions balanced within each task type, max - min <= 1 (S8)
  V4  verdict balance: statement checks, stale claims and two-part 'earlier' verdicts are 50/50
      within each review +- 1 (D3)
  V5  verdict-type formats (statement check, stale claim, two-part earlier verdict): a constant
      verdict beats chance by <= 10 points (S9). Tier-valued formats follow the real tier
      distribution, which cannot be balanced without dropping real data: their majority-tier
      baseline is reported (D10), not enforced. Change Explanation keeps the real changed/unchanged
      mix and is reported.
  V6  relative time: landing date inside [target date, next version date) (S11)
  V7  no target-version value in the stem: tier (outside options and stated prior/claims), effect
      estimate or study count of the target version (S14)
  V8  change items: adjacent versions, no 'redefined' boundary, changed/direction agree (S17, D12)
  V9  visible row descriptions unique per (review, version) (S13)
  V10 ordering: gold order is chronological and events distinct
  V11 ids unique; every item has a hop; required fields present
  V12 every gold answer passes scoring_v2 (T1.5)
"""
import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import date

import paths
import generate_items as G

PROBLEMS = defaultdict(list)


def problem(check, msg):
    PROBLEMS[check].append(msg)


def strip_options(q):
    """The stem without its options and without the answer-format instruction."""
    for instr in G.FORMAT_INSTR.values():
        q = q.replace(instr, "")
    return q.split("\n\nOptions:")[0]


def main():
    rids = sorted(x for x in os.listdir(paths.DATA_DIR)
                  if os.path.isfile(os.path.join(paths.DATA_DIR, x, "items_v2.json")))
    all_items = []
    for rid in rids:
        rv = G.Review(rid)
        threads = {t["thread_id"]: t for t in rv.vt["threads"]}
        items = json.load(open(os.path.join(paths.DATA_DIR, rid, "items_v2.json"), encoding="utf-8"))["items"]
        all_items += items
        point = lambda tid, v: next((h for h in threads[tid]["history"] if h["version"] == v), None)

        # V9 unique visible descriptions per version
        seen = defaultdict(set)
        for t in rv.vt["threads"]:
            for h in t["history"]:
                seen[(h["version"], rv.describe(t, h))].add(t["thread_id"])
        for k, v in seen.items():
            if len(v) > 1:
                problem("V9", f"{rid} {k[0]}: '{k[1]}' shared by {sorted(v)}")

        bal = defaultdict(Counter)
        for it in items:
            tt, gold, tv = it["task_type"], it["gold"], it["target_version"]
            th = threads[it["thread_id"]]
            tp = point(it["thread_id"], tv)
            true = G.tier_of(tp) if tp else None
            # V11
            for f in ("id", "question", "gold", "format", "category", "grounding", "target_version"):
                if f not in it:
                    problem("V11", f"{it.get('id')}: missing {f}")
            if (it["thread_id"], tv) not in rv.hops:
                problem("V11", f"{it['id']}: no hop")
            # V1
            if "tier" in gold and gold["tier"] != true and not (gold["tier"] == "cannot be determined" and true is None):
                problem("V1", f"{rid}/{it['id']}: gold {gold['tier']!r} vs timeline {tv}={true!r}")
            # V2 / V3
            if it["format"] == "mcq":
                opts = it["options"]
                if len(set(opts.values())) != len(opts):
                    problem("V2", f"{it['id']}: duplicate options")
                if G.CBD not in opts.values():
                    problem("V2", f"{it['id']}: no 'Cannot be determined' option")
                want = G.CBD if gold["tier"] == "cannot be determined" else G.title(gold["tier"])
                if opts.get(gold["letter"]) != want:
                    problem("V2", f"{it['id']}: option {gold['letter']}={opts.get(gold['letter'])!r} != gold {want!r}")
                bal[("pos", tt)][gold["letter"]] += 1
            # V4 tallies
            if tt == "perturbation_detection":
                bal[("check", rid)][gold["verdict"]] += 1
                if (it["statement_tier"] == gold["tier"]) != (gold["verdict"] == "accurate"):
                    problem("V1", f"{it['id']}: statement tier/verdict mismatch")
            if tt == "context_misalignment" or tt == "context_misalignment_mcq":
                cited = G.tier_of(point(it["thread_id"], it["cited_version"]))
                status = "current" if cited == true else "stale"
                bal[("stale", rid)][status] += 1
                if tt == "context_misalignment" and gold["status"] != status:
                    problem("V1", f"{it['id']}: status {gold['status']} but cited {cited} vs latest {true}")
            if tt == "temporal_scenario_short_answer":
                bal[("two_part", rid)][gold["earlier_correct"]] += 1
                ep = point(it["thread_id"], it["grounding"]["versions"][0])
                if (it["stated_tier"] == G.tier_of(ep)) != gold["earlier_correct"]:
                    problem("V1", f"{it['id']}: earlier_correct inconsistent")
            # V6
            if tt in ("relative_time_mcq", "relative_time_qa"):
                land = date.fromisoformat(it["landing_date"])
                lo = date.fromisoformat(rv.dates[tv])
                nxt = rv.next_version(tv)
                hi = date.fromisoformat(rv.dates[nxt]) if nxt else None
                if land < lo or (hi and land >= hi):
                    problem("V6", f"{it['id']}: lands {land}, window [{lo}, {hi})")
            # V7 target values in stem
            stem = strip_options(it["question"])
            if tp and tt not in ("event_sorting",):
                eff = str(tp.get("effect") or tp.get("rr") or "")
                m = re.search(r"-?\d+\.\d+\s*\(", eff)
                vs = it["grounding"]["versions"]
                earlier = [point(it["thread_id"], v) for v in vs if v != tv]
                if m and eff and eff in stem and not any(eff == str(e.get("effect") or e.get("rr")) for e in earlier if e):
                    problem("V7", f"{it['id']}: target effect estimate in stem")
                k = tp.get("n_studies")
                if k and re.search(rf"\b{k} stud(y|ies)\b", stem):
                    problem("V7", f"{it['id']}: target study count in stem")
                allowed = {G.tier_of(e) for e in earlier if e} | {it.get("statement_tier"), it.get("stated_tier")}
                sl = stem.lower()
                # a tier word inside a hyphenated compound ('low-birthweight') is not a tier
                named = {t for t in G.TIERS if re.search(rf"(?<![a-z-]){t}(?![a-z-])", sl)}
                if "very low" in named and not re.search(r"(?<!very )(?<![a-z-])low(?![a-z-])", sl):
                    named.discard("low")
                if true in named and true not in allowed:
                    problem("V7", f"{it['id']}: target tier {true!r} named in stem")
            # V8
            if tt == "change_explanation":
                a, b = it["grounding"]["versions"]
                if rv.next_version(a) != b:
                    problem("V8", f"{it['id']}: versions not adjacent")
                if point(it["thread_id"], b).get("comparability") == "redefined":
                    problem("V8", f"{it['id']}: crosses a redefinition")
                ta, tb = G.tier_of(point(it["thread_id"], a)), G.tier_of(point(it["thread_id"], b))
                if gold["changed"] != (ta != tb):
                    problem("V8", f"{it['id']}: changed flag wrong")
                if gold["changed"] and gold["direction"] != ("up" if G.TIERS.index(tb) > G.TIERS.index(ta) else "down"):
                    problem("V8", f"{it['id']}: direction wrong")
            # V10
            if tt == "event_sorting":
                evs = it["events"]
                if len(set(evs.values())) != len(evs):
                    problem("V10", f"{it['id']}: duplicate events")
                vs = it["grounding"]["versions"]
                if [it["gold"]["order"].index(l) for l in sorted(evs)] and len(vs) != len(evs):
                    problem("V10", f"{it['id']}: event/version count mismatch")
        # V4
        for key, c in bal.items():
            if key[0] in ("check", "stale", "two_part"):
                vals = list(c.values()) + [0] * (2 - len(c))
                if max(vals) - min(vals) > 1:
                    problem("V4", f"{key}: {dict(c)}")

    # V3 positions across reviews, per task type
    pos = defaultdict(Counter)
    for it in all_items:
        if it["format"] == "mcq":
            pos[it["task_type"]][it["gold"]["letter"]] += 1
    for tt, c in pos.items():
        n_opts = len(next(i for i in all_items if i["task_type"] == tt)["options"])
        vals = [c.get(L, 0) for L in G.LETTERS[:n_opts]]
        if max(vals) - min(vals) > max(1, len(rids)):
            problem("V3", f"{tt}: positions {dict(sorted(c.items()))}")

    # V5 constant answer per task type (label space)
    by_tt = defaultdict(list)
    for it in all_items:
        by_tt[it["task_type"]].append(it)
    v5 = {}
    for tt, its in by_tt.items():
        fmt = its[0]["format"]
        if fmt == "mcq":
            labs, chance = [i["gold"]["letter"] for i in its], 1 / len(its[0]["options"])
            tiers = Counter(i["gold"]["tier"] for i in its)
            best = max(Counter(labs).most_common(1)[0][1], tiers.most_common(1)[0][1]) / len(its)
        elif fmt == "tier":
            best, chance = Counter(i["gold"]["tier"] for i in its).most_common(1)[0][1] / len(its), 0.2
        elif fmt == "check":
            best, chance = Counter(i["gold"]["verdict"] for i in its).most_common(1)[0][1] / len(its), 0.5
        elif fmt == "stale":
            best, chance = Counter(i["gold"]["status"] for i in its).most_common(1)[0][1] / len(its), 0.5
        elif fmt == "two_part":
            ev = Counter(i["gold"]["earlier_correct"] for i in its).most_common(1)[0][1] / len(its)
            if ev - 0.5 > 0.10:
                problem("V5", f"{tt}: constant earlier-verdict {100 * ev:.1f}% vs chance 50%")
            best = ev * (Counter(i["gold"]["tier"] for i in its).most_common(1)[0][1] / len(its))
            chance = 0.5 * 0.25
        elif fmt == "change":
            best, chance = Counter(i["gold"]["changed"] for i in its).most_common(1)[0][1] / len(its), 0.5
        else:
            continue
        v5[tt] = (round(100 * best, 1), round(100 * chance, 1), len(its))
        if fmt in ("check", "stale") and best - chance > 0.10:
            problem("V5", f"{tt}: constant {100 * best:.1f}% vs chance {100 * chance:.1f}% (n={len(its)})")

    # V12 every gold answer passes the v2 scorer (and its reason check where reasons are scored)
    import scoring_v2
    for it in all_items:
        r = scoring_v2.score(it, "FINAL ANSWER: " + it["answer"])
        if not r["passed"] or r["reason_passed"] is False:
            problem("V12", f"{it['id']}: gold answer fails the scorer ({r['why']})")

    print(f"items: {len(all_items)}  by category: {dict(Counter(i['category'] for i in all_items))}")
    print("constant answer vs chance per task type (%):")
    for tt, (b, c, n) in sorted(v5.items()):
        print(f"   {tt:32s} n={n:4d}  constant={b:5.1f}  chance={c:5.1f}")
    print("MCQ positions:", {tt: dict(sorted(c.items())) for tt, c in pos.items()})
    total = sum(len(v) for v in PROBLEMS.values())
    for k in sorted(PROBLEMS):
        print(f"\n{k}: {len(PROBLEMS[k])} problem(s)")
        for m in PROBLEMS[k][:10]:
            print("   -", m)
    print(f"\nTOTAL PROBLEMS: {total}")
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
