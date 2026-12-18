"""Final pre-run audit of the v2 item set (T3.1). Read only. Complements validate_items.py (V1-V12)
with checks re-derived from the raw timelines and the question TEXT, without the generator's helpers.

  A1  every 'pubN update (date)' / 'As of date' / 'shortly after date' in a question names the real
      date of that version; every version id named exists in the review
  A2  two-part items: the student's stated tier is in the stem; earlier_correct == (stated == the
      earlier version's real tier); LATER gold = target tier
  A3  statement checks: the stated tier is in the statement; verdict == (stated == real tier)
  A4  stale claims: the cited tier and version are in the passage; the cited tier is the real tier at
      the cited version; 'after the pubN update' is the target; status == (cited tier == target tier);
      the target is the latest rated state of the thread
  A5  change items: changed/direction from the real tiers; domains_changed recomputed from the raw
      footnote restatements with a separate parser
  A6  ordering items: every event maps to exactly one of the item's versions (tier + effect), and the
      gold order is chronological
  A7  abstention: gold 'cannot be determined' exactly when the target state is a recorded abstention
      case; MCQ gold option is 'Cannot be determined'; never for a rated state
  A8  relative-time items: the stated prior tier is the real tier at the earlier version
  A9  no raw internal codes in stems (rq ids such as 'MS_SOC', thread ids, 'pubN' without a date
      where a date is required), no hidden characters, review title equals the timeline's title
  A10 data: every rated state has a valid tier word; versions dated as in pub_version_dates; states
      in date order per thread; no item spans a 'redefined' boundary
  A11 totals equal those reported (417 rated states, 176 transitions, 48 rating changes 26 up /
      22 down, 88 abstention items, 1409 items)
"""
import json
import os
import re
from collections import Counter, defaultdict
from datetime import date

import paths

TIERS = ["very low", "low", "moderate", "high"]
TITLE = {"very low": "Very low", "low": "Low", "moderate": "Moderate", "high": "High"}
CBD = "cannot be determined"
P = defaultdict(list)


def bad(check, msg):
    P[check].append(msg)


def fdate(s):
    d = date.fromisoformat(s)
    return f"{d.day} {d.strftime('%B %Y')}"


def tier(h):
    if h.get("certainty_stated") is False or not h.get("certainty"):
        return None
    t = h["certainty"].strip().lower()
    return t if t in TIERS else "INVALID:" + h["certainty"]


def levels(reason):
    """{domain: levels} from 'Downgraded two levels for imprecision. Not downgraded for X.'"""
    if not reason or "not given per domain" in reason:
        return None
    out = Counter()
    for sent in [s.strip() for s in reason.split(".") if s.strip()]:
        m = re.fullmatch(r"Downgraded (one|two|three) levels? (?:for|due to) (.+)", sent)
        if m:
            out[m.group(2).strip()] += {"one": 1, "two": 2, "three": 3}[m.group(1)]
        elif not re.fullmatch(r"Not downgraded(?: for .+)?", sent):
            return "UNPARSED:" + sent
    return out


def main():
    rids = sorted((r for r in os.listdir(paths.DATA_DIR) if os.path.isfile(os.path.join(paths.DATA_DIR, r, "items_v2.json"))),
                  key=lambda r: int(re.sub(r"\D", "", r)))
    tot = Counter()
    all_items = []
    for rid in rids:
        base = os.path.join(paths.DATA_DIR, rid)
        vt = json.load(open(os.path.join(base, "value-timelines.json"), encoding="utf-8"))
        ctx = json.load(open(os.path.join(base, "review_context.json"), encoding="utf-8"))
        items = json.load(open(os.path.join(base, "items_v2.json"), encoding="utf-8"))["items"]
        all_items += items
        dates = vt["pub_version_dates"]
        repub = set(vt.get("republications", []))
        threads = {t["thread_id"]: t for t in vt["threads"]}
        rq_codes = {t.get("rq") for t in vt["threads"] if t.get("rq")}

        # ---- A10 data, and totals
        for t in vt["threads"]:
            hs = t["history"]
            for h in hs:
                if h["version"] not in dates or h["date"] != dates[h["version"]]:
                    bad("A10", f"{rid} {t['thread_id']} {h['version']}: date {h.get('date')} vs {dates.get(h['version'])}")
                tt = tier(h)
                if tt and tt.startswith("INVALID"):
                    bad("A10", f"{rid} {t['thread_id']} {h['version']}: {tt}")
                if tt:
                    tot["rated states"] += 1
            if [h["date"] for h in hs] != sorted(h["date"] for h in hs):
                bad("A10", f"{rid} {t['thread_id']}: states not in date order")
            # a transition joins two rated states with no other (non-republication) state of the
            # thread between them (S17 adjacency); a re-rating after an unrated gap is not one
            states = [h for h in hs if h["version"] not in repub]
            for a, b in zip(states, states[1:]):
                if not (tier(a) and tier(b)):
                    continue
                tot["transitions"] += 1
                if tier(a) != tier(b):
                    tot["changes"] += 1
                    tot["up" if TIERS.index(tier(b)) > TIERS.index(tier(a)) else "down"] += 1

        for it in items:
            q = it["question"]
            th = threads[it["thread_id"]]
            hist = {h["version"]: h for h in th["history"]}
            vs = it["grounding"]["versions"]
            tgt = hist[it["target_version"]]
            g = it["gold"]
            iid = f"{rid}/{it['id']}"
            tot["items"] += 1
            tot["abstention items"] += it["category"] == "abstention"

            # A1 dates and versions named in the stem
            for v, d in re.findall(r"\b(pub\d+) update \((\d{1,2} \w+ \d{4})\)", q) + re.findall(r"\bthe (pub\d+) update of (\d{1,2} \w+ \d{4})", q):
                if v not in dates:
                    bad("A1", f"{iid}: unknown version {v}")
                elif fdate(dates[v]) != d:
                    bad("A1", f"{iid}: {v} dated {d}, real {fdate(dates[v])}")
            for v in re.findall(r"\b(pub\d+)\b", q):
                if v not in dates:
                    bad("A1", f"{iid}: unknown version {v}")
            for d in re.findall(r"(?:As of|shortly after) (\d{1,2} \w+ \d{4})", q):
                if d != fdate(tgt["date"]):
                    bad("A1", f"{iid}: 'as of' {d} but target {it['target_version']} is {fdate(tgt['date'])}")

            # A7 abstention
            case = tgt.get("abstention_case")
            if (g.get("tier") == CBD) != bool(case) and it["task_type"] in ("temporal_mcq", "scenario_short_answer"):
                bad("A7", f"{iid}: gold {g.get('tier')} but abstention case {bool(case)}")
            if g.get("tier") == CBD and tier(tgt):
                bad("A7", f"{iid}: gold CBD on a rated state ({tier(tgt)})")
            if it["format"] == "mcq" and g.get("tier") == CBD and it["options"][g["letter"]] != "Cannot be determined":
                bad("A7", f"{iid}: CBD gold letter shows {it['options'][g['letter']]}")
            if g.get("tier") not in (None, CBD) and g["tier"] != tier(tgt):
                bad("A7", f"{iid}: gold tier {g['tier']} vs timeline {tier(tgt)}")

            tt = it["task_type"]
            if tt == "temporal_scenario_short_answer":                 # A2
                early = hist[vs[0]]
                st = it["stated_tier"]
                if f"was {TITLE[st]}:" not in q:
                    bad("A2", f"{iid}: stated tier {st} not in the stem")
                if g["earlier_correct"] != (st == tier(early)) or g["earlier_tier"] != tier(early) or g["tier"] != tier(tgt):
                    bad("A2", f"{iid}: gold {g} vs earlier {tier(early)}, stated {st}, later {tier(tgt)}")
            if tt == "perturbation_detection":                         # A3
                st = it["statement_tier"]
                if f"rated {TITLE[st]}." not in q:
                    bad("A3", f"{iid}: statement tier {st} not in the statement")
                if (g["verdict"] == "accurate") != (st == tier(tgt)):
                    bad("A3", f"{iid}: verdict {g['verdict']} but stated {st}, real {tier(tgt)}")
            if tt in ("context_misalignment", "context_misalignment_mcq"):   # A4
                cv = it["cited_version"]
                ct = tier(hist[cv])
                m = re.search(r"rates the certainty of the evidence as (\w+(?: low)?) for", q)
                if not m or m.group(1).lower() != ct:
                    bad("A4", f"{iid}: cited tier in passage {m and m.group(1)} vs real {ct} at {cv}")
                if f"per its {cv} update" not in q or f"after the {it['target_version']} update" not in q:
                    bad("A4", f"{iid}: cited/target version not named as expected")
                latest = [h for h in th["history"] if tier(h)][-1]
                if latest["version"] != it["target_version"]:
                    bad("A4", f"{iid}: target {it['target_version']} is not the thread's latest rated state ({latest['version']})")
                if tt == "context_misalignment" and (g["status"] == "current") != (ct == tier(tgt)):
                    bad("A4", f"{iid}: status {g['status']} but cited {ct}, latest {tier(tgt)}")
            if tt == "change_explanation":                              # A5
                pa = hist[vs[0]]
                ch = tier(pa) != tier(tgt)
                if g["changed"] != ch or (ch and g["direction"] != ("up" if TIERS.index(tier(tgt)) > TIERS.index(tier(pa)) else "down")):
                    bad("A5", f"{iid}: changed/direction {g['changed']}/{g['direction']} vs {tier(pa)}->{tier(tgt)}")
                la, lb = levels(pa.get("grade_reason")), levels(tgt.get("grade_reason"))
                for L, v in ((la, vs[0]), (lb, it["target_version"])):
                    if isinstance(L, str):
                        bad("A5", f"{iid}: {v} reason not parsed: {L}")
                if isinstance(la, Counter) and isinstance(lb, Counter) and ch and not la["unnamed domain"] and not lb["unnamed domain"]:
                    want = sorted(k for k in set(la) | set(lb) if la[k] != lb[k])
                    if g.get("domains_changed") != want:
                        bad("A5", f"{iid}: domains_changed {g.get('domains_changed')} vs recomputed {want}")
                elif "domains_changed" in g:
                    bad("A5", f"{iid}: domains_changed given though a version lacks per-domain levels")
            if tt == "event_sorting":                                   # A6
                pts = [hist[v] for v in vs]
                sig = {v: f"certainty rated {TITLE[tier(hist[v])]}; effect estimate {hist[v].get('effect') or hist[v].get('rr') or 'not reported'}" for v in vs}
                mapped = {}
                for lab, txt in it["events"].items():
                    hits = [v for v in vs if sig[v] == txt]
                    if len(hits) != 1:
                        bad("A6", f"{iid}: event {lab} matches {hits}")
                    else:
                        mapped[lab] = hits[0]
                if len(mapped) == len(vs):
                    order = sorted(mapped, key=lambda lab: dates[mapped[lab]])
                    if order != g["order"]:
                        bad("A6", f"{iid}: gold order {g['order']} vs chronological {order}")
            if tt in ("relative_time_mcq", "relative_time_qa"):        # A8
                pa = hist[vs[0]]
                if f"as {TITLE[tier(pa)]}:" not in q:
                    bad("A8", f"{iid}: stated prior tier is not the real {tier(pa)} at {vs[0]}")

            # A9 stems
            q_wo = q
            for lab in list((ctx.get("comparison_labels") or {}).values()) + list((ctx.get("pre_rq_comparison_labels") or {}).values()):
                q_wo = q_wo.replace(lab, " ")                  # the review's own labels may contain abbreviations
            q_wo = re.sub(r"95% CI", " ", q_wo)
            for code in rq_codes:
                if re.search(rf"(?<![\w-]){re.escape(code)}(?![\w-])", q_wo):
                    bad("A9", f"{iid}: raw comparison code {code!r} in the stem")
            if re.search(r"[_-]", it["thread_id"]) and it["thread_id"] in q:     # code-like ids only
                bad("A9", f"{iid}: thread id in the stem")
            if f"'{vt['review']}'" not in q:
                bad("A9", f"{iid}: review title missing or different")
            if re.search("[\u00a0\u00ad\u200b-\u200f\u2028-\u202f\u2060-\u2064\ufeff\x00-\x08\x0b-\x1f\x7f]", q):
                bad("A9", f"{iid}: hidden character")
            # A10 no item across a 'redefined' boundary
            lo, hi = min(dates[v] for v in vs), max(dates[v] for v in vs)
            if any(h.get("comparability") == "redefined" and lo < h["date"] <= hi for h in th["history"]):
                bad("A10", f"{iid}: spans a 'redefined' boundary")

    want = {"rated states": 417, "transitions": 176, "changes": 48, "up": 26, "down": 22, "abstention items": 88, "items": 1409}
    for k, v in want.items():
        if tot[k] != v:
            bad("A11", f"{k}: counted {tot[k]}, reported {v}")
    print("totals:", {k: tot[k] for k in want})
    print("task types:", dict(Counter(i["task_type"] for i in all_items)))
    n = sum(len(v) for v in P.values())
    for k in sorted(P):
        print(f"{k}: {len(P[k])} problem(s)")
        for m in P[k][:12]:
            print("   ", m)
    print(f"TOTAL AUDIT PROBLEMS: {n}")
    return 1 if n else 0


if __name__ == "__main__":
    raise SystemExit(main())
