"""T1.2: the v2 item generator, one file for every review (design D1-D6, D12; fixes S1, S7, S8,
S11, S12, S14, S17).

Reads data/<review>/value-timelines.json, review_context.json and eic_construction_data.json and
writes data/<review>/items_v2.json. Every fact in an item is read from those files; nothing is
typed by hand or written by a model. Every item stores a structured `gold`, so scoring never
parses the human-readable `answer` text.

Formats and their final-answer forms (the instruction is part of the question):
  mcq        a letter; options are the four tiers plus "Cannot be determined"
  tier       one tier, or "cannot be determined"
  two_part   EARLIER: correct|incorrect; LATER: <tier>
  change     CHANGED: yes|no; NEW TIER: <tier>; DOMAINS: <domains whose downgrade changed>|none
  check      VERDICT: accurate|inaccurate; TIER: <correct tier>
  stale      STATUS: current|stale; TIER: <up-to-date tier>
  order      labels in chronological order

Design rules enforced here (the validator re-checks them independently):
  - gold is a function of the published states alone (D1);
  - "Cannot be determined" is an option in every tier MCQ (D2);
  - correct MCQ positions are balanced exactly within each task type (S8);
  - statement checks are 50/50 accurate/altered, stale claims 50/50 current/stale (D3);
  - changed and unchanged transitions share one wording, and no stem contains a target-version
    value (S7, S14);
  - relative-time offsets land inside [target date, next version date) (S11);
  - change items only on adjacent versions, never across a `redefined` boundary (S17, D12);
  - each unit is asked in one format only, formats alternating across the review; each transition
    gets a Change Explanation item plus either a relative-time or a two-part item, alternating.

Usage: python generate_items.py [review_id ...]   (default: every review under data/)
"""
import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import date, timedelta

import paths

GENERATOR_VERSION = "lesbench-v2-items-1"
TIERS = ("very low", "low", "moderate", "high")
CBD = "Cannot be determined"
DOMAINS = ("risk of bias", "inconsistency", "indirectness", "imprecision", "publication bias")
UNNAMED = "unnamed domain"
NUM = {"one": 1, "two": 2, "three": 3}
LETTERS = "ABCDE"
CATEGORY = {
    "temporal_mcq": "state_lookup", "scenario_short_answer": "state_lookup",
    "relative_time_mcq": "state_lookup", "relative_time_qa": "state_lookup",
    "temporal_scenario_short_answer": "change_detection", "event_sorting": "change_detection",
    "change_explanation": "change_explanation",
    "perturbation_detection": "stale_claim_verification",
    "context_misalignment": "stale_claim_verification",
    "context_misalignment_mcq": "stale_claim_verification",
}
SAME_FINDING = ("It is the same finding, tracked by the review across these versions (one Summary of "
                "Findings row for this comparison and outcome).")
FORMAT_INSTR = {
    "mcq": "Answer with the letter of one option.",
    "tier": "Answer with one GRADE certainty tier (High, Moderate, Low or Very low), or say that it "
            "cannot be determined.",
    # Tier fields name the four tiers (the pilot showed placeholder echoes such as 'TIER: <the correct
    # tier>' and 'TIER: 1'). NEW TIER is asked for also when the rating did not change (the pilot
    # showed 'NEW TIER: none' for unchanged ratings under the earlier 'If it changed, give the new
    # tier' wording, a fair reading of that wording).
    "two_part": "Give your final answer in the form: EARLIER: correct or incorrect; LATER: <the tier "
                "in the later version: High, Moderate, Low or Very low>.",
    # CHANGED and DOMAINS defined by the tier, and 'current' by the cited tier (the full run of
    # 2026-11-26 showed models reading 'changed' as 'the reasons for downgrading changed' and 'stale'
    # as 'a newer version exists', with the facts right; prompt version 4)
    "change": "Give your final answer in the form: CHANGED: yes or no (yes only if the certainty tier "
              "differs between the two versions; a change in the reasons for downgrading alone is no); "
              "NEW TIER: <the tier in the later version, also if it did not change: High, Moderate, Low "
              "or Very low>; DOMAINS: <the GRADE domain(s) responsible for the change in tier, or none if "
              "the tier did not change>.",
    "check": "Give your final answer in the form: VERDICT: accurate or inaccurate; TIER: <the "
             "correct tier for that version: High, Moderate, Low or Very low>.",
    "stale": "Give your final answer in the form: STATUS: current or stale (current if the cited tier "
             "is still the review's tier in its latest version, even though the review has been updated "
             "since; stale if the tier has changed); TIER: <the up-to-date tier: High, Moderate, Low or "
             "Very low>.",
    "order": "Give the labels in chronological order, earliest first, separated by commas.",
}


# ------------------------------------------------------------------------------------- helpers
def d(s):
    return date.fromisoformat(s)


def fmt_date(s):
    x = d(s)
    return f"{x.day} {x.strftime('%B %Y')}"


def title(tier):
    return {"very low": "Very low", "low": "Low", "moderate": "Moderate", "high": "High"}[tier]


def tier_of(p):
    if p.get("certainty_stated") is False or not p.get("certainty"):
        return None
    t = p["certainty"].strip().lower()
    return t if t in TIERS else None


def parse_domains(reason):
    """Per-domain downgrade levels from a restated SoF footnote, or None if not given per domain.
    A level the review gives without naming its domain is kept under UNNAMED, so the levels still
    add up to the tier; reasons are then not scored for that transition."""
    if not reason or "not given per domain" in reason:
        return None
    levels = {k: 0 for k in DOMAINS + (UNNAMED,)}
    for n, dom in re.findall(r"Downgraded (one|two|three) levels? (?:for|due to) ([a-z ]+?)\.", reason + "."):
        dom = dom.strip()
        if dom not in levels:
            raise ValueError(f"unknown domain {dom!r} in {reason!r}")
        levels[dom] += NUM[n]
    return levels


def add_months(x, m):
    y, mo = divmod(x.month - 1 + m, 12)
    yy, mm = x.year + y, mo + 1
    last = [31, 29 if yy % 4 == 0 and (yy % 100 or yy % 400 == 0) else 28, 31, 30, 31, 30, 31, 31,
            30, 31, 30, 31][mm - 1]
    return date(yy, mm, min(x.day, last))


def offset_phrase(start, lo, hi):
    """A whole-month offset from `start` that lands in [lo, hi); days if no month boundary fits."""
    for m in range(1, 600):
        x = add_months(start, m)
        if x >= lo:
            if hi is None or x < hi:
                y, mm = divmod(m, 12)
                parts = []
                if y:
                    parts.append("1 year" if y == 1 else f"{y} years")
                if mm:
                    parts.append("1 month" if mm == 1 else f"{mm} months")
                return " and ".join(parts), x
            break
    days = (lo - start).days + max(1, ((hi - lo).days // 2) if hi else 15)
    return f"{days} days", start + timedelta(days=days)


class Balancer:
    """Deterministic, exactly balanced assignment of a label to successive items of one kind."""

    def __init__(self, values):
        self.values, self.n = list(values), Counter()

    def next(self, kind):
        v = self.values[self.n[kind] % len(self.values)]
        self.n[kind] += 1
        return v


# ------------------------------------------------------------------------------------ the review
class Review:
    def __init__(self, rid):
        self.rid = rid
        base = os.path.join(paths.DATA_DIR, rid)
        with open(os.path.join(base, "value-timelines.json"), encoding="utf-8") as f:
            self.vt = json.load(f)
        with open(os.path.join(base, "review_context.json"), encoding="utf-8") as f:
            self.ctx = json.load(f)
        with open(os.path.join(base, "eic_construction_data.json"), encoding="utf-8") as f:
            self.hops = {(h["thread_id"], h["target_version"]) for h in json.load(f)["hops"]}
        self.dates = self.vt["pub_version_dates"]
        # Decision O7: a version republished without a new search or new trials (identical tiers)
        # is a state but not a hop end; transitions and adjacency skip it.
        self.republications = set(self.vt.get("republications", []))
        self.order = [v for v in sorted(self.dates, key=lambda v: self.dates[v]) if v not in self.republications]
        self.name = self.vt["review"]

    def next_version(self, v):
        i = self.order.index(v)
        return self.order[i + 1] if i + 1 < len(self.order) else None

    def path_comparability(self, thread, versions):
        """'scope_changed' if any transition between the first and last of `versions` changed scope,
        'same' otherwise; None for single-version items."""
        vs = sorted(set(versions), key=lambda v: self.dates[v])
        if len(vs) < 2:
            return None
        lo, hi = self.dates[vs[0]], self.dates[vs[-1]]
        labels = {h.get("comparability") for h in thread["history"] if lo < self.dates[h["version"]] <= hi}
        return "scope_changed" if "scope_changed" in labels else "same"

    def describe(self, thread, p, population=True):
        """Visible identity of one row: comparison, outcome and (if recorded) population."""
        rq = thread.get("rq")
        if p.get("pre_rq_structure") and rq in self.ctx.get("pre_rq_comparison_labels", {}):
            comp = self.ctx["pre_rq_comparison_labels"][rq]
        else:
            comp = self.ctx.get("comparison_labels", {}).get(rq) or thread.get("rq_label") or rq
        s = f"{comp}; outcome: {thread['outcome']}"
        scope = p.get("population_scope")
        if scope and population:
            s += f"; population: {self.ctx.get('population_scope_labels', {}).get(scope, scope)}"
        return s


# ---------------------------------------------------------------------------------- the builder
class Builder:
    def __init__(self, rv):
        self.rv = rv
        self.items = []
        self.pos = Balancer(range(5))      # MCQ correct position, per task type (5 options)
        self.alt = Balancer(range(2))      # format alternation / 50-50 balancing, per kind
        self.wrong = Balancer(range(3))    # which wrong tier, per kind

    def add(self, tt, thread, target_v, versions, question, fmt, gold, answer, extra=None):
        if (thread["thread_id"], target_v) not in self.rv.hops:
            raise SystemExit(f"{self.rv.rid}: no hop for {thread['thread_id']}@{target_v} ({tt})")
        vs = sorted(set(versions), key=lambda v: self.rv.dates[v])
        # tiers the item itself shows (earlier versions); an answer may mention them alongside the
        # gold tier, e.g. 'moved from Moderate to Low'
        hist = {h["version"]: h for h in thread["history"]}
        gold = dict(gold, allowed_tiers=sorted({tier_of(hist[v]) for v in vs
                                                if v != target_v and v in hist and tier_of(hist[v])}))
        item = {
            "id": f"{tt}:{thread['thread_id']}:{'-'.join(vs)}",
            "review_id": self.rv.rid, "task_type": tt, "category": CATEGORY[tt], "format": fmt,
            "thread_id": thread["thread_id"], "target_version": target_v,
            "grounding": {"source": "value-timelines.json", "versions": vs,
                          "dates": [self.rv.dates[v] for v in vs]},
            "question": question.rstrip() + "\n\n" + FORMAT_INSTR[fmt],
            "gold": gold, "answer": answer, "scored": True, "generator": GENERATOR_VERSION,
            "comparability": self.rv.path_comparability(thread, vs),
        }
        if extra:
            item.update(extra)
        self.items.append(item)

    def tier_options(self, tt, correct):
        """Four tiers + CBD, correct one at a balanced position; others in a fixed order."""
        k = self.pos.next(tt)
        others = [t for t in list(TIERS) + [CBD.lower()] if t != correct]
        opts = others[:k] + [correct] + others[k:]
        return {LETTERS[i]: (CBD if o == CBD.lower() else title(o)) for i, o in enumerate(opts)}, k

    # ---- State Lookup -------------------------------------------------------------------
    def state_lookup(self, th, p):
        """One State Lookup item, or, for a confirmed abstention case (no SoF row at that version),
        an Abstention item with the SAME wording and gold 'cannot be determined' (D1, D2)."""
        case = p.get("abstention_case")
        t = "cannot be determined" if case else tier_of(p)
        shown = CBD if case else title(t)
        extra = {"category": "abstention", "abstention_kind": case["kind"],
                 "abstention_note": case["note"]} if case else {}
        why = (f"the {p['version']} update has no Summary of Findings row for this outcome" if case
               else f"per the {p['version']} update of {fmt_date(p['date'])}")
        desc = self.rv.describe(th, p)
        if self.alt.next("abstention" if case else "lookup") == 0:
            opts, k = self.tier_options("temporal_mcq", t)
            q = (f"As of {fmt_date(p['date'])}, what was the GRADE certainty of the evidence in the "
                 f"Cochrane review '{self.rv.name}' for this comparison and outcome?\n{desc}\n\nOptions: "
                 + "  ".join(f"{L}: {v}" for L, v in opts.items()))
            self.add("temporal_mcq", th, p["version"], [p["version"]], q, "mcq",
                     {"letter": LETTERS[k], "tier": t}, f"{LETTERS[k]} ({shown}); {why}.",
                     {"options": opts, "answer_index": k, **extra})
        else:
            q = (f"A clinician is writing patient information shortly after {fmt_date(p['date'])} and "
                 f"needs the GRADE certainty rating published at that time in the Cochrane review "
                 f"'{self.rv.name}' for this comparison and outcome:\n{desc}\n\nWhich certainty rating "
                 f"should the clinician cite?")
            self.add("scenario_short_answer", th, p["version"], [p["version"]], q, "tier",
                     {"tier": t}, f"{shown}; {why}.", extra)

    def relative_time(self, th, p, q_):
        tp, tq = tier_of(p), tier_of(q_)
        nxt = self.rv.next_version(q_["version"])
        phrase, landing = offset_phrase(d(p["date"]), d(q_["date"]),
                                        d(self.rv.dates[nxt]) if nxt else None)
        desc = self.rv.describe(th, p)
        stem = (f"On {fmt_date(p['date'])}, the Cochrane review '{self.rv.name}' rated the certainty of "
                f"the evidence for this comparison and outcome as {title(tp)}:\n{desc}\n\n"
                f"What was the most recently published certainty rating {phrase} later?")
        extra = {"relative_offset": phrase, "landing_date": landing.isoformat()}
        if self.alt.next("relative") == 0:
            opts, k = self.tier_options("relative_time_mcq", tq)
            stem += "\n\nOptions: " + "  ".join(f"{L}: {v}" for L, v in opts.items())
            extra.update({"options": opts, "answer_index": k})
            self.add("relative_time_mcq", th, q_["version"], [p["version"], q_["version"]], stem, "mcq",
                     {"letter": LETTERS[k], "tier": tq}, f"{LETTERS[k]} ({title(tq)}), per {q_['version']}.", extra)
        else:
            self.add("relative_time_qa", th, q_["version"], [p["version"], q_["version"]], stem, "tier",
                     {"tier": tq}, f"{title(tq)}, per the {q_['version']} update of {fmt_date(q_['date'])}.", extra)

    # ---- Change Detection ---------------------------------------------------------------
    def two_part(self, th, p, q_):
        tp, tq = tier_of(p), tier_of(q_)
        stated_correct = self.alt.next("two_part") == 0
        stated = tp if stated_correct else [t for t in TIERS if t != tp][self.wrong.next("two_part")]
        q = (f"A trainer shows a class two versions of the Cochrane review '{self.rv.name}': the "
             f"{p['version']} update of {fmt_date(p['date'])} and the {q_['version']} update of "
             f"{fmt_date(q_['date'])}. A student says that, in the earlier version, the certainty of the "
             f"evidence for this comparison and outcome was {title(stated)}:\n{self.rv.describe(th, p)}\n\n"
             f"Was the student right about the earlier version, and what was the certainty in the later "
             f"version?")
        self.add("temporal_scenario_short_answer", th, q_["version"], [p["version"], q_["version"]], q,
                 "two_part", {"earlier_correct": stated_correct, "tier": tq, "earlier_tier": tp},
                 f"EARLIER: {'correct' if stated_correct else 'incorrect'} (it was {title(tp)}); "
                 f"LATER: {title(tq)}.", {"stated_tier": stated})

    def ordering(self, th, pts):
        if len(pts) < 3:
            return
        if len(pts) > 4:
            idx = sorted({round(i * (len(pts) - 1) / 3) for i in range(4)})
            pts = [pts[i] for i in idx]
        labels = [f"e{i + 1}" for i in range(len(pts))]
        # deterministic shuffle that never leaves the chronological order intact
        perm = list(range(len(pts)))
        rot = 1 + self.alt.next("ordering") % (len(pts) - 1)
        perm = perm[rot:] + perm[:rot]
        events = {labels[j]: f"certainty rated {title(tier_of(pts[i]))}; effect estimate "
                             f"{pts[i].get('effect') or pts[i].get('rr') or 'not reported'}"
                  for j, i in enumerate(perm)}
        gold_order = [labels[perm.index(i)] for i in range(len(pts))]
        if len(set(events.values())) < len(events):
            return  # two indistinguishable events: no single correct order
        scopes = {p.get("population_scope") for p in pts}
        note = "\n(The review's population for this comparison changed across these versions.)" \
            if len(scopes) > 1 else ""
        q = (f"These are states of one finding of the Cochrane review '{self.rv.name}', taken from "
             f"different versions of the review:\n{self.rv.describe(th, pts[-1], population=False)}{note}\n\n"
             + "\n".join(f"{k}: {v}" for k, v in events.items())
             + "\n\nPut them in the order in which the review published them.")
        self.add("event_sorting", th, pts[-1]["version"], [p["version"] for p in pts], q, "order",
                 {"order": gold_order}, ", ".join(gold_order), {"events": events})

    # ---- Change Explanation -------------------------------------------------------------
    def change(self, th, p, q_):
        tp, tq = tier_of(p), tier_of(q_)
        dp, dq = parse_domains(p.get("grade_reason")), parse_domains(q_.get("grade_reason"))
        changed = tp != tq
        gold = {"changed": changed, "tier": tq,
                "direction": None if not changed else ("up" if TIERS.index(tq) > TIERS.index(tp) else "down")}
        if changed and dp and dq and not (dp[UNNAMED] or dq[UNNAMED]):
            gold["domains_changed"] = sorted(k for k in DOMAINS if dp[k] != dq[k])
        q = (f"Did the GRADE certainty of the evidence for this comparison and outcome change between "
             f"the {p['version']} update ({fmt_date(p['date'])}) and the {q_['version']} update "
             f"({fmt_date(q_['date'])}) of the Cochrane review '{self.rv.name}'? Give the tier in the "
             f"later version (also if it did not change) and, if it changed, the GRADE domain(s) "
             f"responsible.\n{self.rv.describe(th, p)}")
        if q_.get("comparability") == "scope_changed":
            q += f"\nNote: {q_['comparability_note']}. {SAME_FINDING}"
        self.add("change_explanation", th, q_["version"], [p["version"], q_["version"]], q, "change", gold,
                 f"CHANGED: {'yes' if changed else 'no'}; NEW TIER: {title(tq)}; DOMAINS: "
                 f"{', '.join(gold.get('domains_changed') or []) or ('none' if not changed else 'not stated per domain')}.")

    # ---- Stale-Claim Verification -------------------------------------------------------
    def statement(self, th, p):
        """Statement check. The statement names the version and a tier only: the version's effect
        estimate and study count are never shown, because under EIC they would hand the model the
        re-pooled estimate that only EIC+EG is meant to receive (same reason as S14)."""
        t = tier_of(p)
        accurate = self.alt.next("check") == 0
        shown = t if accurate else [x for x in TIERS if x != t][self.wrong.next("check")]
        stmt = (f"In the {p['version']} update ({fmt_date(p['date'])}) of the Cochrane review "
                f"'{self.rv.name}', the certainty of the evidence for this comparison and outcome was "
                f"rated {title(shown)}.")
        q = f"Is this statement accurate?\n{self.rv.describe(th, p)}\n\n\"{stmt}\""
        self.add("perturbation_detection", th, p["version"], [p["version"]], q, "check",
                 {"verdict": "accurate" if accurate else "inaccurate", "tier": t},
                 f"VERDICT: {'accurate' if accurate else 'inaccurate'}; TIER: {title(t)}.",
                 {"statement_tier": shown, "is_perturbed": not accurate})

    def stale_claim(self, th, p, latest, want_current):
        t_latest = tier_of(latest)
        q = (f"This passage is cited today, after the {latest['version']} update "
             f"({fmt_date(latest['date'])}) of the Cochrane review '{self.rv.name}':\n\"The Cochrane review "
             f"rates the certainty of the evidence as {title(tier_of(p))} for this comparison and outcome "
             f"({self.rv.describe(th, p)}), per its {p['version']} update.\"\n\nIs the cited certainty "
             f"rating still current, and what is the up-to-date rating?")
        lo, hi = self.rv.dates[p["version"]], self.rv.dates[latest["version"]]
        notes = [h["comparability_note"].rstrip(".") for h in sorted(th["history"], key=lambda h: self.rv.dates[h["version"]])
                 if lo < self.rv.dates[h["version"]] <= hi and h.get("comparability") == "scope_changed"
                 and h.get("comparability_note")]
        if notes:   # the same-finding note of Change Explanation, for every scope change in between
            q = q.replace("\n\nIs the cited certainty", "\n" + "".join(f"Note: {n}. " for n in notes)
                          + SAME_FINDING + "\n\nIs the cited certainty")
        current = tier_of(p) == t_latest
        assert current == want_current
        if self.alt.next("stale_fmt") == 0:
            opts, k = self.tier_options("context_misalignment_mcq", t_latest)
            q2 = q.replace("Is the cited certainty rating still current, and what is the up-to-date rating?",
                           "What is the up-to-date certainty rating?") + "\n\nOptions: " + \
                "  ".join(f"{L}: {v}" for L, v in opts.items())
            self.add("context_misalignment_mcq", th, latest["version"], [p["version"], latest["version"]], q2,
                     "mcq", {"letter": LETTERS[k], "tier": t_latest},
                     f"{LETTERS[k]} ({title(t_latest)}).", {"options": opts, "answer_index": k,
                                                            "cited_version": p["version"]})
        else:
            self.add("context_misalignment", th, latest["version"], [p["version"], latest["version"]], q,
                     "stale", {"status": "current" if current else "stale", "tier": t_latest},
                     f"STATUS: {'current' if current else 'stale'}; TIER: {title(t_latest)}.",
                     {"cited_version": p["version"]})

    # ---- run ----------------------------------------------------------------------------
    def build(self):
        stale_pool = []
        for th in self.rv.vt["threads"]:
            hist = sorted(th["history"], key=lambda h: self.rv.dates[h["version"]])
            stated = [h for h in hist if tier_of(h)]
            for p in stated:
                self.state_lookup(th, p)
            for p in hist:
                if p.get("abstention_case"):
                    self.state_lookup(th, p)
            hist = [h for h in hist if h["version"] not in self.rv.republications]
            stated_states = stated
            stated = [h for h in stated if h["version"] not in self.rv.republications]
            for p, q_ in zip(hist, hist[1:]):
                if not (tier_of(p) and tier_of(q_)) or q_.get("comparability") == "redefined":
                    continue
                # each transition: Change Explanation always; relative time OR two-part, alternating
                if self.alt.next("transition") == 0:
                    self.relative_time(th, p, q_)
                else:
                    self.two_part(th, p, q_)
                self.change(th, p, q_)
            self.ordering(th, stated)
            for p in stated_states:
                self.statement(th, p)
            # stale claims: only threads whose last stated version is the review's last version
            if stated and stated[-1]["version"] == self.rv.order[-1]:
                latest = stated[-1]
                for p in stated_states[:-1]:
                    stale_pool.append((th, p, latest, tier_of(p) == tier_of(latest)))
        # 50/50 current/stale: keep all of the rarer kind, an evenly spread subset of the other
        cur = [x for x in stale_pool if x[3]]
        sta = [x for x in stale_pool if not x[3]]
        n = min(len(cur), len(sta))
        def spread(xs, k):
            return [xs[round(i * (len(xs) - 1) / max(1, k - 1))] for i in range(k)] if k else []
        for th, p, latest, c in spread(cur, n) + spread(sta, n):
            self.stale_claim(th, p, latest, c)
        return self.items


def main(rids):
    summary = {}
    for rid in rids:
        rv = Review(rid)
        items = Builder(rv).build()
        ids = Counter(i["id"] for i in items)
        dup = [k for k, c in ids.items() if c > 1]
        if dup:
            raise SystemExit(f"{rid}: duplicate item ids {dup[:5]}")
        out = {"review_id": rid, "generator": GENERATOR_VERSION, "count": len(items), "items": items}
        with open(os.path.join(paths.DATA_DIR, rid, "items_v2.json"), "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, ensure_ascii=False)
            f.write("\n")
        summary[rid] = items
        print(rid, len(items), dict(sorted(Counter(i["category"] for i in items).items())))
    allit = [i for v in summary.values() for i in v]
    print("total", len(allit), dict(sorted(Counter(i["category"] for i in allit).items())))


if __name__ == "__main__":
    args = sys.argv[1:] or sorted(x for x in os.listdir(paths.DATA_DIR)
                                  if os.path.isfile(os.path.join(paths.DATA_DIR, x, "value-timelines.json")))
    main(args)
