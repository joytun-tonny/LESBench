# -*- coding: utf-8 -*-
"""Domain votes for ReGRADE: three LLMs judge one GRADE domain; a level is used
only when at least two agree.
"""
import json
import re

SYSTEM_FRAME = """You are assessing one domain of the GRADE framework for the certainty of a body of evidence on a single clinical outcome. GRADE has five domains that can lower certainty below the body's starting point (High for a body of randomised trials) - risk of bias, inconsistency, indirectness, imprecision, and publication bias - and three that can raise it for non-randomised evidence (large effect, dose-response gradient, plausible confounding that would reduce the observed effect). You are being asked about exactly one domain below. Judge only that domain, using only the evidence given. If the evidence doesn't let you judge it, say so - do not guess to fill in an answer.

Output ONLY a JSON object: {"level": 0, "justification": "<one or two sentences, must cite which evidence you used>", "cannot_determine": false}
"level" must be 0, -1, or -2 (use -2 only when the concern is serious enough to affect two levels, not merely present). Set "cannot_determine": true instead of guessing if the evidence doesn't support a judgment, and still give "level": 0 as a placeholder in that case."""

DOMAIN_PROMPTS = {
    "risk of bias": """Using the evidence given below - the prior GRADE reasoning for this outcome (if any), and the text of any newly added studies - judge how many levels, if any, this body of evidence should be downgraded for risk of bias. Read any newly added studies' own Methods sections for description of randomization, allocation concealment, blinding, or incomplete/selective outcome reporting, and weigh that against what the prior reasoning (if any) said about risk of bias in the existing evidence base. If the given text is a citation only, or does not describe study conduct well enough to judge this, say so (cannot_determine) rather than guessing.""",
    "inconsistency": """Across the studies contributing to this outcome, judge whether their results are consistent enough that pooling them is appropriate, and whether any inconsistency is explained (e.g. by a pre-specified subgroup difference) or unexplained. Consider the point estimates' direction and overlap, not a single statistic in isolation - a high measure of statistical heterogeneity driven by studies that agree on direction and clinical conclusion is a different situation from one driven by studies that disagree on whether the intervention helps or harms. State which situation you believe this is and why.""",
    "indirectness": """Judge whether the population, intervention, comparator, or outcome actually studied matches what the review question is asking about. Consider: is the population different in a way that could change the effect (age, severity, setting)? Is the outcome measured a proxy for what matters to patients, rather than the outcome itself? Is the comparator used in the studies representative of the comparator the review question asks about? Only flag a mismatch that plausibly changes the direction or size of the effect, not any difference at all.""",
    "publication bias": """Judge whether there is a plausible reason that studies relevant to this question, or their results, are more likely to be missing from the evidence than present - for example: are the available studies predominantly small and industry-funded with a narrow range of findings? Are there registered trials relevant to this question with no results reported? If there are too few studies to make this judgment at all (as a rough guide, GRADE guidance treats bodies with very few studies as usually unable to support this judgment), say cannot_determine: true rather than guessing from absence of evidence.""",
    "imprecision": """The deterministic step has already determined that the confidence interval crosses a threshold of clinical importance (either the null, or a stated minimal important difference) - OR could not compute the crossing at all (see the note below, if given - in that case judge imprecision from the raw evidence directly: total events/participants and whether the interval is narrow or wide). Given the width of the interval and what it includes, judge whether this merits a one-level or two-level downgrade, or none. A CI that includes both substantial benefit and substantial harm merits two levels; one that merely crosses the threshold by a narrow margin merits one; a narrow CI entirely on one side merits none.""",
}


def build_domain_prompt(domain, review_id, thread_id, target_version, state_summary):
    """state_summary: the human-readable evidence block the runner builds (prior state if any,
    target evidence, which domains are already resolved and how) - the SAME block regardless of
    domain, per the prompt file's own instruction that this call never sees the review's
    identity or the target tier.
    """
    body = DOMAIN_PROMPTS[domain]
    return (f"{SYSTEM_FRAME}\n\nDomain to judge: {domain}\n\n{body}\n\n"
            f"===== EVIDENCE =====\n{state_summary}\n\n"
            f"Respond with ONLY the JSON object described above.")


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_m11_response(text):
    """Returns (level_or_None, cannot_determine, raw) - None level means unparseable, treated the
    same as cannot_determine (never guessed).
    """
    m = _JSON_RE.search(text or "")
    if not m:
        return None, True, text
    try:
        d = json.loads(m.group(0))
    except (json.JSONDecodeError, TypeError):
        return None, True, text
    cd = bool(d.get("cannot_determine"))
    lvl = d.get("level")
    if lvl not in (0, -1, -2):
        return None, True, text
    return abs(int(lvl)), cd, text


def majority_vote(levels):
    """levels: list of 3 (level_or_None). Returns resolved_level_or_None. A None entry or a genuine
    3-way split (no value appearing >=2 times) leaves the domain unresolved.
    """
    clean = [l for l in levels if l is not None]
    if len(clean) < 2:
        return None
    from collections import Counter
    c = Counter(clean)
    top, n = c.most_common(1)[0]
    return top if n >= 2 else None


def judge_domains(review_id, thread_id, target_version, domains, state_summary, call_fns):
    """domains: list of domain names needing M11'."""
    resolved, raw_votes = {}, {}
    for domain in domains:
        prompt = build_domain_prompt(domain, review_id, thread_id, target_version, state_summary)
        votes = {}
        for label, call_fn in call_fns.items():
            text, usage = call_fn(prompt)
            lvl, cd, raw = parse_m11_response(text)
            votes[label] = {"level": lvl, "cannot_determine": cd, "raw": raw, "usage": usage}
        raw_votes[domain] = votes
        resolved[domain] = majority_vote([v["level"] for v in votes.values()])
    return resolved, raw_votes
