"""Broken generations: answers that are not an answer at all, but a fault of the generation.

The manuscript (Models and inference) says such a response 'was detected automatically and
generated again, so that a broken generation is not scored as a wrong answer'. This module is the
fixed v2 definition; it is decided before the full-run answers are read.

    degenerate(text) -> None (a real answer, scored as it is) or the reason it is broken

Rules (any one is enough):
  R1 short:     fewer than 40 characters after stripping and no FINAL ANSWER line (the v1 rule,
                run_regrade.is_degenerate, without the second condition; with it, a terse but
                proper answer such as 'REASONING: x. FINAL ANSWER: B' is scored, not asked again)
  R2 fragments: more than 15 non-empty lines and more than 60% of them 2 characters or shorter
                (v1 rule, run_regrade.is_degenerate)
  R3 loop:      one unit of 1 to 8 words repeated back to back: a single word 10 or more
                times, a unit of 2 to 8 words 8 or more times; e.g. pilot 1's
                'The The The ...' from Qwen via DeepInfra (fixed by excluding that provider)
R2 is the v1 rule unchanged; R1 is the v1 rule narrowed as above; R3 is new. R3 compares
words case-insensitively and ignores punctuation stuck to them. A model that answers wrongly but
properly is never caught: the check looks only at the form of the text, never at its content.
"""
import re

from scoring_v2 import final_answer

MIN_CHARS = 40
FRAG_LINES, FRAG_SHARE = 15, 0.6
LOOP_MAX_UNIT = 8
LOOP_MIN_REPEATS = {1: 10}          # a single word: 10 repeats; longer units: 8
LOOP_DEFAULT_REPEATS = 8

_word = re.compile(r"\S+")
_strip = re.compile(r"^\W+|\W+$")


def _loop(text):
    w = [_strip.sub("", x).lower() for x in _word.findall(text)]
    w = [x for x in w if x]
    n = len(w)
    for size in range(1, LOOP_MAX_UNIT + 1):
        need = LOOP_MIN_REPEATS.get(size, LOOP_DEFAULT_REPEATS)
        i = 0
        while i + size <= n:
            unit = w[i:i + size]
            j = i + size
            while j + size <= n and w[j:j + size] == unit:
                j += size
            reps = (j - i) // size
            if reps >= need:
                return f"R3 loop: '{' '.join(unit)}' x{reps}"
            i += 1
    return None


def degenerate(text):
    t = (text or "").strip()
    if len(t) < MIN_CHARS and final_answer(t) is None:
        return f"R1 short: {len(t)} characters"
    lines = [l for l in t.split("\n") if l.strip()]
    if len(lines) > FRAG_LINES and sum(len(l.strip()) <= 2 for l in lines) / len(lines) > FRAG_SHARE:
        return f"R2 fragments: {len(lines)} lines, mostly 2 characters or shorter"
    return _loop(t)
