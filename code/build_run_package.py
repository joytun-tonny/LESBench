"""Builds the self-contained run package LESBench-v2/laptop_run/ (Parametric and Gold Context).

    python build_run_package.py                                  # Parametric and Gold Context
    python build_run_package.py --settings parametric gold eic   # also EIC (only once the trial texts are in)
    python build_run_package.py --settings ... --out DIR         # a test build elsewhere

The package needs only Python 3.8+ (standard library; no pip install). Everything a run needs is
frozen into it: the prompts (generated here by run_v2.build_prompt from the v2 data), the items with
their gold (for scoring), the pilot list, the model configuration, byte-identical copies of the
scorer (scoring_v2.py, scoring_v1.py), and MANIFEST.json with the sha256 of every file. run.py and
score.py refuse to start if any file differs from the MANIFEST.

Refuses to overwrite a package whose runs/ folder already holds answers.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import paths
import run_v2 as R

CODE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(CODE, "package_src")
PKG = os.path.join(os.path.dirname(paths.DATA_DIR), "laptop_run")
NAMES = {"parametric": "Parametric", "gold": "Gold Context", "eic": "EIC", "eic_eg": "EIC+EG"}
# expected cost per package (from real usage: the Parametric/Gold run; EIC from its prompt sizes and
# the Gold run's characters per token and answer lengths)
COST = {("parametric", "gold"): "The first full run cost USD 13.47 (the pilot gives the exact figure first).",
        ("eic",): "Expected cost about USD 19-25 (the prompts hold trial excerpts and are about 6 times longer\n"
                  "than Gold Context's; the pilot prints the exact projection before you start the full run).",
        ("eic_eg",): "Expected cost about USD 20-27 (the prompts hold trial excerpts and the estimated GRADE state,\n"
                     "about 7 times longer than Gold Context's; the pilot prints the exact projection first)."}
NOTE = {("eic",): "\nThis is a separate folder from the Parametric/Gold package (`laptop_run`): keep that folder and\n"
                  "its `runs` as they are, and do not copy its `runs` into this one. Parametric and Gold Context are\n"
                  "complete and are not asked again.\n",
        ("eic_eg",): "\nThis is a separate folder from the other packages (`laptop_run`, `laptop_eic`, `laptop_votes`):\n"
                     "keep those folders and their `runs` as they are, and do not copy any `runs` into this one.\n"
                     "Parametric, Gold Context and EIC are run by their own packages and are not asked here.\n"}


def sha256(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def write_json(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
        f.write("\n")


def main():
    import argparse
    global PKG
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="+", default=["parametric", "gold"], choices=list(R.INTRO))
    ap.add_argument("--out", default=PKG)
    a = ap.parse_args()
    PKG = os.path.abspath(a.out)
    settings = [s for s in R.INTRO if s in a.settings]      # fixed order
    runs = os.path.join(PKG, "runs")
    if os.path.isdir(runs) and any(fn.endswith(".jsonl") for _, _, fs in os.walk(runs) for fn in fs):
        sys.exit(f"{runs} already holds answers; refusing to rebuild over them. Move them away first.")
    if os.path.isdir(PKG):
        shutil.rmtree(PKG)
    os.makedirs(PKG)

    items, item_files = R.load_items()
    uids = [R.uid(it) for it in items]
    if len(set(uids)) != len(uids):
        sys.exit("item keys are not unique")
    write_json(os.path.join(PKG, "data", "items.json"),
               {"source_files_sha256": item_files, "count": len(items), "items": [dict(it, uid=R.uid(it)) for it in items]})
    write_json(os.path.join(PKG, "data", "pilot_uids.json"), [R.uid(it) for it in R.pilot_items(items)])

    for s in settings:
        p = os.path.join(PKG, "prompts", f"{s}.jsonl")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            for it in items:
                if not R.in_setting(it, s):
                    continue
                pr = R.build_prompt(it, s)
                f.write(json.dumps({"item_uid": R.uid(it), "setting": s, "prompt": pr,
                                    "prompt_sha256": hashlib.sha256(pr.encode("utf-8")).hexdigest()}, ensure_ascii=False) + "\n")

    cfg = {"prompt_version": R.PROMPT_VERSION, "templates_sha256": R.template_digest(), "runs": 3,
           "settings": settings,
           "max_tokens": R.MAX_TOKENS, "timeout_s": 180, "max_transient_retries": 8,
           "models": {k: {"id": v[0], "extra_body": v[1], "temperature": 0 if v[2] else None,
                          "price_per_m": list(R.PRICE_PER_M[k])} for k, v in R.MODELS.items()}}
    write_json(os.path.join(PKG, "config.json"), cfg)

    for fn in ("run.py", "score.py", "run_pilot.bat", "run_full.bat", "api_keys.local.json.example"):
        shutil.copyfile(os.path.join(SRC, fn), os.path.join(PKG, fn))
    # README: what this package runs (settings, item and answer counts, expected cost)
    n_in = {s: sum(R.in_setting(it, s) for it in items) for s in settings}
    names = [NAMES[s] for s in settings]
    title = " and ".join(names) if len(names) <= 2 else ", ".join(names[:-1]) + " and " + names[-1]
    what = ", ".join(f"{NAMES[s]} on {n_in[s]:,} items" for s in settings)
    answers = sum(n_in.values()) * len(R.MODELS) * 3
    cost = COST.get(tuple(settings), "The pilot prints the expected cost of the full run before you start it.")
    note = NOTE.get(tuple(settings), "")
    readme = open(os.path.join(SRC, "README.md"), encoding="utf-8").read()
    for k, v in (("TITLE", title), ("WHAT", what), ("ANSWERS", f"{answers:,}"), ("COST", cost), ("NOTE", note)):
        readme = readme.replace("{{" + k + "}}", v)
    if "{{" in readme:
        sys.exit("README template: a placeholder is left")
    open(os.path.join(PKG, "README.md"), "w", encoding="utf-8", newline="\n").write(readme)
    for fn in ("scoring_v2.py", "scoring_v1.py", "degenerate.py"):
        shutil.copyfile(os.path.join(CODE, fn), os.path.join(PKG, fn))

    files = {}
    for dp, _, fs in os.walk(PKG):
        for fn in fs:
            rel = os.path.relpath(os.path.join(dp, fn), PKG).replace(os.sep, "/")
            if rel.startswith(("runs/", "results/")) or "__pycache__" in rel or fn == "api_keys.local.json":
                continue
            files[rel] = sha256(os.path.join(dp, fn))
    source = {f"code/{fn}": sha256(os.path.join(CODE, fn)) for fn in ("run_v2.py", "generate_items.py", "scoring_v2.py",
                                                                      "scoring_v1.py", "degenerate.py", "build_run_package.py")}
    write_json(os.path.join(PKG, "MANIFEST.json"), {"built": time.strftime("%Y-%m-%d %H:%M:%S"), "files": files,
                                                   "source_sha256": source})

    # ---- verification of the built package
    errors = []
    for s in settings:
        got = [json.loads(l) for l in open(os.path.join(PKG, "prompts", f"{s}.jsonl"), encoding="utf-8")]
        s_items = [it for it in items if R.in_setting(it, s)]
        if [g["item_uid"] for g in got] != [R.uid(it) for it in s_items]:
            errors.append(f"{s}: prompt order/keys differ from the items")
        for g, it in zip(got, s_items):
            if g["prompt"] != R.build_prompt(it, s):
                errors.append(f"{s}: prompt of {g['item_uid']} differs from a fresh build")
                break
    for fn in ("scoring_v2.py", "scoring_v1.py", "degenerate.py"):
        if sha256(os.path.join(PKG, fn)) != sha256(os.path.join(CODE, fn)):
            errors.append(f"{fn} differs from code/{fn}")
    for args in (["score.py", "--selftest"], ["-c", "import run, score; print('imports ok')"]):
        r = subprocess.run([sys.executable] + args, cwd=PKG, capture_output=True, text=True)
        print("  package:", " ".join(args), "->", (r.stdout or r.stderr).strip().splitlines()[-1] if (r.stdout or r.stderr) else r.returncode)
        if r.returncode:
            errors.append(f"{' '.join(args)} failed: {r.stderr[-500:]}")
    shutil.rmtree(os.path.join(PKG, "__pycache__"), ignore_errors=True)
    if errors:
        sys.exit("PACKAGE CHECK FAILED:\n  " + "\n  ".join(errors))
    n_pilot = len(json.load(open(os.path.join(PKG, "data", "pilot_uids.json"), encoding="utf-8")))
    print(f"built {PKG}: settings {settings}, {len(items)} items "
          f"({', '.join(f'{s} {sum(R.in_setting(it, s) for it in items)}' for s in settings)}), "
          f"{n_pilot} pilot items, {len(files)} files in the MANIFEST; checks passed")


if __name__ == "__main__":
    main()
