"""LESBench v2 runs: Parametric and Gold Context settings (self-contained package).

    python run.py --pilot                    # 20 items x 2 settings x 4 models x 3 runs
    python run.py                            # full runs: 1409 items x 2 settings x 4 models x 3 runs
    python run.py --setting gold --models gpt-5-mini     # a subset
    python run.py --check                    # verify the package and the model roster, no answers

Nothing is lost on a power cut, a closed lid or a lost Wi-Fi connection:
  * every answer is appended to its log and flushed to disk (fsync) the moment it arrives;
  * when the connection drops, workers pause and retry the SAME request until the network is back
    (nothing is recorded as failed because of the network);
  * a resumed run skips every (item, run) already answered with the same prompt; a line cut off by a
    power cut is ignored and that item is asked again;
  * fatal errors (bad key, no credit, model not found, request rejected) stop everything at once,
    before any wrong records are written;
  * a broken generation (degenerate.py: empty or near-empty, fragments, a word or phrase looping) is
    asked again, up to 3 answers per item and run in all; the earlier answers stay in the log and
    the last one counts.
Stop at any time with Ctrl+C and start the same command again to continue.

Inference protocol (paper D7): models through OpenRouter; reasoning off for every model that allows
it; GPT-5-mini at reasoning effort 'minimal'; temperature 0 except GPT-5-mini (its API accepts only
its default); max 1200 output tokens; 3 runs per item. Defined in config.json (hashed in MANIFEST).
"""
import argparse
import atexit
import hashlib
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from degenerate import degenerate  # noqa: E402  (same file as code/degenerate.py, hashed in MANIFEST)

CFG = json.load(open(os.path.join(HERE, "config.json"), encoding="utf-8"))
MAX_ATTEMPTS = 3                  # answers per (item, run) with the current prompt (v1: 1 + 2 retries)
REDO_BROKEN = CFG.get("redo_broken", True)   # off for the EIC+EG vote package (answers are JSON votes)
SETTINGS = tuple(CFG.get("settings", ("parametric", "gold")))   # fixed at build time
STOP = threading.Event()          # set on Ctrl+C, a fatal error or the budget
FATAL = []
RELEASED = threading.Event()  # set when this run releases its lock
PRINT = threading.Lock()


def say(msg):
    with PRINT:
        print(time.strftime("%H:%M:%S"), msg, flush=True)


# ------------------------------------------------------------------------------- package checks
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify_package():
    man = json.load(open(os.path.join(HERE, "MANIFEST.json"), encoding="utf-8"))
    bad = [p for p, h in man["files"].items() if not os.path.exists(os.path.join(HERE, p)) or sha256(os.path.join(HERE, p)) != h]
    if bad:
        sys.exit(f"Package files changed or missing: {bad}. Copy the package again; do not edit its files.")
    return man


def load_prompts(setting):
    out = {}
    for line in open(os.path.join(HERE, "prompts", f"{setting}.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        if hashlib.sha256(r["prompt"].encode("utf-8")).hexdigest() != r["prompt_sha256"]:
            sys.exit(f"prompt hash mismatch for {r['item_uid']}")
        out[r["item_uid"]] = r
    return out


# ------------------------------------------------------------------------------------- API key
def api_key():
    k = os.environ.get("OPENROUTER_API_KEY")
    p = os.path.join(HERE, "api_keys.local.json")
    if not k and os.path.exists(p):
        k = json.load(open(p, encoding="utf-8")).get("openrouter_api_key")
    if not k or "REPLACE" in k:
        sys.exit("Missing API key: copy api_keys.local.json.example to api_keys.local.json in this folder "
                 "and put your OpenRouter key in it (or set OPENROUTER_API_KEY).")
    return k


# ------------------------------------------------------------------------------- HTTP (stdlib)
class Fatal(Exception):
    pass


class Network(Exception):
    pass


class Transient(Exception):
    pass


def post(key, body, timeout):
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode("utf-8"),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                          "X-Title": "LESBench-v2"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        txt = e.read().decode("utf-8", "replace")[:500]
        if e.code in (401, 402, 403):
            raise Fatal(f"HTTP {e.code} (key invalid or out of credit): {txt}")
        if e.code in (400, 404, 422):
            raise Fatal(f"HTTP {e.code} (request rejected; model id or parameters): {txt}")
        if e.code == 429:
            raise Transient(f"HTTP 429 rate limited: {txt}")
        raise Transient(f"HTTP {e.code}: {txt}")
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
        raise Network(f"{type(e).__name__}: {e}")
    except json.JSONDecodeError as e:
        raise Transient(f"unreadable response: {e}")
    if "error" in data:     # OpenRouter can return 200 with an error object (provider failure)
        err = data["error"]
        code = err.get("code") if isinstance(err, dict) else None
        if code in (401, 402, 403):
            raise Fatal(f"error {code}: {err}")
        raise Transient(f"provider error: {str(err)[:300]}")
    return data


def wait_for_network(key):
    """Block until openrouter.ai answers; checks every 30 s. Returns (model list, waited?)."""
    first = True
    while not STOP.is_set():
        try:
            req = urllib.request.Request("https://openrouter.ai/api/v1/models", headers={"Authorization": f"Bearer {key}"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8")), not first
        except Exception as e:  # noqa: BLE001 - any failure here means 'not reachable yet'
            if first:
                say(f"network unavailable ({type(e).__name__}); waiting, checking every 30 s ...")
                first = False
            STOP.wait(30)
    return None, True


def answer(key, label, prompt):
    """One answer. Network loss: wait and retry the same request indefinitely. Rate limits and
    provider errors: exponential back-off. Empty content: asked again up to 2 more times."""
    m = CFG["models"][label]
    body = {"model": m["id"], "messages": [{"role": "user", "content": prompt}], "max_tokens": CFG["max_tokens"],
            "usage": {"include": True}, **m["extra_body"]}
    if m["temperature"] is not None:
        body["temperature"] = m["temperature"]
    transient, empties = 0, 0
    while not STOP.is_set():
        try:
            data = post(key, body, CFG["timeout_s"])
        except Network as e:
            _, waited = wait_for_network(key)
            if waited:                 # the connection really was down: same request again, no count
                say(f"[{label}] network back; continuing")
                continue
            # network is fine, so this request itself failed (e.g. a read timeout): count it
            transient += 1
            if transient > CFG["max_transient_retries"]:
                return {"status": "error", "error": str(e)[:300]}
            delay = min(300, 5 * 2 ** (transient - 1)) * (1 + random.random() / 4)
            say(f"[{label}] {str(e)[:100]}; retry {transient} in {delay:.0f} s")
            STOP.wait(delay)
            continue
        except Transient as e:
            transient += 1
            if transient > CFG["max_transient_retries"]:
                return {"status": "error", "error": str(e)[:300]}
            delay = min(300, 5 * 2 ** (transient - 1)) * (1 + random.random() / 4)
            say(f"[{label}] {str(e)[:100]}; retry {transient} in {delay:.0f} s")
            STOP.wait(delay)
            continue
        ch = (data.get("choices") or [{}])[0]
        content = (ch.get("message") or {}).get("content")
        u = data.get("usage") or {}
        rec = {"response": content, "finish_reason": ch.get("finish_reason") or ch.get("native_finish_reason"),
               "model_returned": data.get("model"), "provider": data.get("provider"), "generation_id": data.get("id"),
               "usage": {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                         "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                         "cost_usd": u.get("cost")}}
        if not content or not content.strip():
            empties += 1
            if empties <= 2:
                continue
            return dict(rec, status="empty")
        return dict(rec, status="truncated" if rec["finish_reason"] == "length" else "ok")
    return None


# ------------------------------------------------------------------------------------- the logs
def read_log(path, counts=None):
    """{item_uid: record} of finished records (the last one of an item counts); a line cut off by a
    power cut is skipped. counts: if a dict, filled with {(item_uid, prompt_sha256): records}."""
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("status") in ("ok", "truncated", "empty"):
                out[r["item_uid"]] = r
                if counts is not None:
                    k = (r["item_uid"], r.get("prompt_sha256"))
                    counts[k] = counts.get(k, 0) + 1
    return out


class Log:
    def __init__(self, path):
        self.path, self.lock = path, threading.Lock()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path) and os.path.getsize(path):
            with open(path, "rb") as f:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":                 # an incomplete last line: start on a new one
                    with open(path, "a", encoding="utf-8") as g:
                        g.write("\n")

    def write(self, rec):
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        with self.lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())


def spent(root):
    """Money spent in this output folder: every finished record, also answers that were replaced
    later (old prompt, broken generation), since each of them was paid for."""
    total = 0.0
    for dp, _, fs in os.walk(root):
        for fn in fs:
            if fn.endswith(".jsonl"):
                with open(os.path.join(dp, fn), encoding="utf-8") as f:
                    for line in f:
                        try:
                            r = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if r.get("status") in ("ok", "truncated", "empty"):
                            total += cost_of(r)
    return total


def cost_of(r):
    u = r.get("usage") or {}
    if u.get("cost_usd") is not None:
        return float(u["cost_usd"])
    pin, pout = CFG["models"][r["model"]]["price_per_m"]
    return ((u.get("prompt_tokens") or 0) * pin + (u.get("completion_tokens") or 0) * pout) / 1e6


# --------------------------------------------------------------------------------------- driver
def run_model(key, label, jobs, root, budget, cost_lock, workers):
    """jobs: [(setting, run, uid, prompt record)] for one model, answered by `workers` threads."""
    lock = threading.Lock()
    queue = list(jobs)
    logs = {}
    done_n = [0]

    def worker():
        while not STOP.is_set():
            with lock:
                if not queue:
                    return
                setting, run, uid, pr = queue.pop(0)
            try:
                r = answer(key, label, pr["prompt"])
            except Fatal as e:
                say(f"[{label}] FATAL: {e}. Stopping everything; nothing wrong was written. Fix the cause and start again.")
                FATAL.append(f"{label}: {e}")
                STOP.set()
                return
            if r is None:          # stopped
                return
            if r["status"] == "error":
                say(f"[{label}] {setting} run{run} {uid}: gave up after retries ({r['error'][:120]}); "
                    f"it is asked again on the next start")
                with open(os.path.join(root, "errors.log"), "a", encoding="utf-8") as f:
                    f.write(json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "model": label, "setting": setting,
                                        "run": run, "item_uid": uid, "error": r["error"]}) + "\n")
                continue
            rec = {"item_uid": uid, "setting": setting, "model": label, "run": run,
                   "prompt_sha256": pr["prompt_sha256"], "ts": time.strftime("%Y-%m-%d %H:%M:%S"), **r}
            path = os.path.join(root, setting, label, f"run{run}.jsonl")
            with lock:
                lg = logs.setdefault(path, Log(path))
            lg.write(rec)
            with cost_lock:
                budget["spent"] += cost_of(rec)
                over = budget["spent"] > budget["max"]
            with lock:
                done_n[0] += 1
                n = done_n[0]
            if n % 100 == 0 or n == len(jobs):
                say(f"[{label}] {n}/{len(jobs)} answered; total cost so far ~USD {budget['spent']:.2f}")
            if over and not STOP.is_set():
                say(f"Budget reached (~USD {budget['spent']:.2f} > {budget['max']}); stopping. Raise --max-usd to continue.")
                STOP.set()

    ts = [threading.Thread(target=worker, daemon=True) for _ in range(workers)]
    for t in ts:
        t.start()
    return ts


def next_step(pilot):
    if os.path.exists(os.path.join(HERE, "score.py")):
        return "python score.py" + (" --pilot" if pilot else "")
    return "copy the runs folder back to the PC"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="the 20 pilot items only (output in runs/pilot)")
    ap.add_argument("--setting", choices=SETTINGS + ("all", "both"), default="all",
                    help="one setting, or all settings of this package (default)")
    ap.add_argument("--models", nargs="+", default=list(CFG["models"]), choices=list(CFG["models"]))
    ap.add_argument("--runs", type=int, default=CFG["runs"])
    ap.add_argument("--workers", type=int, default=4, help="parallel requests per model")
    ap.add_argument("--max-usd", type=float, default=40.0, help="stop when the total cost of this output folder passes this")
    ap.add_argument("--check", action="store_true", help="verify the package and the model roster, then stop")
    a = ap.parse_args()

    man = verify_package()
    say(f"package OK ({len(man['files'])} files, built {man['built']}, prompt version {CFG['prompt_version']})")
    key = api_key()
    models, _ = wait_for_network(key)
    live = {m["id"] for m in (models or {}).get("data", [])}
    missing = [f"{k} ({v['id']})" for k, v in CFG["models"].items() if v["id"] not in live]
    if missing:
        sys.exit(f"Models not available on OpenRouter now: {missing}. Do not change the ids; report this.")
    say(f"all {len(CFG['models'])} models are listed on OpenRouter")
    if a.check:
        return

    settings = SETTINGS if a.setting in ("all", "both") else (a.setting,)
    pilot = set(json.load(open(os.path.join(HERE, "data", "pilot_uids.json"), encoding="utf-8")))
    root = os.path.join(HERE, "runs", "pilot" if a.pilot else "full")
    os.makedirs(root, exist_ok=True)
    lock = os.path.join(root, ".lock")
    if os.path.exists(lock) and time.time() - os.path.getmtime(lock) < 120:
        sys.exit("Another run.py is writing to this folder (its lock was refreshed in the last 2 minutes). "
                 "Run only one copy at a time. If none is running, wait 2 minutes and start again.")

    mine = f"pid {os.getpid()}"

    def heartbeat():
        while not RELEASED.is_set():
            with open(lock, "w", encoding="utf-8") as f:
                f.write(f"{mine} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            RELEASED.wait(30)

    def release():                  # normal end, Ctrl+C, fatal stop; after a power cut it expires
        RELEASED.set()
        try:
            if open(lock, encoding="utf-8").read().startswith(mine + " "):
                os.remove(lock)
        except OSError:
            pass
    atexit.register(release)
    threading.Thread(target=heartbeat, daemon=True).start()
    budget = {"spent": spent(root), "max": a.max_usd}
    say(f"output folder runs/{'pilot' if a.pilot else 'full'}; cost already spent there ~USD {budget['spent']:.2f}")

    def plan():
        """(jobs per model, broken answers asked again, broken answers given up on)."""
        jobs, redo, gave_up = {m: [] for m in a.models}, 0, 0
        for s in settings:
            prompts = load_prompts(s)
            uids = [u for u in prompts if (u in pilot) or not a.pilot]
            for m in a.models:
                for run in range(1, a.runs + 1):
                    counts = {}
                    done = read_log(os.path.join(root, s, m, f"run{run}.jsonl"), counts)
                    for u in uids:
                        d = done.get(u)
                        sha = prompts[u]["prompt_sha256"]
                        if d and d.get("prompt_sha256") == sha:
                            if not REDO_BROKEN or not degenerate(d.get("response")):
                                continue
                            if counts.get((u, sha), 0) >= MAX_ATTEMPTS:
                                gave_up += 1
                                continue
                            redo += 1
                        jobs[m].append((s, run, u, prompts[u]))
        return jobs, redo, gave_up

    cost_lock = threading.Lock()
    for attempt in range(1, MAX_ATTEMPTS + 1):
        jobs, redo, gave_up = plan()
        total = sum(len(v) for v in jobs.values())
        if not total:
            break
        if attempt > 1:
            say(f"pass {attempt}: asking {redo} broken answer(s) again")
        for m, v in jobs.items():
            say(f"{m}: {len(v)} answers to get")
        threads = []
        for m, v in jobs.items():
            if v:
                threads += run_model(key, m, v, root, budget, cost_lock, a.workers)
        try:
            while any(t.is_alive() for t in threads):
                time.sleep(1)
        except KeyboardInterrupt:
            say("Ctrl+C: stopping after the requests in flight (answers already saved are kept) ...")
            STOP.set()
            for t in threads:
                t.join(timeout=CFG["timeout_s"] + 5)
        if FATAL:
            sys.exit("Stopped by a fatal error: " + FATAL[0])
        if STOP.is_set():
            break
    jobs, redo, gave_up = plan()
    left = sum(len(v) for v in jobs.values()) - redo
    if left:
        say(f"{left} answers still missing. Run the same command again to continue.")
    elif redo:
        say(f"{redo} broken answer(s) can still be asked again. Run the same command again.")
    else:
        if gave_up:
            say(f"NOTE: {gave_up} answer(s) were still broken after {MAX_ATTEMPTS} attempts; they are kept and "
                f"scored as they are (report this).")
        say(f"All answers are in (total cost ~USD {budget['spent']:.2f}). Next: " + next_step(a.pilot))


if __name__ == "__main__":
    main()
