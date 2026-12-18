# LESBench v2: {{TITLE}} runs (laptop package)

This folder is complete on its own. It needs Python 3.8 or newer and an internet connection;
nothing has to be installed with pip.

What it runs: {{WHAT}}, 4 models (Claude Haiku 4.5, DeepSeek V3.1, Qwen3-235B, GPT-5-mini)
through OpenRouter, 3 runs each = {{ANSWERS}} answers.
{{COST}}
{{NOTE}}

## Before the first run (once)

1. Copy this whole folder to the laptop (any location) as a zip file or with a USB drive. Do not
   pass it through a tool that rewrites files (for example git with line-ending conversion), and
   do not open and re-save any file: the package checks every file byte for byte.
2. Open a Command Prompt in the folder and check Python: `python --version` (or `py --version`).
   If neither works, install Python from python.org and tick "Add python.exe to PATH".
3. Copy `api_keys.local.json.example` to `api_keys.local.json` and put your OpenRouter key in it.
   Never share or upload that file.
4. Power settings, so the laptop does not sleep during the run (sleep stops the run; it then
   continues by itself only after you start it again):
   Settings > System > Power > Screen and sleep: "When plugged in, put my device to sleep after":
   Never. If you close the lid: Control Panel > Power Options > "Choose what closing the lid does":
   Do nothing (when plugged in).
5. Check everything without spending anything: `python run.py --check`
   It must print `package OK` and `all 4 models are listed on OpenRouter`.

## Step 1: the pilot (about USD 0.30, a few minutes)

Double-click `run_pilot.bat` (or run `python run.py --pilot` and then `python score.py --pilot`).
At the end it prints either `PILOT OK` or a list of PROBLEMS. If it lists problems, stop and send
`results/pilot_scores.json` back before going on.

## Step 2: the full run (a few hours)

Double-click `run_full.bat` (or `python run.py` and then `python score.py`).

## If something interrupts the run

Nothing is lost. Every answer is saved to disk the moment it arrives.
- Wi-Fi drops: the run pauses and waits (it prints `network unavailable; waiting`), then continues
  by itself when the connection is back. Do nothing.
- Power cut, laptop shuts down, window closed, or you press Ctrl+C: start the same command again.
  It skips every answer already saved and continues from there.
- It stops with `FATAL` (for example an invalid key or no credit left): fix that, then start the
  same command again.
- Never run two copies at the same time (the second one refuses to start).
- A broken answer (empty, fragments, a word repeated over and over) is asked again by itself, up to
  3 times; if one is still broken after that, the run says so at the end (`NOTE: ...`). Report it.

## Updating the package (a new prompt version)

When the PC side sends a new version of this folder (the prompt version is printed by
`python run.py --check`):
1. Stop any run. Keep the old folder's `runs` folder and your `api_keys.local.json`.
2. Delete every other file and folder of the old package, then copy in all files of the new one.
   Put `runs` and `api_keys.local.json` back.
3. `python run.py --check` must print `package OK` with the new prompt version.
4. Double-click `run_full.bat`. It asks only the answers whose prompt changed (it says how many
   per model); every other answer is kept. The replaced answers stay in the logs.

## When it is finished

Copy the folders `runs` and `results` back to the PC, into `LESBench-v2/laptop_run/`.
Do not edit any other file here: `run.py` and `score.py` check every file against
`MANIFEST.json` and refuse to start if one was changed.

## Files

- `run.py` the runner; `score.py` scoring and run-health checks; `scoring_v2.py`, `scoring_v1.py`
  the frozen scorer.
- `prompts/parametric.jsonl`, `prompts/gold.jsonl` every prompt exactly as sent.
- `data/items.json` items and gold answers (used only for scoring); `data/pilot_uids.json` the 20
  pilot items.
- `config.json` models and parameters; `MANIFEST.json` sha256 of every file.
- `runs/` answers (created by the run): `runs/<pilot|full>/<setting>/<model>/run<k>.jsonl`,
  plus `errors.log` for requests that failed after all retries (they are asked again on restart).
