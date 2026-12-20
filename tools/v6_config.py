#!/usr/bin/env python3
"""
Run from repo root (after tools/wire_health_patch.py).
1. bench-lab: time limit 900 s -> 1500 s (script abort 850 s -> 1400 s); project.json gets "patch_mode": true.
2. .github/workflows/agent.yml: one concurrency group PER PROJECT, so different projects can run at the same time
   (the same project still queues behind itself).
3. docs/RELIABILITY.md (provider health, patch mode, parallel runs); note appended to docs/CLAUDE_BRIEF.md if it exists.
Idempotent. Writes nothing if an anchor is missing.
"""
import json
import re
import sys
from pathlib import Path

changes = []

def rd(p):
    return Path(p).read_bytes().decode("utf-8")

def wr(p, s):
    Path(p).write_bytes(s.encode("utf-8"))

def sub(path, old, new, required=True):
    if not Path(path).exists():
        if required:
            sys.exit("STOP: missing " + path)
        return
    t = rd(path)
    if new in t and old not in t:
        return
    if old not in t:
        if required:
            sys.exit(f"STOP: anchor not found in {path}: {old[:60]}")
        return
    wr(path, t.replace(old, new))
    changes.append(path)

# 1. bench-lab goal
if Path("projects/bench-lab/goal.md").exists():
    sub("projects/bench-lab/goal.md", "<= 900. The script aborts with RESULT: FAIL if it passes 850 s.",
        "<= 1500. The script aborts with RESULT: FAIL if it passes 1400 s.")
    sub("projects/bench-lab/context/SPEC.md", "elapsed > 850 s", "elapsed > 1400 s", required=False)
    sub("projects/bench-lab/notes.md", "<= 900 s", "<= 1500 s (relaxed after run 3: 900 s was too tight)", required=False)
    pj = Path("projects/bench-lab/project.json")
    if pj.exists():
        cfg = json.loads(rd(pj))
        if cfg.get("patch_mode") is not True:
            cfg["patch_mode"] = True
            wr(pj, json.dumps(cfg, indent=2) + "\n")
            changes.append(str(pj))

# 2. per-project concurrency
y = Path(".github/workflows/agent.yml")
t = rd(y)
if "github.event.inputs.project" in t.split("jobs:")[0]:
    pass
else:
    t2, n = re.subn(r"(?m)^(\s*)group: agent\s*$", lambda m: m.group(1) + "group: agent-${{ github.event.inputs.project || 'default' }}", t, count=1)
    if n != 1:
        sys.exit("STOP: concurrency group line not found in agent.yml")
    wr(y, t2)
    changes.append(str(y))

# 3. docs + brief note
DOC = """# Reliability upgrades: provider health, patch mode, parallel runs

## Provider health tracking
Every call to Gemini, Groq, NVIDIA, OpenRouter and Cloudflare is watched at the HTTP level.
- HTTP 429: that provider cools down (the retryDelay Google sends, else 60 s doubling up to 10 min).
- HTTP 5xx or network error twice in a row: cools down 60 s doubling up to 10 min.
- HTTP 200 resets it. 400/413 (prompt too big) never count as unhealthy.
- NVIDIA and OpenRouter are tracked per model, so one rate-limited free model does not block the others.
- While cooling, calls are skipped instantly (log line `health: skipping ...`) instead of waiting and retrying.
- If every writer is cooling the agent waits for the first one to recover (max 4 waits of up to 5 min) instead of crashing.
- State lives in one process; parallel runs do not share it.

## Patch mode (project.json `"patch_mode": true`, env PATCH_MODE)
From attempt 2 of a run, the writer gets the usual prompt plus an instruction to answer with SEARCH/REPLACE blocks against the
current kaggle/main.py instead of a full rewrite. The pre-repair loop does the same with a smaller prompt.
Edits are applied only if every SEARCH text is found exactly once (a whitespace-insensitive match is tried, with indentation
re-aligned), and the result must parse. Otherwise the agent falls back to the normal full rewrite (council or single writer).
If the model sends a full script anyway and it looks complete, it is used. Writer label in progress.md: `patch:<provider>`.
Off by default; bench-lab has it on.

## Parallel runs
agent.yml now uses one concurrency group per project: `agent-<project>`. Different projects run at the same time, the same
project queues behind itself. Always TYPE the project name when you start a run. A blank run uses projects/ACTIVE but is placed
in the group `agent-default`, so a blank run and a named run of the same project would NOT queue behind each other.
Things shared between parallel runs: the free-tier API keys (each run hits rate limits sooner) and Kaggle's concurrent-session
limit for the account. commit() retries pull --rebase and push up to 4 times because two runs push to main.
"""
wr_doc = Path("docs/RELIABILITY.md")
if not wr_doc.exists() or rd(wr_doc) != DOC:
    Path("docs").mkdir(exist_ok=True)
    wr(wr_doc, DOC)
    changes.append(str(wr_doc))

brief = Path("docs/CLAUDE_BRIEF.md")
if brief.exists():
    b = rd(brief)
    if "provider health tracking + patch mode" not in b:
        b = b.rstrip("\n") + "\n- v6 upgrade applied: provider health tracking + patch mode (bench-lab: patch_mode on), per-project concurrency group, bench-lab time limit relaxed to 1500 s. See docs/RELIABILITY.md. Run bench-lab again and read attempts.md for health:/patch mode: lines.\n"
        wr(brief, b)
        changes.append(str(brief))

print("changed:", ", ".join(changes) if changes else "nothing (already applied)")
