#!/usr/bin/env python3
"""
Run from repo root after wire_diagnostics.py.
1. FIX: attempts.md now accumulates (the file was truncated before it was read).
2. Smoke gate (opt-in, project.json {"smoke": true, "requirements": [...]}): the script is run locally in the runner with
   SMOKE=1 (tiny data, every code path) BEFORE a Kaggle run. A crash goes back to the writer in the pre-repair loop.
   Secrets are removed from the environment of the generated code; it runs in a temp dir.
3. Optimizer candidates are smoke-tested before they use a Kaggle run.
4. Gemini 429: wait the retryDelay Google asks for, then retry (3 tries).
Exact-match edits; aborts (writes nothing) if an anchor is missing or the result does not parse.
"""
import ast
import sys
from pathlib import Path

p = Path("agent.py")
t = p.read_bytes().decode("utf-8")
if "def pre_repair(" not in t:
    sys.exit("STOP: run tools/wire_diagnostics.py first")
if "def smoke_test(" in t:
    print("agent.py already has the smoke gate")
    sys.exit(0)
nl = "\r\n" if "\r\n" in t else "\n"
t = t.replace("\r\n", "\n")

BLOCK = r'''SMOKE = str(_setting("SMOKE", "smoke", False)).lower() in ("1", "true", "yes", "on")
SMOKE_TIMEOUT = int(_setting("SMOKE_TIMEOUT", "smoke_timeout", 300))
REQS = [str(x) for x in CFG.get("requirements", [])]
SMOKE_RULES = """

SMOKE MODE (required): main.py must honor the environment variable SMOKE=1.
- With SMOKE=1 use tiny data (a few hundred rows at most), 1 outer fold, minimal iterations/estimators/epochs, but EVERY code path must still execute: all models, baselines, tuning, artifact writing and the final CHECKS block.
- Write all outputs to os.environ.get("OUT_DIR", "/kaggle/working") and create that folder.
- With SMOKE=1 do not enforce thresholds or time limits. Print RESULT: SMOKE-OK as the last line if everything ran without an error. It must finish in under 120 seconds.
- Normal runs (no SMOKE) are unchanged and print RESULT: PASS or RESULT: FAIL."""
print("Smoke gate:", SMOKE, "| requirements:", REQS)

_REQ_DONE = [False]
_SMOKE = {}

def ensure_reqs():
    if _REQ_DONE[0] or not REQS:
        return
    _REQ_DONE[0] = True
    r = subprocess.run([_sys.executable, "-m", "pip", "install", "-q"] + REQS, capture_output=True, text=True)
    print("smoke: pip install", "ok" if r.returncode == 0 else "FAILED: " + (r.stdout + r.stderr)[-300:])

def smoke_test(code):
    """Run the script locally with SMOKE=1 before a Kaggle run. Returns (ok, output). ok=True when disabled."""
    if not SMOKE:
        return True, ""
    import tempfile
    ensure_reqs()
    d = tempfile.mkdtemp()
    path = os.path.join(d, "main.py")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(code)
    env = {k: v for k, v in os.environ.items() if k not in _SECRET_ENVS}
    env.update(SMOKE="1", OUT_DIR=os.path.join(d, "out"), MPLBACKEND="Agg", HOME=d)
    t0 = time.time()
    try:
        r = subprocess.run([_sys.executable, path], capture_output=True, text=True, timeout=SMOKE_TIMEOUT, env=env, cwd=d)
    except subprocess.TimeoutExpired:
        return False, f"SMOKE TIMEOUT: no result after {SMOKE_TIMEOUT}s with SMOKE=1. Smoke mode must be tiny and finish in under 120 s."
    out = (r.stdout or "") + (r.stderr or "")
    ok = r.returncode == 0 and "RESULT: SMOKE-OK" in out
    print(f"smoke: {'ok' if ok else 'FAILED'} in {time.time() - t0:.0f}s")
    if ok:
        return True, out[-500:]
    if r.returncode == 0:
        return False, "The script finished without error but did not print RESULT: SMOKE-OK as required in SMOKE mode.\n" + out[-2500:]
    return False, out[-3000:]

def cached_smoke(code):
    key = hash(code)
    if key not in _SMOKE:
        _SMOKE[key] = smoke_test(code)
    return _SMOKE[key]

def pre_repair(prompt, code, max_fix=3):
    """Cheap inner loop before a Kaggle attempt: syntax gate -> pre-review -> local smoke run. Whole script, large-context models first."""
    for k in range(max_fix):
        serr = syntax_error(code)
        if serr:
            why = "The script does not parse: " + serr + ". The model output was probably cut off. Output the COMPLETE script."
        else:
            ok_, txt = cached_prereview(goals, code)
            if ok_ is False:
                why = txt
            else:
                s_ok, s_out = cached_smoke(code)
                if s_ok:
                    return code
                why = "LOCAL SMOKE RUN (SMOKE=1) FAILED. Fix the real cause:\n" + s_out
        print(f"pre-repair round {k + 1}: fixing before any Kaggle run")
        p2 = (prompt + "\n\nYOUR PREVIOUS SCRIPT FAILED A PRE-RUN CHECK. Fix every real defect below and reply with the full corrected main.py in one python code block.\nFINDINGS:\n"
              + why[:3500] + "\n\nPREVIOUS SCRIPT:\n" + code)
        text2, who2 = long_chat(p2, 8000)
        if not text2:
            print("pre-repair: no model answered")
            break
        c2 = extract_code(text2)
        if c2.strip():
            code = c2
    return code

'''


def rep(old, new, count=1):
    global t
    c = t.count(old)
    if c != count:
        sys.exit(f"STOP: expected {count} match(es), found {c} for: {old[:80]}")
    t = t.replace(old, new)


# 1) attempts.md accumulates
rep("""        with open(ATTEMPTS_LOG, "w", encoding="utf-8", newline="\\n") as fh:
            fh.write(_scrub((read(ATTEMPTS_LOG) + body)[-60000:]))""",
    """        new_text = _scrub((read(ATTEMPTS_LOG) + body)[-60000:])
        with open(ATTEMPTS_LOG, "w", encoding="utf-8", newline="\\n") as fh:
            fh.write(new_text)""")

# 2) smoke gate: config + functions after the council settings; old pre_repair renamed
rep('print("Council:", COUNCIL, "size", COUNCIL_SIZE, "| optimizer rounds:", OPT_ROUNDS)\n',
    'print("Council:", COUNCIL, "size", COUNCIL_SIZE, "| optimizer rounds:", OPT_ROUNDS)\n' + BLOCK)
rep("def pre_repair(prompt, code, max_fix=2):", "def _pre_repair_v1(prompt, code, max_fix=2):")
rep('    return read("rules.md") + ("\\n" + extra if extra else "")',
    '    return read("rules.md") + ("\\n" + extra if extra else "") + (SMOKE_RULES if SMOKE else "")')

# 3) optimizer candidates are smoke-tested first
rep("        ok2, lg = run_kaggle(kid)",
    '        s_ok, s_out = cached_smoke(cand)\n        if not s_ok:\n            ok2, lg = False, "SMOKE FAILED (not run on Kaggle):\\n" + s_out\n        else:\n            ok2, lg = run_kaggle(kid)')

# 4) Gemini: wait the delay Google asks for
rep("""            print("gemini (council/review) HTTP", r.status_code, r.text[:200])
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(20)
                continue""",
    """            print("gemini (council/review) HTTP", r.status_code, r.text[:200])
            if r.status_code == 429 or r.status_code >= 500:
                _m = re.search(r'"retryDelay":\\s*"(\\d+)', r.text)
                time.sleep(min(int(_m.group(1)) + 3, 120) if _m else 20)
                continue""")
rep("""        for i in range(2):
            try:
                r = requests.post(f"{G}/models/{GMODEL}:generateContent", headers={"x-goog-api-key": GK},
                                  json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=180)
            except requests.RequestException as e:
                print("gemini (council/review) network error:", e)""",
    """        for i in range(3):
            try:
                r = requests.post(f"{G}/models/{GMODEL}:generateContent", headers={"x-goog-api-key": GK},
                                  json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=180)
            except requests.RequestException as e:
                print("gemini (council/review) network error:", e)""")

ast.parse(t)
p.write_bytes(t.replace("\n", nl).encode("utf-8"))
print("agent.py: attempts.md fix, local smoke gate (opt-in), Gemini retry delay added")