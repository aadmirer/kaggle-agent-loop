#!/usr/bin/env python3
"""
Adds council mode + post-PASS optimizer to agent.py. Run from repo root after wire_projects.py.
Settings come from projects/<name>/project.json (or root project.json):
  {"council": true, "council_size": 3, "optimize_rounds": 2}
Env overrides: COUNCIL, COUNCIL_SIZE, OPTIMIZE_ROUNDS. Defaults: both off -> behaviour unchanged.
Exact-match edits; aborts (writes nothing) if an anchor is missing or the result does not parse.
"""
import ast
import sys
from pathlib import Path

p = Path("agent.py")
t = p.read_bytes().decode("utf-8")
if "def project_name():" not in t:
    sys.exit("STOP: run tools/wire_projects.py first")
if "def council_ask(" in t:
    print("agent.py already has council mode")
    sys.exit(0)
nl = "\r\n" if "\r\n" in t else "\n"
t = t.replace("\r\n", "\n")

BLOCK = r'''def _cfg():
    try:
        return json.loads(read(P("project.json")) or "{}")
    except Exception as e:
        print("project.json invalid:", e)
        return {}

CFG = _cfg()

def _setting(env, key, default):
    v = os.environ.get(env)
    return v if v not in (None, "") else CFG.get(key, default)

COUNCIL = str(_setting("COUNCIL", "council", False)).lower() in ("1", "true", "yes", "on")
COUNCIL_SIZE = int(_setting("COUNCIL_SIZE", "council_size", 3))
OPT_ROUNDS = int(_setting("OPTIMIZE_ROUNDS", "optimize_rounds", 0))
COUNCIL_LOG = P("council_last.md")
print("Council:", COUNCIL, "size", COUNCIL_SIZE, "| optimizer rounds:", OPT_ROUNDS)

def call_provider(name, prompt):
    if name in SKIP:
        return None
    if name == "gemini":
        if not (GK and GMODEL):
            return None
        for i in range(2):
            try:
                r = requests.post(f"{G}/models/{GMODEL}:generateContent", headers={"x-goog-api-key": GK},
                                  json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=180)
            except requests.RequestException:
                time.sleep(15)
                continue
            if r.status_code == 200:
                try:
                    return r.json()["candidates"][0]["content"]["parts"][0]["text"]
                except Exception:
                    return None
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(20)
                continue
            return None
        return None
    if name == "groq":
        return groq_chat(prompt[:14000], 4000)
    if name == "nvidia":
        return fb_nvidia(prompt[:20000])
    if name == "openrouter":
        return fb_openrouter(prompt[:20000])
    if name == "cloudflare":
        return fb_cloudflare(prompt[:20000])
    return None

def council_ask(prompt):
    """Several models write, critique, revise; a judge merges. Returns (text, label) or None."""
    if not COUNCIL:
        return None
    t0 = time.time()
    try:
        import council
        names = [n for n, ok in (("gemini", bool(GK and GMODEL)), ("groq", bool(GROQ)),
                                 ("nvidia", bool(os.environ.get("NVIDIA_API_KEY"))),
                                 ("openrouter", bool(os.environ.get("OPENROUTER_API_KEY"))),
                                 ("cloudflare", bool(os.environ.get("CF_API_TOKEN") and os.environ.get("CF_ACCOUNT_ID"))))
                 if ok and n not in SKIP]
        res = council.run(prompt, rules_txt() + "\n" + goals, call_provider, names, extract_code, size=COUNCIL_SIZE, log=print)
    except Exception as e:
        print("council failed, using normal writer:", e)
        return None
    if not res:
        print("council produced nothing, using normal writer")
        return None
    _rec("council", "council", time.time() - t0, res["label"][:60])
    try:
        with open(COUNCIL_LOG, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(res["transcript"][:40000])
    except OSError:
        pass
    return res["text"], res["label"]

def parse_secs(text):
    m = re.findall(r"TOTAL_SECONDS\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)", text or "")
    return float(m[-1]) if m else None

def run_optimizer(goals_txt, code, log_text):
    """After a PASS: ask for faster/better variants; keep one only if it PASSes, is reviewed OK and >5% faster."""
    if not OPT_ROUNDS:
        return
    best_code, best_t = code, parse_secs(log_text)
    if best_t is None:
        print("optimizer: TOTAL_SECONDS not found in the log, skipping")
        return
    first_t = best_t
    for r in range(1, OPT_ROUNDS + 1):
        if time.time() > DEADLINE - 25 * 60:
            print("optimizer: not enough time left")
            break
        prompt = f"""You are optimizing a script that already PASSES. Make it faster and cleaner WITHOUT changing what it verifies.

PERMANENT RULES:
{rules_txt()}

GOAL (success criteria are authoritative):
{goals_txt}

CURRENT SCRIPT (passes; TOTAL_SECONDS={best_t:.0f}):
{best_code}

LAST RUN LOG (tail):
{log_text[-2500:]}

Rules:
- Keep every pass-condition check, threshold, output file and format. Keep RESULT: PASS honest.
- Find the real bottlenecks (redundant computation, serial loops, missing parallelism, needless refits, heavy search spaces that do not change the result) and fix them.
- Also fix any latent bug you notice. Keep TOTAL_SECONDS printed.
- Reply with only the full main.py in one python code block.
"""
        text2, who = ask(prompt)
        cand = extract_code(text2)
        with open(KDIR + "/main.py", "w", encoding="utf-8", newline="\n") as fh:
            fh.write(cand)
        ok2, lg = run_kaggle(kid)
        t2 = parse_secs(lg)
        tail2 = "\n".join(lg.splitlines()[-200:])
        keep = bool(ok2 and "RESULT: PASS" in lg and t2 is not None and t2 < best_t * 0.95)
        why = "kept" if keep else "reverted (not PASS or not >5% faster)"
        if keep:
            appr, rtxt = review(goals_txt, cand, tail2)
            if appr is False:
                keep, why = False, "reverted (reviewer rejected)"
        before = best_t
        if keep:
            best_code, best_t = cand, t2
        with open(KDIR + "/main.py", "w", encoding="utf-8", newline="\n") as fh:
            fh.write(best_code)
        with open(PROGRESS, "a", encoding="utf-8") as fh:
            fh.write(f"\n- {time.strftime('%Y-%m-%d %H:%M')} UTC optimize round {r}/{OPT_ROUNDS} ({who}): {before:.0f}s -> {t2 if t2 is not None else 'n/a'}s {why}\n")
        print(f"optimizer round {r}: {before:.0f}s -> {t2}s {why}")
        commit(f"optimize round {r}: {why.split(' ')[0]}")
    tg(f"Optimizer finished: {first_t:.0f}s -> {best_t:.0f}s")

'''


def rep(old, new, count=1):
    global t
    c = t.count(old)
    if c != count:
        sys.exit(f"STOP: expected {count} match(es), found {c} for: {old[:80]}")
    t = t.replace(old, new)


rep('kid = json.loads(read(KDIR + "/kernel-metadata.json"))["id"]', BLOCK + 'kid = json.loads(read(KDIR + "/kernel-metadata.json"))["id"]')
rep("text, writer = ask(prompt)", "text, writer = council_ask(prompt) or ask(prompt)")
rep('sh(f"git add {PROGRESS} {KDIR}/main.py")',
    'sh(f"git add {PROGRESS} {KDIR}/main.py")\n    if os.path.exists(COUNCIL_LOG):\n        sh(f"git add {COUNCIL_LOG}")')
rep(r'tg(f"PASS on attempt {n}/{MAX_TRIES} {note}\n\n{tail[-1200:]}")',
    r'tg(f"PASS on attempt {n}/{MAX_TRIES} {note}\n\n{tail[-1200:]}")' + "\n        run_optimizer(goals, code, log)")

ast.parse(t)
p.write_bytes(t.replace("\n", nl).encode("utf-8"))
print("agent.py: council mode + optimizer added (off by default)")