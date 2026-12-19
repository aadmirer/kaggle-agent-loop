#!/usr/bin/env python3
"""
Full-script review for agent.py. Run from repo root after wire_projects.py and wire_council.py.
- Reviewers, critics, diagnosis and optimizer see the WHOLE script (line-numbered), never a cut-off one.
- Big prompts go to large-context providers (Gemini, NVIDIA, OpenRouter, Cloudflare); Groq only when it fits.
- Long writer prompts keep their start and end and cut only the middle (instructions are never lost).
- Instant syntax gate (ast.parse) before any model review or Kaggle run; truncated model output is caught for free.
- Writer output limit raised (4000 -> 8000 tokens) so long scripts are not cut off at the source.
Exact-match edits; aborts (writes nothing) if an anchor is missing or the result does not parse.
"""
import ast
import sys
from pathlib import Path

p = Path("agent.py")
t = p.read_bytes().decode("utf-8")
if "def council_ask(" not in t:
    sys.exit("STOP: run tools/wire_projects.py and tools/wire_council.py first")
if "def long_chat(" in t:
    print("agent.py already has full-script review")
    sys.exit(0)
nl = "\r\n" if "\r\n" in t else "\n"
t = t.replace("\r\n", "\n")

BLOCK = r'''import ast as _ast

LAST_WHO = None
BIG = ("gemini", "nvidia", "openrouter", "cloudflare")
FIT_GROQ = 16000

def fit(prompt, limit):
    """Keep the start (rules, goal) and the end (instructions, last output); cut only the middle."""
    if len(prompt) <= limit:
        return prompt
    head = int(limit * 0.35)
    return prompt[:head] + "\n...[middle cut to fit the model limit]...\n" + prompt[-(limit - head):]

def numbered(code):
    return "\n".join(f"{i + 1:4d}| {ln}" for i, ln in enumerate(code.splitlines()))

def syntax_error(code):
    try:
        _ast.parse(code)
        return ""
    except SyntaxError as e:
        return f"SyntaxError line {e.lineno}: {e.msg}"

def _try(name, prompt, max_tokens):
    if name in SKIP:
        return None
    if name == "groq":
        return groq_chat(prompt, max_tokens)
    if name == "gemini":
        return call_provider("gemini", prompt)
    fn = {"nvidia": fb_nvidia, "openrouter": fb_openrouter, "cloudflare": fb_cloudflare}.get(name)
    return fn(prompt) if fn else None

def long_chat(prompt, max_tokens=1500):
    """Whole script, never cut. Small prompts try Groq first; big ones try large-context providers first."""
    global LAST_WHO
    order = (["groq"] + list(BIG)) if len(prompt) <= FIT_GROQ else (list(BIG) + ["groq"])
    for name in order:
        t = _try(name, prompt, max_tokens)
        if t and t.strip():
            LAST_WHO = name
            return t.strip(), name
    LAST_WHO = None
    return None, None

'''


def rep(old, new, count=1):
    global t
    c = t.count(old)
    if c != count:
        sys.exit(f"STOP: expected {count} match(es), found {c} for: {old[:80]}")
    t = t.replace(old, new)


# second reviewer: never cut, never the same provider as the first reviewer (must run before the generic fn(...) edit)
rep("        if name in SKIP:\n            continue\n        txt = fn(prompt[:20000])",
    "        if name in SKIP or name == LAST_WHO:\n            continue\n        txt = fn(fit(prompt, 120000))")
rep("t = fn(prompt[:20000])", "t = fn(fit(prompt, 60000))")
rep("txt = groq_chat(prompt[:14000], 4000)", "txt = groq_chat(fit(prompt, 14000), 8000)")
rep("return groq_chat(prompt[:14000], 4000)", "return groq_chat(fit(prompt, 14000), 8000)")
rep("return fb_nvidia(prompt[:20000])", "return fb_nvidia(fit(prompt, 60000))")
rep("return fb_openrouter(prompt[:20000])", "return fb_openrouter(fit(prompt, 60000))")
rep("return fb_cloudflare(prompt[:20000])", "return fb_cloudflare(fit(prompt, 60000))")
rep("def oa_chat(base, key, model, prompt, max_tokens=4000):", "def oa_chat(base, key, model, prompt, max_tokens=8000):")

# reviewers see the whole script (numbered), the whole goal, more rules and log
rep("SCRIPT:\n{code[:9000]}", 'SCRIPT (line-numbered as "N| code"; the numbers are not part of the code; cite line numbers as evidence):\n{numbered(code)}', 2)
rep("SCRIPT:\n{code[:6000]}", "SCRIPT:\n{numbered(code)}", 2)
rep("{goals_txt[:2500]}", "{goals_txt[:12000]}", 2)
rep("{goals_txt[:1500]}", "{goals_txt[:12000]}", 2)
rep("{rules_txt()[:1000]}", "{rules_txt()[:4000]}", 3)
rep("{log_tail[-2500:]}", "{log_tail[-6000:]}", 2)
rep("{log_tail[-3000:]}", "{log_tail[-6000:]}")

# route reviews/diagnosis through long_chat
rep("txt = groq_chat(prompt, 2000)", "txt, _w = long_chat(prompt, 2000)")
rep('_rec("pre-review", "groq", time.time() - t0,', '_rec("pre-review", LAST_WHO or "groq", time.time() - t0,')
rep("txt = groq_chat(prompt, 1500)", "txt, _w = long_chat(prompt, 1500)")
rep('_rec("review", "groq", time.time() - t0,', '_rec("review", LAST_WHO or "groq", time.time() - t0,')
rep('return groq_chat(prompt, 500) or ""', 'return long_chat(prompt, 700)[0] or ""')

# optimizer sees its whole prompt
rep("text2, who = ask(prompt)",
    'text2, who = long_chat(prompt, 8000)\n        if not text2:\n            print("optimizer: no model answered, stopping")\n            break')

# helpers go in before the council/optimizer block
rep("def _cfg():", BLOCK + "def _cfg():")

# syntax gate in the main loop
rep("    pre_ok, pre_txt = prereview(goals, code)",
    '    serr = syntax_error(code)\n    if serr:\n        pre_ok, pre_txt = None, ""\n        print("SYNTAX GATE:", serr)\n    else:\n        pre_ok, pre_txt = prereview(goals, code)')
rep("        ok, log = run_kaggle(kid)",
    '        if serr:\n            ok, log = False, "SYNTAX GATE REJECTED THE CODE BEFORE RUNNING (not executed): " + serr + "\\nLikely cause: the model output was cut off. Output the COMPLETE script."\n        else:\n            ok, log = run_kaggle(kid)')
rep('log.startswith("PRE-REVIEW REJECTED")', 'log.startswith(("PRE-REVIEW REJECTED", "SYNTAX GATE"))')

ast.parse(t)
p.write_bytes(t.replace("\n", nl).encode("utf-8"))
print("agent.py: full-script review, syntax gate and prompt fitting added")