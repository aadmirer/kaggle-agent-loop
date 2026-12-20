"""
Council mode: several models each write main.py, critique each other, revise, and a judge merges the best.
Used by agent.py when project.json has "council": true (or env COUNCIL=1).
call(name, prompt) -> text or None   (provided by agent.py)
"""
import ast
import re
import time

ORDER = ("gemini", "nvidia", "openrouter", "groq", "cloudflare")
JUDGE_ORDER = ("gemini", "nvidia", "openrouter", "cloudflare", "groq")

CRITIQUE = """You are a strict senior reviewer and performance engineer. Review the script below against the task.
Find REAL problems only: bugs, violated requirements, data leakage, fake or missing checks, wrong thresholds,
output-file/format mistakes, unhandled imports, and performance bottlenecks (redundant refits, serial loops, missing n_jobs).
Numbered list, max 12 items, each with the concrete fix. If there is nothing real, reply exactly: NONE

TASK (rules and goal):
{spec}

SCRIPT (line-numbered as "N| code"; the numbers are not part of the code; cite line numbers):
{code}
"""

REVISE = """You wrote the script below. A reviewer sent the critique below.
For each numbered point decide VALID or INVALID with one short reason, then output the corrected FULL script in ONE python code block.
Do not weaken any pass condition. Keep every requirement. Fix the valid points. Keep it compact.

TASK (rules and goal):
{spec}

YOUR SCRIPT:
{code}

CRITIQUE:
{critique}
"""

JUDGE = """You are the final judge. Below are {n} candidate scripts for the same task, each already revised after review.
Produce ONE final script: pick the best candidate or merge the best parts. It must satisfy EVERY pass clause, be honest
(no hardcoded or faked results), be as fast as possible, and be easy to verify. Keep it compact.
Reply with only the full final script in ONE python code block.

TASK (rules and goal):
{spec}

{cands}
"""


def _num(code):
    return "\n".join(f"{i + 1:4d}| {ln}" for i, ln in enumerate(code.splitlines()))


def _others(names, author):
    """Other providers, large-context first (Groq last), so long prompts are never cut."""
    return [n for n in JUDGE_ORDER if n in names and n != author]


def _ask_any(call, order, prompt):
    for n in order:
        if n == "groq" and len(prompt) > 16000:
            continue  # Groq cannot take it whole; a cut prompt gives bogus findings
        t = call(n, prompt)
        if t and t.strip():
            return t.strip(), n
    return "", None


def _ok(code):
    try:
        ast.parse(code)
        return bool(code.strip())
    except SyntaxError:
        return False


def _count(critique):
    return len(re.findall(r"(?m)^\s*\d+[.)]\s", critique or ""))


def run(prompt, spec, call, names, extract, size=3, log=print):
    t0 = time.time()
    tr = ["# Council transcript", ""]
    cands = {}
    for n in [x for x in ORDER if x in names]:
        if len(cands) >= size:
            break
        t = call(n, prompt)
        c = extract(t) if t else ""
        if c.strip() and _ok(c):
            cands[n] = c
            log(f"council: candidate from {n} ({len(c)} chars)")
        else:
            why = "no answer (see HTTP lines above)" if not t else f"unusable code, {len(c)} chars, ends: {c.strip()[-60:]!r}"
            log(f"council: {n} gave no usable candidate - {why}")
            tr.append(f"{n}: no usable candidate - {why}")
    if not cands:
        return None
    authors = list(cands)
    tr.append(f"Authors: {', '.join(authors)}")
    if len(authors) == 1:
        a = authors[0]
        tr.append("Only one candidate; no debate.")
        return {"text": "```python\n" + cands[a] + "```", "label": f"council-solo:{a}", "transcript": "\n".join(tr)}

    crit = {}
    for a in authors:
        cp = CRITIQUE.format(spec=spec[:12000], code=_num(cands[a]))
        ct, critic = _ask_any(call, _others(names, a) or [a], cp)
        crit[a] = (critic, ct)
        log(f"council: {critic} reviewed {a}: {_count(ct)} defects")
        tr += [f"## Critique of {a}'s script by {critic} ({_count(ct)} items)", ct[:4000] or "(no answer from any reviewer)", ""]

    rev = {}
    for a in authors:
        critic, ct = crit[a]
        if not ct or ct.upper().startswith("NONE"):
            rev[a] = cands[a]
            continue
        rp = REVISE.format(spec=spec[:12000], code=cands[a], critique=ct[:4000])
        order = ([a] + _others(names, a)) if (a != "groq" or len(rp) <= 16000) else (_others(names, a) + [a])
        rt, who = _ask_any(call, order, rp)
        rc = extract(rt) if rt else ""
        if rc.strip() and _ok(rc):
            rev[a] = rc
            log(f"council: {a}'s script revised by {who}")
        else:
            rev[a] = cands[a]
            log(f"council: revision of {a}'s script unusable, kept original")
    tr.append("Revised: " + ", ".join(f"{a} ({len(rev[a])} chars)" for a in authors))
    tr.append("")

    final, judge = None, None
    for j in [x for x in JUDGE_ORDER if x in names]:
        cap = 5000 if j == "groq" else 20000
        blob = "\n\n".join(f"=== CANDIDATE {chr(65 + i)} (by {a}) ===\n{rev[a][:cap]}" for i, a in enumerate(authors))
        jp = JUDGE.format(n=len(authors), spec=spec[:12000], cands=blob)
        if j == "groq" and len(jp) > 16000:
            log("council: judge groq skipped (prompt too long for it)")
            continue
        jt = call(j, jp)
        jc = extract(jt) if jt else ""
        if jc.strip() and _ok(jc):
            final, judge = jc, j
            break
        log(f"council: judge {j} gave no usable script")
    if final is None:
        judge = "fallback"
        final = rev[authors[0]]
        tr.append("No judge produced a usable script; using the first revised candidate.")
    tr.append(f"Judge: {judge}; final {len(final)} chars; total {time.time() - t0:.0f}s")
    label = "council:" + "+".join(authors) + f" judge={judge}"
    return {"text": "```python\n" + final + "```", "label": label, "transcript": "\n".join(tr)}