#!/usr/bin/env python3
"""
Run from repo root after wire_projects.py, wire_council.py, wire_fullreview.py.
1. attempts.md per project: every attempt's pre-review text, run log tail, diagnosis and console lines (secrets scrubbed).
2. Provider failures (HTTP status, bad response) are printed for the Gemini calls used by council/review.
3. Pre-repair loop: syntax / pre-review defects are fixed BEFORE a Kaggle attempt is spent (max 2 rounds, whole script).
4. Big writer prompts go to large-context providers before Groq.
5. Pre-review findings that were not enforced are still passed to the next attempt.
Exact-match edits; aborts (writes nothing) if an anchor is missing or the result does not parse.
"""
import ast
import sys
from pathlib import Path

p = Path("agent.py")
t = p.read_bytes().decode("utf-8")
if "def long_chat(" not in t:
    sys.exit("STOP: run the earlier wire scripts first")
if "def pre_repair(" in t:
    print("agent.py already has diagnostics + pre-repair")
    sys.exit(0)
nl = "\r\n" if "\r\n" in t else "\n"
t = t.replace("\r\n", "\n")

BLOCK = r'''import sys as _sys

class _Tee:
    def __init__(self, stream):
        self._s = stream
        self.parts = []
    def write(self, text):
        self.parts.append(text)
        return self._s.write(text)
    def flush(self):
        return self._s.flush()
    def __getattr__(self, name):
        return getattr(self._s, name)

TEE = _Tee(_sys.stdout)
_sys.stdout = TEE
ATTEMPTS_LOG = P("attempts.md")
_SECRET_ENVS = ("GEMINI_API_KEY", "GROQ_API_KEY", "NVIDIA_API_KEY", "OPENROUTER_API_KEY", "CF_API_TOKEN",
                "CF_ACCOUNT_ID", "TG_TOKEN", "TG_CHAT_ID", "KAGGLE_API_TOKEN", "GH_TOKEN")

def _scrub(text):
    for k in _SECRET_ENVS:
        v = os.environ.get(k)
        if v and len(v) >= 6:
            text = text.replace(v, "***")
    return text

def write_attempt_report(n, writer, verdict, pre_ok, pre_txt, log_text, note):
    console = "".join(TEE.parts)
    TEE.parts.clear()
    if len(console) > 14000:
        console = console[:7000] + "\n...[middle cut]...\n" + console[-7000:]
    body = (f"\n## Attempt {n} - {verdict} - {time.strftime('%Y-%m-%d %H:%M')} UTC - writer {writer}\n"
            f"pre-review verdict: {pre_ok}\n{(pre_txt or '')[:3000]}\n\n"
            f"run log tail:\n{log_text[-2500:]}\n\nnote:\n{note[:2500]}\n\nconsole:\n{console}\n")
    try:
        with open(ATTEMPTS_LOG, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(_scrub((read(ATTEMPTS_LOG) + body)[-60000:]))
    except OSError as e:
        print("attempt report failed:", e)

_PRE = {}

def cached_prereview(goals_txt, code):
    key = hash(code)
    if key not in _PRE:
        _PRE[key] = prereview(goals_txt, code)
    return _PRE[key]

def pre_repair(prompt, code, max_fix=2):
    """Cheap inner loop: fix syntax / pre-review defects BEFORE a Kaggle attempt is spent. Whole script, large-context models first."""
    for k in range(max_fix):
        serr = syntax_error(code)
        if serr:
            why = "The script does not parse: " + serr + ". The model output was probably cut off. Output the COMPLETE script."
        else:
            ok_, txt = cached_prereview(goals, code)
            if ok_ is not False:
                return code
            why = txt
        print(f"pre-repair round {k + 1}: fixing before any Kaggle run")
        p2 = (prompt + "\n\nYOUR PREVIOUS SCRIPT FAILED THE PRE-RUN REVIEW. Fix every real defect below and reply with the full corrected main.py in one python code block.\nFINDINGS:\n"
              + why[:3000] + "\n\nPREVIOUS SCRIPT:\n" + code)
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


rep("import ast as _ast\n", BLOCK + "import ast as _ast\n")

# gemini failures become visible
rep("""            except requests.RequestException:
                time.sleep(15)
                continue
            if r.status_code == 200:
                try:
                    return r.json()["candidates"][0]["content"]["parts"][0]["text"]
                except Exception:
                    return None
            if r.status_code == 429 or r.status_code >= 500:""",
    """            except requests.RequestException as e:
                print("gemini (council/review) network error:", e)
                time.sleep(15)
                continue
            if r.status_code == 200:
                try:
                    return r.json()["candidates"][0]["content"]["parts"][0]["text"]
                except Exception:
                    print("gemini (council/review) bad response shape:", r.text[:300])
                    return None
            print("gemini (council/review) HTTP", r.status_code, r.text[:200])
            if r.status_code == 429 or r.status_code >= 500:""")

# big writer prompts: large-context providers before Groq
rep("""    print("Gemini failed (", last, ") -> falling back to Groq")
    txt = groq_chat(fit(prompt, 14000), 8000)
    if txt:
        return txt, "groq"
    t2, who = fallback_chain(prompt)
    if t2:
        return t2, who
""", """    print("Gemini failed (", last, ") -> falling back")
    if len(prompt) > FIT_GROQ:
        t2, who = fallback_chain(prompt)
        if t2:
            return t2, who
    txt = groq_chat(fit(prompt, 14000), 8000)
    if txt:
        return txt, "groq"
    if len(prompt) <= FIT_GROQ:
        t2, who = fallback_chain(prompt)
        if t2:
            return t2, who
""")

# commit also adds the attempt report
rep("""    if os.path.exists(COUNCIL_LOG):
        sh(f"git add {COUNCIL_LOG}")""", """    for _f in (COUNCIL_LOG, ATTEMPTS_LOG):
        if os.path.exists(_f):
            sh(f"git add {_f}")""")

# main loop
rep("    code = extract_code(text)\n", "    code = extract_code(text)\n    code = pre_repair(prompt, code)\n")
rep("        pre_ok, pre_txt = prereview(goals, code)", "        pre_ok, pre_txt = cached_prereview(goals, code)")
rep('    verdict = "PASS" if passed else "FAIL"\n',
    '    if pre_ok is False and not log.startswith("PRE-REVIEW REJECTED"):\n        note = "PRE-RUN REVIEW FINDINGS (script was run anyway):\\n" + pre_txt[:1500] + "\\n" + note\n    verdict = "PASS" if passed else "FAIL"\n')
rep('    commit(f"agent attempt {n}: {verdict}")', '    write_attempt_report(n, writer, verdict, pre_ok, pre_txt, log, note)\n    commit(f"agent attempt {n}: {verdict}")')

ast.parse(t)
p.write_bytes(t.replace("\n", nl).encode("utf-8"))
print("agent.py: attempts.md, provider error lines, pre-repair loop, big-prompt routing added")