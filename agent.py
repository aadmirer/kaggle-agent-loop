import os, json, subprocess, time, glob, re, shutil, requests

GK = os.environ.get("GEMINI_API_KEY")
GROQ = os.environ.get("GROQ_API_KEY")
MAX_TRIES = 5
DEADLINE = time.time() + 330 * 60
G = "https://generativelanguage.googleapis.com/v1beta"
GB = "https://api.groq.com/openai/v1"
NOISE = ("mistune", "nbconvert", "NbConvertApp", "SyntaxWarning", "re.sub(", "cells[i][c]", "__results__.html")

def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr

def read(p):
    return open(p, encoding="utf-8-sig", errors="ignore").read() if os.path.exists(p) else ""

def project_name():
    raw = (os.environ.get("PROJECT") or read("projects/ACTIVE")).strip().splitlines()
    name = raw[0].strip() if raw else ""
    if name and re.fullmatch(r"[A-Za-z0-9._-]+", name) and os.path.isdir("projects/" + name):
        return name
    return ""

PROJECT = project_name()
BASE = ("projects/" + PROJECT) if PROJECT else "."

def P(*parts):
    return "/".join(([BASE] if PROJECT else []) + list(parts))

GOAL_FILE = P("goal.md") if PROJECT and os.path.exists(P("goal.md")) else "goals.md"
PROGRESS = P("progress.md")
KDIR = P("kaggle")

def rules_txt():
    extra = read(P("rules.md")) if PROJECT else ""
    return read("rules.md") + ("\n" + extra if extra else "") + (SMOKE_RULES if SMOKE else "")

print("Project:", PROJECT or "(root files)", "| goal:", GOAL_FILE, "| kaggle dir:", KDIR)

def tg(msg):
    t, c = os.environ.get("TG_TOKEN"), os.environ.get("TG_CHAT_ID")
    if t and c:
        try:
            requests.post(f"https://api.telegram.org/bot{t}/sendMessage",
                          data={"chat_id": c, "text": msg[:3500]}, timeout=20)
        except Exception as e:
            print("telegram failed:", e)

def issue(title, body):
    repo, tok = os.environ.get("GITHUB_REPOSITORY"), os.environ.get("GH_TOKEN")
    if repo and tok:
        try:
            requests.post(f"https://api.github.com/repos/{repo}/issues",
                          headers={"Authorization": f"Bearer {tok}"},
                          json={"title": title, "body": body}, timeout=20)
        except Exception as e:
            print("issue failed:", e)

def gemini_model(exclude=None):
    m = os.environ.get("GEMINI_MODEL")
    if m and not exclude:
        return m
    try:
        r = requests.get(f"{G}/models", params={"pageSize": 100}, headers={"x-goog-api-key": GK}, timeout=30)
        names = [x["name"].split("/")[-1] for x in r.json().get("models", [])
                 if "generateContent" in x.get("supportedGenerationMethods", [])]
    except Exception as e:
        print("gemini model list failed:", e)
        return None
    names = [n for n in names if n != exclude]
    stable = [n for n in names if re.fullmatch(r"gemini-[\d.]+-flash", n)]
    stable.sort(key=lambda n: [int(p) for p in re.findall(r"\d+", n)], reverse=True)
    if stable:
        return stable[0]
    anyflash = [n for n in names if "flash" in n and "lite" not in n]
    return anyflash[0] if anyflash else None

def groq_model():
    m = os.environ.get("GROQ_MODEL")
    if m:
        return m
    try:
        r = requests.get(f"{GB}/models", headers={"Authorization": f"Bearer {GROQ}"}, timeout=30)
        hit = [x["id"] for x in r.json().get("data", []) if "gpt-oss-120b" in x["id"]]
        if hit:
            return hit[0]
    except Exception as e:
        print("groq model list failed:", e)
    return "openai/gpt-oss-120b"

def groq_chat(prompt, max_tokens=800):
    if not GROQ or "groq" in SKIP:
        return None
    for i in range(2):
        try:
            r = requests.post(f"{GB}/chat/completions", headers={"Authorization": f"Bearer {GROQ}"},
                              json={"model": groq_model(), "messages": [{"role": "user", "content": prompt}],
                                    "temperature": 0.1, "max_tokens": max_tokens}, timeout=120)
        except requests.RequestException as e:
            print("groq network error:", e)
            return None
        if r.status_code == 429 and i == 0:
            print("groq rate limited, waiting 30s")
            time.sleep(30)
            continue
        if r.status_code != 200:
            print("groq HTTP", r.status_code, r.text[:200])
            return None
        return (r.json()["choices"][0]["message"].get("content") or "").strip()
    return None

SKIP = read("skip.txt").lower()

def oa_chat(base, key, model, prompt, max_tokens=8000):
    try:
        r = requests.post(f"{base}/chat/completions", headers={"Authorization": f"Bearer {key}"},
                          json={"model": model, "messages": [{"role": "user", "content": prompt}],
                                "temperature": 0.2, "max_tokens": max_tokens}, timeout=300)
    except requests.RequestException as e:
        print(model, "network error:", e)
        return None
    if r.status_code != 200:
        print(model, "HTTP", r.status_code, r.text[:200])
        return None
    try:
        return (r.json()["choices"][0]["message"].get("content") or "").strip() or None
    except Exception:
        return None

def ranked(ids, prefs, limit=3):
    out = []
    for p in prefs:
        for i in ids:
            if p in i.lower() and i not in out:
                out.append(i)
    return out[:limit]

def via_list(base, key, prefs, prompt, only_free=False):
    try:
        r = requests.get(f"{base}/models", headers={"Authorization": f"Bearer {key}"}, timeout=30)
        ids = [x["id"] for x in r.json().get("data", [])]
    except Exception as e:
        print("model list failed:", e)
        return None
    if only_free:
        ids = [i for i in ids if i.endswith(":free")]
    for m in ranked(ids, prefs):
        print("trying", m)
        t = oa_chat(base, key, m, prompt)
        if t:
            return t
    return None

def fb_nvidia(prompt):
    k = os.environ.get("NVIDIA_API_KEY")
    if not k:
        return None
    m = os.environ.get("NVIDIA_MODEL")
    base = "https://integrate.api.nvidia.com/v1"
    if m:
        return oa_chat(base, k, m, prompt)
    return via_list(base, k, ["kimi", "glm", "qwen3", "nemotron", "gpt-oss"], prompt)

def fb_openrouter(prompt):
    k = os.environ.get("OPENROUTER_API_KEY")
    if not k:
        return None
    m = os.environ.get("OPENROUTER_MODEL")
    base = "https://openrouter.ai/api/v1"
    if m:
        return oa_chat(base, k, m, prompt)
    return via_list(base, k, ["qwen3-coder", "glm", "kimi", "gpt-oss", "nemotron", "deepseek", "gemma"], prompt, only_free=True)

def fb_cloudflare(prompt):
    k, acc = os.environ.get("CF_API_TOKEN"), os.environ.get("CF_ACCOUNT_ID")
    if not (k and acc):
        return None
    m = os.environ.get("CF_MODEL") or "@cf/zai-org/glm-4.7-flash"
    return oa_chat(f"https://api.cloudflare.com/client/v4/accounts/{acc}/ai/v1", k, m, prompt)

def fallback_chain(prompt):
    for name, fn in (("nvidia", fb_nvidia), ("openrouter", fb_openrouter), ("cloudflare", fb_cloudflare)):
        if name in SKIP:
            continue
        print("trying fallback writer:", name)
        t = fn(fit(prompt, 60000))
        if t:
            return t, name
    return None, None

GMODEL = gemini_model() if GK and "gemini" not in SKIP else None
print("Writer: gemini model =", GMODEL, "| groq fallback =", bool(GROQ))

def ask(prompt):
    global GMODEL
    last = None
    if GK and GMODEL:
        for i in range(2):
            _l = _h_left("gemini")
            if _l > 30:
                last = "cooling down"
                break
            if _l > 0:
                time.sleep(_l)
            try:
                r = requests.post(f"{G}/models/{GMODEL}:generateContent", headers={"x-goog-api-key": GK},
                                  json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=180)
            except requests.RequestException as e:
                last = str(e); time.sleep(15); continue
            if r.status_code == 429:
                last = "429"; print("gemini rate limited"); time.sleep(40); continue
            if r.status_code >= 500:
                last = str(r.status_code)
                print(f"gemini {r.status_code}, retrying")
                time.sleep(15 * (i + 1))
                if i == 1:
                    alt = gemini_model(exclude=GMODEL)
                    if alt:
                        GMODEL = alt
                        print("switched gemini model to", alt)
                continue
            if r.status_code != 200:
                last = f"{r.status_code} {r.text[:200]}"
                break
            try:
                return r.json()["candidates"][0]["content"]["parts"][0]["text"], "gemini"
            except Exception:
                last = "bad response shape"
    print("Gemini failed (", last, ") -> falling back")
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
    raise RuntimeError("All writers failed (gemini, groq, nvidia, openrouter, cloudflare): " + str(last))

def extract_code(t):
    m = re.search(r"```(?:python)?\n(.*?)```", t, re.S)
    return (m.group(1) if m else t).strip() + "\n"

def parse_log(raw):
    lines = []
    try:
        for item in json.loads(raw):
            tag = "ERR" if item.get("stream_name") == "stderr" else "OUT"
            for ln in str(item.get("data", "")).splitlines():
                if any(n in ln for n in NOISE):
                    continue
                lines.append(f"[{tag}] {ln}")
    except Exception:
        lines = [l for l in raw.splitlines() if not any(n in l for n in NOISE)]
    return "\n".join(lines)

def context_files():
    out, total = "", 0
    for f in sorted(glob.glob("context/**/*", recursive=True) + (glob.glob(P("context") + "/**/*", recursive=True) if PROJECT else [])):
        if os.path.isfile(f) and f.endswith((".py", ".md", ".txt", ".json", ".csv")):
            body = read(f)[:15000]
            if total + len(body) > 40000:
                break
            out += f"\n--- FILE: {f} ---\n{body}\n"
            total += len(body)
    return out or "(none)"

def run_kaggle(kid):
    rc, out = sh(f"kaggle kernels push -p {KDIR}")
    if rc != 0:
        return False, "KAGGLE PUSH FAILED:\n" + out
    time.sleep(20)
    end = min(time.time() + 300 * 60, DEADLINE)
    done = False
    while time.time() < end:
        _, st = sh(f"kaggle kernels status {kid}")
        s = st.lower()
        if "complete" in s or "error" in s or "cancel" in s:
            done = True
            break
        time.sleep(45)
    if not done:
        return False, "Kaggle run timed out or deadline reached"
    shutil.rmtree("out", ignore_errors=True)
    sh(f"kaggle kernels output {kid} -p out")
    raw = ""
    for f in glob.glob("out/**/*.log", recursive=True) + glob.glob("out/**/*.txt", recursive=True):
        raw += read(f)
    return True, (parse_log(raw) if raw else "(no log files found)")

def review(goals_txt, code, log_tail):
    prompt = f"""You are a strict code reviewer. A script claims RESULT: PASS on a Kaggle run.
Decide whether the script GENUINELY verifies the goal, or just prints PASS without checking.

GOAL AND PASS CONDITION:
{goals_txt[:12000]}

PERMANENT RULES:
{rules_txt()[:4000]}

SCRIPT:
{numbered(code)}

RUN LOG (tail):
{log_tail[-6000:]}

Reply with the single word APPROVED if the checks are real and the log supports the pass.
Otherwise reply with DEFECTS: then a short numbered list of what is wrong or unverified."""
    txt = groq_chat(prompt, 800)
    if txt is None:
        return None, "reviewer unavailable"
    return txt.upper().startswith("APPROVED"), txt

def diagnose(goals_txt, code, log_tail):
    prompt = f"""A Kaggle script failed its goal. Give a SHORT diagnosis (max 6 lines): root cause and the exact fix.

GOAL:
{goals_txt[:12000]}

SCRIPT:
{numbered(code)}

LOG TAIL:
{log_tail[-6000:]}"""
    return long_chat(prompt, 700)[0] or ""

def commit(msg):
    sh('git config user.name "agent-bot"')
    sh('git config user.email "agent-bot@users.noreply.github.com"')
    sh(f"git add {PROGRESS} {KDIR}/main.py")
    for _f in (COUNCIL_LOG, ATTEMPTS_LOG):
        if os.path.exists(_f):
            sh(f"git add {_f}")
    sh(f'git commit -m "{msg}"')
    for _k in range(4):
        sh("git pull --rebase")
        _rc, _o = sh("git push")
        if _rc == 0:
            break
        time.sleep(3 + 4 * _k)

import atexit
STATS = []
def _rec(phase, who, secs, note=""):
    STATS.append((globals().get("n", 0), phase, who, round(secs, 1), note))
_sh, _ask, _review, _diag, _rk = sh, ask, review, diagnose, run_kaggle
def sh(cmd):
    t = time.time(); r = _sh(cmd); d = time.time() - t
    if cmd.startswith("kaggle kernels push"): _rec("kaggle push", "kaggle", d)
    elif cmd.startswith("kaggle kernels output"): _rec("kaggle download", "kaggle", d)
    elif cmd.startswith("git push") or cmd.startswith("git pull"): _rec("git sync", "github", d)
    return r
def ask(prompt):
    t = time.time(); text, w = _ask(prompt)
    _rec("write code", w, time.time() - t, f"{len(text)} chars"); return text, w
def review(g, c, l):
    t = time.time(); a, x = _review(g, c, l)
    _rec("review", "groq", time.time() - t, {True: "approved", False: "rejected", None: "unavailable"}[a]); return a, x
def diagnose(g, c, l):
    t = time.time(); d = _diag(g, c, l)
    _rec("diagnose", "groq", time.time() - t, f"{len(d)} chars"); return d
def run_kaggle(k):
    t = time.time(); ok, log = _rk(k); tot = time.time() - t
    cur = globals().get("n", 0)
    sub = sum(s[3] for s in STATS if s[0] == cur and s[1] in ("kaggle push", "kaggle download"))
    _rec("kaggle queue+run", "kaggle", tot - sub, "ok" if ok else "failed"); return ok, log
T0 = time.time()
def _report():
    out = ["TIMING REPORT  total %.0fs" % (time.time() - T0), "%-3s %-17s %-11s %8s  %s" % ("#", "step", "who", "seconds", "note")]
    for s in STATS:
        out.append("%-3s %-17s %-11s %8s  %s" % s)
    by_phase, by_who = {}, {}
    for s in STATS:
        by_phase[s[1]] = by_phase.get(s[1], 0) + s[3]
        by_who[s[2]] = by_who.get(s[2], 0) + s[3]
    out.append("BY STEP:  " + ", ".join(f"{k} {v:.0f}s" for k, v in sorted(by_phase.items(), key=lambda x: -x[1])))
    out.append("BY MODEL: " + ", ".join(f"{k} {v:.0f}s" for k, v in sorted(by_who.items(), key=lambda x: -x[1])))
    txt = "\n".join(out)
    print(txt); tg(txt)
atexit.register(_report)

PRE_REJECTS = 0

def _verdict(txt):
    u = (txt or "").upper().replace("*", "").replace("`", "")
    if "VERDICT: REJECTED" in u:
        return False
    if "VERDICT: APPROVED" in u:
        return True
    return None

def _second(prompt):
    for name, fn in (("nvidia", fb_nvidia), ("cloudflare", fb_cloudflare), ("openrouter", fb_openrouter)):
        if name in SKIP or name == LAST_WHO:
            continue
        txt = fn(fit(prompt, 120000))
        if txt:
            return txt, name
    return None, None

def prereview(goals_txt, code):
    """Review the code BEFORE the Kaggle run. Returns (True/False/None, text)."""
    prompt = f"""You are a strict senior code reviewer. This script has NOT been run yet.
Find real defects that would make it fail or pass falsely: data leakage, hardcoded answers,
a pass condition that is not truly checked, missing output files, wrong file paths, wrong row counts,
unhandled imports. Do not nitpick style.
Values stated in the goal (row counts, thresholds, column names) are requirements, not hardcoding.
Printing diagnostics before the final RESULT line is allowed. Reject ONLY for a defect that would make the script
fail a stated pass clause or print PASS without checking it. When unsure, APPROVE.

GOAL AND PASS CONDITION:
{goals_txt[:12000]}

PERMANENT RULES:
{rules_txt()[:4000]}

SCRIPT (line-numbered as "N| code"; the numbers are not part of the code; cite line numbers as evidence):
{numbered(code)}

Reply with exactly one first line: VERDICT: APPROVED or VERDICT: REJECTED. Then a numbered list of real defects (or "none"), max 150 words."""
    t0 = time.time()
    txt, _w = long_chat(prompt, 2000)
    _rec("pre-review", LAST_WHO or "groq", time.time() - t0, "unavailable" if not txt else str(_verdict(txt)))
    if not txt:
        return None, "pre-reviewer unavailable"
    return _verdict(txt), txt

def review(goals_txt, code, log_tail):
    """Post-run review: clause-by-clause with log evidence, then a second model family."""
    prompt = f"""You are a strict reviewer. A script claims RESULT: PASS on a Kaggle run.
Check EVERY clause of the pass condition separately. For each clause write one line:
CLAUSE k: OK or FAIL - evidence: quote the exact log line or code line that proves it.
If you cannot quote evidence from the log or code, mark that clause FAIL.
Also FAIL the whole thing if the script hardcodes results, leaks held-out data, or only prints PASS without checking.

GOAL AND PASS CONDITION:
{goals_txt[:12000]}

PERMANENT RULES:
{rules_txt()[:4000]}

SCRIPT (line-numbered as "N| code"; the numbers are not part of the code; cite line numbers as evidence):
{numbered(code)}

RUN LOG (tail):
{log_tail[-6000:]}

Finish with exactly one last line: VERDICT: APPROVED or VERDICT: REJECTED."""
    t0 = time.time()
    txt, _w = long_chat(prompt, 1500)
    v = _verdict(txt)
    _rec("review", LAST_WHO or "groq", time.time() - t0, "unavailable" if not txt else str(v))
    if v is None:
        print("groq review unavailable or unclear, using second reviewer only")
        t1 = time.time()
        txt2, who = _second(prompt)
        if txt2 is None:
            return None, "no reviewer available"
        v2 = _verdict(txt2)
        _rec("review 2", who, time.time() - t1, str(v2))
        if v2 is None:
            return None, who + " verdict unclear: " + txt2[:300]
        return v2, who.upper() + (" APPROVED" if v2 else " REJECTED") + " (only reviewer):\n" + txt2
    if v is False:
        return False, "GROQ REJECTED:\n" + txt
    t1 = time.time()
    txt2, who = _second(prompt)
    if txt2 is None:
        return True, txt + "\n[second reviewer unavailable]"
    v2 = _verdict(txt2)
    _rec("review 2", who, time.time() - t1, str(v2))
    if v2 is False:
        return False, who.upper() + " REJECTED:\n" + txt2
    return True, txt + "\n[second reviewer " + who + ": " + ("approved" if v2 else "unclear") + "]"

import sys as _sys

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
        new_text = _scrub((read(ATTEMPTS_LOG) + body)[-60000:])
        with open(ATTEMPTS_LOG, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(new_text)
    except OSError as e:
        print("attempt report failed:", e)

_PRE = {}

def cached_prereview(goals_txt, code):
    key = hash(code)
    if key not in _PRE:
        _PRE[key] = prereview(goals_txt, code)
    return _PRE[key]

def _pre_repair_v1(prompt, code, max_fix=2):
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

import ast as _ast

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

def _cfg():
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
SMOKE = str(_setting("SMOKE", "smoke", False)).lower() in ("1", "true", "yes", "on")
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
        c2 = patch_repair(why, code) if PATCH_MODE else None
        if c2 is None:
            text2, who2 = long_chat(p2, 8000)
            if not text2:
                print("pre-repair: no model answered")
                break
            c2 = extract_code(text2)
        if c2.strip():
            code = c2
    return code


def call_provider(name, prompt):
    if name in SKIP:
        return None
    if name == "gemini":
        if not (GK and GMODEL):
            return None
        for i in range(3):
            _l = _h_left("gemini")
            if _l > 30:
                return None
            if _l > 0:
                time.sleep(_l)
            try:
                r = requests.post(f"{G}/models/{GMODEL}:generateContent", headers={"x-goog-api-key": GK},
                                  json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=180)
            except requests.RequestException as e:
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
            if r.status_code == 429 or r.status_code >= 500:
                _m = re.search(r'"retryDelay":\s*"(\d+)', r.text)
                time.sleep(min(int(_m.group(1)) + 3, 120) if _m else 20)
                continue
            return None
        return None
    if name == "groq":
        return groq_chat(fit(prompt, 14000), 8000)
    if name == "nvidia":
        return fb_nvidia(fit(prompt, 60000))
    if name == "openrouter":
        return fb_openrouter(fit(prompt, 60000))
    if name == "cloudflare":
        return fb_cloudflare(fit(prompt, 60000))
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
        text2, who = long_chat(prompt, 8000)
        if not text2:
            print("optimizer: no model answered, stopping")
            break
        cand = extract_code(text2)
        with open(KDIR + "/main.py", "w", encoding="utf-8", newline="\n") as fh:
            fh.write(cand)
        s_ok, s_out = cached_smoke(cand)
        if not s_ok:
            ok2, lg = False, "SMOKE FAILED (not run on Kaggle):\n" + s_out
        else:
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

# ---- provider health tracking + patch mode ----
PATCH_MODE = str(_setting("PATCH_MODE", "patch_mode", False)).lower() in ("1", "true", "yes", "on")
_HOSTS = (("generativelanguage.googleapis.com", "gemini"), ("api.groq.com", "groq"),
          ("integrate.api.nvidia.com", "nvidia"), ("openrouter.ai", "openrouter"),
          ("api.cloudflare.com", "cloudflare"))
_HEALTH = {}
_real_post = requests.post

def _h_key(url, kw):
    for host, name in _HOSTS:
        if host in str(url):
            if name in ("nvidia", "openrouter"):
                m = (kw.get("json") or {}).get("model") if isinstance(kw.get("json"), dict) else None
                return name + ":" + str(m)
            return name
    return None

def _h_left(key):
    st = _HEALTH.get(key)
    return max(0.0, st["until"] - time.time()) if st else 0.0

def _h_ok(key):
    return _h_left(key) <= 0

def _h_soonest():
    left = [_h_left(k) for k in _HEALTH]
    left = [x for x in left if x > 0]
    return min(left) if left else None

def _h_note(key, status, text=""):
    st = _HEALTH.setdefault(key, {"fails": 0, "until": 0.0})
    if status == 200:
        st["fails"] = 0
        st["until"] = 0.0
        return
    cool = 0
    if status == 429:
        st["fails"] += 1
        m = re.search(r'"retryDelay":\s*"(\d+)', text or "")
        cool = int(m.group(1)) + 5 if m else min(60 * 2 ** (st["fails"] - 1), 600)
        cool = min(cool, 900)
    elif status == 0 or status >= 500:
        st["fails"] += 1
        if st["fails"] >= 2:
            cool = min(60 * 2 ** (st["fails"] - 2), 600)
    if cool:
        st["until"] = time.time() + cool
        print(f"health: {key} cooling down {cool}s after HTTP {status}")

def _fake_response(key):
    r = requests.Response()
    r.status_code = 503
    r._content = ('{"error": "skipped: ' + key + ' is cooling down"}').encode()
    r.encoding = "utf-8"
    return r

def _hpost(url, *a, **kw):
    key = _h_key(url, kw)
    if key is None:
        return _real_post(url, *a, **kw)
    if _h_left(key) > 0:
        print(f"health: skipping {key} (cooling down {_h_left(key):.0f}s more)")
        return _fake_response(key)
    try:
        r = _real_post(url, *a, **kw)
    except requests.RequestException:
        _h_note(key, 0)
        raise
    _h_note(key, r.status_code, r.text[:500] if r.status_code == 429 else "")
    return r

requests.post = _hpost

_ask_plain = ask
def ask(prompt):
    """Writer call. If every provider is cooling down, wait for the first to come back instead of crashing."""
    for k in range(4):
        try:
            return _ask_plain(prompt)
        except RuntimeError:
            w = _h_soonest()
            if k == 3 or w is None:
                raise
            print(f"health: all writers failed, waiting {min(w + 2, 300):.0f}s for a provider to recover")
            time.sleep(min(w + 2, 300))

PATCH_RULES = """

PATCH MODE (this OVERRIDES the 'reply with the full main.py' rule above). Do NOT rewrite the whole script.
Fix what the last output / review / diagnosis shows is wrong, plus any other defect you are certain about.
Reply with one or more edit blocks and nothing else, exactly in this format:
<<<<<<< SEARCH
(lines copied EXACTLY from the CURRENT main.py, keep indentation, enough lines to be unique)
=======
(the replacement lines)
>>>>>>> REPLACE
Rules: each SEARCH text must appear exactly once in the current main.py. Keep blocks small and few. To delete code leave the
replacement empty. The result must still be one complete working script and RESULT: PASS / RESULT: FAIL must stay honest."""

_EDIT_RE = re.compile(r"<<<<<<<[ \t]*SEARCH[ \t]*\n(.*?)\n=======[ \t]*\n(.*?)\n?>>>>>>>[ \t]*REPLACE", re.S)

def _shift(lines, delta):
    out = []
    for x in lines:
        if not x.strip():
            out.append(x)
        elif delta > 0:
            out.append(" " * delta + x)
        else:
            lead = len(x) - len(x.lstrip(" "))
            out.append(x[min(lead, -delta):])
    return out

def apply_edits(code, text):
    """Apply SEARCH/REPLACE blocks. Returns (new_code, message) or (None, reason)."""
    edits = _EDIT_RE.findall(text or "")
    if not edits:
        return None, "no edit blocks"
    for s, r in edits:
        s = s.strip("\n")
        if not s.strip():
            return None, "empty SEARCH block"
        n = code.count(s)
        if n == 1:
            code = code.replace(s, r, 1)
            continue
        if n > 1:
            return None, f"SEARCH text is ambiguous ({n} matches)"
        cl = code.split("\n")
        sl = s.split("\n")
        key = [x.strip() for x in sl]
        hits = [i for i in range(len(cl) - len(sl) + 1) if [x.strip() for x in cl[i:i + len(sl)]] == key]
        if len(hits) != 1:
            return None, "SEARCH text not found" if not hits else f"SEARCH text is ambiguous ({len(hits)} matches)"
        i = hits[0]
        a = len(sl[0]) - len(sl[0].lstrip())
        b = len(cl[i]) - len(cl[i].lstrip())
        rl = r.split("\n") if r != "" else []
        cl[i:i + len(sl)] = _shift(rl, b - a) if a != b else rl
        code = "\n".join(cl)
    if not code.endswith("\n"):
        code += "\n"
    serr = syntax_error(code)
    if serr:
        return None, "result does not parse: " + serr
    return code, f"{len(edits)} edit(s) applied"

def try_patch(prompt):
    """Ask the writer for edits to the current main.py. Returns (code, label) or None (caller does a full rewrite)."""
    cur = read(KDIR + "/main.py")
    try:
        text, who = ask(prompt + PATCH_RULES)
    except RuntimeError as e:
        print("patch mode: no writer answered:", str(e)[:200])
        return None
    new, msg = apply_edits(cur, text)
    if new is None and msg == "no edit blocks":
        c = extract_code(text)
        if c.strip() and not syntax_error(c) and len(c) > 0.6 * len(cur):
            print("patch mode: model sent a full script, using it")
            return c, "full:" + who
    if new is None:
        print("patch mode:", msg, "-> falling back to a full rewrite")
        return None
    print("patch mode:", msg, "by", who)
    return new, "patch:" + who

def patch_repair(why, code):
    """Pre-repair by edits with a small prompt. Returns new code or None."""
    p = ("You fix ONE Python script that runs on a Kaggle notebook kernel.\n\nPERMANENT RULES:\n" + rules_txt()
         + "\n\nGOAL (success criteria are authoritative):\n" + goals[:6000]
         + "\n\nFINDINGS FROM A PRE-RUN CHECK (fix every REAL defect, ignore false alarms):\n" + why[:3500]
         + "\n\nCURRENT main.py:\n" + code + PATCH_RULES)
    text, who = long_chat(p, 4000)
    if not text:
        return None
    new, msg = apply_edits(code, text)
    if new is None:
        print("pre-repair patch:", msg, "-> trying a full rewrite")
        return None
    print("pre-repair patch:", msg, "by", who)
    return new

kid = json.loads(read(KDIR + "/kernel-metadata.json"))["id"]
goals = read(GOAL_FILE)
last_tail = ""

for n in range(1, MAX_TRIES + 1):
    if time.time() > DEADLINE:
        break
    prompt = f"""You write ONE Python script that runs on a Kaggle notebook kernel.

PERMANENT RULES (always follow, highest priority):
{rules_txt()}

GOAL (success criteria are authoritative):
{goals}

REFERENCE FILES:
{context_files()}

PROGRESS NOTES (lines starting with USER GUIDANCE come from the user and override your assumptions):
{read(PROGRESS)[-3000:]}

CURRENT kaggle/main.py:
{read(KDIR + '/main.py')}

OUTPUT, REVIEW AND DIAGNOSIS FROM THE LAST ATTEMPT (empty on first try):
{last_tail}

Rules:
- Reply with only the full contents of main.py in one python code block. No explanation.
- Genuinely test the goal. Print "RESULT: PASS" only if the success criteria are truly met, otherwise print "RESULT: FAIL" and why.
- Never print secrets.
"""
    _pt = try_patch(prompt) if (PATCH_MODE and last_tail and len(read(KDIR + "/main.py")) > 300) else None
    if _pt:
        code, writer = _pt
    else:
        text, writer = council_ask(prompt) or ask(prompt)
        code = extract_code(text)
    code = pre_repair(prompt, code)
    with open(KDIR + "/main.py", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(code)

    ok, log = True, ""
    serr = syntax_error(code)
    if serr:
        pre_ok, pre_txt = None, ""
        print("SYNTAX GATE:", serr)
    else:
        pre_ok, pre_txt = cached_prereview(goals, code)
    if pre_ok is False and PRE_REJECTS < 2:
        PRE_REJECTS += 1
        ok = False
        log = "PRE-REVIEW REJECTED THE CODE BEFORE RUNNING (not executed):\n" + pre_txt
        print(log[:800])
    else:
        if serr:
            ok, log = False, "SYNTAX GATE REJECTED THE CODE BEFORE RUNNING (not executed): " + serr + "\nLikely cause: the model output was cut off. Output the COMPLETE script."
        else:
            ok, log = run_kaggle(kid)
    tail = "\n".join(log.splitlines()[-200:])
    passed = ok and "RESULT: PASS" in log
    note = ""
    if passed:
        appr, rtxt = review(goals, code, tail)
        print("reviewer:", rtxt[:600])
        if appr is False:
            passed = False
            note = "REVIEWER REJECTED THE PASS:\n" + rtxt
        elif appr is None:
            note = "(PASS was NOT reviewed)"
        else:
            note = "(reviewed)"
    else:
        d = "" if log.startswith(("PRE-REVIEW REJECTED", "SYNTAX GATE")) else diagnose(goals, code, tail)
        if d:
            note = "DIAGNOSIS:\n" + d
    if pre_ok is False and not log.startswith("PRE-REVIEW REJECTED"):
        note = "PRE-RUN REVIEW FINDINGS (script was run anyway):\n" + pre_txt[:1500] + "\n" + note
    verdict = "PASS" if passed else "FAIL"
    print(f"--- attempt {n}/{MAX_TRIES} writer={writer}: {verdict} ---\n{tail[-1500:]}")
    if note:
        print(note[:800])
    with open(PROGRESS, "a", encoding="utf-8") as fh:
        fh.write(f"\n- {time.strftime('%Y-%m-%d %H:%M')} UTC attempt {n}/{MAX_TRIES} ({writer}): {verdict}\n")
    write_attempt_report(n, writer, verdict, pre_ok, pre_txt, log, note)
    commit(f"agent attempt {n}: {verdict}")
    if passed:
        tg(f"PASS on attempt {n}/{MAX_TRIES} {note}\n\n{tail[-1200:]}")
        run_optimizer(goals, code, log)
        raise SystemExit(0)
    last_tail = tail[-3000:] + "\n" + note

msg = f"PROJECT: {PROJECT or '(root)'}\nStuck after {MAX_TRIES} tries. Last output:\n\n{last_tail[-1500:]}"
issue("Agent stuck: " + (PROJECT or "root") + " needs your input", msg + "\n\nComment here with guidance (start with RULE: to make it permanent), and the agent restarts.")
tg(msg)
raise SystemExit(1)