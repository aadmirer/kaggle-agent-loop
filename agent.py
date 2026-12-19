import os, json, subprocess, time, glob, re, shutil, requests

KEY = os.environ["GEMINI_API_KEY"]
MAX_TRIES = 5
DEADLINE = time.time() + 40 * 60
G = "https://generativelanguage.googleapis.com/v1beta"

def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr

def read(p):
    return open(p, encoding="utf-8-sig", errors="ignore").read() if os.path.exists(p) else ""

def tg(msg):
    t, c = os.environ.get("TG_TOKEN"), os.environ.get("TG_CHAT_ID")
    if t and c:
        try:
            requests.post(f"https://api.telegram.org/bot{t}/sendMessage",
                          data={"chat_id": c, "text": msg[:3500]}, timeout=20)
        except Exception as e:
            print("telegram failed:", e)

def pick_model(exclude=None):
    m = os.environ.get("GEMINI_MODEL")
    if m:
        return m
    r = requests.get(f"{G}/models", params={"pageSize": 100},
                     headers={"x-goog-api-key": KEY}, timeout=30)
    names = [x["name"].split("/")[-1] for x in r.json().get("models", [])
             if "generateContent" in x.get("supportedGenerationMethods", [])]
    names = [n for n in names if n != exclude]
    stable = [n for n in names if re.fullmatch(r"gemini-[\d.]+-flash", n)]
    stable.sort(key=lambda n: [int(p) for p in re.findall(r"\d+", n)], reverse=True)
    if stable:
        return stable[0]
    anyflash = [n for n in names if "flash" in n and "lite" not in n]
    if anyflash:
        return anyflash[0]
    raise SystemExit("No Gemini flash model found. Models seen: " + ", ".join(names[:20]))

MODEL = pick_model()
print("Using model:", MODEL)

def ask(prompt):
    global MODEL
    last = None
    for i in range(6):
        try:
            r = requests.post(f"{G}/models/{MODEL}:generateContent",
                              headers={"x-goog-api-key": KEY},
                              json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=180)
        except requests.RequestException as e:
            last = str(e); print("network error:", e); time.sleep(20); continue
        if r.status_code == 429:
            print("rate limited, waiting 65s"); time.sleep(65); continue
        if r.status_code >= 500:
            last = f"{r.status_code}"
            wait = 15 * (i + 1)
            print(f"Gemini {r.status_code}, retry in {wait}s")
            time.sleep(wait)
            if i == 2:
                alt = pick_model(exclude=MODEL)
                if alt:
                    print("switching model to", alt); MODEL = alt
            continue
        r.raise_for_status()
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]
    raise RuntimeError("Gemini failed after retries: " + str(last))
def extract_code(t):
    m = re.search(r"```(?:python)?\n(.*?)```", t, re.S)
    return (m.group(1) if m else t).strip() + "\n"

def issue(title, body):
    repo, tok = os.environ.get("GITHUB_REPOSITORY"), os.environ.get("GH_TOKEN")
    if repo and tok:
        requests.post(f"https://api.github.com/repos/{repo}/issues",
                      headers={"Authorization": f"Bearer {tok}"},
                      json={"title": title, "body": body}, timeout=20)

def run_kaggle(kid):
    rc, out = sh("kaggle kernels push -p kaggle")
    if rc != 0:
        return False, "KAGGLE PUSH FAILED:\n" + out
    time.sleep(20)
    end = time.time() + 20 * 60
    while time.time() < end and time.time() < DEADLINE:
        _, st = sh(f"kaggle kernels status {kid}")
        s = st.lower()
        if "complete" in s or "error" in s or "cancel" in s:
            break
        time.sleep(30)
    else:
        return False, "Kaggle run timed out"
    shutil.rmtree("out", ignore_errors=True)
    sh(f"kaggle kernels output {kid} -p out")
    log = ""
    for f in glob.glob("out/**/*", recursive=True):
        if os.path.isfile(f) and f.endswith((".log", ".txt")):
            log += read(f)
    return True, log

def commit(msg):
    sh('git config user.name "agent-bot"')
    sh('git config user.email "agent-bot@users.noreply.github.com"')
    sh("git add progress.md kaggle/main.py")
    sh(f'git commit -m "{msg}"')
    sh("git pull --rebase")
    sh("git push")

GROQ = os.environ.get("GROQ_API_KEY")
GB = "https://api.groq.com/openai/v1"

def groq_model():
    m = os.environ.get("GROQ_MODEL")
    if m:
        return m
    try:
        r = requests.get(f"{GB}/models", headers={"Authorization": f"Bearer {GROQ}"}, timeout=30)
        ids = [x["id"] for x in r.json().get("data", [])]
        hit = [i for i in ids if "gpt-oss-120b" in i]
        if hit:
            return hit[0]
    except Exception as e:
        print("groq model list failed:", e)
    return "openai/gpt-oss-120b"

def review(goals_txt, code, log_tail):
    """Returns (True/False/None, text). None = could not review."""
    if not GROQ:
        return None, "no GROQ_API_KEY"
    prompt = f"""You are a strict code reviewer. A script claims RESULT: PASS on a Kaggle run.
Decide whether the script GENUINELY verifies the goal, or just prints PASS without really checking.

GOAL AND PASS CONDITION:
{goals_txt[:1500]}

PERMANENT RULES:
{read('rules.md')[:1000]}

SCRIPT:
{code[:6000]}

RUN LOG (tail):
{log_tail[-2500:]}

Reply with the single word APPROVED if the checks are real and the log supports the pass.
Otherwise reply with DEFECTS: followed by a short numbered list of what is wrong or unverified."""
    for i in range(2):
        try:
            r = requests.post(f"{GB}/chat/completions",
                              headers={"Authorization": f"Bearer {GROQ}"},
                              json={"model": groq_model(),
                                    "messages": [{"role": "user", "content": prompt}],
                                    "temperature": 0.1, "max_tokens": 800}, timeout=90)
        except requests.RequestException as e:
            return None, f"groq network error: {e}"
        if r.status_code == 429 and i == 0:
            print("groq rate limited, waiting 30s"); time.sleep(30); continue
        if r.status_code != 200:
            return None, f"groq HTTP {r.status_code}: {r.text[:200]}"
        txt = (r.json()["choices"][0]["message"].get("content") or "").strip()
        return txt.upper().startswith("APPROVED"), txt
    return None, "groq rate limit persisted"

kid = json.loads(read("kaggle/kernel-metadata.json"))["id"]
goals = read("goals.md")
last_tail = ""

for n in range(1, MAX_TRIES + 1):
    if time.time() > DEADLINE:
        break
    prompt = f"""You write ONE Python script that runs on a Kaggle notebook kernel.

PERMANENT RULES (always follow, highest priority):
{read('rules.md')}

GOAL (success criteria are authoritative):
{goals}

PROGRESS NOTES:
{read('progress.md')[-3000:]}

CURRENT kaggle/main.py:
{read('kaggle/main.py')}

OUTPUT OF THE LAST RUN (empty on first try):
{last_tail}

Rules:
- Reply with only the full contents of main.py in one python code block. No explanation.
- Genuinely test the goal. Print "RESULT: PASS" only if the success criteria are truly met, otherwise print "RESULT: FAIL" and why.
- Lines in PROGRESS NOTES starting with USER GUIDANCE come from the user and override your assumptions. Never print secrets. CPU only unless the goal says otherwise.
"""
    code = extract_code(ask(prompt))
    if n == 1 and os.path.exists("force_fail.txt"):
        code = 'print("RESULT: FAIL forced test")\n'
    if n == 1 and os.path.exists("force_fake.txt"):
        code = 'print("RESULT: PASS")' + "\n"
    with open("kaggle/main.py", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(code)

    ok, log = run_kaggle(kid)
    tail = "\n".join(log.splitlines()[-200:])
    passed = ok and "RESULT: PASS" in log
    review_note = ""
    if passed:
        appr, rtxt = review(goals, code, tail)
        print("reviewer:", rtxt[:600])
        if appr is False:
            passed = False
            review_note = "REVIEWER REJECTED THE PASS:\n" + rtxt
        elif appr is None:
            review_note = "(PASS was NOT reviewed: " + rtxt + ")"
    verdict = "PASS" if passed else "FAIL"
    print(f"--- attempt {n}: {verdict} ---\n{tail[-1500:]}")
    with open("progress.md", "a", encoding="utf-8") as fh:
        fh.write(f"\n- {time.strftime('%Y-%m-%d %H:%M')} UTC attempt {n}/{MAX_TRIES}: {verdict}\n")
    commit(f"agent attempt {n}: {verdict}")
    if passed:
        tg(f"PASS on attempt {n}/{MAX_TRIES} {review_note or chr(40) + chr(114) + chr(101) + chr(118) + chr(105) + chr(101) + chr(119) + chr(101) + chr(100) + chr(41)}\n\n{tail[-1200:]}")
        raise SystemExit(0)
    last_tail = tail[-3000:] + "\n" + review_note

msg = f"Stuck after {MAX_TRIES} tries. Last output:\n\n{last_tail[-1500:]}"
issue("Agent stuck: needs your input", msg + "\n\nComment here with guidance, then re-run the workflow.")
tg(msg)
raise SystemExit(1)