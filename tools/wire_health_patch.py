#!/usr/bin/env python3
"""
Run from repo root after wire_smoke.py.

1. PROVIDER HEALTH: every HTTP call to Gemini / Groq / NVIDIA / OpenRouter / Cloudflare is watched. After a 429 (rate limit)
   or repeated 5xx / network errors the provider (or, for NVIDIA and OpenRouter, that model) cools down for a while and is
   skipped instantly instead of being retried at every step. If every provider is cooling, the agent waits for the first one
   to come back instead of crashing.
2. PATCH MODE (opt-in, project.json {"patch_mode": true}): from the second attempt on, the writer returns SEARCH/REPLACE edits
   to the current main.py instead of a full rewrite. The pre-repair loop uses edits too. If edits cannot be applied
   (not found / ambiguous / result does not parse) it falls back to the normal full rewrite.
3. commit() retries pull --rebase + push (needed when several projects run in parallel).

Exact-match edits; aborts (writes nothing) if an anchor is missing or the result does not parse.
"""
import ast
import sys
from pathlib import Path

p = Path("agent.py")
t = p.read_bytes().decode("utf-8")
if "def smoke_test(" not in t:
    sys.exit("STOP: run tools/wire_smoke.py first")
if "def apply_edits(" in t:
    print("agent.py already has health tracking + patch mode")
    sys.exit(0)
nl = "\r\n" if "\r\n" in t else "\n"
t = t.replace("\r\n", "\n")

BLOCK = r'''# ---- provider health tracking + patch mode ----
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

'''

ANCHOR = 'kid = json.loads(read(KDIR + "/kernel-metadata.json"))["id"]\n'
EDITS = [
    # insert block
    (ANCHOR, BLOCK + ANCHOR),
    # ask(): skip Gemini while it cools down
    ('    if GK and GMODEL:\n        for i in range(2):\n',
     '    if GK and GMODEL:\n        for i in range(2):\n'
     '            _l = _h_left("gemini")\n'
     '            if _l > 30:\n                last = "cooling down"\n                break\n'
     '            if _l > 0:\n                time.sleep(_l)\n'),
    # call_provider(): same for council / review calls
    ('        for i in range(3):\n            try:\n                r = requests.post(f"{G}/models/{GMODEL}:generateContent", headers={"x-goog-api-key": GK},\n'
     '                                  json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=180)\n'
     '            except requests.RequestException as e:\n                print("gemini (council/review) network error:", e)\n',
     '        for i in range(3):\n'
     '            _l = _h_left("gemini")\n'
     '            if _l > 30:\n                return None\n'
     '            if _l > 0:\n                time.sleep(_l)\n'
     '            try:\n                r = requests.post(f"{G}/models/{GMODEL}:generateContent", headers={"x-goog-api-key": GK},\n'
     '                                  json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=180)\n'
     '            except requests.RequestException as e:\n                print("gemini (council/review) network error:", e)\n'),
    # commit(): retry the push (parallel projects)
    ('    sh("git pull --rebase")\n    sh("git push")\n\nimport atexit\n',
     '    for _k in range(4):\n        sh("git pull --rebase")\n        _rc, _o = sh("git push")\n        if _rc == 0:\n            break\n        time.sleep(3 + 4 * _k)\n\nimport atexit\n'),
    # pre_repair(): edits first, full rewrite as the fallback
    ('              + why[:3500] + "\\n\\nPREVIOUS SCRIPT:\\n" + code)\n        text2, who2 = long_chat(p2, 8000)\n        if not text2:\n            print("pre-repair: no model answered")\n            break\n        c2 = extract_code(text2)\n',
     '              + why[:3500] + "\\n\\nPREVIOUS SCRIPT:\\n" + code)\n'
     '        c2 = patch_repair(why, code) if PATCH_MODE else None\n'
     '        if c2 is None:\n'
     '            text2, who2 = long_chat(p2, 8000)\n'
     '            if not text2:\n                print("pre-repair: no model answered")\n                break\n'
     '            c2 = extract_code(text2)\n'),
    # main loop: patch first from attempt 2 on
    ('    text, writer = council_ask(prompt) or ask(prompt)\n    code = extract_code(text)\n',
     '    _pt = try_patch(prompt) if (PATCH_MODE and last_tail and len(read(KDIR + "/main.py")) > 300) else None\n'
     '    if _pt:\n        code, writer = _pt\n'
     '    else:\n        text, writer = council_ask(prompt) or ask(prompt)\n        code = extract_code(text)\n'),
]

for old, new in EDITS:
    if t.count(old) != 1:
        sys.exit("STOP: anchor not found exactly once:\n" + old[:160])
    t = t.replace(old, new, 1)

try:
    ast.parse(t)
except SyntaxError as e:
    sys.exit(f"STOP: result does not parse: {e}")
p.write_bytes(t.replace("\n", nl).encode("utf-8"))
print("agent.py patched: provider health tracking, patch mode, commit retry")
