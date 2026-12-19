#!/usr/bin/env python3
"""
Makes agent.py project-aware. Run from repo root: python tools/wire_projects.py
Backward compatible: no projects/ACTIVE and no PROJECT env -> behaves exactly as before.
Exact-match edits only. Aborts (writes nothing) if any anchor is missing or the result does not parse.
"""
import ast
import sys
from pathlib import Path

p = Path("agent.py")
t = p.read_bytes().decode("utf-8")
if "def project_name():" in t:
    print("agent.py already wired")
    sys.exit(0)
nl = "\r\n" if "\r\n" in t else "\n"
t = t.replace("\r\n", "\n")

HELPERS = '''def project_name():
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
    return read("rules.md") + ("\\n" + extra if extra else "")

print("Project:", PROJECT or "(root files)", "| goal:", GOAL_FILE, "| kaggle dir:", KDIR)

'''


def rep(old, new, count=1):
    global t
    c = t.count(old)
    if c != count:
        sys.exit(f"STOP: expected {count} match(es), found {c} for: {old[:80]}")
    t = t.replace(old, new)


rep("def tg(msg):", HELPERS + "def tg(msg):")
rep('sh("kaggle kernels push -p kaggle")', 'sh(f"kaggle kernels push -p {KDIR}")')
rep("read('rules.md')", "rules_txt()", 4)
rep('for f in sorted(glob.glob("context/**/*", recursive=True)):',
    'for f in sorted(glob.glob("context/**/*", recursive=True) + (glob.glob(P("context") + "/**/*", recursive=True) if PROJECT else [])):')
rep('sh("git add progress.md kaggle/main.py")', 'sh(f"git add {PROGRESS} {KDIR}/main.py")')
rep('kid = json.loads(read("kaggle/kernel-metadata.json"))["id"]', 'kid = json.loads(read(KDIR + "/kernel-metadata.json"))["id"]')
rep('goals = read("goals.md")', "goals = read(GOAL_FILE)")
rep("{read('progress.md')[-3000:]}", "{read(PROGRESS)[-3000:]}")
rep("{read('kaggle/main.py')}", "{read(KDIR + '/main.py')}")
rep('with open("kaggle/main.py", "w", encoding="utf-8", newline="\\n") as fh:',
    'with open(KDIR + "/main.py", "w", encoding="utf-8", newline="\\n") as fh:')
rep('with open("progress.md", "a", encoding="utf-8") as fh:', 'with open(PROGRESS, "a", encoding="utf-8") as fh:')
rep('msg = f"Stuck after {MAX_TRIES} tries.', 'msg = f"PROJECT: {PROJECT or \'(root)\'}\\nStuck after {MAX_TRIES} tries.')
rep('issue("Agent stuck: needs your input", msg', 'issue("Agent stuck: " + (PROJECT or "root") + " needs your input", msg')

ast.parse(t)
p.write_bytes(t.replace("\n", nl).encode("utf-8"))
print("agent.py wired for projects/")