#!/usr/bin/env python3
"""
Builds HANDOFF.md at the repo root.
Paste HANDOFF.md into a fresh Claude chat to continue when credits run out.

Usage:  python tools/update_handoff.py
Stdlib only. Safe to run in GitHub Actions or locally.
Writes nothing if the content (ignoring the timestamp line) is unchanged.
"""
import datetime
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "HANDOFF.md"

MAX_RULES = 6000
MAX_GOAL = 6000
MAX_PROGRESS_LINES = 120
MAX_PROGRESS_CHARS = 9000
MAX_COMMITS = 15
TREE_DEPTH = 2
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", ".idea", ".vscode"}


def read(path):
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def head(text, limit):
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "\n... [truncated, see file in repo]"


def tail_lines(text, max_lines, max_chars):
    lines = text.splitlines()
    cut = len(lines) > max_lines
    lines = lines[-max_lines:]
    out = "\n".join(lines)
    if len(out) > max_chars:
        out = out[-max_chars:]
        cut = True
    return ("... [older entries cut, see file in repo]\n" if cut else "") + out


def git(*args):
    try:
        r = subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=30
        )
        return r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def tree(base, depth):
    rows = []

    def walk(d, level):
        try:
            items = sorted(d.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        except OSError:
            return
        for p in items:
            if p.name in SKIP_DIRS:
                continue
            rows.append("  " * level + p.name + ("/" if p.is_dir() else ""))
            if p.is_dir() and level + 1 < depth:
                walk(p, level + 1)

    walk(base, 0)
    return "\n".join(rows)


def active_project():
    """projects/ACTIVE holds a folder name. Falls back to root goals.md/progress.md."""
    name = read(ROOT / "projects" / "ACTIVE").splitlines()
    name = name[0].strip() if name else ""
    if name and (ROOT / "projects" / name).is_dir():
        d = ROOT / "projects" / name
        goal = read(d / "goal.md") or read(d / "goals.md")
        return name, goal, read(d / "progress.md"), d.relative_to(ROOT).as_posix()
    return "(root files)", read(ROOT / "goals.md"), read(ROOT / "progress.md"), "."


def other_projects(active):
    base = ROOT / "projects"
    rows = []
    if not base.is_dir():
        return rows
    for d in sorted(base.iterdir()):
        if not d.is_dir() or d.name.startswith("_") or d.name == active:
            continue
        prog = [l for l in read(d / "progress.md").splitlines() if l.strip()]
        last = prog[-1] if prog else "(no progress yet)"
        rows.append(f"- {d.name}: {last[:160]}")
    return rows


def build():
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    ist = now_utc + datetime.timedelta(hours=5, minutes=30)
    sha = git("rev-parse", "--short", "HEAD") or "unknown"
    name, goal, progress, where = active_project()
    rules = read(ROOT / "rules.md")
    commits = git("log", f"-n{MAX_COMMITS}", "--date=format:%Y-%m-%d %H:%M", "--pretty=%h | %ad | %s")

    p = []
    p.append("# HANDOFF - kaggle-agent-loop")
    p.append(f"Generated: {now_utc:%Y-%m-%d %H:%M} UTC / {ist:%Y-%m-%d %H:%M} IST | commit {sha}")
    p.append("")
    p.append("## 0. INSTRUCTIONS TO THE NEW CLAUDE")
    p.append("```")
    p.append("Previous Claude chat ran out of credits. Continue from this file.")
    p.append("1. Read sections 1-6. Do not redo finished work.")
    p.append("2. Resume from the LAST entry in PROGRESS (section 3).")
    p.append("3. Repo: github.com/aadmirer/kaggle-agent-loop (owner works from Windows PowerShell).")
    p.append("4. Give complete replacement files or full PowerShell scripts, not diffs.")
    p.append("5. Ask the user only when blocked on something only the user can answer.")
    p.append("6. Docs: terse, code-like, no theory.")
    p.append("```")
    p.append("")
    p.append("## 1. ENGINE")
    p.append("```")
    p.append("What : GitHub Actions (agent.yml, phone-triggered) runs agent.py: goal -> writer model writes main.py ->")
    p.append("       pre-review -> Kaggle run -> parse logs -> RESULT: PASS/FAIL -> reviewers verify PASS -> on FAIL diagnose + retry (5 max).")
    p.append("Writers: Gemini > Groq > NVIDIA > OpenRouter > Cloudflare. Reviewers: Groq + second model family.")
    p.append("Stuck after 5 tries -> GitHub issue 'Agent stuck: <project>' + Telegram; owner comment ('RULE: ...' = permanent) -> reply.yml restarts.")
    p.append("Project = PROJECT input | projects/ACTIVE | root goals.md. Files: agent.py rules.md projects/<p>/{goal,progress,rules}.md kaggle/")
    p.append("Docs : docs/HOW_IT_WORKS.md docs/ARCHITECTURE.md docs/PROJECT.md docs/ROADMAP.md")
    p.append("```")
    p.append("")
    p.append(f"## 2. ACTIVE PROJECT GOAL  [{name}  @ {where}]")
    p.append(head(goal, MAX_GOAL) or "(no goal file found)")
    p.append("")
    p.append("## 3. PROGRESS (latest at bottom)")
    p.append(tail_lines(progress, MAX_PROGRESS_LINES, MAX_PROGRESS_CHARS) or "(no progress yet)")
    p.append("")
    p.append("## 4. RULES")
    p.append(head(rules, MAX_RULES) or "(no rules.md found)")
    p.append("")
    p.append(f"## 5. LAST {MAX_COMMITS} COMMITS")
    p.append("```")
    p.append(commits or "(git log unavailable)")
    p.append("```")
    p.append("")
    p.append("## 6. REPO TREE")
    p.append("```")
    p.append(tree(ROOT, TREE_DEPTH))
    p.append("```")
    others = other_projects(name)
    if others:
        p.append("")
        p.append("## 7. OTHER PROJECTS (last progress line)")
        p.extend(others)
    p.append("")
    return "\n".join(p)


def strip_stamp(text):
    return "\n".join(l for l in text.splitlines() if not l.startswith("Generated:"))


def main():
    new = build()
    old = read(OUT)
    if old and strip_stamp(old) == strip_stamp(new):
        print("HANDOFF.md unchanged")
        return 0
    OUT.write_text(new, encoding="utf-8", newline="\n")
    print(f"HANDOFF.md written ({len(new)} chars)")
    return 0


if __name__ == "__main__":
    sys.exit(main())