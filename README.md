<!-- engine-readme -->
# kaggle-agent-loop

Autonomous full-cycle project agent. Set a goal, it writes, runs, tests and fixes itself, and stops only when done or stuck.

```
INPUT    goal + pass condition (goal.md), rules
LOOP     write main.py -> pre-review -> run on Kaggle -> parse logs -> RESULT: PASS/FAIL -> review PASS
FAIL     diagnose -> retry (5 max)      writers: Gemini > Groq > NVIDIA > OpenRouter > Cloudflare
STUCK    GitHub issue "Agent stuck: <project>" + Telegram -> you comment -> auto restart
TRIGGER  GitHub > Actions > agent > Run workflow   (phone OK)
```

## Layout
```
agent.py              engine
rules.md              global permanent rules
goals.md progress.md  legacy root project (used when no project is active)
kaggle/               legacy root project kernel
context/              reference files fed to the writer
projects/<name>/      goal.md progress.md rules.md README.md notes.md kaggle/ context/
projects/ACTIVE       default project name
.github/workflows/    agent.yml  reply.yml  handoff.yml
docs/                 PROJECT HOW_IT_WORKS ARCHITECTURE WHY HANDOFF_GUIDE ROADMAP
tools/                handoff.ps1  new_project.ps1  update_handoff.py  wire_projects.py
HANDOFF.md            generated; paste into a new Claude when credits end
```

## Use
```
New project : .\tools\new_project.ps1 <name> -Activate     then edit projects\<name>\goal.md, commit, push
Run         : Actions > agent > Run workflow > project = <name>  (blank = ACTIVE)
Handoff     : .\tools\handoff.ps1                          copies HANDOFF.md to clipboard
Phone       : GitHub > HANDOFF.md > Raw > select all > copy
```

## Docs
```
docs/PROJECT.md        engine goal, status, changelog
docs/HOW_IT_WORKS.md   step-by-step loop
docs/ARCHITECTURE.md   components, resolution rules
docs/WHY.md            design decisions
docs/HANDOFF_GUIDE.md  credit-limit continuation
docs/ROADMAP.md        planned work
```