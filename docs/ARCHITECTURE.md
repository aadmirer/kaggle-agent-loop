# ARCHITECTURE

```
 phone / web
    | workflow_dispatch (input: project)
    v
 agent.yml --> agent.py
                |- resolve project  (PROJECT env | projects/ACTIVE | root)
                |- WRITE   Gemini > Groq > NVIDIA > OpenRouter > Cloudflare
                |- PRE-REVIEW (Groq)  -> reject = FAIL without run
                |- kaggle kernels push  --> Kaggle kernel  (<kaggle dir>/main.py, CPU, internet on)
                |- poll + download logs --> parse_log
                |- JUDGE  RESULT: PASS ? -> review (Groq + 2nd family)
                |- FAIL -> diagnose (Groq) -> next attempt (max 5)
                |- commit progress + main.py (agent-bot)
                '- stuck -> GitHub issue + Telegram
                                  |
                       owner comments on issue
                                  v
                              reply.yml --> saves guidance --> re-runs agent.yml

 handoff.yml --> tools/update_handoff.py --> HANDOFF.md   (push + every 15 min)
```

## Repo
```
agent.py                       orchestrator
rules.md                       global permanent rules
goals.md progress.md kaggle/   legacy root project (used when no project is active)
context/                       reference files fed to the writer (.py .md .txt .json .csv, 40k chars max)
projects/<name>/               goal.md progress.md rules.md README.md notes.md kaggle/ context/
projects/ACTIVE                one line: project to run by default
.github/workflows/             agent.yml  reply.yml  handoff.yml
tools/                         update_handoff.py  handoff.ps1  new_project.ps1  wire_projects.py
docs/                          this documentation
HANDOFF.md                     generated
```

## Project resolution
```
PROJECT env (workflow input)  >  projects/ACTIVE  >  root files
folder must exist under projects/ and match [A-Za-z0-9._-]+
```

## Kaggle kernel ids
```
root project      admirer1/agent-loop-run
projects/<name>   admirer1/agent-<name>   (created by tools/new_project.ps1; ids must be unique)
```