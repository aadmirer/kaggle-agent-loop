# HOW IT WORKS   (matches agent.py as of 2026-12-19)

```
0  TRIGGER     GitHub > Actions > agent > Run workflow   (phone OK). Optional input: project
1  SETUP       ubuntu, python 3.11, pip install kaggle six requests openai, secrets -> env
2  RESOLVE     project = env PROJECT | projects/ACTIVE | none (root files)
3  LOAD        goal, rules.md (+ project rules), context/*, last 3000 chars of progress, current main.py
4  WRITE       ask(): Gemini -> Groq (gpt-oss-120b) -> NVIDIA -> OpenRouter (free) -> Cloudflare
                      Gemini: 2 tries, 429 wait 40s, 5xx retry + switch model
5  PRE-REVIEW  Groq reviews code BEFORE run. REJECTED -> counts as FAIL, no Kaggle run (max 2 per session)
6  RUN         kaggle kernels push -p <kaggle dir>; poll every 45s (max 300 min); download output; parse_log
7  JUDGE       PASS = "RESULT: PASS" in log
               then review(): Groq clause-by-clause with log evidence, then 2nd model family
               (NVIDIA > Cloudflare > OpenRouter). REJECTED flips PASS -> FAIL
8  FAIL        diagnose() (Groq, max 6 lines) + log tail -> next WRITE
9  LOG         progress += "- <time> UTC attempt n/5 (writer): PASS|FAIL" ; commit + push (agent-bot)
10 NOTIFY      Telegram on PASS; timing report at exit
11 STOP        PASS -> exit 0
               5 failed attempts or 330 min deadline -> GitHub issue "Agent stuck: <project> needs your input"
                 + Telegram -> exit 1
12 REPLY       owner comments on that issue -> reply.yml:
                 "RULE: ..." -> appended to rules.md (project rules.md if project)
                 anything else -> "USER GUIDANCE" line in progress.md
               -> closes issue -> re-runs agent.yml with same project
```

## Files
```
READ    goal (goals.md | projects/<p>/goal.md)   rules.md   projects/<p>/rules.md   context/**   progress tail
        kaggle dir main.py   skip.txt (optional: provider names to skip, e.g. "gemini groq")
WRITE   <kaggle dir>/main.py   progress.md (project's own when project active)
```

## Env knobs (optional)
```
GEMINI_MODEL GROQ_MODEL NVIDIA_MODEL OPENROUTER_MODEL CF_MODEL     force a model
PROJECT                                                             force project
```

## Secrets (GitHub Actions)
```
KAGGLE_API_TOKEN GEMINI_API_KEY GROQ_API_KEY NVIDIA_API_KEY OPENROUTER_API_KEY CF_API_TOKEN CF_ACCOUNT_ID TG_TOKEN TG_CHAT_ID
Never committed. Never printed. Repo is public.
```

## Limits (current)
```
One goal = one script (main.py) that prints RESULT: PASS / RESULT: FAIL
MAX_TRIES = 5 (hard-coded), DEADLINE = 330 min
"Blocked" is detected only after 5 failed tries (no early blocker detection yet)
Prompt sees only last 3000 chars of progress -> lasting rules go in rules.md
```