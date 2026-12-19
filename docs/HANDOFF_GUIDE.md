# HANDOFF GUIDE

```
WHEN     Claude credits/limit ended mid-work
WHAT     HANDOFF.md at repo root (auto-refreshed)
HOW
  desktop : .\tools\handoff.ps1               -> clipboard; paste into new Claude chat
  phone   : GitHub > HANDOFF.md > Raw > select all > copy > paste
  manual  : python tools/update_handoff.py    then copy HANDOFF.md
```

## HANDOFF.md sections
```
0 instructions to new Claude
1 engine summary
2 active project goal
3 progress (last 120 lines)
4 rules
5 last 15 commits
6 repo tree (depth 2)
7 other projects (last progress line each)
```

## Refresh
```
handoff.yml : on push to main (ignores HANDOFF.md) + every 15 min + manual
agent-bot pushes use GITHUB_TOKEN and do not trigger workflows -> the 15 min schedule covers them
unchanged content -> no commit
```

## Rule
```
No secrets in goal/progress/rules (repo is public).
```