# PROJECT: kaggle-agent-loop (the engine itself)

This repo is a project. Its own goal/status live here; projects it builds live in projects/.

```
GOAL      For any project: user sets goal + details -> Claude prepares the prompt/goal file -> engine runs it
          end to end, tests it, self-fixes failures via model APIs, stops only when BLOCKED or DONE.
STATUS    v1 works. To be enhanced.
OWNER     aadmirer
TRIGGER   phone (GitHub Actions: agent > Run workflow)
```

## Done
```
[x] Actions -> agent.py -> Kaggle push -> poll -> logs -> verdict loop, phone-triggered
[x] writer chain: Gemini (retry + model switch) > Groq > NVIDIA > OpenRouter > Cloudflare
[x] retry on FAIL with diagnosis (tested: forced failure, attempt 2 passed)
[x] pre-run review + post-run review (Groq, then second model family); fake bare PASS caught
[x] rules.md read on every attempt
[x] Kaggle JSON log parsing (noise filtered)
[x] context/ folder fed to writer
[x] Telegram ping + timing report
[x] stuck -> GitHub issue; owner comment -> guidance saved -> agent restarts (reply.yml)
[x] repo restructure: docs/, projects/, tools/, HANDOFF.md, handoff workflow
[x] projects/ wired into agent.py (PROJECT env | projects/ACTIVE | root fallback)
```

## Not yet verified
```
[ ] issue-comment restart end to end (built, not tested as of 2026-12-19)
[ ] project mode on a real run (first projects/<name> run)
```

## Next (docs/ROADMAP.md)
```
[ ] early BLOCKED detection (missing secret / decision) instead of only after 5 failures
[ ] multi-step goals (one goal currently = one main.py)
```

## Changelog
```
2026-12-19  restructure + project wiring + HANDOFF.md
```