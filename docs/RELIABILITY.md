# Reliability upgrades: provider health, patch mode, parallel runs

## Provider health tracking
Every call to Gemini, Groq, NVIDIA, OpenRouter and Cloudflare is watched at the HTTP level.
- HTTP 429: that provider cools down (the retryDelay Google sends, else 60 s doubling up to 10 min).
- HTTP 5xx or network error twice in a row: cools down 60 s doubling up to 10 min.
- HTTP 200 resets it. 400/413 (prompt too big) never count as unhealthy.
- NVIDIA and OpenRouter are tracked per model, so one rate-limited free model does not block the others.
- While cooling, calls are skipped instantly (log line `health: skipping ...`) instead of waiting and retrying.
- If every writer is cooling the agent waits for the first one to recover (max 4 waits of up to 5 min) instead of crashing.
- State lives in one process; parallel runs do not share it.

## Patch mode (project.json `"patch_mode": true`, env PATCH_MODE)
From attempt 2 of a run, the writer gets the usual prompt plus an instruction to answer with SEARCH/REPLACE blocks against the
current kaggle/main.py instead of a full rewrite. The pre-repair loop does the same with a smaller prompt.
Edits are applied only if every SEARCH text is found exactly once (a whitespace-insensitive match is tried, with indentation
re-aligned), and the result must parse. Otherwise the agent falls back to the normal full rewrite (council or single writer).
If the model sends a full script anyway and it looks complete, it is used. Writer label in progress.md: `patch:<provider>`.
Off by default; bench-lab has it on.

## Parallel runs
agent.yml now uses one concurrency group per project: `agent-<project>`. Different projects run at the same time, the same
project queues behind itself. Always TYPE the project name when you start a run. A blank run uses projects/ACTIVE but is placed
in the group `agent-default`, so a blank run and a named run of the same project would NOT queue behind each other.
Things shared between parallel runs: the free-tier API keys (each run hits rate limits sooner) and Kaggle's concurrent-session
limit for the account. commit() retries pull --rebase and push up to 4 times because two runs push to main.
