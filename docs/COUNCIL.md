# COUNCIL + OPTIMIZER (optional, off by default)

```
ENABLE   projects/<name>/project.json  {"council": true, "council_size": 3, "optimize_rounds": 2}
         or env COUNCIL=1 COUNCIL_SIZE=3 OPTIMIZE_ROUNDS=2
OFF      no project.json / flags false -> agent behaves as before
```

## Council (every attempt, instead of a single writer)
```
1 WRITE     up to N models (Gemini, NVIDIA, OpenRouter, Groq, Cloudflare order) each write main.py
2 CRITIQUE  each script reviewed by a different model: bugs, spec violations, leakage, fake checks, bottlenecks
3 DEBATE    each author marks every point VALID/INVALID and revises its script
4 JUDGE     one model merges/picks the best script (Gemini > NVIDIA > OpenRouter > Cloudflare > Groq)
5 CONTINUE  normal flow: pre-review -> Kaggle run -> judge PASS -> post-review -> diagnose on FAIL
LOG         projects/<name>/council_last.md (critiques, authors, judge), progress.md label council:a+b+c judge=x
FALLBACK    council error or nothing usable -> normal single writer
COST        about 3N+1 model calls per attempt
```

## Optimizer (after a PASS)
```
needs       main.py prints TOTAL_SECONDS=<float>
loop        ask writer for a faster/cleaner variant -> Kaggle run -> keep only if PASS, post-review not rejected, >5% faster
rounds      optimize_rounds (stops early if less than 25 min left before the deadline)
LOG         progress.md "optimize round r/N: before -> after kept|reverted"; Telegram summary
```