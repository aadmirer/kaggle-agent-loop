# Scorecard (fill after each run)

v1 (2026-12-19): PASS attempt 3/5, 58 min total, TOTAL_SECONDS 550. Council debate had no effect (reviewers saw a cut-off script), optimizer got no gain.
v2: tougher goal (baseline check, <= 1500 s (relaxed after run 3: 900 s was too tight)) + full-script review. Compare against v1.

```
run date            :
attempts used (n/5) :
writers used        : (progress.md shows gemini/groq/nvidia/openrouter/cloudflare per attempt)
pre-review rejects  :
post-review rejects : (grep "REJECTED" in the Actions log)
end result          : PASS | FAIL | STUCK issue
Kaggle run seconds  : (TIMING REPORT: "kaggle queue+run")
TOTAL_SECONDS       : (printed by main.py)
total agent seconds : (TIMING REPORT first line)
slowest step        : (TIMING REPORT BY STEP)
council (debate)    : projects/bench-lab/council_last.md  (authors, defects found per script, judge)
optimizer           : progress.md lines "optimize round" (seconds before -> after, kept/reverted)
real defects caught by reviewers/council :
```

## Reading the result
```
1 attempt PASS                  strong
2-3 attempts PASS               good (self-repair works)
STUCK after 5                   read last log + issue; note which check failed
PASS but TOTAL_SECONDS ~7000    works, but code too slow
```