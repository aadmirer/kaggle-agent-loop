# Scorecard (fill after each run)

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