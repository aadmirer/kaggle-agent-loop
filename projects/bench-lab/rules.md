# Project rules (bench-lab)
- main.py must stay under 9000 characters (compact helper functions, no long comments). Reviewers only see the first 9000 characters.
- Logs: one short line per stage or model with seconds. At the very end print a CHECKS block (numbered, with measured values), then the single RESULT line last. Reviewers only see the last 3000 characters of the log.
- Only sklearn, scipy, numpy, pandas, matplotlib (Agg backend). No pip installs. sklearn dataset downloads are allowed.
- Fixed seeds everywhere (42 unless the goal says otherwise).
- Never hardcode or fabricate metrics. Every number comes from real computation. Never weaken a threshold.- integer hyperparameters (n_neighbors, n_estimators, max_depth, max_iter) must use scipy randint, never uniform.
