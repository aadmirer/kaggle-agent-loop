# Project rules (bench-lab)
- Keep main.py compact (under 14000 characters): helper functions, no long comments.
- Logs: one short line per stage or model with seconds. At the very end print a CHECKS block (numbered, with measured values), then the single RESULT line last. Reviewers see the last 6000 characters of the log.
- Only sklearn, scipy, numpy, pandas, matplotlib (Agg backend). No pip installs. sklearn dataset downloads are allowed.
- Fixed seeds everywhere (42 unless the goal says otherwise).
- Never hardcode or fabricate metrics. Every number comes from real computation. Never weaken a threshold.