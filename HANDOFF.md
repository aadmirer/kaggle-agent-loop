# HANDOFF - kaggle-agent-loop
Generated: 2026-12-24 16:29 UTC / 2026-12-24 21:59 IST | commit b36700c

## 0. INSTRUCTIONS TO THE NEW CLAUDE
```
Previous Claude chat ran out of credits. Continue from this file.
1. Read sections 1-6. Do not redo finished work.
2. Resume from the LAST entry in PROGRESS (section 3).
3. Repo: github.com/aadmirer/kaggle-agent-loop (owner works from Windows PowerShell).
4. Give complete replacement files or full PowerShell scripts, not diffs.
5. Ask the user only when blocked on something only the user can answer.
6. Docs: terse, code-like, no theory.
```

## 1. ENGINE
```
What : GitHub Actions (agent.yml, phone-triggered) runs agent.py: goal -> writer model writes main.py ->
       pre-review -> Kaggle run -> parse logs -> RESULT: PASS/FAIL -> reviewers verify PASS -> on FAIL diagnose + retry (5 max).
Writers: Gemini > Groq > NVIDIA > OpenRouter > Cloudflare. Reviewers: Groq + second model family.
Stuck after 5 tries -> GitHub issue 'Agent stuck: <project>' + Telegram; owner comment ('RULE: ...' = permanent) -> reply.yml restarts.
Project = PROJECT input | projects/ACTIVE | root goals.md. Files: agent.py rules.md projects/<p>/{goal,progress,rules}.md kaggle/
Docs : docs/HOW_IT_WORKS.md docs/ARCHITECTURE.md docs/PROJECT.md docs/ROADMAP.md
```

## 2. ACTIVE PROJECT GOAL  [(root files)  @ .]
# Goal
Build a complete ML pipeline on the California housing dataset (sklearn.datasets.fetch_california_housing).
1. Split 80/20 with random_state=42.
2. Train and compare at least 3 different model types using 5-fold cross-validation on the training set (e.g. Ridge, RandomForest, HistGradientBoosting).
3. Pick the best by CV RMSE, refit on the full training set, and evaluate on the held-out 20%.
4. Print a comparison table (model, CV RMSE, fit seconds) and the held-out RMSE and R2.
5. Save predictions to /kaggle/working/predictions.csv and the model comparison to /kaggle/working/report.json.

# Pass condition
Print RESULT: PASS only if: at least 3 models were compared with 5-fold CV, held-out RMSE is below 0.52 (target units of 100k USD), predictions.csv has exactly 4128 rows, report.json is valid JSON, and the held-out set was never used for model selection, report.json must also contain the key "feature_importances" with 8 values. Otherwise print RESULT: FAIL and say which check failed.

## 3. PROGRESS (latest at bottom)
﻿# Progress
- [ ] Repo scaffold created
- [ ] Toy goal passes end to end
- [ ] Merge of the two Kaggle notebooks (about 70% done, move details here)

- 2026-12-16 18:28 UTC run: PASS

- 2026-12-16 18:40 UTC attempt 1/5: PASS

- 2026-12-16 18:49 UTC attempt 1/5: PASS

- 2026-12-16 18:54 UTC attempt 1/5: PASS

- 2026-12-16 18:57 UTC attempt 1/5: FAIL

- 2026-12-16 18:57 UTC attempt 2/5: PASS

- 2026-12-19 05:35 UTC attempt 1/5: PASS

- 2026-12-19 05:52 UTC attempt 1/5: PASS

- 2026-12-19 06:37 UTC attempt 1/5: PASS

- 2026-12-19 06:44 UTC attempt 1/5: PASS

- 2026-12-19 07:06 UTC attempt 1/5: FAIL

- 2026-12-19 07:06 UTC attempt 2/5: PASS

## Status as of 2026-12-19
Done and verified:
- Phone-only loop works: GitHub Actions runs agent.py, pushes to Kaggle, polls, reads logs, sends a Telegram ping.
- Gemini writes kaggle/main.py (retries on 503/429, switches model if needed).
- Retry on FAIL works (tested with a forced failure, attempt 2 passed).
- Groq GPT OSS 120B reviews every PASS claim (a fake bare PASS was caught, a real one approved).
- rules.md is read on every attempt (permanent rules).

Built but not yet tested:
- Issue comment restart: a comment on an issue titled "Agent stuck..." saves guidance and restarts the agent. A comment starting with "RULE:" goes to rules.md.

Next:
1. Move the real notebook-merge project in (goals.md with exact checkable pass conditions).
2. Parse Kaggle JSON logs into plain text.
3. NVIDIA and Cloudflare as writer fallbacks if Gemini limits bite.

Known limits: repo is public (no keys, no private code). Agent reads only the last 3000 chars of progress.md, so lasting rules belong in rules.md.
- 2026-12-19 07:25 UTC attempt 1/5 (openrouter): PASS

- 2026-12-19 07:33 UTC attempt 1/5 (gemini): PASS

- 2026-12-19 07:39 UTC attempt 1/5 (gemini): FAIL

- 2026-12-19 07:41 UTC attempt 2/5 (gemini): FAIL

- 2026-12-19 07:42 UTC attempt 3/5 (gemini): FAIL

- 2026-12-19 07:43 UTC attempt 4/5 (gemini): FAIL

- 2026-12-19 07:44 UTC attempt 5/5 (gemini): FAIL

- 2026-12-19 07:48 UTC attempt 1/5 (gemini): FAIL

- 2026-12-19 07:51 UTC attempt 2/5 (gemini): FAIL

- 2026-12-19 08:00 UTC attempt 1/5 (cloudflare): FAIL

- 2026-12-19 08:00 UTC attempt 2/5 (cloudflare): FAIL

- 2026-12-19 08:02 UTC attempt 3/5 (cloudflare): FAIL

- 2026-12-19 08:02 UTC attempt 4/5 (cloudflare): FAIL

- 2026-12-19 08:03 UTC attempt 5/5 (cloudflare): FAIL

- 2026-12-19 08:11 UTC attempt 1/5 (gemini): PASS

- 2026-12-19 08:21 UTC attempt 1/5 (gemini): PASS

- 2026-12-19 08:39 UTC attempt 1/5 (gemini): FAIL

- 2026-12-19 08:43 UTC attempt 2/5 (gemini): PASS

- 2026-12-19 08:55 UTC attempt 1/5 (gemini): FAIL

- 2026-12-19 08:58 UTC attempt 2/5 (gemini): PASS

- 2026-12-19 09:41 UTC attempt 1/5 (gemini): PASS

- 2026-12-19 09:49 UTC attempt 1/5 (gemini): PASS

- 2026-12-19 10:17 UTC attempt 1/5 (groq): PASS

- 2026-12-19 10:25 UTC attempt 1/5 (gemini): PASS

- 2026-12-19 11:39 UTC attempt 1/5 (gemini): PASS

## 4. RULES
# Permanent rules (the agent reads this in full on every attempt)
- Free tools and services only. Never add paid APIs or paid tiers.
- Never print secrets, tokens or keys.
- CPU only unless goals.md explicitly says GPU.
- Print exactly one final line: RESULT: PASS or RESULT: FAIL, as defined in goals.md.
- Never weaken or fake the pass condition just to make a test pass.

## 5. LAST 15 COMMITS
```
b36700c | 2026-12-24 09:09 | chore: refresh HANDOFF.md [skip ci]
7dbe759 | 2026-12-24 02:17 | chore: refresh HANDOFF.md [skip ci]
c00f699 | 2026-12-23 21:56 | chore: refresh HANDOFF.md [skip ci]
4eb84b4 | 2026-12-23 17:09 | chore: refresh HANDOFF.md [skip ci]
840410a | 2026-12-23 09:58 | chore: refresh HANDOFF.md [skip ci]
62d0b7b | 2026-12-23 03:06 | chore: refresh HANDOFF.md [skip ci]
6781b50 | 2026-12-22 22:46 | chore: refresh HANDOFF.md [skip ci]
761b9ce | 2026-12-22 17:51 | chore: refresh HANDOFF.md [skip ci]
f56cba2 | 2026-12-22 10:49 | chore: refresh HANDOFF.md [skip ci]
c1e0dde | 2026-12-22 03:32 | chore: refresh HANDOFF.md [skip ci]
ee9b89e | 2026-12-21 22:42 | chore: refresh HANDOFF.md [skip ci]
ae1a86c | 2026-12-21 15:19 | chore: refresh HANDOFF.md [skip ci]
74e0330 | 2026-12-21 06:01 | chore: refresh HANDOFF.md [skip ci]
5a4df3b | 2026-12-21 00:23 | chore: refresh HANDOFF.md [skip ci]
f0be8fe | 2026-12-20 21:07 | chore: refresh HANDOFF.md [skip ci]
```

## 6. REPO TREE
```
.github/
  workflows/
context/
  .gitkeep
docs/
  archive/
  ARCHITECTURE.md
  COUNCIL.md
  DIAGNOSTICS.md
  HANDOFF_GUIDE.md
  HOW_IT_WORKS.md
  PROJECT.md
  RELIABILITY.md
  REVIEW.md
  ROADMAP.md
  SMOKE.md
  WHY.md
kaggle/
  kernel-metadata.json
  main.py
projects/
  _template/
  bench-lab/
  README.md
tools/
  handoff.ps1
  new_project.ps1
  update_handoff.py
  v6_config.py
  wire_council.py
  wire_diagnostics.py
  wire_fullreview.py
  wire_health_patch.py
  wire_projects.py
  wire_smoke.py
.gitignore
agent.py
council.py
goals.md
HANDOFF.md
progress.md
README.md
rules.md
```

## 7. OTHER PROJECTS (last progress line)
- bench-lab: - 2026-12-20 14:53 UTC attempt 4/5 (groq): FAIL
