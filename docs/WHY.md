# WHY

```
Git is the state store      goal/progress are plain files -> any device, any Claude, full history
Actions is the trigger      phone-friendly, no server to keep alive
Kaggle is the runner        free compute, isolated from the repo
Writer fallback chain       free-tier quotas die often; loop must survive that
Reviewers on other models   writer can print PASS without checking; reviewers demand log evidence
Pre-run review              saves a 5-30 min Kaggle run on obviously broken code
Stop only on stuck/done     user should not babysit; issue + Telegram when input is needed
rules.md                    permanent guidance survives the 3000-char progress window
HANDOFF.md                  Claude credits end mid-project; one paste resumes work
projects/ folder            engine stays generic; each project keeps its own goal/progress/kaggle kernel
```