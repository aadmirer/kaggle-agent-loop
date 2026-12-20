# SMOKE GATE (opt-in per project)

```
ENABLE   projects/<name>/project.json  {"smoke": true, "smoke_timeout": 300, "requirements": ["numpy", "scikit-learn", ...]}
PURPOSE  catch crashes (wrong argument, bad type, wrong path) in seconds instead of after a 10-20 min Kaggle run
```

## Flow (inside the pre-repair loop, before every Kaggle attempt)
```
writer answers -> syntax gate -> pre-review -> LOCAL SMOKE RUN -> Kaggle run
smoke run : python main.py with env SMOKE=1 OUT_DIR=<temp dir> in a temp dir, on the GitHub runner
            pip install of "requirements" once per session
            pass = exit code 0 and last output has "RESULT: SMOKE-OK"
crash     : traceback goes to the writer with the whole script (max 3 repair rounds in total)
optimizer : its candidate scripts are smoke-tested first as well
```

## Contract the writer is told (added to the rules automatically)
```
main.py honors SMOKE=1: tiny data, 1 fold, minimal iterations, but EVERY code path runs (models, baselines, tuning, artifacts, CHECKS)
outputs go to os.environ.get("OUT_DIR", "/kaggle/working")
SMOKE=1: no thresholds, no time limits, last line RESULT: SMOKE-OK, finishes in < 120 s
normal runs unchanged: RESULT: PASS / RESULT: FAIL
```

## Safety / limits
```
generated code runs on the GitHub runner: secrets are removed from its environment, cwd and HOME are a temp dir.
the checkout's git credentials stay on disk, so enable smoke only for projects you trust.
Runner python (3.11) and library versions can differ from Kaggle's; a smoke failure is a strong hint, not proof.
Not a replacement for the real run: thresholds, data size and speed are only checked on Kaggle.
```