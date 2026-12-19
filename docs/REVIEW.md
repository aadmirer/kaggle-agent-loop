# REVIEW DESIGN (how scripts are checked)

```
PRINCIPLE  reviewers always see the WHOLE script. No part-by-part review: chunks lose cross-references
           (a check in one function uses names defined in another) and produce false defects.
```

## Order of checks (cheap first)
```
1 SYNTAX GATE   ast.parse right after the writer answers. Free, instant. Catches cut-off model output.
                Failure -> back to the writer with "output the COMPLETE script"; no review, no Kaggle run.
2 PRE-REVIEW    whole script, line-numbered ("N| code"), whole goal. Rejects only real defects.
3 RUN           Kaggle
4 POST-REVIEW   whole script + 6000 chars of log, clause by clause with evidence; second model family confirms
5 DIAGNOSE      on FAIL: whole script + log tail
```

## Routing (nothing is cut)
```
prompt <= 16000 chars   Groq first, then Gemini, NVIDIA, OpenRouter, Cloudflare
prompt  > 16000 chars   Gemini, NVIDIA, OpenRouter, Cloudflare first; Groq last
second reviewer         never the same provider as the first
writer prompts too long for a provider: keep start (rules, goal) + end (instructions, last output), cut the middle only
writer output limit     8000 tokens (was 4000), so long scripts are not cut at the source
```

## Council and optimizer use the same rules
```
critics, judge, optimizer prompts carry the full numbered script; Groq is skipped when it cannot take them whole
```

## Limits
```
scripts above about 90k chars are still middle-cut (rare). Split such a project into modules instead.
```