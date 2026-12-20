# DIAGNOSTICS + PRE-REPAIR

```
WHERE   projects/<name>/attempts.md   (committed every attempt, last 60k chars, secrets scrubbed)
HAS     per attempt: writer label, pre-review verdict + full text, Kaggle log tail, diagnosis, console lines
        console lines include: council: <provider> gave no usable candidate - <reason>, HTTP status lines, pre-repair rounds
READ    first stop when an attempt fails or the council collapses to one model
```

## Pre-repair (cheap inner loop, before a Kaggle attempt is spent)
```
writer answers -> syntax gate (ast.parse) -> pre-review
  cut-off / rejected -> writer gets the FINDINGS + the whole previous script -> rewrites (max 2 rounds)
  large-context models first (Gemini, NVIDIA, OpenRouter, Cloudflare); Groq only if the prompt fits
then the normal attempt: pre-review result is reused (no second review of identical code)
still rejected after repair -> at most 2 enforced rejections per session, then the script runs anyway
a rejection that was not enforced is passed to the next attempt as "PRE-RUN REVIEW FINDINGS"
```

## Writer routing for big prompts
```
prompt > 16000 chars : Gemini -> NVIDIA -> OpenRouter -> Cloudflare -> Groq (last, middle of the prompt cut)
prompt <= 16000      : Gemini -> Groq -> NVIDIA -> OpenRouter -> Cloudflare
```