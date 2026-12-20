  breast_cancer acc=0.979
[OUT] 4.    digits acc=0.985
[OUT] 5.    wine acc=0.989
[OUT] 6. 3. report keys=['datasets', 'mean_ranks', 'friedman_statistic', 'friedman_pvalue', 'best_per_dataset', 'total_seconds', 'reproducible', 'models_below_baseline']
[OUT] 7. 4. reproducible=True
[OUT] 8. 5. ranks.png size=13284 bytes
[OUT] 9. 6. TOTAL_SECONDS=1537.10
[OUT] 10. 7. models_below_baseline empty=False
[OUT] RESULT: FAIL
PRE-RUN REVIEW FINDINGS (script was run anyway):
VERDICT: REJECTED

1. **Estimator reuse across outer folds (lines 146‑160)** – the same estimator object is fitted repeatedly without re‑initialisation, leaking information between train and test splits and violating rule 7.  
2. **Baseline computed on full data (lines 171‑181)** instead of using the outer CV folds, so the “models beat baseline” check is not meaningful.  
3. **Missing verification of rule 7** – the CHECKS block never confirms that no test‑fold information is used for tuning, scaling or stacking.  
4. **Ranks image size not enforced** – although check 5 prints the PNG size, the pass condition “ranks.png > 5 KB” is never validated, allowing a tiny file to pass.  
5. **summary.md content not validated** – the script writes the 


## Attempt 1 - FAIL - 2026-12-20 14:35 UTC - writer council-solo:groq
pre-review verdict: None
pre-reviewer unavailable

run log tail:
[OUT] [1797775066] Eval wine-Linear
[OUT] [1797775067] Eval wine-KNN
[OUT] [1797775068] Eval wine-SVM
[OUT] [1797775069] Eval wine-RF
[OUT] [1797775090] Eval wine-HGB
[OUT] [1797775111] Eval wine-MLP
[OUT] [1797775122] Eval wine-Stacking
[OUT] [1797775145] Eval breast_cancer-Linear
[OUT] [1797775146] Eval breast_cancer-KNN
[OUT] [1797775147] Eval breast_cancer-SVM
[OUT] [1797775148] Eval breast_cancer-RF
[OUT] [1797775176] Eval breast_cancer-HGB
[OUT] [1797775204] Eval breast_cancer-MLP
[OUT] [1797775233] Eval breast_cancer-Stacking
[OUT] [1797775267] Eval digits-Linear
[OUT] [1797775275] Eval digits-KNN
[OUT] [1797775277] Eval digits-SVM
[OUT] [1797775284] Eval digits-RF
[OUT] [1797775324] Eval digits-HGB
[OUT] [1797775712] Eval digits-MLP
[OUT] [1797775788] Eval digits-Stacking
[OUT] [1797775971] Eval california-Linear
[OUT] [1797775971] Eval california-KNN
[OUT] [1797775981] Eval california-SVM
[OUT] [1797776121] Eval california-RF
[OUT] [1797776510] Eval california-HGB
[OUT] [1797776561] Eval california-MLP
[OUT] [1797776824] Eval california-Stacking
[OUT] CHECKS
[OUT] 1. 1. leaderboard rows=28 (expected 28)
[OUT] 2. 2. california RMSE=0.480
[OUT] 3.    breast_cancer acc=0.981
[OUT] 4.    digits acc=0.984
[OUT] 5.    wine acc=0.989
[OUT] 6. 3. report keys=['datasets', 'mean_ranks', 'friedman_statistic', 'friedman_pvalue', 'best_per_dataset', 'total_seconds', 'reproducible', 'models_below_baseline']
[OUT] 7. 4. reproducible=True
[OUT] 8. 5. ranks.png size=20944 bytes
[OUT] 9. 6. TOTAL_SECONDS=2104.79
[OUT] 10. 7. models_below_baseline empty=False
[OUT] RESULT: FAIL

note:
DIAGNOSIS:
**Root cause**  
1️⃣ The outer‑inner CV loop runs *serially

console:
Council: True size 3 | optimizer rounds: 2
Smoke gate: True | requirements: ['numpy', 'pandas', 'scikit-learn', 'scipy', 'matplotlib']
health: gemini cooling down 60s after HTTP 429
gemini (council/review) HTTP 429 {
  "error": {
    "code": 429,
    "message": "You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://aistudio.google.com/do
health: gemini cooling down 120s after HTTP 429
gemini (council/review) HTTP 429 {
  "error": {
    "code": 429,
    "message": "You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://aistudio.google.com/do
health: gemini cooling down 240s after HTTP 429
gemini (council/review) HTTP 429 {
  "error": {
    "code": 429,
    "message": "You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://aistudio.google.com/do
council: gemini gave no usable candidate - no answer (see HTTP lines above)
trying ~z-ai/glm-latest:free
health: openrouter:~z-ai/glm-latest:free cooling down 60s after HTTP 429
~z-ai/glm-latest:free HTTP 429 {"error":{"message":"Rate limit exceeded: free-models-per-day. Add 10 credits to unlock 1000 free model requests per day: https://openrouter.ai/settings/credits?utm_source=api&utm_campaign=free_daily_
trying z-ai/glm-5.3:free
health: openrouter:z-ai/glm-5.3:free cooling down 60s after HTTP 429
z-ai/glm-5.3:free HTTP 429 {"error":{"message":"Rate limit exceeded: free-models-per-day. Add 10 credits to unlock 1000 free model requests per day: https://openrouter.ai/settings/credits?utm_source=api&utm_campaign=free_daily_
trying nvidia/nemotron-3.5-super-vl:free
health: openrouter:nvidia/nemotron-3.5-super-vl:free cooling down 60s after HTTP 429
nvidia/nemotron-3.5-super-vl:free HTTP 429 {"error":{"message":"Rate limit exceeded: free-models-per-day. Add 10 credits to unlock 1000 free model requests per day: https://openrouter.ai/settings/credits?utm_source=api&utm_campaign=free_daily_
council: openrouter gave no usable candidate - no answer (see HTTP lines above)
council: candidate from groq (12677 chars)
health: cloudflare cooling down 60s after HTTP 429
@cf/zai-org/glm-4.7-flash HTTP 429 {"errors":[{"message":"AiError: AiError: you have used up your daily free allocation of 10,000 neurons, please upgrade to Cloudflare's Workers Paid plan if you would like to continue usage. (ffc428c1-
council: cloudflare gave no usable candidate - no answer (see HTTP lines above)
trying ~z-ai/glm-latest:free
health: skipping openrouter:~z-ai/glm-latest:free (cooling down 51s more)
~z-ai/glm-latest:free HTTP 503 {"error": "skipped: openrouter:~z-ai/glm-latest:free is cooling down"}
trying z-ai/glm-5.3:free
health: skipping openrouter:z-ai/glm-5.3:free (cooling down 51s more)
z-ai/glm-5.3:free HTTP 503 {"error": "skipped: openrouter:z-ai/glm-5.3:free is cooling down"}
trying nvidia/nemotron-3.5-super-vl:free
health: skipping openrouter:nvidia/nemotron-3.5-super-vl:free (cooling down 51s more)
nvidia/nemotron-3.5-super-vl:free HTTP 503 {"error": "skipped: openrouter:nvidia/nemotron-3.5-super-vl:free is cooling down"}
health: skipping cloudflare (cooling down 60s more)
@cf/zai-org/glm-4.7-flash HTTP 503 {"error": "skipped: cloudflare is cooling down"}
health: groq cooling down 60s after HTTP 429
groq rate limited, waiting 30s
health: skipping groq (cooling down 30s more)
groq HTTP 503 {"error": "skipped: groq is cooling down"}
smoke: pip install ok
smoke: FAILED in 3s
pre-repair round 1: fixing before any Kaggle run
trying ~z-ai/glm-latest:free
health: skipping openrouter:~z-ai/glm-latest:free (cooling down 5s more)
~z-ai/glm-latest:free HTTP 503 {"error": "skipped: openrouter:~z-ai/glm-latest:free is cooling down"}
trying z-ai/glm-5.3:free
health: skipping openrouter:z-ai/glm-5.3:free (cooling down 5s more)
z-ai/glm-5.3:free HTTP 503 {"error": "skipped: openrouter:z-ai/glm-5.3:free is cooling down"}
trying nvidia/nemotron-3.5-super-vl:free
health: skipping openrouter:nvidia/nemotron-3.5-super-vl:free (cooling down 5s more)
nvidia/nemotron-3.5-super-vl:free HTTP 503 {"error": "skipped: openrouter:nvidia/nemotron-3.5-super-vl:free is cooling down"}
health: skipping cloudflare (cooling down 15s more)
@cf/zai-org/glm-4.7-flash HTTP 503 {"error": "skipped: cloudflare is cooling down"}
health: skipping groq (cooling down 15s more)
groq HTTP 503 {"error": "skipped: groq is cooling down"}
trying ~z-ai/glm-latest:free
health: skipping openrouter:~z-ai/glm-latest:free (cooling down 5s more)
~z-ai/glm-latest:free HTTP 503 {"error": "skipped: openrouter:~z-ai/glm-latest:free is cooling down"}
trying z-ai/glm-5.3:free
health: skipping openrouter:z-ai/glm-5.3:free (cooling down 5s more)
z-ai/glm-5.3:free HTTP 503 {"error": "skipped: openrouter:z-ai/glm-5.3:free is cooling down"}
trying nvidia/nemotron-3.5-super-vl:free
health: skipping openrouter:nvidia/nemotron-3.5-super-vl:free (cooling down 5s more)
nvidia/nemotron-3.5-super-vl:free HTTP 503 {"error": "skipped: openrouter:nvidia/nemotron-3.5-super-vl:free is cooling down"}
health: skipping cloudflare (cooling down 14s more)
@cf/zai-org/glm-4.7-flash HTTP 503 {"error": "skipped: cloudflare is cooling down"}
health: skipping groq (cooling down 15s more)
groq HTTP 503 {"error": "skipped: groq is cooling down"}
pre-repair: no model answered
health: gemini cooling down 480s after HTTP 429
gemini (council/review) HTTP 429 {
  "error": {
    "code": 429,
    "message": "You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://aistudio.google.com/do
trying ~z-ai/glm-latest:free
health: openrouter:~z-ai/glm-latest:free cooling down 120s after HTTP 429
~z-ai/glm-latest:free HTTP 429 {"error":{"message":"Rate limit exceeded: free-models-per-day. Add 10 credits to unlock 1000 free model requests per day: https://openrouter.ai/settings/credits?utm_source=api&utm_campaign=free_daily_
trying z-ai/glm-5.3:free
health: openrouter:z-ai/glm-5.3:free cooling down 120s after HTTP 429
z-ai/glm-5.3:free HTTP 429 {"error":{"message":"Rate limit exceeded: free-models-per-day. Add 10 credits to unlock 1000 free model requests per day: https://openrouter.ai/settings/credits?utm_source=api&utm_campaign=free_daily_
trying nvidia/nemotron-3.5-super-vl:free
health: openrouter:nvidia/nemotron-3.5-super-vl:free cooling down 120s after HTTP 429
nvidia/nemotron-3.5-super-vl:free HTTP 429 {"error":{"message":"Rate limit exceeded: free-models-per-day. Add 10 credits to unlock 1000 free model requests per day: https://openrouter.ai/settings/credits?utm_source=api&utm_campaign=free_daily_
health: cloudflare cooling down 120s after HTTP 429
@cf/zai-org/glm-4.7-flash HTTP 429 {"errors":[{"message":"AiError: AiError: you have used up your daily free allocation of 10,000 neurons, please upgrade to Cloudflare's Workers Paid plan if you would like to continue usage. (245ab82c-
--- attempt 1/5 writer=council-solo:groq: FAIL ---
ine-SVM
[OUT] [1797775069] Eval wine-RF
[OUT] [1797775090] Eval wine-HGB
[OUT] [1797775111] Eval wine-MLP
[OUT] [1797775122] Eval wine-Stacking
[OUT] [1797775145] Eval breast_cancer-Linear
[OUT] [1797775146] Eval breast_cancer-KNN
[OUT] [1797775147] Eval breast_cancer-SVM
[OUT] [1797775148] Eval breast_cancer-RF
[OUT] [1797775176] Eval breast_cancer-HGB
[OUT] [1797775204] Eval breast_cancer-MLP
[OUT] [1797775233] Eval breast_cancer-Stacking
[OUT] [1797775267] Eval digits-Linear
[OUT] [1797775275] Eval digits-KNN
[OUT] [1797775277] Eval digits-SVM
[OUT] [1797775284] Eval digits-RF
[OUT] [1797775324] Eval digits-HGB
[OUT] [1797775712] Eval digits-MLP
[OUT] [1797775788] Eval digits-Stacking
[OUT] [1797775971] Eval california-Linear
[OUT] [1797775971] Eval california-KNN
[OUT] [1797775981] Eval california-SVM
[OUT] [1797776121] Eval california-RF
[OUT] [1797776510] Eval california-HGB
[OUT] [1797776561] Eval california-MLP
[OUT] [1797776824] Eval california-Stacking
[OUT] CHECKS
[OUT] 1. 1. leaderboard rows=28 (expected 28)
[OUT] 2. 2. california RMSE=0.480
[OUT] 3.    breast_cancer acc=0.981
[OUT] 4.    digits acc=0.984
[OUT] 5.    wine acc=0.989
[OUT] 6. 3. report keys=['datasets', 'mean_ranks', 'friedman_statistic', 'friedman_pvalue', 'best_per_dataset', 'total_seconds', 'reproducible', 'models_below_baseline']
[OUT] 7. 4. reproducible=True
[OUT] 8. 5. ranks.png size=20944 bytes
[OUT] 9. 6. TOTAL_SECONDS=2104.79
[OUT] 10. 7. models_below_baseline empty=False
[OUT] RESULT: FAIL
DIAGNOSIS:
**Root cause**  
1️⃣ The outer‑inner CV loop runs *serially


## Attempt 2 - FAIL - 2026-12-20 14:39 UTC - writer groq
pre-review verdict: None
pre-reviewer unavailable

run log tail:
es/sklearn/base.py", line 1389, in wrapper
[ERR]     return fit_method(estimator, *args, **kwargs)
[ERR]   File "/usr/local/lib/python3.13/dist-packages/sklearn/model_selection/_search.py", line 1024, in fit
[ERR]     self._run_search(evaluate_candidates)
[ERR]     ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^
[ERR]   File "/usr/local/lib/python3.13/dist-packages/sklearn/model_selection/_search.py", line 1951, in _run_search
[ERR]     evaluate_candidates(
[ERR]     ~~~~~~~~~~~~~~~~~~~^
[ERR]         ParameterSampler(
[ERR]         ^^^^^^^^^^^^^^^^^
[ERR]             self.param_distributions, self.n_iter, random_state=self.random_state
[ERR]             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[ERR]         )
[ERR]         ^
[ERR]     )
[ERR]     ^
[ERR]   File "/usr/local/lib/python3.13/dist-packages/sklearn/model_selection/_search.py", line 970, in evaluate_candidates
[ERR]     out = parallel(
[ERR]         delayed(_fit_and_score)(
[ERR]     ...<13 lines>...
[ERR]         )
[ERR]     )
[ERR]   File "/usr/local/lib/python3.13/dist-packages/sklearn/utils/parallel.py", line 77, in __call__
[ERR]     return super().__call__(iterable_with_config)
[ERR]            ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^
[ERR]   File "/usr/local/lib/python3.13/dist-packages/joblib/parallel.py", line 2098, in __call__
[ERR]     return output if self.return_generator else list(output)
[ERR]                                                 ~~~~^^^^^^^^
[ERR]   File "/usr/local/lib/python3.13/dist-packages/joblib/parallel.py", line 1704, in _get_outputs
[ERR]     yield from self._retrieve()
[ERR]   File "/usr/local/lib/python3.13/dist-packages/joblib/parallel.py", line 1806, in _retrieve
[ERR]     self._raise_error_fast()
[ERR]     ~~~~~~~~~~~~~~~~~~~~~~^^
[ERR]   File "/usr/local/lib/python3.13/dist-packages/joblib/parallel.py", line 1885, in _raise_error_fast
[ERR]     error_job.get_result(self.timeout)
[ERR]     ~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^
[ERR]   File "/usr/local/lib/python3.13/dist-packages/joblib/parallel.py", line 780, in get_result
[ERR]     return self._return_or_raise()
[ERR]            ~~~~~~~~~~~~~~~~~~~~~^^
[ERR]   File "/usr/local/lib/python3.13/dist-packages/joblib/parallel.py", line 795, in _return_or_raise
[ERR]     raise self._result
[ERR] ValueError: Invalid parameter 'weights' for estimator Pipeline(steps=[('sc', StandardScaler()), ('est', KNeighborsClassifier())]). Valid parameters are: ['memory', 'steps', 'transform_input', 'verbose'].

note:
DIAGNOSIS:
**Root cause** – `RandomizedSearchCV` receives a `Pipeline` (e.g., `StandardScaler → KNeighborsClassifier`) but the hyper‑parameter grid uses the raw estimator names (`"n_neighbors"`, `"weights"`). Pipelines expose inner‑estimator params with the `est__` prefix, so the search tries to set `"weights"` on the whole pipeline and raises *ValueError: Invalid parameter 'weights'*.

**Exact fix** – Update `param_grid` (and any other grids) to use the pipeline prefix:

```python
def param_grid(name, task):
    prefix = "est__"          # pipeline step name
    if task == "reg":
        if name == "KNN":
            return {f"{prefix}n_neighbors": [3,5,7],
                    f"{prefix}weights": ["uniform","distance"]}
        if name == "SVM":
            return {f"{prefix}C": [0.1,1,10],
                    f"{prefix}gamma": ["scale","auto"]}
        if name == "RF":
            return {f"{prefix}n_estimators": [50,100],
                    f"{prefix}max_depth": [None,10,20]}
        if name == "HGB":
            return {f"{prefix}max_iter": [100,200],
                    f"{prefix}learning_rate": [0.05,0.1]}
        if name == "MLP":
            return {f"{prefix}hidden_layer_sizes": [(50,),(100,)],
                    f"{prefix}alpha": [1e-4,1e-3]}
    else:  # classification – same keys
        ...
```

(Or simply prepend `"est__"` to every key in the existing dictionaries.)

After this change the hyper‑parameter search runs on the inner estimator, the script completes, and all checks can pass.

console:
Gemini failed ( cooling down ) -> falling back
trying fallback writer: nvidia
trying fallback writer: openrouter
trying ~z-ai/glm-latest:free
health: skipping openrouter:~z-ai/glm-latest:free (cooling down 117s more)
~z-ai/glm-latest:free HTTP 503 {"error": "skipped: openrouter:~z-ai/glm-latest:free is cooling down"}
trying z-ai/glm-5.3:free
health: skipping openrouter:z-ai/glm-5.3:free (cooling down 117s more)
z-ai/glm-5.3:free HTTP 503 {"error": "skipped: openrouter:z-ai/glm-5.3:free is cooling down"}
trying nvidia/nemotron-3.5-super-vl:free
health: skipping openrouter:nvidia/nemotron-3.5-super-vl:free (cooling down 117s more)
nvidia/nemotron-3.5-super-vl:free HTTP 503 {"error": "skipped: openrouter:nvidia/nemotron-3.5-super-vl:free is cooling down"}
trying fallback writer: cloudflare
health: skipping cloudflare (cooling down 117s more)
@cf/zai-org/glm-4.7-flash HTTP 503 {"error": "skipped: cloudflare is cooling down"}
health: groq cooling down 60s after HTTP 429
groq rate limited, waiting 30s
health: skipping groq (cooling down 30s more)
groq HTTP 503 {"error": "skipped: groq is cooling down"}
health: all writers failed, waiting 32s for a provider to recover
Gemini failed ( cooling down ) -> falling back
trying fallback writer: nvidia
trying fallback writer: openrouter
trying ~z-ai/glm-latest:free
health: skipping openrouter:~z-ai/glm-latest:free (cooling down 54s more)
~z-ai/glm-latest:free HTTP 503 {"error": "skipped: openrouter:~z-ai/glm-latest:free is cooling down"}
trying z-ai/glm-5.3:free
health: skipping openrouter:z-ai/glm-5.3:free (cooling down 54s more)
z-ai/glm-5.3:free HTTP 503 {"error": "skipped: openrouter:z-ai/glm-5.3:free is cooling down"}
trying nvidia/nemotron-3.5-super-vl:free
health: skipping openrouter:nvidia/nemotron-3.5-super-vl:free (cooling down 54s more)
nvidia/nemotron-3.5-super-vl:free HTTP 503 {"error": "skipped: openrouter:nvidia/nemotron-3.5-super-vl:free is cooling down"}
trying fallback writer: cloudflare
health: skipping cloudflare (cooling down 55s more)
@cf/zai-org/glm-4.7-flash HTTP 503 {"error": "skipped: cloudflare is cooling down"}
patch mode: SEARCH text not found -> falling back to a full rewrite
council: gemini gave no usable candidate - no answer (see HTTP lines above)
trying ~z-ai/glm-latest:free
health: skipping openrouter:~z-ai/glm-latest:free (cooling down 50s more)
~z-ai/glm-latest:free HTTP 503 {"error": "skipped: openrouter:~z-ai/glm-latest:free is cooling down"}
trying z-ai/glm-5.3:free
health: skipping openrouter:z-ai/glm-5.3:free (cooling down 51s more)
z-ai/glm-5.3:free HTTP 503 {"error": "skipped: openrouter:z-ai/glm-5.3:free is cooling down"}
trying nvidia/nemotron-3.5-super-vl:free
health: skipping openrouter:nvidia/nemotron-3.5-super-vl:free (cooling down 51s more)
nvidia/nemotron-3.5-super-vl:free HTTP 503 {"error": "skipped: openrouter:nvidia/nemotron-3.5-super-vl:free is cooling down"}
council: openrouter gave no usable candidate - no answer (see HTTP lines above)
health: groq cooling down 60s after HTTP 429
groq rate limited, waiting 30s
health: skipping groq (cooling down 30s more)
groq HTTP 503 {"error": "skipped: groq is cooling down"}
council: groq gave no usable candidate - no answer (see HTTP lines above)
health: skipping cloudflare (cooling down 20s more)
@cf/zai-org/glm-4.7-flash HTTP 503 {"error": "skipped: cloudflare is cooling down"}
council: cloudflare gave no usable candidate - no answer (see HTTP lines above)
council produced nothing, using normal writer
Gemini failed ( cooling down ) -> falling back
trying fallback writer: nvidia
trying fallback writer: openrouter
trying ~z-ai/glm-latest:free
health: skipping openrouter:~z-ai/glm-latest:free (cooling down 20s more)
~z-ai/glm-latest:free HTTP 503 {"error": "skipped: openrouter:~z-ai/glm-latest:free is cooling down"}
trying z-ai/glm-5.3:free
health: skipping openrouter:z-ai/glm-5.3:free (cooling down 20s more)
z-ai/glm-5.3:free HTTP 503 {"error": "skipped: openrouter:z-ai/glm-5.3:free is cooling down"}
trying nvidia/nemotron-3.5-super-vl:free
health: skipping openrouter:nvidia/nemotron-3.5-super-vl:free (cooling down 20s more)
nvidia/nemotron-3.5-super-vl:free HTTP 503 {"error": "skipped: openrouter:nvidia/nemotron-3.5-super-vl:free is cooling down"}
trying fallback writer: cloudflare
health: skipping cloudflare (cooling down 20s more)
@cf/zai-org/glm-4.7-flash HTTP 503 {"error": "skipped: cloudflare is cooling down"}
health: skipping groq (cooling down 30s more)
groq HTTP 503 {"error": "skipped: groq is cooling down"}
health: all writers failed, waiting 22s for a provider to recover
Gemini failed ( cooling down ) -> falling back
trying fallback writer: nvidia
trying fallback writer: openrouter
trying ~z-ai/glm-latest:free
health: openrouter:~z-ai/glm-latest:free cooling down 240s after HTTP 429
~z-ai/glm-latest:free HTTP 429 {"error":{"message":"Rate limit exceeded: free-models-per-day. Add 10 credits to unlock 1000 free model requests per day: https://openrouter.ai/settings/credits?utm_source=api&utm_campaign=free_daily_
trying z-ai/glm-5.3:free
health: openrouter:z-ai/glm-5.3:free cooling down 240s after HTTP 429
z-ai/glm-5.3:free HTTP 429 {"error":{"message":"Rate limit exceeded: free-models-per-day. Add 10 credits to unlock 1000 free model requests per day: https://openrouter.ai/settings/credits?utm_source=api&utm_campaign=free_daily_
trying nvidia/nemotron-3.5-super-vl:free
health: openrouter:nvidia/nemotron-3.5-super-vl:free cooling down 240s after HTTP 429
nvidia/nemotron-3.5-super-vl:free HTTP 429 {"error":{"message":"Rate limit exceeded: free-models-per-day. Add 10 credits to unlock 1000 free model requests per day: https://openrouter.ai/settings/credits?utm_source=api&utm_campaign=free_daily_
trying fallback writer: cloudflare
health: cloudflare cooling down 240s after HTTP 429
@cf/zai-org/glm-4.7-flash HTTP 429 {"errors":[{"message":"AiError: AiError: you have used up your daily free allocation of 10,000 neurons, please upgrade to Cloudflare's Workers Paid plan if you would like to continue usage. (4eb94417-
health: skipping groq (cooling down 7s more)
groq HTTP 503 {"error": "skipped: groq is cooling down"}
health: all writers failed, waiting 9s for a provider to recover
Gemini failed ( cooling down ) -> falling back
trying fallback writer: nvidia
trying fallback writer: openrouter
trying ~z-ai/glm-latest:free
health: skipping openrouter:~z-ai/glm-latest:free (cooling down 230s more)
~z-ai/glm-latest:free HTTP 503 {"error": "skipped: openrouter:~z-ai/glm-latest:free is cooling down"}
trying z-ai/glm-5.3:free
health: skipping openrouter:z-ai/glm-5.3:free (cooling down 230s more)
z-ai/glm-5.3:free HTTP 503 {"error": "skipped: openrouter:z-ai/glm-5.3:free is cooling down"}
trying nvidia/nemotron-3.5-super-vl:free
health: skipping openrouter:nvidia/nemotron-3.5-super-vl:free (cooling down 230s more)
nvidia/nemotron-3.5-super-vl:free HTTP 503 {"error": "skipped: openrouter:nvidia/nemotron-3.5-super-vl:free is cooling down"}
trying fallback writer: cloudflare
health: skipping cloudflare (cooling down 231s more)
@cf/zai-org/glm-4.7-flash HTTP 503 {"error": "skipped: cloudflare is cooling down"}
trying ~z-ai/glm-latest:free
health: skipping openrouter:~z-ai/glm-latest:free (cooling down 223s more)
~z-ai/glm-latest:free HTTP 503 {"error": "skipped: openrouter:~z-ai/glm-latest:free is cooling down"}
trying z-ai/glm-5.3:free
health: skipping openrouter:z-ai/glm-5.3:free (cooling down 223s more)
z-ai/glm-5.3:free HTTP 503 {"error": "skipped: openrouter:z-ai/glm-5.3:free is cooling down"}
trying nvidia/nemotron-3.5-super-vl:free
health: skipping openrouter:nvidia/nemotron-3.5-super-vl:free (cooling down 223s more)
nvidia/nemotron-3.5-super-vl:free HTTP 503 {"error": "skipped: openrouter:nvidia/nemotron-3.5-super-vl:free is cooling down"}
health: skipping cloudflare (cooling down 223s more)
@cf/zai-org/glm-4.7-flash HTTP 503 {"error": "skipped: cloudflare is cooling down"}
health: groq cooling down 60s after HTTP 429
groq rate limited, waiting 30s
health: skipping groq (cooling down 30s more)
groq HTTP 503 {"error": "skipped: groq is cooling down"}
smoke: FAILED in 1s
pre-repair round 1: fixing before any Kaggle run
trying ~z-ai/glm-latest:free
health: skipping openrouter:~z-ai/glm-latest:free (cooling down 192s more)
~z-ai/glm-latest:free HTTP 503 {"error": "skipped: openrouter:~z-ai/glm-latest:free is cooling down"}
trying z-ai/glm-5.3:free
health: skipping openrouter:z-ai/glm-5.3:free (cooling down 192s more)
z-ai/glm-5.3:free HTTP 503 {"error": "skipped: openrouter:z-ai/glm-5.3:free is cooling down"}
trying nvidia/nemotron-3.5-super-vl:free
health: skipping openrouter:nvidia/nemotron-3.5-super-vl:free (cooling down 192s more)
nvidia/nemotron-3.5-super-vl:free HTTP 503 {"error": "skipped: openrouter:nvidia/nemotron-3.5-super-vl:free is cooling down"}
health: skipping cloudflare (cooling down 192s more)
@cf/zai-org/glm-4.7-flash HTTP 503 {"error": "skipped: cloudflare is cooling down"}
health: skipping groq (cooling down 28s more)
groq HTTP 503 {"error": "skipped: groq is cooling down"}
trying ~z-ai/glm-latest:free
health: skipping openrouter:~z-ai/glm-latest:free (cooling down 192s more)
~z-ai/glm-latest:free HTTP 503 {"error": "skipped: openrouter:~z-ai/glm-latest:free is cooling down"}
trying z-ai/glm-5.3:free
health: skipping openrouter:z-ai/glm-5.3:free (cooling down 192s more)
z-ai/glm-5.3:free HTTP 503 {"error": "skipped: openrouter:z-ai/glm-5.3:free is cooling down"}
trying nvidia/nemotron-3.5-super-vl:free
health: skipping openrouter:nvidia/nemotron-3.5-super-vl:free (cooling down 192s more)
nvidia/nemotron-3.5-super-vl:free HTTP 503 {"error": "skipped: openrouter:nvidia/nemotron-3.5-super-vl:free is cooling down"}
health: skipping cloudflare (cooling down 192s more)
@cf/zai-org/glm-4.7-flash HTTP 503 {"error": "skipped: cloudflare is cooling down"}
health: skipping groq (cooling down 28s more)
groq HTTP 503 {"error": "skipped: groq is cooling down"}
pre-repair: no model answered
trying ~z-ai/glm-latest:free
health: skipping openrouter:~z-ai/glm-latest:free (cooling down 123s more)
~z-ai/glm-latest:free HTTP 503 {"error": "skipped: openrouter:~z-ai/glm-latest:free is cooling down"}
trying z-ai/glm-5.3:free
health: skipping openrouter:z-ai/glm-5.3:free (cooling down 123s more)
z-ai/glm-5.3:free HTTP 503 {"error": "skipped: openrouter:z-ai/glm-5.3:free is cooling down"}
trying nvidia/nemotron-3.5-super-vl:free
health: skipping openrouter:nvidia/nemotron-3.5-super-vl:free (cooling down 123s more)
nvidia/nemotron-3.5-super-vl:free HTTP 503 {"error": "skipped: openrouter:nvidia/nemotron-3.5-super-vl:free is cooling down"}
health: skipping cloudflare (cooling down 124s more)
@cf/zai-org/glm-4.7-flash HTTP 503 {"error": "skipped: cloudflare is cooling down"}
--- attempt 2/5 writer=groq: FAIL ---
         )
[ERR]     )
[ERR]   File "/usr/local/lib/python3.13/dist-packages/sklearn/utils/parallel.py", line 77, in __call__
[ERR]     return super().__call__(iterable_with_config)
[ERR]            ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^
[ERR]   File "/usr/local/lib/python3.13/dist-packages/joblib/parallel.py", line 2098, in __call__
[ERR]     return output if self.return_generator else list(output)
[ERR]                                                 ~~~~^^^^^^^^
[ERR]   File "/usr/local/lib/python3.13/dist-packages/joblib/parallel.py", line 1704, in _get_outputs
[ERR]     yield from self._retrieve()
[ERR]   File "/usr/local/lib/python3.13/dist-packages/joblib/parallel.py", line 1806, in _retrieve
[ERR]     self._raise_error_fast()
[ERR]     ~~~~~~~~~~~~~~~~~~~~~~^^
[ERR]   File "/usr/local/lib/python3.13/dist-packages/joblib/parallel.py", line 1885, in _raise_error_fast
[ERR]     error_job.get_result(self.timeout)
[ERR]     ~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^
[ERR]   File "/usr/local/lib/python3.13/dist-packages/joblib/parallel.py", line 780, in get_result
[ERR]     return self._return_or_raise()
[ERR]            ~~~~~~~~~~~~~~~~~~~~~^^
[ERR]   File "/usr/local/lib/python3.13/dist-packages/joblib/parallel.py", line 795, in _return_or_raise
[ERR]     raise self._result
[ERR] ValueError: Invalid parameter 'weights' for estimator Pipeline(steps=[('sc', StandardScaler()), ('est', KNeighborsClassifier())]). Valid parameters are: ['memory', 'steps', 'transform_input', 'verbose'].
DIAGNOSIS:
**Root cause** – `RandomizedSearchCV` receives a `Pipeline` (e.g., `StandardScaler → KNeighborsClassifier`) but the hyper‑parameter grid uses the raw estimator names (`"n_neighbors"`, `"weights"`). Pipelines expose inner‑estimator params with the `est__` prefix, so the search tries to set `"weights"` on the whole pipeline and raises *ValueError: Invalid parameter 'weights'*.

**Exact fix** – Update `param_grid` (and any other grids) to use the pipeline prefix:

```python
def param_grid(name, task):
    prefix = "est__"          # pipeline step name
    if task == "reg":
        if name == "KNN":
            return {f"{prefix}n_neighbors": [3,5,7],
                    f"{prefix}weights": ["uniform","distance"]}
        if name == "SVM":
            return {f"{prefix}C": [0.1,1,10


## Attempt 3 - FAIL - 2026-12-20 14:45 UTC - writer groq
pre-review verdict: None
pre-reviewer unavailable

run log tail:
rgs)
[ERR]   File "/usr/local/lib/python3.13/dist-packages/sklearn/model_selection/_search.py", line 1024, in fit
[ERR]     self._run_search(evaluate_candidates)
[ERR]     ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^
[ERR]   File "/usr/local/lib/python3.13/dist-packages/sklearn/model_selection/_search.py", line 1951, in _run_search
[ERR]     evaluate_candidates(
[ERR]     ~~~~~~~~~~~~~~~~~~~^
[ERR]         ParameterSampler(
[ERR]         ^^^^^^^^^^^^^^^^^
[ERR]             self.param_distributions, self.n_iter, random_state=self.random_state
[ERR]             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
[ERR]         )
[ERR]         ^
[ERR]     )
[ERR]     ^
[ERR]   File "/usr/local/lib/python3.13/dist-packages/sklearn/model_selection/_search.py", line 970, in evaluate_candidates
[ERR]     out = parallel(
[ERR]         delayed(_fit_and_score)(
[ERR]     ...<13 lines>...
[ERR]         )
[ERR]     )
[ERR]   File "/usr/local/lib/python3.13/dist-packages/sklearn/utils/parallel.py", line 77, in __call__
[ERR]     return super().__call__(iterable_with_config)
[ERR]            ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^
[ERR]   File "/usr/local/lib/python3.13/dist-packages/joblib/parallel.py", line 2012, in __call__
[ERR]     return output if self.return_generator else list(output)
[ERR]                                                 ~~~~^^^^^^^^
[ERR]   File "/usr/local/lib/python3.13/dist-packages/joblib/parallel.py", line 1940, in _get_sequential_output
[ERR]     res = func(*args, **kwargs)
[ERR]   File "/usr/local/lib/python3.13/dist-packages/sklearn/utils/parallel.py", line 139, in __call__
[ERR]     return self.function(*args, **kwargs)
[ERR]            ~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
[ERR]   File "/usr/local/lib/python3.13/dist-packages/sklearn/model_selection/_validation.py", line 854, in _fit_and_score
[ERR]     estimator = estimator.set_params(**clone(parameters, safe=False))
[ERR]   File "/usr/local/lib/python3.13/dist-packages/sklearn/base.py", line 283, in set_params
[ERR]     raise ValueError(
[ERR]     ...<2 lines>...
[ERR]     )
[ERR] ValueError: Invalid parameter 'est' for estimator RandomForestClassifier(). Valid parameters are: ['bootstrap', 'ccp_alpha', 'class_weight', 'criterion', 'max_depth', 'max_features', 'max_leaf_nodes', 'max_samples', 'min_impurity_decrease', 'min_samples_leaf', 'min_samples_split', 'min_weight_fraction_leaf', 'monotonic_cst', 'n_estimators', 'n_jobs', 'oob_score', 'random_state', 'verbose', 'warm_start'].

note:
DIAGNOSIS:
**Root cause** – `param_grid()` always prefixes hyper‑parameters with `est__`.  
For tree‑based models (`RandomForest*`, `HistGradientBoosting*`) the estimator is **not** inside a `Pipeline`, so `RandomizedSearchCV` receives keys like `est__n_estimators`, which are invalid (see the traceback).

**Exact fix** – Make the prefix conditional: use `est__` only when the estimator is wrapped in a pipeline. Replace the `pref` line (78‑80) with:

```python
def param_grid(name, task):
    # Use the pipeline prefix only for models that are inside a Pipeline
    use_prefix = name in {'KNN', 'SVM', 'MLP'}   # these are always pipelined
    pref = 'est__' if use_prefix else ''
    if task == 'reg':
        if name == 'KNN':
            return {f'{pref}n_neighbors':[3,5,7],
                    f'{pref}weights':['uniform','distance']}
        if name == 'SVM':
            return {f'{pref}C':[0.1,1,10],
                    f'{pref}gamma':['scale','auto']}
        if name == 'RF':
            return {f'{pref}n_estimators':[50,100],
                    f'{pref}max_depth':[None,10,20]}
        if name == 'HGB':
            return {f'{pref}max_iter':[100,200],
                    f'{pref}learning_rate':[0.05,0.1]}
        if name == 'MLP':
            return {f'{pref}hidden_layer_sizes':[(50,),(100,)],
                    f'{pref}alpha':[1e-4,1e-3]}
    else:   # classification
        if name == 'KNN':
            return {f'{pref}n_neighbors':[3,5,7],
                    f'{pref}weights':['uniform','distance']}
        if name == 'SVM':
            return {f'{pref}C':[0.1,1,10],
                    f'{pref}gamma':['scale','auto']}
        if name == 'RF':
            return {f'{pref}n_estimators':[50,100],
                    f'{pref}max_depth':[None,10,20]}
        if name == 'HGB':
            return {f'{pref}max_iter':[100,200],
                    f'{pref}learning_rate

console:
Gemini failed ( cooling down ) -> falling back
trying fallback writer: nvidia
trying fallback writer: openrouter
trying ~z-ai/glm-latest:free
health: skipping openrouter:~z-ai/glm-latest:free (cooling down 121s more)
~z-ai/glm-latest:free HTTP 503 {"error": "skipped: openrouter:~z-ai/glm-latest:free is cooling down"}
trying z-ai/glm-5.3:free
health: skipping openrouter:z-ai/glm-5.3:free (cooling down 121s more)
z-ai/glm-5.3:free HTTP 503 {"error": "skipped: openrouter:z-ai/glm-5.3:free is cooling down"}
trying nvidia/nemotron-3.5-super-vl:free
health: skipping openrouter:nvidia/nemotron-3.5-super-vl:free (cooling down 121s more)
nvidia/nemotron-3.5-super-vl:free HTTP 503 {"error": "skipped: openrouter:nvidia/nemotron-3.5-super-vl:free is cooling down"}
trying fallback writer: cloudflare
health: skipping cloudflare (cooling down 121s more)
@cf/zai-org/glm-4.7-flash HTTP 503 {"error": "skipped: cloudflare is cooling down"}
groq HTTP 413 {"error":{"message":"Request too large for model `openai/gpt-oss-120b` in organization `org_01ma6d5ds3e64tqm3erabgyhra` service tier `on_demand` on tokens per minute (TPM): Limit 8000, Requested 8468,
health: all writers failed, waiting 119s for a provider to recover
health: gemini cooling down 600s after HTTP 429
gemini rate limited
Gemini failed ( cooling down ) -> falling back
trying fallback writer: nvidia
trying fallback writer: openrouter
trying ~z-ai/glm-latest:free
health: openrouter:~z-ai/glm-latest:free cooling down 480s after HTTP 429
~z-ai/glm-latest:free HTTP 429 {"error":{"message":"Rate limit exceeded: free-models-per-day. Add 10 credits to unlock 1000 free model requests per day: https://openrouter.ai/settings/credits?utm_source=api&utm_campaign=free_daily_
trying z-ai/glm-5.3:free
health: openrouter:z-ai/glm-5.3:free cooling down 480s after HTTP 429
z-ai/glm-5.3:free HTTP 429 {"error":{"message":"Rate limit exceeded: free-models-per-day. Add 10 credits to unlock 1000 free model requests per day: https://openrouter.ai/settings/credits?utm_source=api&utm_campaign=free_daily_
trying nvidia/nemotron-3.5-super-vl:free
health: openrouter:nvidia/nemotron-3.5-super-vl:free cooling down 480s after HTTP 429
nvidia/nemotron-3.5-super-vl:free HTTP 429 {"error":{"message":"Rate limit exceeded: free-models-per-day. Add 10 credits to unlock 1000 free model requests per day: https://openrouter.ai/settings/credits?utm_source=api&utm_campaign=free_daily_
trying fallback writer: cloudflare
health: cloudflare cooling down 480s after HTTP 429
@cf/zai-org/glm-4.7-flash HTTP 429 {"errors":[{"message":"AiError: AiError: you have used up your daily free allocation of 10,000 neurons, please upgrade to Cloudflare's Workers Paid plan if you would like to continue usage. (79c6e542-
patch mode: SEARCH text not found -> falling back to a full rewrite
council: gemini gave no usable candidate - no answer (see HTTP lines above)
trying ~z-ai/glm-latest:free
health: skipping openrouter:~z-ai/glm-latest:free (cooling down 478s more)
~z-ai/glm-latest:free HTTP 503 {"error": "skipped: openrouter:~z-ai/glm-latest:free is cooling down"}
trying z-ai/glm-5.3:free
health: skipping openrouter:z-ai/glm-5.3:free (cooling down 478s more)
z-ai/glm-5.3:free HTTP 503 {"error": "skipped: openrouter:z-ai/glm-5.3:free is cooling down"}
trying nvidia/nemotron-3.5-super-vl:free
health: skipping openrouter:nvidia/nemotron-3.5-super-vl:free (cooling down 478s more)
nvidia/nemotron-3.5-super-vl:free HTTP 503 {"error": "skipped: openrouter:nvidia/nemotron-3.5-super-vl:free is cooling down"}
council: openrouter gave no usable candidate - no answer (see HTTP lines above)
health: groq cooling down 60s after HTTP 429
groq rate limited, waiting 30s
health: skipping groq (cooling down 30s more)
groq HTTP 503 {"error": "skipped: groq is cooling down"}
council: groq gave no usable candidate - no answer (see HTTP lines above)
health: skipping cloudflare (cooling down 448s more)
@cf/zai-org/glm-4.7-flash HTTP 503 {"error": "skipped: cloudflare is cooling down"}
council: cloudflare gave no usable candidate - no answer (see HTTP lines above)
council produced nothing, using normal writer
Gemini failed ( cooling down ) -> falling back
trying fallback writer: nvidia
trying fallback writer: openrouter
trying ~z-ai/glm-latest:free
health: skipping openrouter:~z-ai/glm-latest:free (cooling down 447s more)
~z-ai/glm-latest:free HTTP 503 {"error": "skipped: openrouter:~z-ai/glm-latest:free is cooling down"}
trying z-ai/glm-5.3:free
health: skipping openrouter:z-ai/glm-5.3:free (cooling down 447s more)
z-ai/glm-5.3:free HTTP 503 {"error": "skipped: openrouter:z-ai/glm-5.3:free is cooling down"}
trying nvidia/nemotron-3.5-super-vl:free
health: skipping openrouter:nvidia/nemotron-3.5-super-vl:free (cooling down 447s more)
nvidia/nemotron-3.5-super-vl:free HTTP 503 {"error": "skipped: openrouter:nvidia/nemotron-3.5-super-vl:free is cooling down"}
trying fallback writer: cloudflare
health: skipping cloudflare (cooling down 447s more)
@cf/zai-org/glm-4.7-flash HTTP 503 {"error": "skipped: cloudflare is cooling down"}
health: skipping groq (cooling down 29s more)
groq HTTP 503 {"error": "skipped: groq is cooling down"}
health: all writers failed, waiting 31s for a provider to recover
Gemini failed ( cooling down ) -> falling back
trying fallback writer: nvidia
trying fallback writer: openrouter
trying ~z-ai/glm-latest:free
health: skipping openrouter:~z-ai/glm-latest:free (cooling down 416s more)
~z-ai/glm-latest:free HTTP 503 {"error": "skipped: openrouter:~z-ai/glm-latest:free is cooling down"}
trying z-ai/glm-5.3:free
health: skipping openrouter:z-ai/glm-5.3:free (cooling down 416s more)
z-ai/glm-5.3:free HTTP 503 {"error": "skipped: openrouter:z-ai/glm-5.3:free is cooling down"}
trying nvidia/nemotron-3.5-super-vl:free
health: skipping openrouter:nvidia/nemotron-3.5-super-vl:free (cooling down 416s more)
nvidia/nemotron-3.5-super-vl:free HTTP 503 {"error": "skipped: openrouter:nvidia/nemotron-3.5-super-vl:free is cooling down"}
trying fallback writer: cloudflare
health: skipping cloudflare (cooling down 416s more)
@cf/zai-org/glm-4.7-flash HTTP 503 {"error": "skipped: cloudflare is cooling down"}
trying ~z-ai/glm-latest:free
health: skipping openrouter:~z-ai/glm-latest:free (cooling down 409s more)
~z-ai/glm-latest:free HTTP 503 {"error": "skipped: openrouter:~z-ai/glm-latest:free is cooling down"}
trying z-ai/glm-5.3:free
health: skipping openrouter:z-ai/glm-5.3:free (cooling down 409s more)
z-ai/glm-5.3:free HTTP 503 {"error": "skipped: openrouter:z-ai/glm-5.3:free is cooling down"}
trying nvidia/nemotron-3.5-super-vl:free
health: skipping openrouter:nvidia/nemotron-3.5-super-vl:free (cooling down 409s more)
nvidia/nemotron-3.5-super-vl:free HTTP 503 {"error": "skipped: openrouter:nvidia/nemotron-3.5-super-vl:free is cooling down"}
health: skipping cloudflare (cooling down 409s more)
@cf/zai-org/glm-4.7-flash HTTP 503 {"error": "skipped: cloudflare is cooling down"}
health: groq cooling down 60s after HTTP 429
groq rate limited, waiting 30s
health: skipping groq (cooling down 30s more)
groq HTTP 503 {"error": "skipped: groq is cooling down"}
smoke: FAILED in 1s
pre-repair round 1: fixing before any Kaggle run
trying ~z-ai/glm-latest:free
health: skipping openrouter:~z-ai/glm-latest:free (cooling down 377s more)
~z-ai/glm-latest:free HTTP 503 {"error": "skipped: openrouter:~z-ai/glm-latest:free is cooling down"}
trying z-ai/glm-5.3:free
health: skipping openrouter:z-ai/glm-5.3:free (cooling down 377s more)
z-ai/glm-5.3:free HTTP 503 {"error": "skipped: openrouter:z-ai/glm-5.3:free is cooling down"}
trying nvidia/nemotron-3.5-super-vl:free
health: skipping openrouter:nvidia/nemotron-3.5-super-vl:free (cooling down 377s more)
nvidia/nemotron-3.5-super-vl:free HTTP 503 {"error": "skipped: openrouter:nvidia/nemotron-3.5-super-vl:free is cooling down"}
health: skipping cloudflare (cooling down 377s more)
@cf/zai-org/glm-4.7-flash HTTP 503 {"error": "skipped: cloudflare is cooling down"}
health: skipping groq (cooling down 28s more)
groq HTTP 503 {"error": "skipped: groq is cooling down"}
trying ~z-ai/glm-latest:free
health: skipping openrouter:~z-ai/glm-latest:free (cooling down 376s more)
~z-ai/glm-latest:free HTTP 503 {"error": "skipped: openrouter:~z-ai/glm-latest:free is cooling down"}
trying z-ai/glm-5.3:free
health: skipping openrouter:z-ai/glm-5.3:free (cooling down 376s more)
z-ai/glm-5.3:free HTTP 503 {"error": "skipped: openrouter:z-ai/glm-5.3:free is cooling down"}
trying nvidia/nemotron-3.5-super-vl:free
health: skipping openrouter:nvidia/nemotron-3.5-super-vl:free (cooling down 377s more)
nvidia/nemotron-3.5-super-vl:free HTTP 503 {"error": "skipped: openrouter:nvidia/nemotron-3.5-super-vl:free is cooling down"}
health: skipping cloudflare (cooling down 377s more)
@cf/zai-org/glm-4.7-flash HTTP 503 {"error": "skipped: cloudflare is cooling down"}
health: skipping groq (cooling down 28s more)
groq HTTP 503 {"error": "skipped: groq is cooling down"}
pre-repair: no model answered
trying ~z-ai/glm-latest:free
health: skipping openrouter:~z-ai/glm-latest:free (cooling down 308s more)
~z-ai/glm-latest:free HTTP 503 {"error": "skipped: openrouter:~z-ai/glm-latest:free is cooling down"}
trying z-ai/glm-5.3:free
health: skipping openrouter:z-ai/glm-5.3:free (cooling down 308s more)
z-ai/glm-5.3:free HTTP 503 {"error": "skipped: openrouter:z-ai/glm-5.3:free is cooling down"}
trying nvidia/nemotron-3.5-super-vl:free
health: skipping openrouter:nvidia/nemotron-3.5-super-vl:free (cooling down 308s more)
nvidia/nemotron-3.5-super-vl:free HTTP 503 {"error": "skipped: openrouter:nvidia/nemotron-3.5-super-vl:free is cooling down"}
health: skipping cloudflare (cooling down 309s more)
@cf/zai-org/glm-4.7-flash HTTP 503 {"error": "skipped: cloudflare is cooling down"}
--- attempt 3/5 writer=groq: FAIL ---
allel.py", line 77, in __call__
[ERR]     return super().__call__(iterable_with_config)
[ERR]            ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^
[ERR]   File "/usr/local/lib/python3.13/dist-packages/joblib/parallel.py", line 2012, in __call__
[ERR]     return output if self.return_generator else list(output)
[ERR]                                                 ~~~~^^^^^^^^
[ERR]   File "/usr/local/lib/python3.13/dist-packages/joblib/parallel.py", line 1940, in _get_sequential_output
[ERR]     res = func(*args, **kwargs)
[ERR]   File "/usr/local/lib/python3.13/dist-packages/sklearn/utils/parallel.py", line 139, in __call__
[ERR]     return self.function(*args, **kwargs)
[ERR]            ~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
[ERR]   File "/usr/local/lib/python3.13/dist-packages/sklearn/model_selection/_validation.py", line 854, in _fit_and_score
[ERR]     estimator = estimator.set_params(**clone(parameters, safe=False))
[ERR]   File "/usr/local/lib/python3.13/dist-packages/sklearn/base.py", line 283, in set_params
[ERR]     raise ValueError(
[ERR]     ...<2 lines>...
[ERR]     )
[ERR] ValueError: Invalid parameter 'est' for estimator RandomForestClassifier(). Valid parameters are: ['bootstrap', 'ccp_alpha', 'class_weight', 'criterion', 'max_depth', 'max_features', 'max_leaf_nodes', 'max_samples', 'min_impurity_decrease', 'min_samples_leaf', 'min_samples_split', 'min_weight_fraction_leaf', 'monotonic_cst', 'n_estimators', 'n_jobs', 'oob_score', 'random_state', 'verbose', 'warm_start'].
DIAGNOSIS:
**Root cause** – `param_grid()` always prefixes hyper‑parameters with `est__`.  
For tree‑based models (`RandomForest*`, `HistGradientBoosting*`) the estimator is **not** inside a `Pipeline`, so `RandomizedSearchCV` receives keys like `est__n_estimators`, which are invalid (see the traceback).

**Exact fix** – Make the prefix conditional: use `est__` only when the estimator is wrapped in a pipeline. Replace the `pref` line (78‑80) with:

```python
def param_grid(name, task):
    # Use the pipeline prefix only for models that are inside a Pipeline
    use_prefix = name in {'KNN', 'SVM', 'MLP'}   # these are always pipelined
    pref = 'est__' if use_prefix else ''
    if task == 'reg':
        if name == 'KNN':
            return {f'{pref}n_neighbors':[3,5,7],
                   


## Attempt 4 - FAIL - 2026-12-20 14:53 UTC - writer groq
pre-review verdict: None
pre-reviewer unavailable

run log tail:
[ERR] Traceback (most recent call last):
[ERR]   File "/kaggle/src/script.py", line 305, in <module>
[ERR]     main()
[ERR]     ~~~~^^
[ERR]   File "/kaggle/src/script.py", line 184, in main
[ERR]     base_metric = baseline_one(X, y, task)
[ERR]   File "/kaggle/src/script.py", line 165, in baseline_one
[ERR]     for tr_idx, te_idx in outer_cv(task, y):
[ERR]                           ~~~~~~~~^^^^^^^^^
[ERR]   File "/kaggle/src/script.py", line 131, in outer_cv
[ERR]     return cv.split(y)
[ERR]            ~~~~~~~~^^^
[ERR] TypeError: StratifiedKFold.split() missing 1 required positional argument: 'y'

note:
DIAGNOSIS:
**Root cause** – `outer_cv()` returns `cv.split(y)`.  
`StratifiedKFold.split` requires both *X* (or dummy array) **and** *y*; calling it with only `y` raises `TypeError`, stopping the script before any evaluation.

**Exact fix** – Change `outer_cv()` to pass a dummy feature array (or the index array) together with `y`:

```python
def outer_cv(task, y):
    if task == 'cls':
        cv = StratifiedKFold(n_splits=5 if not SMOKE else 1,
                             shuffle=False)
        # X dummy = array of indices; only y is used for stratification
        return cv.split(np.arange(len(y)), y)
    else:
        cv = KFold(n_splits=5 if not SMOKE else 1,
                   shuffle=False)
        return cv.split(np.arange(len(y)))   # only indices needed
```

(Import `numpy as np` is already present.) After this change the script runs, produces the required files, and can meet the PASS criteria.

console:
Gemini failed ( cooling down ) -> falling back
trying fallback writer: nvidia
trying fallback writer: openrouter
trying ~z-ai/glm-latest:free
health: skipping openrouter:~z-ai/glm-latest:free (cooling down 306s more)
~z-ai/glm-latest:free HTTP 503 {"error": "skipped: openrouter:~z-ai/glm-latest:free is cooling down"}
trying z-ai/glm-5.3:free
health: skipping openrouter:z-ai/glm-5.3:free (cooling down 306s more)
z-ai/glm-5.3:free HTTP 503 {"error": "skipped: openrouter:z-ai/glm-5.3:free is cooling down"}
trying nvidia/nemotron-3.5-super-vl:free
health: skipping openrouter:nvidia/nemotron-3.5-super-vl:free (cooling down 306s more)
nvidia/nemotron-3.5-super-vl:free HTTP 503 {"error": "skipped: openrouter:nvidia/nemotron-3.5-super-vl:free is cooling down"}
trying fallback writer: cloudflare
health: skipping cloudflare (cooling down 306s more)
@cf/zai-org/glm-4.7-flash HTTP 503 {"error": "skipped: cloudflare is cooling down"}
health: groq cooling down 60s after HTTP 429
groq rate limited, waiting 30s
health: skipping groq (cooling down 30s more)
groq HTTP 503 {"error": "skipped: groq is cooling down"}
health: all writers failed, waiting 32s for a provider to recover
Gemini failed ( cooling down ) -> falling back
trying fallback writer: nvidia
trying fallback writer: openrouter
trying ~z-ai/glm-latest:free
health: skipping openrouter:~z-ai/glm-latest:free (cooling down 243s more)
~z-ai/glm-latest:free HTTP 503 {"error": "skipped: openrouter:~z-ai/glm-latest:free is cooling down"}
trying z-ai/glm-5.3:free
health: skipping openrouter:z-ai/glm-5.3:free (cooling down 243s more)
z-ai/glm-5.3:free HTTP 503 {"error": "skipped: openrouter:z-ai/glm-5.3:free is cooling down"}
trying nvidia/nemotron-3.5-super-vl:free
health: skipping openrouter:nvidia/nemotron-3.5-super-vl:free (cooling down 243s more)
nvidia/nemotron-3.5-super-vl:free HTTP 503 {"error": "skipped: openrouter:nvidia/nemotron-3.5-super-vl:free is cooling down"}
trying fallback writer: cloudflare
health: skipping cloudflare (cooling down 243s more)
@cf/zai-org/glm-4.7-flash HTTP 503 {"error": "skipped: cloudflare is cooling down"}
patch mode: SEARCH text not found -> falling back to a full rewrite
council: gemini gave no usable candidate - no answer (see HTTP lines above)
trying ~z-ai/glm-latest:free
health: skipping openrouter:~z-ai/glm-latest:free (cooling down 240s more)
~z-ai/glm-latest:free HTTP 503 {"error": "skipped: openrouter:~z-ai/glm-latest:free is cooling down"}
trying z-ai/glm-5.3:free
health: skipping openrouter:z-ai/glm-5.3:free (cooling down 240s more)
z-ai/glm-5.3:free HTTP 503 {"error": "skipped: openrouter:z-ai/glm-5.3:free is cooling down"}
trying nvidia/nemotron-3.5-super-vl:free
health: skipping openrouter:nvidia/nemotron-3.5-super-vl:free (cooling down 240s more)
nvidia/nemotron-3.5-super-vl:free HTTP 503 {"error": "skipped: openrouter:nvidia/nemotron-3.5-super-vl:free is cooling down"}
council: openrouter gave no usable candidate - no answer (see HTTP lines above)
health: groq cooling down 60s after HTTP 429
groq rate limited, waiting 30s
health: skipping groq (cooling down 30s more)
groq HTTP 503 {"error": "skipped: groq is cooling down"}
council: groq gave no usable candidate - no answer (see HTTP lines above)
health: skipping cloudflare (cooling down 210s more)
@cf/zai-org/glm-4.7-flash HTTP 503 {"error": "skipped: cloudflare is cooling down"}
council: cloudflare gave no usable candidate - no answer (see HTTP lines above)
council produced nothing, using normal writer
Gemini failed ( cooling down ) -> falling back
trying fallback writer: nvidia
trying fallback writer: openrouter
trying ~z-ai/glm-latest:free
health: skipping openrouter:~z-ai/glm-latest:free (cooling down 209s more)
~z-ai/glm-latest:free HTTP 503 {"error": "skipped: openrouter:~z-ai/glm-latest:free is cooling down"}
trying z-ai/glm-5.3:free
health: skipping openrouter:z-ai/glm-5.3:free (cooling down 210s more)
z-ai/glm-5.3:free HTTP 503 {"error": "skipped: openrouter:z-ai/glm-5.3:free is cooling down"}
trying nvidia/nemotron-3.5-super-vl:free
health: skipping openrouter:nvidia/nemotron-3.5-super-vl:free (cooling down 210s more)
nvidia/nemotron-3.5-super-vl:free HTTP 503 {"error": "skipped: openrouter:nvidia/nemotron-3.5-super-vl:free is cooling down"}
trying fallback writer: cloudflare
health: skipping cloudflare (cooling down 210s more)
@cf/zai-org/glm-4.7-flash HTTP 503 {"error": "skipped: cloudflare is cooling down"}
health: skipping groq (cooling down 30s more)
groq HTTP 503 {"error": "skipped: groq is cooling down"}
health: all writers failed, waiting 32s for a provider to recover
Gemini failed ( cooling down ) -> falling back
trying fallback writer: nvidia
trying fallback writer: openrouter
trying ~z-ai/glm-latest:free
health: skipping openrouter:~z-ai/glm-latest:free (cooling down 177s more)
~z-ai/glm-latest:free HTTP 503 {"error": "skipped: openrouter:~z-ai/glm-latest:free is cooling down"}
trying z-ai/glm-5.3:free
health: skipping openrouter:z-ai/glm-5.3:free (cooling down 177s more)
z-ai/glm-5.3:free HTTP 503 {"error": "skipped: openrouter:z-ai/glm-5.3:free is cooling down"}
trying nvidia/nemotron-3.5-super-vl:free
health: skipping openrouter:nvidia/nemotron-3.5-super-vl:free (cooling down 177s more)
nvidia/nemotron-3.5-super-vl:free HTTP 503 {"error": "skipped: openrouter:nvidia/nemotron-3.5-super-vl:free is cooling down"}
trying fallback writer: cloudflare
health: skipping cloudflare (cooling down 178s more)
@cf/zai-org/glm-4.7-flash HTTP 503 {"error": "skipped: cloudflare is cooling down"}
groq HTTP 413 {"error":{"message":"Request too large for model `openai/gpt-oss-120b` in organization `org_01ma6d5ds3e64tqm3erabgyhra` service tier `on_demand` on tokens per minute (TPM): Limit 8000, Requested 8747,
health: all writers failed, waiting 179s for a provider to recover
Gemini failed ( cooling down ) -> falling back
trying fallback writer: nvidia
trying fallback writer: openrouter
trying ~z-ai/glm-latest:free
health: openrouter:~z-ai/glm-latest:free cooling down 600s after HTTP 429
~z-ai/glm-latest:free HTTP 429 {"error":{"message":"Rate limit exceeded: free-models-per-day. Add 10 credits to unlock 1000 free model requests per day: https://openrouter.ai/settings/credits?utm_source=api&utm_campaign=free_daily_
trying z-ai/glm-5.3:free
health: openrouter:z-ai/glm-5.3:free cooling down 600s after HTTP 429
z-ai/glm-5.3:free HTTP 429 {"error":{"message":"Rate limit exceeded: free-models-per-day. Add 10 credits to unlock 1000 free model requests per day: https://openrouter.ai/settings/credits?utm_source=api&utm_campaign=free_daily_
trying nvidia/nemotron-3.5-super-vl:free
health: openrouter:nvidia/nemotron-3.5-super-vl:free cooling down 600s after HTTP 429
nvidia/nemotron-3.5-super-vl:free HTTP 429 {"error":{"message":"Rate limit exceeded: free-models-per-day. Add 10 credits to unlock 1000 free model requests per day: https://openrouter.ai/settings/credits?utm_source=api&utm_campaign=free_daily_
trying fallback writer: cloudflare
health: cloudflare cooling down 600s after HTTP 429
@cf/zai-org/glm-4.7-flash HTTP 429 {"errors":[{"message":"AiError: AiError: you have used up your daily free allocation of 10,000 neurons, please upgrade to Cloudflare's Workers Paid plan if you would like to continue usage. (40907e64-
trying ~z-ai/glm-latest:free
health: skipping openrouter:~z-ai/glm-latest:free (cooling down 592s more)
~z-ai/glm-latest:free HTTP 503 {"error": "skipped: openrouter:~z-ai/glm-latest:free is cooling down"}
trying z-ai/glm-5.3:free
health: skipping openrouter:z-ai/glm-5.3:free (cooling down 592s more)
z-ai/glm-5.3:free HTTP 503 {"error": "skipped: openrouter:z-ai/glm-5.3:free is cooling down"}
trying nvidia/nemotron-3.5-super-vl:free
health: skipping openrouter:nvidia/nemotron-3.5-super-vl:free (cooling down 592s more)
nvidia/nemotron-3.5-super-vl:free HTTP 503 {"error": "skipped: openrouter:nvidia/nemotron-3.5-super-vl:free is cooling down"}
health: skipping cloudflare (cooling down 593s more)
@cf/zai-org/glm-4.7-flash HTTP 503 {"error": "skipped: cloudflare is cooling down"}
health: groq cooling down 60s after HTTP 429
groq rate limited, waiting 30s
health: skipping groq (cooling down 30s more)
groq HTTP 503 {"error": "skipped: groq is cooling down"}
smoke: FAILED in 1s
pre-repair round 1: fixing before any Kaggle run
trying ~z-ai/glm-latest:free
health: skipping openrouter:~z-ai/glm-latest:free (cooling down 560s more)
~z-ai/glm-latest:free HTTP 503 {"error": "skipped: openrouter:~z-ai/glm-latest:free is cooling down"}
trying z-ai/glm-5.3:free
health: skipping openrouter:z-ai/glm-5.3:free (cooling down 561s more)
z-ai/glm-5.3:free HTTP 503 {"error": "skipped: openrouter:z-ai/glm-5.3:free is cooling down"}
trying nvidia/nemotron-3.5-super-vl:free
health: skipping openrouter:nvidia/nemotron-3.5-super-vl:free (cooling down 561s more)
nvidia/nemotron-3.5-super-vl:free HTTP 503 {"error": "skipped: openrouter:nvidia/nemotron-3.5-super-vl:free is cooling down"}
health: skipping cloudflare (cooling down 561s more)
@cf/zai-org/glm-4.7-flash HTTP 503 {"error": "skipped: cloudflare is cooling down"}
health: skipping groq (cooling down 28s more)
groq HTTP 503 {"error": "skipped: groq is cooling down"}
trying ~z-ai/glm-latest:free
health: skipping openrouter:~z-ai/glm-latest:free (cooling down 560s more)
~z-ai/glm-latest:free HTTP 503 {"error": "skipped: openrouter:~z-ai/glm-latest:free is cooling down"}
trying z-ai/glm-5.3:free
health: skipping openrouter:z-ai/glm-5.3:free (cooling down 560s more)
z-ai/glm-5.3:free HTTP 503 {"error": "skipped: openrouter:z-ai/glm-5.3:free is cooling down"}
trying nvidia/nemotron-3.5-super-vl:free
health: skipping openrouter:nvidia/nemotron-3.5-super-vl:free (cooling down 560s more)
nvidia/nemotron-3.5-super-vl:free HTTP 503 {"error": "skipped: openrouter:nvidia/nemotron-3.5-super-vl:free is cooling down"}
health: skipping cloudflare (cooling down 561s more)
@cf/zai-org/glm-4.7-flash HTTP 503 {"error": "skipped: cloudflare is cooling down"}
health: skipping groq (cooling down 28s more)
groq HTTP 503 {"error": "skipped: groq is cooling down"}
pre-repair: no model answered
health: gemini cooling down 600s after HTTP 429
gemini (council/review) HTTP 429 {
  "error": {
    "code": 429,
    "message": "You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://aistudio.google.com/do
trying ~z-ai/glm-latest:free
health: skipping openrouter:~z-ai/glm-latest:free (cooling down 372s more)
~z-ai/glm-latest:free HTTP 503 {"error": "skipped: openrouter:~z-ai/glm-latest:free is cooling down"}
trying z-ai/glm-5.3:free
health: skipping openrouter:z-ai/glm-5.3:free (cooling down 372s more)
z-ai/glm-5.3:free HTTP 503 {"error": "skipped: openrouter:z-ai/glm-5.3:free is cooling down"}
trying nvidia/nemotron-3.5-super-vl:free
health: skipping openrouter:nvidia/nemotron-3.5-super-vl:free (cooling down 372s more)
nvidia/nemotron-3.5-super-vl:free HTTP 503 {"error": "skipped: openrouter:nvidia/nemotron-3.5-super-vl:free is cooling down"}
health: skipping cloudflare (cooling down 372s more)
@cf/zai-org/glm-4.7-flash HTTP 503 {"error": "skipped: cloudflare is cooling down"}
--- attempt 4/5 writer=groq: FAIL ---
[ERR] Traceback (most recent call last):
[ERR]   File "/kaggle/src/script.py", line 305, in <module>
[ERR]     main()
[ERR]     ~~~~^^
[ERR]   File "/kaggle/src/script.py", line 184, in main
[ERR]     base_metric = baseline_one(X, y, task)
[ERR]   File "/kaggle/src/script.py", line 165, in baseline_one
[ERR]     for tr_idx, te_idx in outer_cv(task, y):
[ERR]                           ~~~~~~~~^^^^^^^^^
[ERR]   File "/kaggle/src/script.py", line 131, in outer_cv
[ERR]     return cv.split(y)
[ERR]            ~~~~~~~~^^^
[ERR] TypeError: StratifiedKFold.split() missing 1 required positional argument: 'y'
DIAGNOSIS:
**Root cause** – `outer_cv()` returns `cv.split(y)`.  
`StratifiedKFold.split` requires both *X* (or dummy array) **and** *y*; calling it with only `y` raises `TypeError`, stopping the script before any evaluation.

**Exact fix** – Change `outer_cv()` to pass a dummy feature array (or the index array) together with `y`:

```python
def outer_cv(task, y):
    if task == 'cls':
        cv = StratifiedKFold(n_splits=5 if not SMOKE else 1,
                             shuffle=False)
        # X dummy = array of indices; only y is used for stratification
        return cv.split(np.arange(len(y)), y)
    else:
        cv = KFold(n_splits=5 if not SMOKE else 1,
                   shuffle=False)
        return cv.split(np.arange(len(y)))   # only indices needed
```

(Import `numpy as np`

