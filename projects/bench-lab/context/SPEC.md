# bench-lab SPEC (writer reference; goal.md is authoritative)

## main.py structure (compact, under 9000 chars)
helpers: log(stage), load_data(), make_models(task), nested_eval(...), ranks/friedman, write_artifacts(), validate(), main()

## Data
california: fetch_california_housing(as_frame=True); X, y = ...; X = X.sample(8000, random_state=0); y = y.loc[X.index]
breast_cancer, digits, wine: sklearn load_* with return_X_y=True
Dataset order for the run: wine, breast_cancer, digits, california (slowest last)

## Models (names MUST be exactly: Linear, KNN, SVM, RF, HGB, MLP, Stacking)
regression:     Ridge, KNeighborsRegressor, SVR(rbf), RandomForestRegressor, HistGradientBoostingRegressor, MLPRegressor, StackingRegressor
classification: LogisticRegression(max_iter large), KNeighborsClassifier, SVC(rbf, probability=True), RandomForestClassifier, HistGradientBoostingClassifier, MLPClassifier, StackingClassifier
Stacking: base estimators >=3 of the other models (e.g. Ridge/Logistic, RF, HGB), final_estimator RidgeCV or LogisticRegression, cv=5 (internal).
Pipelines with StandardScaler for Linear, KNN, SVM, MLP.
Tuned with RandomizedSearchCV (inner KFold/StratifiedKFold 3, n_iter>=6, random_state=42): KNN, SVM, RF, HGB, MLP. Linear and Stacking use fixed settings.
Keep search spaces small. RF n_estimators <= 150. MLP max_iter <= 300. n_jobs=-1 where available. Suppress ConvergenceWarning.

## Nested CV
outer = KFold(5, shuffle=True, random_state=42) for regression, StratifiedKFold(5, shuffle=True, random_state=42) for classification.
Per outer fold: clone the model, fit on the training part (RandomizedSearchCV runs inside the fit), predict the test part.
Record per-fold metrics; mean and std over the 5 folds; fit_seconds = total fit time over all folds.
Primary metric: regression RMSE (lower is better), classification accuracy (higher is better).
Also compute: regression R2; classification macro-F1 and log-loss (use predict_proba).

## leaderboard.csv
Columns: dataset,model,metric,mean,std,fit_seconds. metric = name of the primary metric. 28 rows. (Optional extra file leaderboard_full.csv with all metrics.)

## Ranks and Friedman
Table: rows = 4 datasets, columns = 7 models, values = primary metric.
Per dataset convert to ranks (1 = best; regression ascending RMSE, classification descending accuracy; ties get average rank).
mean_ranks = average rank per model. scipy.stats.friedmanchisquare(*[one list per model across the 4 datasets]).

## Reproducibility check
On breast_cancer evaluate Linear and RF twice through the same code path. Compare the primary mean metric: abs difference < 1e-9 for both -> reproducible = true.

## report.json
{"datasets": {name: {"task": str, "n_rows": int, "best_model": str, "best_value": float, "baseline": float, "models_below_baseline": [str]}},
 "mean_ranks": {model: float}, "friedman_statistic": float, "friedman_pvalue": float,
 "best_per_dataset": {name: model}, "total_seconds": float, "reproducible": bool}

## summary.md
Markdown: best model per dataset (with value) and a mean-rank table.

## ranks.png
matplotlib with Agg backend; bar chart of mean ranks per model; savefig dpi 120 to /kaggle/working/ranks.png.

## Baseline
DummyRegressor(strategy="mean") / DummyClassifier(strategy="prior") evaluated with the same outer CV and the same primary metric. A model is "below baseline" if its mean is worse than the baseline (higher RMSE / lower accuracy). The list must be empty for every dataset.

## Time guard
t0 = time.time() at start. Call check_time() before each model evaluation; if elapsed > 1400 s print RESULT: FAIL (time guard) and exit. Target: as fast as possible (TOTAL_SECONDS <= 900).
Print TOTAL_SECONDS=<float> before the CHECKS block.

## Final validation (self-check, not just a print)
After writing the files, re-open them from disk: count csv rows, parse report.json, check keys, file sizes, thresholds.
Print:
CHECKS
1 rows=28 ok=True
2 california_rmse=0.4xx ok=True ...
...
7 ... ok=True
then the last line: RESULT: PASS or RESULT: FAIL <failed numbers>