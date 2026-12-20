# Goal
Build bench-lab, a mini AutoML benchmark, in ONE script (kaggle/main.py). CPU only. Libraries: sklearn, scipy, numpy, pandas, matplotlib only.
Datasets (4): california_housing (X.sample(8000, random_state=0), regression), breast_cancer, digits, wine (classification).
Models (7, exact names): Linear, KNN, SVM, RF, HGB, MLP, Stacking. Stacking combines >=3 of the others.
Evaluation: nested CV. Outer 5-fold (seed 42, stratified for classification). Inner 3-fold RandomizedSearchCV (n_iter>=6) for KNN, SVM, RF, HGB, MLP. All scaling inside Pipelines.
Metrics: regression RMSE and R2; classification accuracy, macro-F1, log-loss. Record mean, std, total fit seconds.
Compare models across the 4 datasets with mean ranks and a Friedman test (scipy).
Speed matters: TOTAL_SECONDS is the optimization metric (an optimizer pass later tries to cut it without changing results).
Full spec and file formats: context/SPEC.md

# Pass condition
Print RESULT: PASS only if ALL hold. Each is re-checked by reading the saved files back from /kaggle/working and printed in a CHECKS block with the measured value:
1. leaderboard.csv has exactly 28 rows (4 datasets x 7 models), columns dataset,model,metric,mean,std,fit_seconds.
2. Best nested-CV result per dataset: california RMSE < 0.56; breast_cancer accuracy >= 0.95; digits accuracy >= 0.97; wine accuracy >= 0.95.
3. report.json is valid JSON with keys: datasets, mean_ranks, friedman_statistic, friedman_pvalue, best_per_dataset, total_seconds, reproducible.
4. Reproducibility: breast_cancer evaluation of Linear and RF run twice gives identical mean metrics (abs diff < 1e-9); report.json reproducible is true.
5. ranks.png exists (> 5 KB). summary.md exists and names the best model for every dataset.
6. TOTAL_SECONDS is printed and <= 1500. The script aborts with RESULT: FAIL if it passes 1400 s.
7. No test-fold information is used for tuning, scaling or stacking. Stacking uses internal cross-validation on training folds only.
8. Every model beats a baseline on every dataset (DummyRegressor mean / DummyClassifier prior, same outer CV). report.json datasets.<name>.baseline holds it and models_below_baseline is an empty list.
Otherwise print RESULT: FAIL and list which numbered checks failed.