# Goal
Build a complete ML pipeline on the California housing dataset (sklearn.datasets.fetch_california_housing).
1. Split 80/20 with random_state=42.
2. Train and compare at least 3 different model types using 5-fold cross-validation on the training set (e.g. Ridge, RandomForest, HistGradientBoosting).
3. Pick the best by CV RMSE, refit on the full training set, and evaluate on the held-out 20%.
4. Print a comparison table (model, CV RMSE, fit seconds) and the held-out RMSE and R2.
5. Save predictions to /kaggle/working/predictions.csv and the model comparison to /kaggle/working/report.json.

# Pass condition
Print RESULT: PASS only if: at least 3 models were compared with 5-fold CV, held-out RMSE is below 0.52 (target units of 100k USD), predictions.csv has exactly 4128 rows, report.json is valid JSON, and the held-out set was never used for model selection, report.json must also contain the key "feature_importances" with 8 values. Otherwise print RESULT: FAIL and say which check failed.
