import json
import os
import time
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main():
    work_dir = "/kaggle/working"
    os.makedirs(work_dir, exist_ok=True)
    pred_path = os.path.join(work_dir, "predictions.csv")
    report_path = os.path.join(work_dir, "report.json")

    # 1. Split 80/20 with random_state=42
    housing = fetch_california_housing(as_frame=True)
    X, y = housing.data, housing.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    # 2. Train and compare at least 3 different model types using 5-fold CV on training set
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "Ridge": Pipeline(
            [("scaler", StandardScaler()), ("ridge", Ridge())]
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=100, random_state=42, n_jobs=-1
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(random_state=42),
    }

    comparison = []
    best_model_name = None
    best_cv_rmse = float("inf")

    for name, model in models.items():
        start_time = time.time()
        neg_mse_scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=kf,
            scoring="neg_mean_squared_error",
            n_jobs=-1,
        )
        fit_time = time.time() - start_time
        cv_rmse = float(np.mean(np.sqrt(-neg_mse_scores)))

        comparison.append(
            {
                "model": name,
                "cv_rmse": round(cv_rmse, 4),
                "fit_seconds": round(fit_time, 2),
            }
        )

        if cv_rmse < best_cv_rmse:
            best_cv_rmse = cv_rmse
            best_model_name = name

    if best_model_name is None:
        print("Checks failed: No model was evaluated successfully.")
        print("RESULT: FAIL")
        return

    # 3. Pick best by CV RMSE, refit on full training set, evaluate on held-out 20%
    best_model = models[best_model_name]
    best_model.fit(X_train, y_train)
    y_pred = best_model.predict(X_test)

    test_rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    test_r2 = float(r2_score(y_test, y_pred))

    # Compute feature importances (8 features)
    if hasattr(best_model, "feature_importances_"):
        feature_importances = [float(v) for v in best_model.feature_importances_]
    else:
        perm_res = permutation_importance(
            best_model, X_train, y_train, n_repeats=5, random_state=42, n_jobs=-1
        )
        feature_importances = [float(v) for v in perm_res.importances_mean]

    # 4. Print comparison table and held-out metrics
    print(f"{'Model':<25} | {'CV RMSE':<10} | {'Fit Seconds':<12}")
    print("-" * 55)
    for row in comparison:
        print(
            f"{row['model']:<25} | {row['cv_rmse']:<10.4f} | {row['fit_seconds']:<12.2f}"
        )
    print("-" * 55)
    print(f"Selected Best Model: {best_model_name}")
    print(f"Held-out RMSE: {test_rmse:.4f}")
    print(f"Held-out R2:   {test_r2:.4f}")

    # 5. Save predictions to predictions.csv and report to report.json
    pred_df = pd.DataFrame({"prediction": y_pred})
    pred_df.to_csv(pred_path, index=False)

    report_data = {
        "models_compared": comparison,
        "selected_model": best_model_name,
        "cv_rmse": best_cv_rmse,
        "test_rmse": test_rmse,
        "test_r2": test_r2,
        "feature_importances": feature_importances,
    }
    with open(report_path, "w") as f:
        json.dump(report_data, f, indent=2)

    # Validate pass criteria
    failed_checks = []

    if len(comparison) < 3:
        failed_checks.append("At least 3 models must be compared with 5-fold CV.")

    if test_rmse >= 0.52:
        failed_checks.append(
            f"Held-out RMSE ({test_rmse:.4f}) is not below 0.52."
        )

    if not os.path.exists(pred_path):
        failed_checks.append("predictions.csv does not exist.")
    else:
        loaded_preds = pd.read_csv(pred_path)
        if len(loaded_preds) != 4128:
            failed_checks.append(
                f"predictions.csv has {len(loaded_preds)} rows, expected exactly 4128."
            )

    if not os.path.exists(report_path):
        failed_checks.append("report.json does not exist.")
    else:
        try:
            with open(report_path, "r") as f:
                parsed_json = json.load(f)
            if not isinstance(parsed_json, dict):
                failed_checks.append("report.json is not a valid JSON dictionary.")
            elif "feature_importances" not in parsed_json:
                failed_checks.append("report.json missing 'feature_importances' key.")
            elif len(parsed_json["feature_importances"]) != 8:
                failed_checks.append(
                    f"'feature_importances' has {len(parsed_json['feature_importances'])} values, expected 8."
                )
        except Exception as e:
            failed_checks.append(f"report.json could not be parsed: {e}")

    if not failed_checks:
        print("RESULT: PASS")
    else:
        print("Checks failed: " + "; ".join(failed_checks))
        print("RESULT: FAIL")


if __name__ == "__main__":
    main()
