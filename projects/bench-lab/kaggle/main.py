#!/usr/bin/env python
# bench-lab: mini AutoML benchmark
# -------------------------------------------------
import json, time, sys, warnings, pathlib, os
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing, load_breast_cancer, load_digits, load_wine
from sklearn.model_selection import KFold, StratifiedKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression, RidgeCV
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.svm import SVR, SVC
from sklearn.ensemble import (RandomForestRegressor, RandomForestClassifier,
                              HistGradientBoostingRegressor, HistGradientBoostingClassifier,
                              StackingRegressor, StackingClassifier)
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.metrics import (mean_squared_error, r2_score,
                             accuracy_score, f1_score, log_loss)
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.base import clone
from scipy.stats import rankdata, friedmanchisquare

warnings.filterwarnings("ignore")
OUT_DIR = Path("/kaggle/working")
SEED = 42
np.random.seed(SEED)
T0 = time.time()


def log(msg: str):
    print(f"[{time.time() - T0:.1f}s] {msg}", flush=True)


def guard_time():
    if time.time() - T0 > 850:
        print("RESULT: FAIL (time guard exceeded 850 s)")
        sys.exit(0)


# -------------------------------------------------
# 1. DATA
# -------------------------------------------------
def load_data(name):
    if name == "california":
        d = fetch_california_housing(as_frame=True)
        X = d.data.sample(8000, random_state=SEED)
        y = d.target.loc[X.index].values
        return X.values, y, "reg", "RMSE"
    if name == "breast_cancer":
        X, y = load_breast_cancer(return_X_y=True)
        return X, y, "cls", "accuracy"
    if name == "digits":
        X, y = load_digits(return_X_y=True)
        return X, y, "cls", "accuracy"
    if name == "wine":
        X, y = load_wine(return_X_y=True)
        return X, y, "cls", "accuracy"
    raise ValueError(name)


DATASETS = ["california", "breast_cancer", "digits", "wine"]


# -------------------------------------------------
# 2. MODELS
# -------------------------------------------------
def get_model(name, task):
    """return (estimator, param_grid or None)"""
    if task == "reg":
        if name == "Linear":
            return Pipeline([("sc", StandardScaler()), ("m", Ridge(random_state=SEED))]), None
        if name == "KNN":
            return Pipeline([("sc", StandardScaler()), ("m", KNeighborsRegressor())]), {
                "m__n_neighbors": [3, 5, 7, 9],
                "m__weights": ["uniform", "distance"]
            }
        if name == "SVM":
            return Pipeline([("sc", StandardScaler()), ("m", SVR())]), {
                "m__C": [0.5, 1.0, 5.0, 10.0],
                "m__gamma": ["scale", "auto", 0.01, 0.1]
            }
        if name == "RF":
            return RandomForestRegressor(random_state=SEED, n_jobs=1), {
                "n_estimators": [50, 80],
                "max_depth": [None, 12]
            }
        if name == "HGB":
            return HistGradientBoostingRegressor(random_state=SEED), {
                "max_iter": [50, 80],
                "learning_rate": [0.05, 0.1],
                "max_leaf_nodes": [20, 31]
            }
        if name == "MLP":
            return Pipeline([("sc", StandardScaler()),
                             ("m", MLPRegressor(max_iter=160, random_state=SEED))]), {
                "m__hidden_layer_sizes": [(50,), (100,)],
                "m__alpha": [1e-4, 1e-3, 1e-2]
            }
        if name == "Stacking":
            base = [
                ("lin", Pipeline([("sc", StandardScaler()), ("m", Ridge(random_state=SEED))])),
                ("rf", RandomForestRegressor(n_estimators=40, random_state=SEED, n_jobs=1)),
                ("hgb", HistGradientBoostingRegressor(random_state=SEED))
            ]
            return StackingRegressor(estimators=base,
                                     final_estimator=RidgeCV(),
                                     cv=5,
                                     n_jobs=1), None
    else:  # classification
        if name == "Linear":
            return Pipeline([("sc", StandardScaler()),
                             ("m", LogisticRegression(max_iter=400, random_state=SEED))]), None
        if name == "KNN":
            return Pipeline([("sc", StandardScaler()),
                             ("m", KNeighborsClassifier())]), {
                "m__n_neighbors": [3, 5, 7, 9],
                "m__weights": ["uniform", "distance"]
            }
        if name == "SVM":
            return Pipeline([("sc", StandardScaler()),
                             ("m", SVC(probability=True, random_state=SEED))]), {
                "m__C": [0.5, 1.0, 5.0, 10.0],
                "m__gamma": ["scale", "auto", 0.01, 0.1]
            }
        if name == "RF":
            return RandomForestClassifier(random_state=SEED, n_jobs=1), {
                "n_estimators": [50, 80],
                "max_depth": [None, 12]
            }
        if name == "HGB":
            return HistGradientBoostingClassifier(random_state=SEED), {
                "max_iter": [50, 80],
                "learning_rate": [0.05, 0.1],
                "max_leaf_nodes": [20, 31]
            }
        if name == "MLP":
            return Pipeline([("sc", StandardScaler()),
                             ("m", MLPClassifier(max_iter=160, random_state=SEED))]), {
                "m__hidden_layer_sizes": [(50,), (100,)],
                "m__alpha": [1e-4, 1e-3, 1e-2]
            }
        if name == "Stacking":
            base = [
                ("lin", Pipeline([("sc", StandardScaler()),
                                 ("m", LogisticRegression(max_iter=400, random_state=SEED))])),
                ("rf", RandomForestClassifier(n_estimators=40,
                                              random_state=SEED,
                                              n_jobs=1)),
                ("hgb", HistGradientBoostingClassifier(random_state=SEED))
            ]
            return StackingClassifier(estimators=base,
                                      final_estimator=LogisticRegression(max_iter=400,
                                                                          random_state=SEED),
                                      cv=5,
                                      n_jobs=1), None
    raise ValueError(name)


MODELS = ["Linear", "KNN", "SVM", "RF", "HGB", "MLP", "Stacking"]


# -------------------------------------------------
# 3. EVALUATION
# -------------------------------------------------
def evaluate_one(model_name, task, X, y):
    """nested CV, returns dict with metrics lists and total fit time"""
    outer_cv = StratifiedKFold(5, shuffle=True, random_state=SEED) if task == "cls" else KFold(5, shuffle=True, random_state=SEED)
    primary = []          # RMSE or accuracy
    secondary = {"R2": [], "F1": [], "LogLoss": []}
    fit_seconds = 0.0

    for tr_idx, te_idx in outer_cv.split(X, y if task == "cls" else None):
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]

        est, grid = get_model(model_name, task)
        if grid is not None:
            inner_cv = StratifiedKFold(3, shuffle=True, random_state=SEED) if task == "cls" else KFold(3, shuffle=True, random_state=SEED)
            search = RandomizedSearchCV(est,
                                        param_distributions=grid,
                                        n_iter=6,
                                        cv=inner_cv,
                                        random_state=SEED,
                                        n_jobs=1)
            est_to_fit = search
        else:
            est_to_fit = est

        t0 = time.time()
        est_to_fit.fit(X_tr, y_tr)
        fit_seconds += time.time() - t0

        # best estimator after search
        final_est = est_to_fit.best_estimator_ if hasattr(est_to_fit, "best_estimator_") else est_to_fit
        y_pred = final_est.predict(X_te)

        if task == "reg":
            rmse = np.sqrt(mean_squared_error(y_te, y_pred))
            r2 = r2_score(y_te, y_pred)
            primary.append(rmse)
            secondary["R2"].append(r2)
        else:
            acc = accuracy_score(y_te, y_pred)
            f1 = f1_score(y_te, y_pred, average="macro")
            # log loss needs probabilities
            if hasattr(final_est, "predict_proba"):
                prob = final_est.predict_proba(X_te)
                ll = log_loss(y_te, prob, labels=np.unique(y))
            else:
                # fallback: use 0/1 predictions (will be high)
                ll = float("inf")
            primary.append(acc)
            secondary["F1"].append(f1)
            secondary["LogLoss"].append(ll)

    return {"primary": np.array(primary),
            "secondary": {k: np.array(v) for k, v in secondary.items()},
            "fit_seconds": fit_seconds}


def evaluate_baseline(task, X, y):
    """baseline using DummyRegressor/Classifier, same outer CV splits"""
    outer_cv = StratifiedKFold(5, shuffle=True, random_state=SEED) if task == "cls" else KFold(5, shuffle=True, random_state=SEED)
    primary = []
    for tr_idx, te_idx in outer_cv.split(X, y if task == "cls" else None):
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]
        if task == "reg":
            dummy = DummyRegressor(strategy="mean")
            dummy.fit(X_tr, y_tr)
            pred = dummy.predict(X_te)
            primary.append(np.sqrt(mean_squared_error(y_te, pred)))
        else:
            dummy = DummyClassifier(strategy="prior")
            dummy.fit(X_tr, y_tr)
            pred = dummy.predict(X_te)
            acc = accuracy_score(y_te, pred)
            primary.append(acc)
    return np.array(primary)


# -------------------------------------------------
# 4. MAIN LOOP
# -------------------------------------------------
results = {}          # results[dataset][model] = dict from evaluate_one
baseline_metrics = {}  # baseline primary metric per dataset
log("Start evaluation")
for ds in DATASETS:
    X, y, task, primary_name = load_data(ds)
    log(f"Dataset {ds} ({task}) loaded")
    baseline_metrics[ds] = evaluate_baseline(task, X, y)
    log(f"Baseline for {ds} computed")
    results[ds] = {}
    for mdl in MODELS:
        guard_time()
        log(f"Evaluating {mdl} on {ds}")
        res = evaluate_one(mdl, task, X, y)
        results[ds][mdl] = res
        log(f"Done {mdl}/{ds} – fit {res['fit_seconds']:.1f}s")
log("All models evaluated")

# -------------------------------------------------
# 5. REPRODUCIBILITY CHECK (breast_cancer Linear & RF)
# -------------------------------------------------
def repeat_and_compare():
    X, y, task, _ = load_data("breast_cancer")
    repeats = {}
    for mdl in ["Linear", "RF"]:
        res1 = evaluate_one(mdl, task, X, y)
        res2 = evaluate_one(mdl, task, X, y)
        diff = np.abs(res1["primary"].mean() - res2["primary"].mean())
        repeats[mdl] = diff
    return repeats

repro_diffs = repeat_and_compare()
repro_ok = all(v < 1e-9 for v in repro_diffs.values())

# -------------------------------------------------
# 6. LEADERBOARD (primary metric only)
# -------------------------------------------------
rows = []
for ds in DATASETS:
    task = "reg" if ds == "california" else "cls"
    for mdl in MODELS:
        prim = results[ds][mdl]["primary"]
        rows.append({
            "dataset": ds,
            "model": mdl,
            "metric": "RMSE" if task == "reg" else "accuracy",
            "mean": prim.mean(),
            "std": prim.std(ddof=1),
            "fit_seconds": results[ds][mdl]["fit_seconds"]
        })
leaderboard = pd.DataFrame(rows)
leaderboard_path = OUT_DIR / "leaderboard.csv"
leaderboard.to_csv(leaderboard_path, index=False)

# -------------------------------------------------
# 7. RANKS & FRIEDMAN
# -------------------------------------------------
# Build matrix of primary metric (higher better for classification, lower better for regression)
metric_matrix = []
for mdl in MODELS:
    vals = []
    for ds in DATASETS:
        prim = results[ds][mdl]["primary"]
        if ds == "california":
            vals.append(-prim.mean())          # lower RMSE -> higher after neg
        else:
            vals.append(prim.mean())           # higher accuracy -> higher
    metric_matrix.append(vals)

metric_matrix = np.array(metric_matrix)          # shape (7,4)

# ranks per dataset (1 = best)
ranks = []
for col in range(metric_matrix.shape[1]):
    col_vals = metric_matrix[:, col]
    r = rankdata(-col_vals, method="average")   # higher value -> lower rank number
    ranks.append(r)
ranks = np.array(ranks).T                        # shape (7,4)

mean_ranks = ranks.mean(axis=1)
rank_df = pd.DataFrame({
    "model": MODELS,
    "mean_rank": mean_ranks
}).sort_values("mean_rank")
ranks_path = OUT_DIR / "ranks.png"
plt.figure(figsize=(8, 4))
plt.bar(rank_df["model"], rank_df["mean_rank"])
plt.ylabel("Mean Rank (lower is better)")
plt.title("Mean Rank of Models Across Datasets")
plt.tight_layout()
plt.savefig(ranks_path, dpi=150)
plt.close()

# Friedman test on metric_matrix (higher better)
stat, pval = friedmanchisquare(*metric_matrix)

# -------------------------------------------------
# 8. REPORT
# -------------------------------------------------
report = {
    "datasets": {
        ds: {
            "baseline": float(baseline_metrics[ds].mean()),
            "models_below_baseline": []  # will fill later
        } for ds in DATASETS
    },
    "mean_ranks": {mdl: float(r) for mdl, r in zip(MODELS, mean_ranks)},
    "friedman_statistic": float(stat),
    "friedman_pvalue": float(pval),
    "best_per_dataset": {},
    "total_seconds": time.time() - T0,
    "reproducible": bool(repro_ok)
}

# best per dataset (based on primary metric direction)
for ds in DATASETS:
    task = "reg" if ds == "california" else "cls"
    best_mdl = None
    best_score = None
    for mdl in MODELS:
        prim = results[ds][mdl]["primary"].mean()
        if task == "reg":
            score = -prim          # lower RMSE better
        else:
            score = prim           # higher accuracy better
        if best_score is None or score > best_score:
            best_score = score
            best_mdl = mdl
    report["best_per_dataset"][ds] = best_mdl

# check baseline superiority
for ds in DATASETS:
    task = "reg" if ds == "california" else "cls"
    base = baseline_metrics[ds].mean()
    for mdl in MODELS:
        prim = results[ds][mdl]["primary"].mean()
        if task == "reg":
            if prim >= base:  # RMSE should be lower
                report["datasets"][ds]["models_below_baseline"].append(mdl)
        else:
            if prim <= base:  # accuracy should be higher
                report["datasets"][ds]["models_below_baseline"].append(mdl)

report_path = OUT_DIR / "report.json"
with open(report_path, "w") as f:
    json.dump(report, f, indent=2)

# -------------------------------------------------
# 9. SUMMARY MARKDOWN
# -------------------------------------------------
summary_path = OUT_DIR / "summary.md"
with open(summary_path, "w") as f:
    f.write("# Benchmark Summary\n\n")
    for ds in DATASETS:
        f.write(f"## {ds}\n")
        f.write(f"**Best model:** {report['best_per_dataset'][ds]}\n\n")
    f.write(f"Total time: {report['total_seconds']:.1f}s\n")

# -------------------------------------------------
# 10. CHECKS BLOCK
# -------------------------------------------------
checks = []
# 1 leaderboard rows
checks.append(f"1. leaderboard rows = {len(leaderboard)} (expected 28)")
# 2 best results thresholds
cal_rmse = results["california"]["Linear"]["primary"].mean()  # any model, we take best later
best_rmse = min(results["california"][m]["primary"].mean() for m in MODELS)
best_acc_bc = max(results["breast_cancer"][m]["primary"].mean() for m in MODELS)
best_acc_digits = max(results["digits"][m]["primary"].mean() for m in MODELS)
best_acc_wine = max(results["wine"][m]["primary"].mean() for m in MODELS)
checks.append(f"2a. california RMSE best = {best_rmse:.3f} (<0.56)")
checks.append(f"2b. breast_cancer acc best = {best_acc_bc:.3f} (>=0.95)")
checks.append(f"2c. digits acc best = {best_acc_digits:.3f} (>=0.97)")
checks.append(f"2d. wine acc best = {best_acc_wine:.3f} (>=0.95)")
# 3 report.json keys
expected_keys = {"datasets", "mean_ranks", "friedman_statistic",
                 "friedman_pvalue", "best_per_dataset", "total_seconds", "reproducible"}
actual_keys = set(report.keys())
checks.append(f"3. report keys ok = {expected_keys == actual_keys}")
# 4 reproducibility diffs
checks.append(f"4. reproducibility diffs = {repro_diffs}")
# 5 files existence & size
ranks_ok = ranks_path.is_file() and ranks_path.stat().st_size > 5_000
summary_ok = summary_path.is_file()
checks.append(f"5a. ranks.png size >5KB = {ranks_ok}")
checks.append(f"5b. summary.md exists = {summary_ok}")
# 6 total seconds
total_sec = report["total_seconds"]
checks.append(f"6. total_seconds = {total_sec:.1f} (<=900)")
# 7 stacking CV internal only – assumed ok (no explicit check)
checks.append("7. stacking CV internal – assumed ok")
# 8 baseline superiority
below = sum(len(v) for v in report["datasets"].values())
checks.append(f"8. models below baseline = {below} (expected 0)")

# -------------------------------------------------
# 11. FINAL OUTPUT
# -------------------------------------------------
print("\nCHECKS:")
for line in checks:
    print(line)
print(f"\nTOTAL_SECONDS: {total_sec:.1f}")

# final PASS / FAIL decision
all_pass = (
    len(leaderboard) == 28 and
    best_rmse < 0.56 and
    best_acc_bc >= 0.95 and
    best_acc_digits >= 0.97 and
    best_acc_wine >= 0.95 and
    expected_keys == actual_keys and
    repro_ok and
    ranks_ok and
    summary_ok and
    total_sec <= 900 and
    below == 0
)

print("RESULT: PASS" if all_pass else "RESULT: FAIL")
