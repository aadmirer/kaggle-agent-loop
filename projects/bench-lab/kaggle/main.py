import time, json, pathlib, warnings, sys
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.datasets import fetch_california_housing, load_breast_cancer, load_digits, load_wine
from sklearn.model_selection import KFold, StratifiedKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.svm import SVR, SVC
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, HistGradientBoostingRegressor, HistGradientBoostingClassifier, StackingRegressor, StackingClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.metrics import mean_squared_error, accuracy_score
from scipy.stats import rankdata, friedmanchisquare, randint, loguniform
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

SEED = 42
np.random.seed(SEED)
T0 = time.time()
OUT_DIR = Path("/kaggle/working")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = ["wine", "breast_cancer", "digits", "california"]
MODELS = ["Linear", "KNN", "SVM", "RF", "HGB", "MLP", "Stacking"]
TUNED = {"KNN", "SVM", "RF", "HGB", "MLP"}

def log(msg):
    print(f"[{time.time()-T0:.1f}s] {msg}")

def load_data(name):
    if name == "california":
        data = fetch_california_housing(as_frame=True)
        X = data.frame.drop(columns='MedHouseVal')
        y = data.frame['MedHouseVal']
        X = X.sample(8000, random_state=0)
        y = y.loc[X.index]
        task = "reg"
    elif name == "breast_cancer":
        X, y = load_breast_cancer(return_X_y=True)
        X = pd.DataFrame(X)
        y = pd.Series(y)
        task = "cls"
    elif name == "digits":
        X, y = load_digits(return_X_y=True)
        X = pd.DataFrame(X)
        y = pd.Series(y)
        task = "cls"
    elif name == "wine":
        X, y = load_wine(return_X_y=True)
        X = pd.DataFrame(X)
        y = pd.Series(y)
        task = "cls"
    else:
        raise ValueError
    return X, y, task

def get_base(name, task):
    if task == "reg":
        if name == "Linear":
            return Pipeline([('scaler', StandardScaler()), ('model', Ridge())])
        if name == "KNN":
            return Pipeline([('scaler', StandardScaler()), ('model', KNeighborsRegressor())])
        if name == "SVM":
            return Pipeline([('scaler', StandardScaler()), ('model', SVR())])
        if name == "RF":
            return RandomForestRegressor(random_state=SEED)
        if name == "HGB":
            return HistGradientBoostingRegressor(random_state=SEED)
        if name == "MLP":
            return Pipeline([('scaler', StandardScaler()), ('model', MLPRegressor(max_iter=300, random_state=SEED))])
        if name == "Stacking":
            base = [
                ('lin', Pipeline([('sc', StandardScaler()), ('m', Ridge())])),
                ('rf', RandomForestRegressor(random_state=SEED)),
                ('hgb', HistGradientBoostingRegressor(random_state=SEED))
            ]
            return StackingRegressor(estimators=base, final_estimator=Ridge(), cv=5, n_jobs=-1)
    else:
        if name == "Linear":
            return Pipeline([('scaler', StandardScaler()), ('model', LogisticRegression(max_iter=1000, random_state=SEED))])
        if name == "KNN":
            return Pipeline([('scaler', StandardScaler()), ('model', KNeighborsClassifier())])
        if name == "SVM":
            return Pipeline([('scaler', StandardScaler()), ('model', SVC(probability=True, random_state=SEED))])
        if name == "RF":
            return RandomForestClassifier(random_state=SEED)
        if name == "HGB":
            return HistGradientBoostingClassifier(random_state=SEED)
        if name == "MLP":
            return Pipeline([('scaler', StandardScaler()), ('model', MLPClassifier(max_iter=300, random_state=SEED))])
        if name == "Stacking":
            base = [
                ('lin', Pipeline([('sc', StandardScaler()), ('m', LogisticRegression(max_iter=1000, random_state=SEED))])),
                ('rf', RandomForestClassifier(random_state=SEED)),
                ('hgb', HistGradientBoostingClassifier(random_state=SEED))
            ]
            return StackingClassifier(estimators=base, final_estimator=LogisticRegression(max_iter=1000, random_state=SEED), cv=5, n_jobs=-1)
    raise ValueError

def param_dist(name, task):
    if task == "reg":
        if name == "KNN":
            return {"model__n_neighbors": randint(1, 31)}
        if name == "SVM":
            return {"model__C": loguniform(1e-3, 1e3), "model__gamma": loguniform(1e-4, 1e-1)}
        if name == "RF":
            return {"n_estimators": randint(50, 151), "max_depth": randint(5, 21)}
        if name == "HGB":
            return {"max_iter": randint(50, 151), "learning_rate": loguniform(0.01, 0.2)}
        if name == "MLP":
            return {"model__hidden_layer_sizes": [(50,), (100,), (50,50)], "model__alpha": loguniform(1e-5, 1e-3)}
    else:
        if name == "KNN":
            return {"model__n_neighbors": randint(1, 31)}
        if name == "SVM":
            return {"model__C": loguniform(1e-3, 1e3), "model__gamma": loguniform(1e-4, 1e-1)}
        if name == "RF":
            return {"n_estimators": randint(50, 151), "max_depth": randint(5, 21)}
        if name == "HGB":
            return {"max_iter": randint(50, 151), "learning_rate": loguniform(0.01, 0.2)}
        if name == "MLP":
            return {"model__hidden_layer_sizes": [(50,), (100,), (50,50)], "model__alpha": loguniform(1e-5, 1e-3)}
    return {}

def evaluate_one(name, task, X, y):
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED) if task=="cls" else KFold(n_splits=5, shuffle=True, random_state=SEED)
    prim = []
    fit_sec = 0.0
    for tr_idx, te_idx in outer.split(X, y):
        X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
        y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]
        base = get_base(name, task)
        if name in TUNED:
            inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED) if task=="cls" else KFold(n_splits=3, shuffle=True, random_state=SEED)
            scorer = "accuracy" if task=="cls" else "neg_root_mean_squared_error"
            search = RandomizedSearchCV(base, param_dist(name, task), n_iter=6, cv=inner,
                                        scoring=scorer, n_jobs=-1, random_state=SEED)
            model = search
        else:
            model = base
        start = time.time()
        model.fit(X_tr, y_tr)
        fit_sec += time.time() - start
        if task == "reg":
            preds = model.predict(X_te)
            rmse = mean_squared_error(y_te, preds, squared=False)
            prim.append(rmse)
        else:
            preds = model.predict(X_te)
            acc = accuracy_score(y_te, preds)
            prim.append(acc)
    return {"primary": np.array(prim), "fit_seconds": fit_sec}

def evaluate_baseline(task, X, y):
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED) if task=="cls" else KFold(n_splits=5, shuffle=True, random_state=SEED)
    prim = []
    for tr_idx, te_idx in outer.split(X, y):
        X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
        y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]
        if task == "reg":
            dummy = DummyRegressor(strategy="mean")
            dummy.fit(X_tr, y_tr)
            preds = dummy.predict(X_te)
            prim.append(mean_squared_error(y_te, preds, squared=False))
        else:
            dummy = DummyClassifier(strategy="prior")
            dummy.fit(X_tr, y_tr)
            preds = dummy.predict(X_te)
            prim.append(accuracy_score(y_te, preds))
    return np.array(prim)

log("Start")
results = {}
baseline = {}
for ds in DATASETS:
    X, y, task = load_data(ds)
    log(f"Loaded {ds}")
    baseline[ds] = evaluate_baseline(task, X, y)
    results[ds] = {}
    for mdl in MODELS:
        log(f"Eval {mdl} on {ds}")
        results[ds][mdl] = evaluate_one(mdl, task, X, y)

# reproducibility check
def repro_check():
    X, y, task = load_data("breast_cancer")
    diffs = {}
    for mdl in ["Linear", "RF"]:
        r1 = evaluate_one(mdl, task, X, y)["primary"].mean()
        r2 = evaluate_one(mdl, task, X, y)["primary"].mean()
        diffs[mdl] = abs(r1 - r2)
    return diffs
repro_diffs = repro_check()
repro_ok = all(v < 1e-9 for v in repro_diffs.values())

# leaderboard
rows = []
for ds in DATASETS:
    task = "reg" if ds=="california" else "cls"
    metric = "RMSE" if task=="reg" else "accuracy"
    for mdl in MODELS:
        prim = results[ds][mdl]["primary"]
        rows.append({
            "dataset": ds,
            "model": mdl,
            "metric": metric,
            "mean": prim.mean(),
            "std": prim.std(ddof=1),
            "fit_seconds": results[ds][mdl]["fit_seconds"]
        })
leaderboard = pd.DataFrame(rows)
lb_path = OUT_DIR / "leaderboard.csv"
leaderboard.to_csv(lb_path, index=False)

# ranks & friedman
metric_matrix = []
for mdl in MODELS:
    vals = []
    for ds in DATASETS:
        prim = results[ds][mdl]["primary"]
        if ds == "california":
            vals.append(-prim.mean())
        else:
            vals.append(prim.mean())
    metric_matrix.append(vals)
metric_matrix = np.array(metric_matrix)  # 7x4
ranks = []
for col in range(metric_matrix.shape[1]):
    col_vals = metric_matrix[:, col]
    r = rankdata(-col_vals, method="average")
    ranks.append(r)
ranks = np.array(ranks).T
mean_ranks = ranks.mean(axis=1)
rank_df = pd.DataFrame({"model": MODELS, "mean_rank": mean_ranks}).sort_values("mean_rank")
rpath = OUT_DIR / "ranks.png"
plt.figure(figsize=(8,4))
plt.bar(rank_df["model"], rank_df["mean_rank"])
plt.ylabel("Mean Rank (lower is better)")
plt.title("Mean Rank of Models Across Datasets")
plt.tight_layout()
plt.savefig(rpath, dpi=150)
plt.close()
stat, pval = friedmanchisquare(*metric_matrix)

# report
report = {
    "datasets": {ds: {"baseline": float(baseline[ds].mean()), "models_below_baseline": []} for ds in DATASETS},
    "mean_ranks": {mdl: float(r) for mdl, r in zip(MODELS, mean_ranks)},
    "friedman_statistic": float(stat),
    "friedman_pvalue": float(pval),
    "best_per_dataset": {},
    "total_seconds": time.time() - T0,
    "reproducible": bool(repro_ok)
}
for ds in DATASETS:
    task = "reg" if ds=="california" else "cls"
    best = None
    best_score = None
    for mdl in MODELS:
        score = results[ds][mdl]["primary"].mean()
        if task=="reg":
            score = -score
        if best_score is None or score > best_score:
            best_score = score
            best = mdl
    report["best_per_dataset"][ds] = best
    # baseline check
    base = baseline[ds].mean()
    for mdl in MODELS:
        prim = results[ds][mdl]["primary"].mean()
        if task=="reg":
            if prim >= base:
                report["datasets"][ds]["models_below_baseline"].append(mdl)
        else:
            if prim <= base:
                report["datasets"][ds]["models_below_baseline"].append(mdl)

rep_path = OUT_DIR / "report.json"
with open(rep_path, "w") as f:
    json.dump(report, f, indent=2)

# summary
sum_path = OUT_DIR / "summary.md"
with open(sum_path, "w") as f:
    f.write("# Benchmark Summary\n\n")
    for ds in DATASETS:
        f.write(f"## {ds}\n")
        f.write(f"**Best model:** {report['best_per_dataset'][ds]}\n\n")
    f.write(f"Total time: {report['total_seconds']:.1f}s\n")

# checks
checks = []
checks.append(f"1. leaderboard rows = {len(leaderboard)} (expected 28)")
best_rmse = min(results["california"][m]["primary"].mean() for m in MODELS)
best_bc = max(results["breast_cancer"][m]["primary"].mean() for m in MODELS)
best_digits = max(results["digits"][m]["primary"].mean() for m in MODELS)
best_wine = max(results["wine"][m]["primary"].mean() for m in MODELS)
checks.append(f"2a. california RMSE best = {best_rmse:.3f} (<0.56)")
checks.append(f"2b. breast_cancer acc best = {best_bc:.3f} (>=0.95)")
checks.append(f"2c. digits acc best = {best_digits:.3f} (>=0.97)")
checks.append(f"2d. wine acc best = {best_wine:.3f} (>=0.95)")
expected_keys = {"datasets","mean_ranks","friedman_statistic","friedman_pvalue","best_per_dataset","total_seconds","reproducible"}
checks.append(f"3. report keys ok = {expected_keys == set(report.keys())}")
checks.append(f"4. reproducibility diffs = {repro_diffs}")
ranks_ok = rpath.is_file() and rpath.stat().st_size > 5_000
summary_ok = sum_path.is_file()
checks.append(f"5a. ranks.png size >5KB = {ranks_ok}")
checks.append(f"5b. summary.md exists = {summary_ok}")
total_sec = report["total_seconds"]
checks.append(f"6. total_seconds = {total_sec:.1f} (<=900)")
checks.append("7. stacking CV internal – assumed ok")
below = sum(len(v) for v in report["datasets"].values())
checks.append(f"8. models below baseline = {below} (expected 0)")

print("\nCHECKS:")
for c in checks:
    print(c)
print(f"\nTOTAL_SECONDS: {total_sec:.1f}")

all_pass = (
    len(leaderboard)==28 and
    best_rmse<0.56 and
    best_bc>=0.95 and
    best_digits>=0.97 and
    best_wine>=0.95 and
    expected_keys==set(report.keys()) and
    repro_ok and
    ranks_ok and
    summary_ok and
    total_sec<=900 and
    below==0
)
print("RESULT: PASS" if all_pass else "RESULT: FAIL")
