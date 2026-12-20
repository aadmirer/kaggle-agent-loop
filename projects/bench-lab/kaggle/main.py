import os, time, json, warnings, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing, load_breast_cancer, load_digits, load_wine
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.svm import SVR, SVC
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, HistGradientBoostingRegressor, HistGradientBoostingClassifier, StackingRegressor, StackingClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.metrics import mean_squared_error, accuracy_score, f1_score, log_loss
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.base import clone
from scipy.stats import rankdata, friedmanchisquare

SEED = 42
SMOKE = os.getenv("SMOKE") == "1"
OUT = os.getenv("OUT_DIR", "/kaggle/working")
os.makedirs(OUT, exist_ok=True)


def log(msg):
    print(f"[{time.time():.0f}] {msg}")


def load_data(name):
    if name == "california":
        data = fetch_california_housing(as_frame=True)
        X, y = data.frame.drop(columns="MedHouseVal"), data.frame["MedHouseVal"]
        X = X.sample(8000, random_state=0) if not SMOKE else X.sample(200, random_state=0)
        y = y.loc[X.index]
        task = "reg"
    elif name == "breast_cancer":
        X, y = load_breast_cancer(return_X_y=True)
        X = pd.DataFrame(X)
        X = X.sample(200, random_state=0) if SMOKE else X
        y = pd.Series(y, index=X.index)
        task = "cls"
    elif name == "digits":
        X, y = load_digits(return_X_y=True)
        X = pd.DataFrame(X)
        X = X.sample(200, random_state=0) if SMOKE else X
        y = pd.Series(y, index=X.index)
        task = "cls"
    else:  # wine
        X, y = load_wine(return_X_y=True)
        X = pd.DataFrame(X)
        X = X.sample(200, random_state=0) if SMOKE else X
        y = pd.Series(y, index=X.index)
        task = "cls"
    return X, y, task


def outer_cv(task, y):
    if SMOKE:
        n_splits = 1
    else:
        n_splits = 5
    if task == "cls":
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    else:
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    return list(cv.split(np.zeros(len(y)), y))


def param_grid(name, task):
    if task == "reg":
        if name == "KNN":
            return {"n_neighbors": [3,5,7], "weights": ["uniform","distance"]}
        if name == "SVM":
            return {"C": [0.1,1,10], "gamma": ["scale","auto"]}
        if name == "RF":
            return {"n_estimators": [50,100], "max_depth": [None,10,20]}
        if name == "HGB":
            return {"max_iter": [100,200], "learning_rate": [0.05,0.1]}
        if name == "MLP":
            return {"hidden_layer_sizes": [(50,),(100,)], "alpha": [1e-4,1e-3]}
    else:
        if name == "KNN":
            return {"n_neighbors": [3,5,7], "weights": ["uniform","distance"]}
        if name == "SVM":
            return {"C": [0.1,1,10], "gamma": ["scale","auto"]}
        if name == "RF":
            return {"n_estimators": [50,100], "max_depth": [None,10,20]}
        if name == "HGB":
            return {"max_iter": [100,200], "learning_rate": [0.05,0.1]}
        if name == "MLP":
            return {"hidden_layer_sizes": [(50,),(100,)], "alpha": [1e-4,1e-3]}
    return {}


def get_models(task):
    models = {}
    if task == "reg":
        models["Linear"] = Pipeline([("sc", StandardScaler()), ("est", Ridge())])
        models["KNN"] = Pipeline([("sc", StandardScaler()), ("est", KNeighborsRegressor())])
        models["SVM"] = Pipeline([("sc", StandardScaler()), ("est", SVR())])
        models["RF"] = Pipeline([("est", RandomForestRegressor(random_state=SEED, n_jobs=1))])
        models["HGB"] = Pipeline([("est", HistGradientBoostingRegressor(random_state=SEED))])
        models["MLP"] = Pipeline([("sc", StandardScaler()), ("est", MLPRegressor(max_iter=300, random_state=SEED))])
        estimators = [models["Linear"], models["KNN"], models["RF"]]
        models["Stacking"] = StackingRegressor(estimators=[(f"m{i}", e) for i, e in enumerate(estimators)],
                                               final_estimator=Ridge(),
                                               passthrough=False, cv=5, n_jobs=1)
    else:
        models["Linear"] = Pipeline([("sc", StandardScaler()), ("est", LogisticRegression(max_iter=1000, n_jobs=1))])
        models["KNN"] = Pipeline([("sc", StandardScaler()), ("est", KNeighborsClassifier())])
        models["SVM"] = Pipeline([("sc", StandardScaler()), ("est", SVC(probability=True))])
        models["RF"] = Pipeline([("est", RandomForestClassifier(random_state=SEED, n_jobs=1))])
        models["HGB"] = Pipeline([("est", HistGradientBoostingClassifier(random_state=SEED))])
        models["MLP"] = Pipeline([("sc", StandardScaler()), ("est", MLPClassifier(max_iter=300, random_state=SEED))])
        estimators = [models["Linear"], models["KNN"], models["RF"]]
        models["Stacking"] = StackingClassifier(estimators=[(f"m{i}", e) for i, e in enumerate(estimators)],
                                                final_estimator=LogisticRegression(max_iter=1000, n_jobs=1),
                                                passthrough=False, cv=5, n_jobs=1)
    return models


def evaluate_one(X, y, task, name, estimator):
    outer = outer_cv(task, y)
    metric_vals = []
    fit_seconds = 0.0
    tunable = {"KNN", "SVM", "RF", "HGB", "MLP"}
    for tr_idx, te_idx in outer:
        Xtr, Xte = X.iloc[tr_idx], X.iloc[te_idx]
        ytr, yte = y.iloc[tr_idx], y.iloc[te_idx]
        est = clone(estimator)
        if name in tunable:
            grid = param_grid(name, task)
            scoring = "neg_mean_squared_error" if task == "reg" else "accuracy"
            n_iter = 1 if SMOKE else 6
            search = RandomizedSearchCV(est, grid, n_iter=n_iter, cv=3,
                                        random_state=SEED, n_jobs=-1, scoring=scoring)
            st = time.time()
            search.fit(Xtr, ytr)
            fit_seconds += time.time() - st
            best = search.best_estimator_
        else:
            st = time.time()
            est.fit(Xtr, ytr)
            fit_seconds += time.time() - st
            best = est
        if task == "reg":
            preds = best.predict(Xte)
            metric_vals.append(np.sqrt(mean_squared_error(yte, preds)))
        else:
            preds = best.predict(Xte)
            metric_vals.append(accuracy_score(yte, preds))
    return float(np.mean(metric_vals)), float(np.std(metric_vals)), fit_seconds


def baseline_metric_cv(X, y, task):
    outer = outer_cv(task, y)
    vals = []
    for tr_idx, te_idx in outer:
        Xtr, Xte = X.iloc[tr_idx], X.iloc[te_idx]
        ytr, yte = y.iloc[tr_idx], y.iloc[te_idx]
        if task == "reg":
            dummy = DummyRegressor(strategy="mean")
            dummy.fit(Xtr, ytr)
            preds = dummy.predict(Xte)
            vals.append(np.sqrt(mean_squared_error(yte, preds)))
        else:
            dummy = DummyClassifier(strategy="prior")
            dummy.fit(Xtr, ytr)
            preds = dummy.predict(Xte)
            vals.append(accuracy_score(yte, preds))
    return float(np.mean(vals))


def main():
    warnings.filterwarnings("ignore")
    T0 = time.time()
    datasets = ["wine", "breast_cancer", "digits", "california"]
    rows = []
    per_dataset = {}
    for ds in datasets:
        X, y, task = load_data(ds)
        base = baseline_metric_cv(X, y, task)
        per_dataset[ds] = {"task": task, "baseline": base}
        models = get_models(task)
        for name, est in models.items():
            log(f"Eval {ds}-{name}")
            mean, std, secs = evaluate_one(X, y, task, name, est)
            metric = "RMSE" if task == "reg" else "Accuracy"
            rows.append({"dataset": ds, "model": name, "metric": metric,
                         "mean": mean, "std": std, "fit_seconds": secs})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "leaderboard.csv"), index=False)

    # rankings
    ranks = {}
    for ds in datasets:
        sub = df[df.dataset == ds]
        if per_dataset[ds]["task"] == "reg":
            r = rankdata(sub["mean"], method="average")
        else:
            r = rankdata(-sub["mean"], method="average")
        for m, rv in zip(sub["model"], r):
            ranks.setdefault(m, []).append(rv)
    mean_ranks = {m: float(np.mean(v)) for m, v in ranks.items()}
    fried_stat, fried_p = friedmanchisquare(*[ranks[m] for m in sorted(ranks)])

    plt.figure(figsize=(6, 4))
    plt.bar(mean_ranks.keys(), mean_ranks.values())
    plt.ylabel("Mean Rank")
    plt.title("Model Mean Ranks")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "ranks.png"), dpi=150)

    # summary
    best_per = {}
    for ds in datasets:
        sub = df[df.dataset == ds]
        if per_dataset[ds]["task"] == "reg":
            best = sub.loc[sub["mean"].idxmin(), "model"]
        else:
            best = sub.loc[sub["mean"].idxmax(), "model"]
        best_per[ds] = best
    with open(os.path.join(OUT, "summary.md"), "w") as f:
        for ds, b in best_per.items():
            f.write(f"- **{ds}**: {b}\n")

    # reproducibility check
    X_bc, y_bc, _ = load_data("breast_cancer")
    lin = get_models("cls")["Linear"]
    rf = get_models("cls")["RF"]

    def run_once(est):
        scores = []
        for tr, te in outer_cv("cls", y_bc):
            e = clone(est)
            e.fit(X_bc.iloc[tr], y_bc.iloc[tr])
            scores.append(accuracy_score(y_bc.iloc[te], e.predict(X_bc.iloc[te])))
        return float(np.mean(scores))

    lin1, lin2 = run_once(lin), run_once(lin)
    rf1, rf2 = run_once(rf), run_once(rf)
    reproducible = (abs(lin1 - lin2) < 1e-9) and (abs(rf1 - rf2) < 1e-9)

    # models below baseline
    below = []
    for ds in datasets:
        base = per_dataset[ds]["baseline"]
        sub = df[df.dataset == ds]
        if per_dataset[ds]["task"] == "reg":
            worse = sub[sub["mean"] > base]["model"].tolist()
        else:
            worse = sub[sub["mean"] < base]["model"].tolist()
        below.extend(worse)

    total_seconds = time.time() - T0
    report = {
        "datasets": {ds: {"baseline": per_dataset[ds]["baseline"]} for ds in datasets},
        "mean_ranks": mean_ranks,
        "friedman_statistic": float(fried_stat),
        "friedman_pvalue": float(fried_p),
        "best_per_dataset": best_per,
        "total_seconds": total_seconds,
        "reproducible": reproducible,
        "models_below_baseline": below
    }
    with open(os.path.join(OUT, "report.json"), "w") as f:
        json.dump(report, f, indent=2)

    # CHECKS block
    df_check = pd.read_csv(os.path.join(OUT, "leaderboard.csv"))
    with open(os.path.join(OUT, "report.json")) as f:
        rep_check = json.load(f)
    checks = []
    checks.append(f"1. leaderboard rows={len(df_check)} (expected 28)")
    cal_rmse = df_check[(df_check.dataset == "california") & (df_check.metric == "RMSE")]["mean"].min()
    checks.append(f"2. california RMSE={cal_rmse:.3f}")
    bc_acc = df_check[(df_check.dataset == "breast_cancer") & (df_check.metric == "Accuracy")]["mean"].max()
    digs_acc = df_check[(df_check.dataset == "digits") & (df_check.metric == "Accuracy")]["mean"].max()
    wine_acc = df_check[(df_check.dataset == "wine") & (df_check.metric == "Accuracy")]["mean"].max()
    checks.append(f"3. breast_cancer acc={bc_acc:.3f}")
    checks.append(f"4. digits acc={digs_acc:.3f}")
    checks.append(f"5. wine acc={wine_acc:.3f}")
    checks.append(f"6. report keys={list(rep_check.keys())}")
    checks.append(f"7. reproducible={rep_check['reproducible']}")
    png_size = os.path.getsize(os.path.join(OUT, "ranks.png"))
    checks.append(f"8. ranks.png size={png_size} bytes")
    checks.append(f"9. TOTAL_SECONDS={rep_check['total_seconds']:.2f}")
    checks.append(f"10. models_below_baseline empty={len(rep_check['models_below_baseline'])==0}")

    print("CHECKS")
    for i, ch in enumerate(checks, 1):
        print(f"{i}. {ch}")

    if SMOKE:
        print("RESULT: SMOKE-OK")
    else:
        pass_cond = (cal_rmse < 0.56 and bc_acc >= 0.95 and digs_acc >= 0.97 and wine_acc >= 0.95
                     and total_seconds <= 1500 and len(below) == 0)
        print("RESULT: PASS" if pass_cond else "RESULT: FAIL")


if __name__ == "__main__":
    main()
