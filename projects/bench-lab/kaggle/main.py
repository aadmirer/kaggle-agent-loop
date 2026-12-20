import os, time, json, warnings, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing, load_breast_cancer, load_digits, load_wine
from sklearn.model_selection import KFold, StratifiedKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.svm import SVR, SVC
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, HistGradientBoostingRegressor, HistGradientBoostingClassifier, StackingRegressor, StackingClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.metrics import mean_squared_error, accuracy_score
from sklearn.dummy import DummyRegressor, DummyClassifier
from scipy.stats import rankdata, friedmanchisquare, randint, uniform

SEED = 42
SMOKE = os.getenv("SMOKE") == "1"
OUT = os.getenv("OUT_DIR", "/kaggle/working")
os.makedirs(OUT, exist_ok=True)
np.random.seed(SEED)

def log(msg):
    print(f"[{time.time():.2f}] {msg}")

def load_data(name):
    if name == "california":
        data = fetch_california_housing(as_frame=True)
        X, y = data.frame.drop(columns="MedHouseVal"), data.frame["MedHouseVal"]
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

def get_models(task):
    models = {}
    if task == "reg":
        models["Linear"] = Pipeline([("scaler", StandardScaler()), ("est", Ridge(random_state=SEED))])
        models["KNN"] = Pipeline([("scaler", StandardScaler()), ("est", KNeighborsRegressor())])
        models["SVM"] = Pipeline([("scaler", StandardScaler()), ("est", SVR())])
        models["RF"] = Pipeline([("est", RandomForestRegressor(random_state=SEED, n_jobs=1))])
        models["HGB"] = Pipeline([("est", HistGradientBoostingRegressor(random_state=SEED))])
        models["MLP"] = Pipeline([("scaler", StandardScaler()), ("est", MLPRegressor(random_state=SEED, max_iter=200))])
        base_estimators = [("lin", models["Linear"]), ("knn", models["KNN"]), ("svm", models["SVM"])]
        models["Stacking"] = StackingRegressor(estimators=base_estimators,
                                               final_estimator=Ridge(random_state=SEED),
                                               passthrough=False, n_jobs=1)
    else:
        models["Linear"] = Pipeline([("scaler", StandardScaler()), ("est", LogisticRegression(max_iter=1000, random_state=SEED))])
        models["KNN"] = Pipeline([("scaler", StandardScaler()), ("est", KNeighborsClassifier())])
        models["SVM"] = Pipeline([("scaler", StandardScaler()), ("est", SVC(probability=True, random_state=SEED))])
        models["RF"] = Pipeline([("est", RandomForestClassifier(random_state=SEED, n_jobs=1))])
        models["HGB"] = Pipeline([("est", HistGradientBoostingClassifier(random_state=SEED))])
        models["MLP"] = Pipeline([("scaler", StandardScaler()), ("est", MLPClassifier(random_state=SEED, max_iter=200))])
        base_estimators = [("lin", models["Linear"]), ("knn", models["KNN"]), ("svm", models["SVM"])]
        models["Stacking"] = StackingClassifier(estimators=base_estimators,
                                                final_estimator=LogisticRegression(max_iter=1000, random_state=SEED),
                                                passthrough=False, n_jobs=1)
    return models

def param_grid(name, task):
    if name == "KNN":
        if task == "reg":
            return {"est__n_neighbors": randint(1, 31),
                    "est__weights": ["uniform", "distance"],
                    "est__p": [1, 2]}
        else:
            return {"est__n_neighbors": randint(1, 31),
                    "est__weights": ["uniform", "distance"],
                    "est__p": [1, 2]}
    if name == "SVM":
        if task == "reg":
            return {"est__C": uniform(0.1, 10),
                    "est__gamma": ["scale", "auto"]}
        else:
            return {"est__C": uniform(0.1, 10),
                    "est__gamma": ["scale", "auto"]}
    if name == "RF":
        if task == "reg":
            return {"est__n_estimators": randint(50, 201),
                    "est__max_depth": [None] + list(range(5, 21)),
                    "est__min_samples_split": randint(2, 11)}
        else:
            return {"est__n_estimators": randint(50, 201),
                    "est__max_depth": [None] + list(range(5, 21)),
                    "est__min_samples_split": randint(2, 11)}
    if name == "HGB":
        if task == "reg":
            return {"est__max_iter": randint(100, 301),
                    "est__learning_rate": uniform(0.01, 0.19),
                    "est__max_depth": randint(3, 11)}
        else:
            return {"est__max_iter": randint(100, 301),
                    "est__learning_rate": uniform(0.01, 0.19),
                    "est__max_depth": randint(3, 11)}
    if name == "MLP":
        if task == "reg":
            return {"est__hidden_layer_sizes": [(50,), (100,)],
                    "est__activation": ["relu", "tanh"],
                    "est__alpha": uniform(1e-5, 9e-4),
                    "est__learning_rate_init": uniform(1e-4, 9e-3)}
        else:
            return {"est__hidden_layer_sizes": [(50,), (100,)],
                    "est__activation": ["relu", "tanh"],
                    "est__alpha": uniform(1e-5, 9e-4),
                    "est__learning_rate_init": uniform(1e-4, 9e-3)}
    return {}

def outer_cv(task, y):
    n = len(y)
    if SMOKE:
        idx = np.arange(n)
        return [(idx, idx)]
    if task == "cls":
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        return list(cv.split(np.zeros(n), y))
    else:
        cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
        return list(cv.split(np.zeros(n)))

def evaluate_one(X, y, task, name, estimator):
    outer = outer_cv(task, y)
    metric_vals = []
    fit_seconds = 0.0
    tunable = {"KNN", "SVM", "RF", "HGB", "MLP"}
    for tr_idx, te_idx in outer:
        Xtr, Xte = X.iloc[tr_idx], X.iloc[te_idx]
        ytr, yte = y.iloc[tr_idx], y.iloc[te_idx]
        est = estimator
        if name in tunable:
            grid = param_grid(name, task)
            scoring = "neg_mean_squared_error" if task == "reg" else "accuracy"
            search = RandomizedSearchCV(est, grid, n_iter=6, cv=3,
                                        random_state=SEED, n_jobs=1, scoring=scoring)
            start = time.time()
            search.fit(Xtr, ytr)
            fit_seconds += time.time() - start
            best = search.best_estimator_
        else:
            start = time.time()
            est.fit(Xtr, ytr)
            fit_seconds += time.time() - start
            best = est
        if task == "reg":
            preds = best.predict(Xte)
            rmse = np.sqrt(mean_squared_error(yte, preds))
            metric_vals.append(rmse)
        else:
            preds = best.predict(Xte)
            acc = accuracy_score(yte, preds)
            metric_vals.append(acc)
    return float(np.mean(metric_vals)), float(np.std(metric_vals)), fit_seconds

def baseline_metric(X, y, task):
    if task == "reg":
        dummy = DummyRegressor(strategy="mean")
        dummy.fit(X, y)
        preds = dummy.predict(X)
        return np.sqrt(mean_squared_error(y, preds))
    else:
        dummy = DummyClassifier(strategy="prior")
        dummy.fit(X, y)
        preds = dummy.predict(X)
        return accuracy_score(y, preds)

def main():
    warnings.filterwarnings("ignore")
    T0 = time.time()
    datasets = ["wine", "breast_cancer", "digits", "california"]
    rows = []
    per_dataset = {}
    for ds in datasets:
        X, y, task = load_data(ds)
        models = get_models(task)
        base = baseline_metric(X, y, task)
        per_dataset[ds] = {"task": task, "baseline": base}
        for name, est in models.items():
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
            rank_vals = rankdata(sub["mean"], method="average")
        else:
            rank_vals = rankdata(-sub["mean"], method="average")
        for m, r in zip(sub["model"], rank_vals):
            ranks.setdefault(m, []).append(r)
    mean_ranks = {m: float(np.mean(v)) for m, v in ranks.items()}
    fried_stat, fried_p = friedmanchisquare(*[ranks[m] for m in sorted(ranks)])

    plt.figure(figsize=(6, 4))
    plt.bar(mean_ranks.keys(), mean_ranks.values())
    plt.ylabel("Mean Rank")
    plt.title("Model Mean Ranks")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "ranks.png"))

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
            est.fit(X_bc.iloc[tr], y_bc.iloc[tr])
            scores.append(accuracy_score(y_bc.iloc[te], est.predict(X_bc.iloc[te])))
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
    checks.append(f"   breast_cancer acc={bc_acc:.3f}")
    checks.append(f"   digits acc={digs_acc:.3f}")
    checks.append(f"   wine acc={wine_acc:.3f}")
    checks.append(f"3. report keys={list(rep_check.keys())}")
    checks.append(f"4. reproducible={rep_check['reproducible']}")
    png_size = os.path.getsize(os.path.join(OUT, "ranks.png"))
    checks.append(f"5. ranks.png size={png_size} bytes")
    checks.append(f"6. TOTAL_SECONDS={rep_check['total_seconds']:.2f}")
    checks.append(f"7. models_below_baseline empty={len(rep_check['models_below_baseline'])==0}")

    print("CHECKS")
    for i, ch in enumerate(checks, 1):
        print(f"{i}. {ch}")

    if SMOKE:
        print("RESULT: SMOKE-OK")
    else:
        pass_cond = (cal_rmse < 0.56 and bc_acc >= 0.95 and digs_acc >= 0.97 and wine_acc >= 0.95
                     and total_seconds <= 850 and len(below) == 0)
        print("RESULT: PASS" if pass_cond else "RESULT: FAIL")

if __name__ == "__main__":
    main()
