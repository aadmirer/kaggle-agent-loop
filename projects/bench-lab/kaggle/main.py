# main.py
import time, json, random, pathlib, warnings
import numpy as np, pandas as pd
from sklearn.datasets import fetch_california_housing, load_breast_cancer, load_digits, load_wine
from sklearn.model_selection import KFold, StratifiedKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression, RidgeCV
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.svm import SVR, SVC
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, HistGradientBoostingRegressor, HistGradientBoostingClassifier, StackingRegressor, StackingClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.metrics import mean_squared_error, accuracy_score, f1_score, log_loss
from sklearn.dummy import DummyRegressor, DummyClassifier
from scipy.stats import friedmanchisquare, rankdata, loguniform, uniform
warnings.filterwarnings("ignore")
np.random.seed(42); random.seed(42)
OUT = pathlib.Path("/kaggle/working")
DATASETS = ["wine", "breast_cancer", "digits", "california"]
MODELS = ["Linear", "KNN", "SVM", "RF", "HGB", "MLP", "Stacking"]
TUNABLE = {"KNN", "SVM", "RF", "HGB", "MLP"}

def load_data(name):
    if name == "california":
        d = fetch_california_housing(as_frame=True)
        X, y = d.data, d.target
        X = X.sample(8000, random_state=0)
        y = y.loc[X.index]
        task = "reg"
    elif name == "breast_cancer":
        X, y = load_breast_cancer(return_X_y=True)
        task = "cls"
    elif name == "digits":
        X, y = load_digits(return_X_y=True)
        task = "cls"
    else:  # wine
        X, y = load_wine(return_X_y=True)
        task = "cls"
    if isinstance(X, np.ndarray):
        X = pd.DataFrame(X)
    if isinstance(y, np.ndarray):
        y = pd.Series(y)
    return X, y, task

def get_estimator(name, task):
    if task == "reg":
        if name == "Linear":
            return Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=1.0, random_state=42))])
        if name == "KNN":
            return Pipeline([("sc", StandardScaler()), ("m", KNeighborsRegressor())])
        if name == "SVM":
            return Pipeline([("sc", StandardScaler()), ("m", SVR())])
        if name == "RF":
            return RandomForestRegressor(random_state=42, n_jobs=-1)
        if name == "HGB":
            return HistGradientBoostingRegressor(random_state=42)
        if name == "MLP":
            return Pipeline([("sc", StandardScaler()), ("m", MLPRegressor(max_iter=300, random_state=42))])
        if name == "Stacking":
            base = [("lin", get_estimator("Linear", "reg")),
                    ("rf", get_estimator("RF", "reg")),
                    ("hgb", get_estimator("HGB", "reg"))]
            return StackingRegressor(estimators=base, final_estimator=RidgeCV(), cv=5, n_jobs=-1)
    else:
        if name == "Linear":
            return Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(max_iter=1000, random_state=42))])
        if name == "KNN":
            return Pipeline([("sc", StandardScaler()), ("m", KNeighborsClassifier())])
        if name == "SVM":
            return Pipeline([("sc", StandardScaler()), ("m", SVC(probability=True))])
        if name == "RF":
            return RandomForestClassifier(random_state=42, n_jobs=-1)
        if name == "HGB":
            return HistGradientBoostingClassifier(random_state=42)
        if name == "MLP":
            return Pipeline([("sc", StandardScaler()), ("m", MLPClassifier(max_iter=300, random_state=42))])
        if name == "Stacking":
            base = [("lin", get_estimator("Linear", "cls")),
                    ("rf", get_estimator("RF", "cls")),
                    ("hgb", get_estimator("HGB", "cls"))]
            return StackingClassifier(estimators=base, final_estimator=LogisticRegression(max_iter=1000, random_state=42), cv=5, n_jobs=-1)

def param_dist(name, task):
    if task == "reg":
        if name == "KNN":
            return {"m__n_neighbors": uniform(3, 12), "m__weights": ["uniform", "distance"]}
        if name == "SVM":
            return {"m__C": loguniform(1e-3, 1e3), "m__gamma": loguniform(1e-4, 1e-1)}
        if name == "RF":
            return {"n_estimators": uniform(50, 100), "max_depth": uniform(5, 15)}
        if name == "HGB":
            return {"max_iter": uniform(100, 100), "learning_rate": loguniform(0.05, 0.2), "max_depth": uniform(3, 7)}
        if name == "MLP":
            return {"m__hidden_layer_sizes": [(50,), (100,)], "m__alpha": loguniform(1e-4, 1e-2), "m__learning_rate_init": loguniform(1e-3, 1e-2)}
    else:
        if name == "KNN":
            return {"m__n_neighbors": uniform(3, 12), "m__weights": ["uniform", "distance"]}
        if name == "SVM":
            return {"m__C": loguniform(1e-3, 1e3), "m__gamma": loguniform(1e-4, 1e-1)}
        if name == "RF":
            return {"n_estimators": uniform(50, 100), "max_depth": uniform(5, 15)}
        if name == "HGB":
            return {"max_iter": uniform(100, 100), "learning_rate": loguniform(0.05, 0.2), "max_depth": uniform(3, 7)}
        if name == "MLP":
            return {"m__hidden_layer_sizes": [(50,), (100,)], "m__alpha": loguniform(1e-4, 1e-2), "m__learning_rate_init": loguniform(1e-3, 1e-2)}
    return {}

def outer_cv(task):
    if task == "cls":
        return StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    return KFold(n_splits=5, shuffle=True, random_state=42)

def inner_cv(task):
    if task == "cls":
        return StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    return KFold(n_splits=3, shuffle=True, random_state=42)

def nested_cv(name, X, y, task):
    o_cv = outer_cv(task)
    scores, fit_secs = [], 0.0
    for tr, te in o_cv.split(X, y):
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ytr, yte = y.iloc[tr], y.iloc[te]
        est = get_estimator(name, task)
        if name in TUNABLE:
            search = RandomizedSearchCV(est, param_dist(name, task), n_iter=6,
                                        cv=inner_cv(task), random_state=42,
                                        n_jobs=-1, scoring="neg_mean_squared_error" if task=="reg" else "accuracy")
            st = time.time(); search.fit(Xtr, ytr); fit_secs += time.time() - st
            best = search.best_estimator_
        else:
            st = time.time(); est.fit(Xtr, ytr); fit_secs += time.time() - st
            best = est
        if task == "reg":
            pred = best.predict(Xte)
            scores.append(mean_squared_error(yte, pred, squared=False))
        else:
            pred = best.predict(Xte)
            scores.append(accuracy_score(yte, pred))
    return {"mean": float(np.mean(scores)), "std": float(np.std(scores, ddof=1)), "fit_seconds": float(fit_secs)}

def baseline(X, y, task):
    cv = outer_cv(task)
    vals = []
    for tr, te in cv.split(X, y):
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ytr, yte = y.iloc[tr], y.iloc[te]
        if task == "reg":
            est = DummyRegressor(strategy="mean")
            est.fit(Xtr, ytr)
            pred = est.predict(Xte)
            vals.append(mean_squared_error(yte, pred, squared=False))
        else:
            est = DummyClassifier(strategy="prior")
            est.fit(Xtr, ytr)
            pred = est.predict(Xte)
            vals.append(accuracy_score(yte, pred))
    return float(np.mean(vals))

def main():
    results, baselines, repro = [], {}, {}
    total_start = time.time()
    for ds in DATASETS:
        X, y, task = load_data(ds)
        baselines[ds] = baseline(X, y, task)
        per = {}
        for mdl in MODELS:
            res = nested_cv(mdl, X, y, task)
            per[mdl] = res
            if ds == "breast_cancer" and mdl in ("Linear", "RF"):
                repro.setdefault(mdl, []).append(res["mean"])
        if task == "reg":
            order = sorted(MODELS, key=lambda m: per[m]["mean"])
        else:
            order = sorted(MODELS, key=lambda m: -per[m]["mean"])
        for m in order:
            metric = "RMSE" if task == "reg" else "accuracy"
            results.append([ds, m, metric,
                            per[m]["mean"], per[m]["std"], per[m]["fit_seconds"]])
    total_seconds = time.time() - total_start
    df = pd.DataFrame(results, columns=["dataset","model","metric","mean","std","fit_seconds"])
    # ranks
    rank_mat = []
    mean_ranks = {}
    for ds in DATASETS:
        sub = df[df.dataset == ds]
        if sub.iloc[0].metric == "RMSE":
            ranks = rankdata(sub.mean, method="average")
        else:
            ranks = rankdata(-sub.mean, method="average")
        rank_mat.append(ranks)
        for m, r in zip(sub.model, ranks):
            mean_ranks.setdefault(m, []).append(r)
    mean_rank_series = pd.Series({m: np.mean(r) for m, r in mean_ranks.items()}, name="mean_rank")
    fried = friedmanchisquare(*rank_mat)
    best_per = {ds: df[df.dataset == ds].iloc[0].model for ds in DATASETS}
    report = {
        "datasets": {ds: {"baseline": baselines[ds]} for ds in DATASETS},
        "mean_ranks": mean_rank_series.to_dict(),
        "friedman_statistic": fried.statistic,
        "friedman_pvalue": fried.pvalue,
        "best_per_dataset": best_per,
        "total_seconds": total_seconds,
        "reproducible": all(len(v) == 2 and abs(v[0] - v[1]) < 1e-9 for v in repro.values())
    }
    OUT.joinpath("leaderboard.csv").write_text(df.to_csv(index=False))
    OUT.joinpath("report.json").write_text(json.dumps(report, indent=2))
    # plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8,4))
    mean_rank_series.sort_values().plot(kind="bar")
    plt.ylabel("Mean Rank")
    plt.title("Model Mean Ranks")
    plt.tight_layout()
    plt.savefig(OUT/"ranks.png", dpi=150)
    # summary
    lines = ["# Benchmark Summary", ""]
    for ds in DATASETS:
        lines.append(f"**{ds}** best model: `{best_per[ds]}`")
    OUT.joinpath("summary.md").write_text("\n".join(lines))
    # checks
    checks = []
    checks.append(f"1. leaderboard rows={len(df)} (expected 28)")
    cal_rmse = df[(df.dataset=="california")&(df.metric=="RMSE")].iloc[0].mean
    checks.append(f"2. california RMSE={cal_rmse:.3f} (<0.56)")
    bc_acc = df[(df.dataset=="breast_cancer")&(df.metric=="accuracy")].iloc[0].mean
    checks.append(f"   breast_cancer acc={bc_acc:.3f} (>=0.95)")
    dg_acc = df[(df.dataset=="digits")&(df.metric=="accuracy")].iloc[0].mean
    checks.append(f"   digits acc={dg_acc:.3f} (>=0.97)")
    wn_acc = df[(df.dataset=="wine")&(df.metric=="accuracy")].iloc[0].mean
    checks.append(f"   wine acc={wn_acc:.3f} (>=0.95)")
    checks.append(f"3. report.json valid={OUT.joinpath('report.json').exists()}")
    checks.append(f"4. reproducibility diff ok={report['reproducible']}")
    checks.append(f"5. ranks.png size={OUT.joinpath('ranks.png').stat().st_size} (>5120 bytes)")
    checks.append(f"6. total_seconds={total_seconds:.1f} (<=900)")
    checks.append(f"7. stacking internal CV used (by design)")
    # baseline beat check
    beat = True
    for ds in DATASETS:
        sub = df[df.dataset == ds]
        for _, row in sub.iterrows():
            if row.metric == "RMSE":
                if row.mean >= baselines[ds]:
                    beat = False
            else:
                if row.mean <= baselines[ds]:
                    beat = False
    checks.append(f"8. all models beat baseline={beat}")
    print("\nCHECKS")
    for i, ch in enumerate(checks, 1):
        print(f"{i}. {ch}")
    # final result
    if (len(df)==28 and cal_rmse<0.56 and bc_acc>=0.95 and dg_acc>=0.97 and wn_acc>=0.95
        and report["reproducible"] and OUT.joinpath('ranks.png').stat().st_size>5120
        and total_seconds<=900):
        print("\nRESULT: PASS")
    else:
        print("\nRESULT: FAIL")

if __name__ == "__main__":
    main()
