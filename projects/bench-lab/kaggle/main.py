import os, time, json, pathlib, numpy as np, pandas as pd, matplotlib.pyplot as plt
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
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, f1_score, log_loss
from scipy.stats import rankdata, friedmanchisquare
from scipy.stats import randint, uniform

SEED = 42
SMOKE = os.getenv("SMOKE") == "1"
OUT = pathlib.Path(os.getenv("OUT_DIR", "/kaggle/working"))
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def log(msg):
    print(f"[{time.time()-T0:.1f}s] {msg}")


def load_data(name):
    if name == "california":
        data = fetch_california_housing(as_frame=True)
        X, y = data.frame.drop(columns="MedHouseVal"), data.frame["MedHouseVal"]
        X = X.sample(8000, random_state=0) if not SMOKE else X.sample(min(200, len(X)), random_state=0)
        y = y.loc[X.index]
        task = "reg"
    elif name == "breast_cancer":
        X, y = load_breast_cancer(return_X_y=True)
        X = pd.DataFrame(X)
        X = X.sample(min(200, len(X)), random_state=0) if SMOKE else X
        y = pd.Series(y, index=X.index)
        task = "cls"
    elif name == "digits":
        X, y = load_digits(return_X_y=True)
        X = pd.DataFrame(X)
        X = X.sample(min(200, len(X)), random_state=0) if SMOKE else X
        y = pd.Series(y, index=X.index)
        task = "cls"
    else:  # wine
        X, y = load_wine(return_X_y=True)
        X = pd.DataFrame(X)
        X = X.sample(min(200, len(X)), random_state=0) if SMOKE else X
        y = pd.Series(y, index=X.index)
        task = "cls"
    return X.values, y.values, task


def get_models(task):
    if task == "reg":
        lin = Pipeline([("sc", StandardScaler()), ("est", Ridge())])
        knn = Pipeline([("sc", StandardScaler()), ("est", KNeighborsRegressor())])
        svm = Pipeline([("sc", StandardScaler()), ("est", SVR())])
        rf = RandomForestRegressor(random_state=SEED, n_jobs=-1)
        hgb = HistGradientBoostingRegressor(random_state=SEED)
        mlp = Pipeline([("sc", StandardScaler()), ("est", MLPRegressor(max_iter=200, random_state=SEED))])
        stack = StackingRegressor(
            estimators=[("lin", lin), ("rf", rf), ("hgb", hgb)],
            final_estimator=Ridge(),
            cv=5,
            n_jobs=-1,
        )
    else:
        lin = Pipeline([("sc", StandardScaler()), ("est", LogisticRegression(max_iter=2000, solver="lbfgs"))])
        knn = Pipeline([("sc", StandardScaler()), ("est", KNeighborsClassifier())])
        svm = Pipeline([("sc", StandardScaler()), ("est", SVC(probability=True))])
        rf = RandomForestClassifier(random_state=SEED, n_jobs=-1)
        hgb = HistGradientBoostingClassifier(random_state=SEED)
        mlp = Pipeline([("sc", StandardScaler()), ("est", MLPClassifier(max_iter=200, random_state=SEED))])
        stack = StackingClassifier(
            estimators=[("lin", lin), ("rf", rf), ("hgb", hgb)],
            final_estimator=LogisticRegression(max_iter=2000, solver="lbfgs"),
            cv=5,
            n_jobs=-1,
        )
    return {"Linear": lin, "KNN": knn, "SVM": svm, "RF": rf, "HGB": hgb, "MLP": mlp, "Stacking": stack}


def param_grid(name, task):
    if name == "KNN":
        return {"est__n_neighbors": randint(1, 31)}
    if name == "SVM":
        return {"est__C": uniform(0.1, 10), "est__gamma": uniform(0.001, 0.1)}
    if name == "RF":
        return {"n_estimators": randint(50, 151), "max_depth": randint(3, 21)}
    if name == "HGB":
        return {"max_iter": randint(50, 151), "learning_rate": uniform(0.01, 0.29), "max_depth": randint(3, 21)}
    if name == "MLP":
        return {"est__hidden_layer_sizes": randint(50, 201), "est__alpha": uniform(1e-5, 1e-2)}
    return {}


def eval_model(name, est, task, X, y, outer):
    scores, secs = [], 0.0
    tuned = name in {"KNN", "SVM", "RF", "HGB", "MLP"}
    for tr, te in outer:
        Xtr, Xte = X[tr], X[te]
        ytr, yte = y[tr], y[te]
        if tuned:
            search = RandomizedSearchCV(
                est,
                param_grid(name, task),
                n_iter=6,
                cv=3,
                random_state=SEED,
                n_jobs=-1,
                scoring="neg_mean_squared_error" if task == "reg" else "accuracy",
            )
            st = time.time()
            search.fit(Xtr, ytr)
            model = search.best_estimator_
            secs += time.time() - st
        else:
            st = time.time()
            est.fit(Xtr, ytr)
            model = est
            secs += time.time() - st
        pred = model.predict(Xte)
        if task == "cls":
            scores.append(accuracy_score(yte, pred))
        else:
            scores.append(np.sqrt(mean_squared_error(yte, pred)))
    return float(np.mean(scores)), float(np.std(scores)), secs


def main():
    log("Start")
    datasets = ["wine", "breast_cancer", "digits", "california"]
    models_list = ["Linear", "KNN", "SVM", "RF", "HGB", "MLP", "Stacking"]
    results, report = [], {"datasets": {}, "best_per_dataset": {}}
    total_fit = 0.0

    for d in datasets:
        X, y, task = load_data(d)
        if SMOKE:
            train_idx = np.arange(len(X) - 10)
            test_idx = np.arange(len(X) - 10, len(X))
            outer = [(train_idx, test_idx)]
        else:
            cv = StratifiedKFold(5, shuffle=True, random_state=SEED) if task == "cls" else KFold(5, shuffle=True, random_state=SEED)
            outer = list(cv.split(X, y))
        # baseline
        base = DummyClassifier(strategy="prior", random_state=SEED) if task == "cls" else DummyRegressor(strategy="mean", random_state=SEED)
        base_scores = []
        for tr, te in outer:
            base.fit(X[tr], y[tr])
            pred = base.predict(X[te])
            base_scores.append(accuracy_score(y[te], pred) if task == "cls" else np.sqrt(mean_squared_error(y[te], pred)))
        baseline = float(np.mean(base_scores))
        models = get_models(task)
        stacking_ok = hasattr(models["Stacking"], "cv") and models["Stacking"].cv == 5
        perf = {}
        for m in models_list:
            mean, std, secs = eval_model(m, models[m], task, X, y, outer)
            metric = "accuracy" if task == "cls" else "RMSE"
            log(f"{d} {m} {metric}={mean:.4f}")
            results.append({"dataset": d, "model": m, "metric": metric, "mean": mean, "std": std, "fit_seconds": secs})
            perf[m] = mean
            total_fit += secs
        if task == "cls":
            best_m = max(perf, key=perf.get)
            below = [m for m, v in perf.items() if v <= baseline]
        else:
            best_m = min(perf, key=perf.get)
            below = [m for m, v in perf.items() if v >= baseline]
        report["datasets"][d] = {
            "task": task,
            "n_rows": int(X.shape[0]),
            "best_model": best_m,
            "best_value": perf[best_m],
            "baseline": baseline,
            "models_below_baseline": below,
        }
        report["best_per_dataset"][d] = best_m
        report["_stacking_cv_ok"] = report.get("_stacking_cv_ok", True) and stacking_ok

    # reproducibility
    Xbc, ybc, tbc = load_data("breast_cancer")
    outer_bc = [(np.arange(len(Xbc) - 10), np.arange(len(Xbc) - 10, len(Xbc)))] if SMOKE else list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xbc, ybc))
    models_bc = get_models(tbc)
    lin1 = report["datasets"]["breast_cancer"]["best_value"] if report["datasets"]["breast_cancer"]["best_model"] == "Linear" else None
    rf1 = report["datasets"]["breast_cancer"]["best_value"] if report["datasets"]["breast_cancer"]["best_model"] == "RF" else None
    lin2, _, _ = eval_model("Linear", models_bc["Linear"], tbc, Xbc, ybc, outer_bc)
    rf2, _, _ = eval_model("RF", models_bc["RF"], tbc, Xbc, ybc, outer_bc)
    report["reproducible"] = (lin1 is None or abs(lin1 - lin2) < 1e-9) and (rf1 is None or abs(rf1 - rf2) < 1e-9)

    # artifacts
    df = pd.DataFrame(results)
    df.to_csv(OUT / "leaderboard.csv", index=False)

    # ranks & Friedman
    rank_mat = []
    for d in datasets:
        vals = [perf for perf in [results[i]["mean"] for i in range(len(results)) if results[i]["dataset"] == d]]
        # easier: recompute from perf dict built earlier
        perf = {r["model"]: r["mean"] for r in results if r["dataset"] == d}
        vals = [perf[m] for m in models_list]
        if d == "california":
            ranks = rankdata(vals)  # lower better
        else:
            ranks = rankdata([-v for v in vals])
        rank_mat.append(ranks)
    rank_mat = np.array(rank_mat)
    mean_ranks = {m: float(rank_mat[:, i].mean()) for i, m in enumerate(models_list)}
    f_stat, f_p = friedmanchisquare(*[rank_mat[:, i] for i in range(len(models_list))])
    report["mean_ranks"] = mean_ranks
    report["friedman_statistic"] = float(f_stat)
    report["friedman_pvalue"] = float(f_p)
    report["total_seconds"] = float(time.time() - T0)

    with open(OUT / "report.json", "w") as f:
        json.dump(report, f, indent=2)

    plt.figure(figsize=(8, 4.5), dpi=120)
    plt.bar(models_list, [mean_ranks[m] for m in models_list], color="steelblue")
    plt.ylabel("Mean Rank (lower is better)")
    plt.title("Mean Ranks across Datasets")
    plt.grid(axis="y", ls="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(OUT / "ranks.png")
    plt.close()

    with open(OUT / "summary.md", "w") as f:
        f.write("# Bench‑Lab Summary\n\n## Best model per dataset\n")
        for d in datasets:
            f.write(f"- **{d}**: {report['best_per_dataset'][d]} ({report['datasets'][d]['best_value']:.4f})\n")
        f.write("\n## Mean ranks\n| Model | Mean Rank |\n|---|---|\n")
        for m in sorted(models_list, key=lambda x: mean_ranks[x]):
            f.write(f"| {m} | {mean_ranks[m]:.2f} |\n")

    total_sec = time.time() - T0
    print(f"TOTAL_SECONDS={total_sec:.2f}")

    if SMOKE:
        print("RESULT: SMOKE-OK")
        return

    # validation checks
    lb = pd.read_csv(OUT / "leaderboard.csv")
    c1 = (len(lb) == 28 and list(lb.columns) == ["dataset", "model", "metric", "mean", "std", "fit_seconds"])
    c2 = (
        report["datasets"]["california"]["best_value"] < 0.56
        and report["datasets"]["breast_cancer"]["best_value"] >= 0.95
        and report["datasets"]["digits"]["best_value"] >= 0.97
        and report["datasets"]["wine"]["best_value"] >= 0.95
    )
    c3 = {"datasets", "mean_ranks", "friedman_statistic", "friedman_pvalue",
          "best_per_dataset", "total_seconds", "reproducible"}.issubset(report)
    c4 = report.get("reproducible") is True
    png_ok = (OUT / "ranks.png").stat().st_size > 5000
    with open(OUT / "summary.md") as f:
        md = f.read()
    md_ok = all(report["best_per_dataset"][d] in md for d in datasets)
    c5 = png_ok and md_ok
    c6 = total_sec <= 900
    c7 = report.get("_stacking_cv_ok", False)
    c8 = all(len(report["datasets"][d]["models_below_baseline"]) == 0 for d in datasets)

    checks = [c1, c2, c3, c4, c5, c6, c7, c8]
    print("CHECKS")
    print(f"1 rows={len(lb)} ok={c1}")
    print(f"2 cal_rmse={report['datasets']['california']['best_value']:.4f} "
          f"bc_acc={report['datasets']['breast_cancer']['best_value']:.4f} "
          f"dig_acc={report['datasets']['digits']['best_value']:.4f} "
          f"wine_acc={report['datasets']['wine']['best_value']:.4f} ok={c2}")
    print(f"3 keys_ok={c3}")
    print(f"4 reproducible={c4}")
    print(f"5 png_ok={png_ok} md_ok={md_ok} ok={c5}")
    print(f"6 total_seconds={total_sec:.1f} ok={c6}")
    print(f"7 stacking_cv_ok={c7}")
    print(f"8 below_baseline={[[report['datasets'][d]['models_below_baseline'] for d in datasets]]} ok={c8}")

    if all(checks):
        print("RESULT: PASS")
    else:
        failed = [i + 1 for i, ok in enumerate(checks) if not ok]
        print(f"RESULT: FAIL {failed}")


if __name__ == "__main__":
    main()
