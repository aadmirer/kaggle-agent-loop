import sys, time, json, warnings, pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import randint, uniform, friedmanchisquare, rankdata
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
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.metrics import mean_squared_error, accuracy_score
from sklearn.base import clone

warnings.filterwarnings("ignore")
T0 = time.time()
OUT = pathlib.Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
np.random.seed(SEED)

def check_time():
    if time.time() - T0 > 850:
        print(f"RESULT: FAIL 7")
        sys.exit(0)

def log(msg):
    print(f"[{time.time()-T0:6.1f}s] {msg}", flush=True)

def load_data(name):
    if name == "wine":
        X, y = load_wine(return_X_y=True); return X, y, "cls"
    if name == "breast_cancer":
        X, y = load_breast_cancer(return_X_y=True); return X, y, "cls"
    if name == "digits":
        X, y = load_digits(return_X_y=True); return X, y, "cls"
    if name == "california":
        d = fetch_california_housing(as_frame=True)
        X, y = d.data, d.target
        X = X.sample(8000, random_state=0)
        y = y.loc[X.index].to_numpy()
        return X.to_numpy(), y, "reg"
    raise ValueError(name)

def get_base_models(task):
    if task == "cls":
        return {
            "Linear": Pipeline([("sc", StandardScaler()),
                                ("clf", LogisticRegression(max_iter=500, random_state=SEED))]),
            "KNN": Pipeline([("sc", StandardScaler()),
                             ("clf", KNeighborsClassifier())]),
            "SVM": Pipeline([("sc", StandardScaler()),
                             ("clf", SVC(probability=True, random_state=SEED))]),
            "RF": RandomForestClassifier(n_estimators=80, random_state=SEED),
            "HGB": HistGradientBoostingClassifier(random_state=SEED),
            "MLP": Pipeline([("sc", StandardScaler()),
                             ("clf", MLPClassifier(max_iter=200, random_state=SEED))]),
            "Stacking": StackingClassifier(
                estimators=[
                    ("lr", Pipeline([("sc", StandardScaler()),
                                     ("clf", LogisticRegression(max_iter=500,
                                                                random_state=SEED))])),
                    ("rf", RandomForestClassifier(n_estimators=60,
                                                  random_state=SEED)),
                    ("hgb", HistGradientBoostingClassifier(random_state=SEED))
                ],
                final_estimator=LogisticRegression(max_iter=500,
                                                   random_state=SEED),
                cv=5, n_jobs=-1)
        }
    else:
        return {
            "Linear": Pipeline([("sc", StandardScaler()),
                                ("reg", Ridge(random_state=SEED))]),
            "KNN": Pipeline([("sc", StandardScaler()),
                             ("reg", KNeighborsRegressor())]),
            "SVM": Pipeline([("sc", StandardScaler()),
                             ("reg", SVR())]),
            "RF": RandomForestRegressor(n_estimators=80, random_state=SEED),
            "HGB": HistGradientBoostingRegressor(random_state=SEED),
            "MLP": Pipeline([("sc", StandardScaler()),
                             ("reg", MLPRegressor(max_iter=200,
                                                   random_state=SEED))]),
            "Stacking": StackingRegressor(
                estimators=[
                    ("ridge", Pipeline([("sc", StandardScaler()),
                                       ("reg", Ridge(random_state=SEED))])),
                    ("rf", RandomForestRegressor(n_estimators=60,
                                                 random_state=SEED)),
                    ("hgb", HistGradientBoostingRegressor(random_state=SEED))
                ],
                final_estimator=RidgeCV(),
                cv=5, n_jobs=-1)
        }

def get_search_spaces(task):
    pre = "clf__" if task == "cls" else "reg__"
    return {
        "KNN": {f"{pre}n_neighbors": randint(3, 31)},
        "SVM": {f"{pre}C": uniform(0.5, 9.5),
                f"{pre}gamma": uniform(0.001, 0.05)},
        "RF": {"n_estimators": randint(50, 151),
               "max_depth": randint(3, 21)},
        "HGB": {"max_iter": randint(50, 151),
                "learning_rate": uniform(0.01, 0.3)},
        "MLP": {f"{pre}alpha": uniform(1e-4, 1e-2)}
    }

def eval_model(name, proto, task, X, y, outer):
    check_time()
    t0 = time.time()
    scores = []
    spaces = get_search_spaces(task)
    for tr, te in outer:
        Xtr, Xte = X[tr], X[te]
        ytr, yte = y[tr], y[te]
        if name in spaces:
            inner = (StratifiedKFold(3, shuffle=True, random_state=SEED)
                     if task == "cls" else KFold(3, shuffle=True, random_state=SEED))
            scorer = "accuracy" if task == "cls" else "neg_root_mean_squared_error"
            est = RandomizedSearchCV(clone(proto), spaces[name],
                                     n_iter=8, cv=inner, scoring=scorer,
                                     random_state=SEED, n_jobs=1)
        else:
            est = clone(proto)
        est.fit(Xtr, ytr)
        pred = est.predict(Xte)
        if task == "cls":
            scores.append(accuracy_score(yte, pred))
        else:
            scores.append(np.sqrt(mean_squared_error(yte, pred)))
    return np.mean(scores), np.std(scores), time.time() - t0

def main():
    log("Benchmark start")
    datasets = ["wine", "breast_cancer", "digits", "california"]
    all_models = ["Linear", "KNN", "SVM", "RF", "HGB", "MLP", "Stacking"]
    results = []
    report = {"datasets": {}, "best_per_dataset": {}}
    perf = {d: {} for d in datasets}
    for d in datasets:
        X, y, task = load_data(d)
        n_rows = X.shape[0]
        prim = "accuracy" if task == "cls" else "RMSE"
        cv = (StratifiedKFold(5, shuffle=True, random_state=SEED)
              if task == "cls" else KFold(5, shuffle=True, random_state=SEED))
        outer = list(cv.split(X, y))
        # baseline
        base = DummyClassifier(strategy="prior") if task == "cls" else DummyRegressor(strategy="mean")
        base_scores = []
        for tr, te in outer:
            base.fit(X[tr], y[tr])
            pred = base.predict(X[te])
            if task == "cls":
                base_scores.append(accuracy_score(y[te], pred))
            else:
                base_scores.append(np.sqrt(mean_squared_error(y[te], pred)))
        baseline = float(np.mean(base_scores))
        models = get_base_models(task)
        # check stacking internal CV
        stacking_cv_ok = hasattr(models["Stacking"], "cv") and models["Stacking"].cv == 5
        for m in all_models:
            mean, std, secs = eval_model(m, models[m], task, X, y, outer)
            log(f"{d} {m} {prim}={mean:.4f}")
            results.append({"dataset": d, "model": m, "metric": prim,
                            "mean": mean, "std": std, "fit_seconds": secs})
            perf[d][m] = mean
        # best & below baseline
        if task == "cls":
            best_m = max(perf[d], key=perf[d].get)
            below = [m for m, v in perf[d].items() if v <= baseline]
        else:
            best_m = min(perf[d], key=perf[d].get)
            below = [m for m, v in perf[d].items() if v >= baseline]
        report["datasets"][d] = {"task": task, "n_rows": n_rows,
                                 "best_model": best_m,
                                 "best_value": perf[d][best_m],
                                 "baseline": baseline,
                                 "models_below_baseline": below}
        report["best_per_dataset"][d] = best_m
        # store stacking check for later
        report.setdefault("_stacking_cv_ok", True)
        report["_stacking_cv_ok"] &= stacking_cv_ok

    # reproducibility check
    Xbc, ybc, tbc = load_data("breast_cancer")
    cvbc = StratifiedKFold(5, shuffle=True, random_state=SEED)
    outer_bc = list(cvbc.split(Xbc, ybc))
    models_bc = get_base_models(tbc)
    lin1 = perf["breast_cancer"]["Linear"]
    rf1 = perf["breast_cancer"]["RF"]
    lin2, _, _ = eval_model("Linear", models_bc["Linear"], tbc, Xbc, ybc, outer_bc)
    rf2, _, _ = eval_model("RF", models_bc["RF"], tbc, Xbc, ybc, outer_bc)
    reproducible = (abs(lin1 - lin2) < 1e-9) and (abs(rf1 - rf2) < 1e-9)
    report["reproducible"] = reproducible

    # leaderboard
    df = pd.DataFrame(results)
    df.to_csv(OUT / "leaderboard.csv", index=False)

    # ranks & Friedman
    rank_mat = []
    for d in datasets:
        vals = [perf[d][m] for m in all_models]
        if d == "california":
            ranks = rankdata(vals)  # lower RMSE better
        else:
            ranks = rankdata([-v for v in vals])  # higher acc better
        rank_mat.append(ranks)
    rank_mat = np.array(rank_mat)
    mean_ranks = {m: float(rank_mat[:, i].mean()) for i, m in enumerate(all_models)}
    f_stat, f_p = friedmanchisquare(*[rank_mat[:, i] for i in range(len(all_models))])
    report["mean_ranks"] = mean_ranks
    report["friedman_statistic"] = float(f_stat)
    report["friedman_pvalue"] = float(f_p)
    report["total_seconds"] = float(time.time() - T0)

    # files
    with open(OUT / "report.json", "w") as f:
        json.dump(report, f, indent=2)
    plt.figure(figsize=(8, 4.5), dpi=120)
    plt.bar(all_models, [mean_ranks[m] for m in all_models], color="steelblue")
    plt.ylabel("Mean Rank (lower is better)")
    plt.title("Mean Ranks across Datasets")
    plt.grid(axis="y", ls="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(OUT / "ranks.png")
    plt.close()
    with open(OUT / "summary.md", "w") as f:
        f.write("# Bench‑Lab Summary\n\n## Best model per dataset\n")
        for d in datasets:
            f.write(f"- **{d}**: {report['best_per_dataset'][d]} "
                    f"({report['datasets'][d]['best_value']:.4f})\n")
        f.write("\n## Mean ranks\n| Model | Mean Rank |\n|---|---|\n")
        for m in sorted(all_models, key=lambda x: mean_ranks[x]):
            f.write(f"| {m} | {mean_ranks[m]:.2f} |\n")

    total_sec = time.time() - T0
    print(f"TOTAL_SECONDS={total_sec:.2f}")

    # validation
    lb = pd.read_csv(OUT / "leaderboard.csv")
    c1 = (len(lb) == 28 and list(lb.columns) == ["dataset","model","metric","mean","std","fit_seconds"])
    with open(OUT / "report.json") as f:
        rep = json.load(f)
    c2 = (rep["datasets"]["california"]["best_value"] < 0.56 and
          rep["datasets"]["breast_cancer"]["best_value"] >= 0.95 and
          rep["datasets"]["digits"]["best_value"] >= 0.97 and
          rep["datasets"]["wine"]["best_value"] >= 0.95)
    c3 = {"datasets","mean_ranks","friedman_statistic","friedman_pvalue",
          "best_per_dataset","total_seconds","reproducible"}.issubset(rep)
    c4 = rep.get("reproducible") is True
    png_ok = (OUT / "ranks.png").stat().st_size > 5000
    with open(OUT / "summary.md") as f:
        md = f.read()
    md_ok = all(rep["best_per_dataset"][d] in md for d in datasets)
    c5 = png_ok and md_ok
    c6 = total_sec <= 900
    c7 = rep.get("_stacking_cv_ok", False)
    c8 = all(len(rep["datasets"][d]["models_below_baseline"]) == 0 for d in datasets)

    checks = [c1,c2,c3,c4,c5,c6,c7,c8]
    print("CHECKS")
    print(f"1 rows={len(lb)} ok={c1}")
    print(f"2 cal_rmse={rep['datasets']['california']['best_value']:.4f} "
          f"bc_acc={rep['datasets']['breast_cancer']['best_value']:.4f} "
          f"dig_acc={rep['datasets']['digits']['best_value']:.4f} "
          f"wine_acc={rep['datasets']['wine']['best_value']:.4f} ok={c2}")
    print(f"3 keys_ok={c3} ok={c3}")
    print(f"4 reproducible={c4} ok={c4}")
    print(f"5 png_ok={png_ok} md_ok={md_ok} ok={c5}")
    print(f"6 total_seconds={total_sec:.1f} ok={c6}")
    print(f"7 stacking_cv_ok={c7} ok={c7}")
    print(f"8 below_baseline={[[rep['datasets'][d]['models_below_baseline'] for d in datasets]]} ok={c8}")
    if all(checks):
        print("RESULT: PASS")
    else:
        failed = [i+1 for i,ok in enumerate(checks) if not ok]
        print(f"RESULT: FAIL {failed}")

if __name__ == "__main__":
    main()
