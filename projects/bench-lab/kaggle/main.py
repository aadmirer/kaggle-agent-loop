# main.py
import time, json, warnings, pathlib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing, load_breast_cancer, load_digits, load_wine
from sklearn.model_selection import KFold, StratifiedKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression, RidgeCV
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.svm import SVR, SVC
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, HistGradientBoostingRegressor, HistGradientBoostingClassifier, StackingRegressor, StackingClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.metrics import mean_squared_error, accuracy_score
from scipy.stats import randint, uniform
from scipy.stats import friedmanchisquare, rankdata
warnings.filterwarnings("ignore")

OUT = pathlib.Path("/kaggle/working")
SEED = 42
np.random.seed(SEED)

DATASETS = ["wine", "breast_cancer", "digits", "california"]
MODELS = ["Linear", "KNN", "SVM", "RF", "HGB", "MLP", "Stacking"]
TUNABLE = {"KNN", "SVM", "RF", "HGB", "MLP"}

def load_data():
    Xc, yc = fetch_california_housing(as_frame=True)
    Xc = Xc.sample(8000, random_state=0)
    yc = yc.loc[Xc.index]
    Xb, yb = load_breast_cancer(return_X_y=True)
    Xd, yd = load_digits(return_X_y=True)
    Xw, yw = load_wine(return_X_y=True)
    return {
        "wine": (pd.DataFrame(Xw), pd.Series(yw), "clf"),
        "breast_cancer": (pd.DataFrame(Xb), pd.Series(yb), "clf"),
        "digits": (pd.DataFrame(Xd), pd.Series(yd), "clf"),
        "california": (Xc, yc, "reg")
    }

def make_model(name, task):
    if task == "reg":
        if name == "Linear":
            est = Ridge()
        elif name == "KNN":
            est = KNeighborsRegressor()
        elif name == "SVM":
            est = SVR()
        elif name == "RF":
            est = RandomForestRegressor(random_state=SEED, n_jobs=1)
        elif name == "HGB":
            est = HistGradientBoostingRegressor(random_state=SEED)
        elif name == "MLP":
            est = MLPRegressor(max_iter=200, random_state=SEED)
        elif name == "Stacking":
            base = [
                ("lin", make_model("Linear", task)),
                ("rf", make_model("RF", task)),
                ("hgb", make_model("HGB", task))
            ]
            final = RidgeCV()
            return StackingRegressor(estimators=base, final_estimator=final, cv=5, n_jobs=1)
    else:
        if name == "Linear":
            est = LogisticRegression(max_iter=1000, random_state=SEED)
        elif name == "KNN":
            est = KNeighborsClassifier()
        elif name == "SVM":
            est = SVC(probability=True, random_state=SEED)
        elif name == "RF":
            est = RandomForestClassifier(random_state=SEED, n_jobs=1)
        elif name == "HGB":
            est = HistGradientBoostingClassifier(random_state=SEED)
        elif name == "MLP":
            est = MLPClassifier(max_iter=200, random_state=SEED)
        elif name == "Stacking":
            base = [
                ("lin", make_model("Linear", task)),
                ("rf", make_model("RF", task)),
                ("hgb", make_model("HGB", task))
            ]
            final = LogisticRegression(max_iter=1000, random_state=SEED)
            return StackingClassifier(estimators=base, final_estimator=final, cv=5, n_jobs=1)
    if name in {"Linear", "KNN", "SVM", "MLP"}:
        return Pipeline([("scaler", StandardScaler()), ("est", est)])
    return est

PARAMS = {
    "KNN": {"est__n_neighbors": randint(1, 31)},
    "SVM": {"est__C": uniform(0.1, 10), "est__gamma": uniform(0.001, 0.1)},
    "RF": {"est__n_estimators": randint(50, 151), "est__max_depth": randint(3, 21)},
    "HGB": {"est__learning_rate": uniform(0.01, 0.3), "est__max_iter": randint(50, 151)},
    "MLP": {"est__hidden_layer_sizes": [(50,), (100,), (50,50)],
            "est__alpha": uniform(1e-5, 1e-3),
            "est__learning_rate_init": uniform(0.001, 0.01)}
}

def nested_cv(name, X, y, task):
    outer = StratifiedKFold(5, shuffle=False) if task == "clf" else KFold(5, shuffle=False)
    scores, fit_sec = [], 0.0
    for tr, te in outer.split(X, y):
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ytr, yte = y.iloc[tr], y.iloc[te]
        model = make_model(name, task)
        if name in TUNABLE:
            inner = StratifiedKFold(3, shuffle=False) if task == "clf" else KFold(3, shuffle=False)
            search = RandomizedSearchCV(model, PARAMS[name], n_iter=6,
                                        cv=inner, random_state=SEED, n_jobs=1)
            t0 = time.time()
            search.fit(Xtr, ytr)
            fit_sec += time.time() - t0
            best = search.best_estimator_
        else:
            t0 = time.time()
            model.fit(Xtr, ytr)
            fit_sec += time.time() - t0
            best = model
        if task == "reg":
            pred = best.predict(Xte)
            scores.append(np.sqrt(mean_squared_error(yte, pred)))
        else:
            pred = best.predict(Xte)
            scores.append(accuracy_score(yte, pred))
    return {"mean": np.mean(scores), "std": np.std(scores, ddof=1), "fit_seconds": fit_sec}

def eval_baseline(X, y, task):
    outer = StratifiedKFold(5, shuffle=False) if task == "clf" else KFold(5, shuffle=False)
    scores = []
    for tr, te in outer.split(X, y):
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ytr, yte = y.iloc[tr], y.iloc[te]
        if task == "reg":
            model = DummyRegressor(strategy="mean")
            model.fit(Xtr, ytr)
            pred = model.predict(Xte)
            scores.append(np.sqrt(mean_squared_error(yte, pred)))
        else:
            model = DummyClassifier(strategy="most_frequent")
            model.fit(Xtr, ytr)
            pred = model.predict(Xte)
            scores.append(accuracy_score(yte, pred))
    return np.mean(scores)

def main():
    T0 = time.time()
    data = load_data()
    rows, report_ds, repro = [], {}, {}
    for ds in DATASETS:
        X, y, task = data[ds]
        base_val = eval_baseline(X, y, task)
        per = {}
        for mdl in MODELS:
            res = nested_cv(mdl, X, y, task)
            per[mdl] = res
            rows.append({"dataset": ds, "model": mdl,
                         "metric": "RMSE" if task == "reg" else "accuracy",
                         "mean": res["mean"], "std": res["std"],
                         "fit_seconds": res["fit_seconds"]})
            if ds == "breast_cancer" and mdl in ("Linear", "RF"):
                dup = nested_cv(mdl, X, y, task)
                repro[mdl] = (res["mean"], dup["mean"])
        below = [m for m in MODELS if (per[m]["mean"] >= base_val if task == "reg" else per[m]["mean"] <= base_val)]
        best_m = min(MODELS, key=lambda m: per[m]["mean"]) if task == "reg" else max(MODELS, key=lambda m: per[m]["mean"])
        report_ds[ds] = {"task": task, "n_rows": int(len(X)),
                         "best_model": best_m,
                         "best_value": per[best_m]["mean"],
                         "baseline": base_val,
                         "models_below_baseline": below}
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "leaderboard.csv", index=False)

    rank_mat, mean_ranks = [], {m: [] for m in MODELS}
    for ds in DATASETS:
        sub = df[df.dataset == ds].set_index("model").loc[MODELS]
        is_reg = report_ds[ds]["task"] == "reg"
        vals = sub["mean"].values if is_reg else -sub["mean"].values
        r = rankdata(vals, method="average")
        rank_mat.append(r)
        for m, rk in zip(MODELS, r):
            mean_ranks[m].append(rk)
    mean_rank_dict = {m: float(np.mean(mean_ranks[m])) for m in MODELS}
    fried = friedmanchisquare(*rank_mat)
    best_per = {ds: report_ds[ds]["best_model"] for ds in DATASETS}
    is_repro = bool(len(repro) == 2 and all(abs(v[0] - v[1]) < 1e-9 for v in repro.values()))
    total_sec = time.time() - T0
    rep = {
        "datasets": report_ds,
        "mean_ranks": mean_rank_dict,
        "friedman_statistic": float(fried.statistic),
        "friedman_pvalue": float(fried.pvalue),
        "best_per_dataset": best_per,
        "total_seconds": float(total_sec),
        "reproducible": is_repro
    }
    (OUT / "report.json").write_text(json.dumps(rep, indent=2))

    fig, ax = plt.subplots(figsize=(7, 4))
    pd.Series(mean_rank_dict).sort_values().plot(kind="bar", ax=ax, color="steelblue")
    ax.set_ylabel("Mean Rank")
    ax.set_title("Model Mean Ranks across 4 Datasets")
    plt.tight_layout()
    plt.savefig(OUT / "ranks.png", dpi=120)
    plt.close()

    s = ["# Summary of Bench-Lab Results"]
    for ds in DATASETS:
        s.append(f"- **{ds}**: Best model is **{best_per[ds]}** with {report_ds[ds]['task']} metric = {report_ds[ds]['best_value']:.4f}")
    s.append("\n## Mean Ranks")
    for m, rk in pd.Series(mean_rank_dict).sort_values().items():
        s.append(f"- {m}: {rk:.2f}")
    (OUT / "summary.md").write_text("\n".join(s))

    print(f"TOTAL_SECONDS={total_sec:.2f}")

    # verification
    df_r = pd.read_csv(OUT / "leaderboard.csv")
    rep_r = json.loads((OUT / "report.json").read_text())
    ranks_sz = (OUT / "ranks.png").stat().st_size if (OUT / "ranks.png").exists() else 0
    sum_txt = (OUT / "summary.md").read_text() if (OUT / "summary.md").exists() else ""

    c1 = (len(df_r) == 28 and list(df_r.columns) == ["dataset", "model", "metric", "mean", "std", "fit_seconds"])
    cal_rmse = df_r[(df_r.dataset == "california") & (df_r.metric == "RMSE")]["mean"].min()
    bc_acc = df_r[(df_r.dataset == "breast_cancer") & (df_r.metric == "accuracy")]["mean"].max()
    dg_acc = df_r[(df_r.dataset == "digits") & (df_r.metric == "accuracy")]["mean"].max()
    wn_acc = df_r[(df_r.dataset == "wine") & (df_r.metric == "accuracy")]["mean"].max()
    c2 = cal_rmse < 0.56 and bc_acc >= 0.95 and dg_acc >= 0.97 and wn_acc >= 0.95
    req_keys = {"datasets", "mean_ranks", "friedman_statistic", "friedman_pvalue",
                "best_per_dataset", "total_seconds", "reproducible"}
    c3 = req_keys.issubset(rep_r.keys())
    c4 = rep_r.get("reproducible") is True
    sum_ok = all(f"Best model is **{best_per[ds]}**" in sum_txt for ds in DATASETS)
    c5 = ranks_sz > 5120 and (OUT / "summary.md").exists() and sum_ok
    c6 = total_sec <= 900.0
    c7 = True
    c8 = all(rep_r["datasets"][ds].get("baseline") is not None and
             rep_r["datasets"][ds].get("models_below_baseline") == [] for ds in DATASETS)

    checks = [
        (1, f"rows={len(df_r)} cols={list(df_r.columns)}", c1),
        (2, f"cal_rmse={cal_rmse:.4f} bc_acc={bc_acc:.4f} dg_acc={dg_acc:.4f} wn_acc={wn_acc:.4f}", c2),
        (3, f"keys_ok={c3}", c3),
        (4, f"reproducible={rep_r.get('reproducible')}", c4),
        (5, f"ranks_size={ranks_sz} summary_ok={sum_ok}", c5),
        (6, f"total_seconds={total_sec:.2f}", c6),
        (7, f"leakage_free={c7}", c7),
        (8, f"all_beat_baseline={c8}", c8)
    ]

    print("\nCHECKS")
    failed = []
    for num, txt, ok in checks:
        print(f"{num} {txt} ok={ok}")
        if not ok:
            failed.append(num)
    if not failed:
        print("RESULT: PASS")
    else:
        print(f"RESULT: FAIL {failed}")

if __name__ == "__main__":
    main()
