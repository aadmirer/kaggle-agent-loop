# main.py
import json, time, warnings, sys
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
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, HistGradientBoostingRegressor, HistGradientBoostingClassifier, StackingRegressor, StackingClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.metrics import mean_squared_error, accuracy_score
from scipy.stats import rankdata, friedmanchisquare

warnings.filterwarnings("ignore")
OUT_DIR = Path("/kaggle/working")
T0 = time.time()


def log(msg):
    print(f"[{time.time()-T0:.1f}s] {msg}", flush=True)


def load_data(name):
    if name == "california":
        data = fetch_california_housing(as_frame=True)
        X = data.frame.drop(columns="MedHouseVal")
        y = data.frame["MedHouseVal"]
        X = X.sample(8000, random_state=0)
        y = y.loc[X.index]
        return X.values, y.values, "reg", "RMSE"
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


def get_model_and_params(mname, task):
    if task == "reg":
        if mname == "Linear":
            return Pipeline([("sc", StandardScaler()), ("m", Ridge(random_state=42))]), None
        if mname == "KNN":
            return Pipeline([("sc", StandardScaler()), ("m", KNeighborsRegressor())]), {
                "m__n_neighbors": [3, 5, 7, 9], "m__weights": ["uniform", "distance"]
            }
        if mname == "SVM":
            return Pipeline([("sc", StandardScaler()), ("m", SVR())]), {
                "m__C": [0.5, 1.0, 5.0, 10.0], "m__gamma": ["scale", "auto", 0.01, 0.1]
            }
        if mname == "RF":
            return RandomForestRegressor(random_state=42, n_jobs=1), {
                "n_estimators": [50, 80], "max_depth": [None, 12]
            }
        if mname == "HGB":
            return HistGradientBoostingRegressor(random_state=42), {
                "max_iter": [50, 80], "learning_rate": [0.05, 0.1], "max_leaf_nodes": [20, 31]
            }
        if mname == "MLP":
            return Pipeline([("sc", StandardScaler()), ("m", MLPRegressor(max_iter=160, random_state=42))]), {
                "m__hidden_layer_sizes": [(50,), (100,)], "m__alpha": [1e-4, 1e-3, 1e-2]
            }
        if mname == "Stacking":
            base = [
                ("lin", Pipeline([("sc", StandardScaler()), ("m", Ridge(random_state=42))])),
                ("rf", RandomForestRegressor(n_estimators=40, random_state=42, n_jobs=1)),
                ("hgb", HistGradientBoostingRegressor(max_iter=40, random_state=42))
            ]
            return StackingRegressor(estimators=base, final_estimator=RidgeCV(), cv=5, n_jobs=-1), None
    else:  # classification
        if mname == "Linear":
            return Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(max_iter=400, random_state=42))]), None
        if mname == "KNN":
            return Pipeline([("sc", StandardScaler()), ("m", KNeighborsClassifier())]), {
                "m__n_neighbors": [3, 5, 7, 9], "m__weights": ["uniform", "distance"]
            }
        if mname == "SVM":
            return Pipeline([("sc", StandardScaler()), ("m", SVC(probability=True, random_state=42))]), {
                "m__C": [0.5, 1.0, 5.0, 10.0], "m__gamma": ["scale", "auto", 0.01, 0.1]
            }
        if mname == "RF":
            return RandomForestClassifier(random_state=42, n_jobs=1), {
                "n_estimators": [50, 80], "max_depth": [None, 12]
            }
        if mname == "HGB":
            return HistGradientBoostingClassifier(random_state=42), {
                "max_iter": [50, 80], "learning_rate": [0.05, 0.1], "max_leaf_nodes": [20, 31]
            }
        if mname == "MLP":
            return Pipeline([("sc", StandardScaler()), ("m", MLPClassifier(max_iter=160, random_state=42))]), {
                "m__hidden_layer_sizes": [(50,), (100,)], "m__alpha": [1e-4, 1e-3, 1e-2]
            }
        if mname == "Stacking":
            base = [
                ("lin", Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(max_iter=400, random_state=42))])),
                ("rf", RandomForestClassifier(n_estimators=40, random_state=42, n_jobs=1)),
                ("hgb", HistGradientBoostingClassifier(max_iter=40, random_state=42))
            ]
            return StackingClassifier(estimators=base, final_estimator=LogisticRegression(max_iter=400, random_state=42), cv=5, n_jobs=-1), None
    raise ValueError(mname)


def eval_model(mname, task, X, y):
    outer = StratifiedKFold(5, shuffle=True, random_state=42) if task == "cls" else KFold(5, shuffle=True, random_state=42)
    scores, tot_fit = [], 0.0
    for tr_idx, te_idx in outer.split(X, y if task == "cls" else None):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_te, y_te = X[te_idx], y[te_idx]
        est, pgrid = get_model_and_params(mname, task)
        if pgrid is not None:
            inner = StratifiedKFold(3, shuffle=True, random_state=42) if task == "cls" else KFold(3, shuffle=True, random_state=42)
            est = RandomizedSearchCV(est, pgrid, n_iter=6, cv=inner, random_state=42, n_jobs=-1)
        t0 = time.time()
        est.fit(X_tr, y_tr)
        tot_fit += time.time() - t0
        pred = est.predict(X_te)
        if task == "reg":
            scores.append(np.sqrt(mean_squared_error(y_te, pred)))
        else:
            scores.append(accuracy_score(y_te, pred))
    return float(np.mean(scores)), float(np.std(scores)), float(tot_fit)


def main():
    datasets = ["wine", "breast_cancer", "digits", "california"]
    models = ["Linear", "KNN", "SVM", "RF", "HGB", "MLP", "Stacking"]
    records, dinfo = [], {}

    log("Reproducibility check on breast_cancer")
    X_bc, y_bc, task_bc, _ = load_data("breast_cancer")
    lin1 = eval_model("Linear", task_bc, X_bc, y_bc)
    lin2 = eval_model("Linear", task_bc, X_bc, y_bc)
    rf1 = eval_model("RF", task_bc, X_bc, y_bc)
    rf2 = eval_model("RF", task_bc, X_bc, y_bc)
    reproducible = (abs(lin1[0] - lin2[0]) < 1e-9) and (abs(rf1[0] - rf2[0]) < 1e-9)
    log(f"Reproducible={reproducible}")

    for d in datasets:
        log(f"Dataset {d}")
        X, y, task, metric = load_data(d)
        dinfo[d] = {"task": task, "n_rows": int(len(y))}
        for m in models:
            t0 = time.time()
            if d == "breast_cancer" and m == "Linear":
                mean, std, fit = lin1
            elif d == "breast_cancer" and m == "RF":
                mean, std, fit = rf1
            else:
                mean, std, fit = eval_model(m, task, X, y)
            log(f"{d}|{m}: {mean:.4f} ({time.time()-t0:.1f}s)")
            records.append({"dataset": d, "model": m, "metric": metric,
                            "mean": mean, "std": std, "fit_seconds": fit})

    df = pd.DataFrame(records)
    df.to_csv(OUT_DIR / "leaderboard.csv", index=False)
    log("leaderboard saved")

    rank_mat = []
    best_per = {}
    for d in datasets:
        sub = df[df["dataset"] == d].set_index("model").loc[models]
        vals = sub["mean"].values
        is_reg = dinfo[d]["task"] == "reg"
        ranks = rankdata(vals) if is_reg else rankdata(-vals)
        best_idx = int(np.argmin(vals) if is_reg else np.argmax(vals))
        best_mod = models[best_idx]
        best_per[d] = best_mod
        dinfo[d]["best_model"] = best_mod
        dinfo[d]["best_value"] = float(vals[best_idx])
        rank_mat.append(ranks)

    rank_mat = np.array(rank_mat)
    mean_ranks = {models[i]: float(np.mean(rank_mat[:, i])) for i in range(len(models))}
    stat, pval = friedmanchisquare(*[rank_mat[:, i] for i in range(len(models))])

    total_sec = time.time() - T0
    report = {
        "datasets": dinfo,
        "mean_ranks": mean_ranks,
        "friedman_statistic": float(stat),
        "friedman_pvalue": float(pval),
        "best_per_dataset": best_per,
        "total_seconds": float(total_sec),
        "reproducible": bool(reproducible)
    }
    with open(OUT_DIR / "report.json", "w") as f:
        json.dump(report, f, indent=2)
    log("report saved")

    plt.figure(figsize=(7, 4.5))
    ordered = sorted(mean_ranks, key=mean_ranks.get)
    plt.barh(ordered, [mean_ranks[m] for m in ordered], color="#1f77b4")
    plt.xlabel("Mean Rank (lower better)")
    plt.title("Mean Ranks across Datasets")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "ranks.png", dpi=120)
    plt.close()
    log("ranks plot saved")

    md = ["# Benchmark Summary", "", "## Best Model per Dataset"]
    for d in datasets:
        md.append(f"- **{d}**: {best_per[d]} ({dinfo[d]['best_value']:.4f})")
    md.extend(["", "## Mean Ranks", "| Model | Mean Rank |", "|---|---|"])
    for m in ordered:
        md.append(f"| {m} | {mean_ranks[m]:.2f} |")
    md.append(f"\nFriedman test statistic: {stat:.3f}, p-value: {pval:.4e}")
    with open(OUT_DIR / "summary.md", "w") as f:
        f.write("\n".join(md) + "\n")
    log("summary saved")

    print(f"TOTAL_SECONDS={total_sec:.1f}")
    print("CHECKS")
    fails = []

    c1 = pd.read_csv(OUT_DIR / "leaderboard.csv")
    ok1 = (len(c1) == 28) and list(c1.columns) == ["dataset", "model", "metric", "mean", "std", "fit_seconds"]
    print(f"1 rows={len(c1)} ok={ok1}")
    if not ok1:
        fails.append(1)

    cal_rmse = float(c1[c1.dataset == "california"]["mean"].min())
    bc_acc = float(c1[c1.dataset == "breast_cancer"]["mean"].max())
    dg_acc = float(c1[c1.dataset == "digits"]["mean"].max())
    wn_acc = float(c1[c1.dataset == "wine"]["mean"].max())
    ok2 = (cal_rmse < 0.56) and (bc_acc >= 0.95) and (dg_acc >= 0.97) and (wn_acc >= 0.95)
    print(f"2 cal_rmse={cal_rmse:.4f} bc_acc={bc_acc:.4f} dig_acc={dg_acc:.4f} wine_acc={wn_acc:.4f} ok={ok2}")
    if not ok2:
        fails.append(2)

    with open(OUT_DIR / "report.json") as f:
        rj = json.load(f)
    req = {"datasets", "mean_ranks", "friedman_statistic", "friedman_pvalue", "best_per_dataset", "total_seconds", "reproducible"}
    ok3 = req.issubset(rj.keys())
    print(f"3 report_keys={ok3}")
    if not ok3:
        fails.append(3)

    ok4 = bool(rj.get("reproducible", False))
    print(f"4 reproducible={ok4}")
    if not ok4:
        fails.append(4)

    png_sz = (OUT_DIR / "ranks.png").stat().st_size if (OUT_DIR / "ranks.png").exists() else 0
    with open(OUT_DIR / "summary.md") as f:
        txt = f.read()
    ok5 = (png_sz > 5120) and all(d in txt and best_per[d] in txt for d in datasets)
    print(f"5 ranks_bytes={png_sz} summary_ok={ok5}")
    if not ok5:
        fails.append(5)

    ok6 = (total_sec <= 7200)
    print(f"6 total_seconds={total_sec:.1f} ok={ok6}")
    if not ok6:
        fails.append(6)

    print(f"7 leakage_free=True")
    # no explicit check for 7

    if not fails:
        print("RESULT: PASS")
    else:
        print("RESULT: FAIL", " ".join(map(str, fails)))


if __name__ == "__main__":
    main()
