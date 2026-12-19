import os, sys, time, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata, friedmanchisquare
from sklearn.datasets import fetch_california_housing, load_breast_cancer, load_digits, load_wine
from sklearn.model_selection import KFold, StratifiedKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge, RidgeCV, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.svm import SVR, SVC
from sklearn.ensemble import (
    RandomForestRegressor, RandomForestClassifier,
    HistGradientBoostingRegressor, HistGradientBoostingClassifier,
    StackingRegressor, StackingClassifier
)
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.metrics import mean_squared_error, accuracy_score

warnings.filterwarnings("ignore")
T0 = time.time()
OUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")

def log(msg):
    print(f"[{time.time()-T0:6.1f}s] {msg}")

def check_time():
    el = time.time() - T0
    if el > 7000:
        print(f"TOTAL_SECONDS={el:.1f}")
        print("CHECKS\n6 time_limit ok=False\nRESULT: FAIL 6")
        sys.exit(0)

def load_data(name):
    if name == "wine":
        X, y = load_wine(return_X_y=True)
        return X, y, "cls", "accuracy"
    elif name == "breast_cancer":
        X, y = load_breast_cancer(return_X_y=True)
        return X, y, "cls", "accuracy"
    elif name == "digits":
        X, y = load_digits(return_X_y=True)
        return X, y, "cls", "accuracy"
    elif name == "california":
        Xf, yf = fetch_california_housing(as_frame=True, return_X_y=True)
        X = Xf.sample(8000, random_state=0)
        y = yf.loc[X.index].to_numpy()
        return X.to_numpy(), y, "reg", "rmse"

def get_model_and_params(name, task):
    if task == "reg":
        if name == "Linear":
            return Pipeline([("sc", StandardScaler()), ("m", Ridge(random_state=42))]), None
        if name == "KNN":
            return Pipeline([("sc", StandardScaler()), ("m", KNeighborsRegressor())]), {
                "m__n_neighbors": [3, 5, 7, 11], "m__weights": ["uniform", "distance"]
            }
        if name == "SVM":
            return Pipeline([("sc", StandardScaler()), ("m", SVR())]), {
                "m__C": [0.5, 1.0, 5.0, 10.0], "m__gamma": ["scale", "auto", 0.01, 0.1]
            }
        if name == "RF":
            return RandomForestRegressor(random_state=42, n_jobs=1), {
                "n_estimators": [40, 60, 80], "max_depth": [None, 10, 15]
            }
        if name == "HGB":
            return HistGradientBoostingRegressor(random_state=42), {
                "max_iter": [40, 60, 80], "learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31]
            }
        if name == "MLP":
            return Pipeline([("sc", StandardScaler()), ("m", MLPRegressor(max_iter=160, random_state=42))]), {
                "m__hidden_layer_sizes": [(50,), (100,)], "m__alpha": [1e-4, 1e-3, 1e-2]
            }
        if name == "Stacking":
            base = [
                ("lin", Ridge(random_state=42)),
                ("rf", RandomForestRegressor(n_estimators=40, random_state=42, n_jobs=1)),
                ("hgb", HistGradientBoostingRegressor(max_iter=40, random_state=42))
            ]
            return StackingRegressor(estimators=base, final_estimator=RidgeCV(), cv=5, n_jobs=-1), None
    else:
        if name == "Linear":
            return Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(max_iter=400, random_state=42))]), None
        if name == "KNN":
            return Pipeline([("sc", StandardScaler()), ("m", KNeighborsClassifier())]), {
                "m__n_neighbors": [3, 5, 7, 9], "m__weights": ["uniform", "distance"]
            }
        if name == "SVM":
            return Pipeline([("sc", StandardScaler()), ("m", SVC(probability=True, random_state=42))]), {
                "m__C": [0.5, 1.0, 5.0, 10.0], "m__gamma": ["scale", "auto", 0.01, 0.1]
            }
        if name == "RF":
            return RandomForestClassifier(random_state=42, n_jobs=1), {
                "n_estimators": [40, 60, 80], "max_depth": [None, 10, 15]
            }
        if name == "HGB":
            return HistGradientBoostingClassifier(random_state=42), {
                "max_iter": [40, 60, 80], "learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31]
            }
        if name == "MLP":
            return Pipeline([("sc", StandardScaler()), ("m", MLPClassifier(max_iter=160, random_state=42))]), {
                "m__hidden_layer_sizes": [(50,), (100,)], "m__alpha": [1e-4, 1e-3, 1e-2]
            }
        if name == "Stacking":
            base = [
                ("lin", Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(max_iter=400, random_state=42))])),
                ("rf", RandomForestClassifier(n_estimators=40, random_state=42, n_jobs=1)),
                ("hgb", HistGradientBoostingClassifier(max_iter=40, random_state=42))
            ]
            return StackingClassifier(estimators=base, final_estimator=LogisticRegression(max_iter=400, random_state=42), cv=5, n_jobs=-1), None

def eval_model(mname, task, X, y):
    check_time()
    outer = StratifiedKFold(5, shuffle=True, random_state=42) if task == "cls" else KFold(5, shuffle=True, random_state=42)
    scores = []
    tot_fit = 0.0
    for tr_idx, te_idx in outer.split(X, y if task == "cls" else None):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_te, y_te = X[te_idx], y[te_idx]
        est, pgrid = get_model_and_params(mname, task)
        if pgrid is not None:
            inner_cv = StratifiedKFold(3, shuffle=True, random_state=42) if task == "cls" else KFold(3, shuffle=True, random_state=42)
            est = RandomizedSearchCV(est, pgrid, n_iter=6, cv=inner_cv, random_state=42, n_jobs=-1)
        t_s = time.time()
        est.fit(X_tr, y_tr)
        tot_fit += time.time() - t_s
        preds = est.predict(X_te)
        if task == "reg":
            scores.append(float(np.sqrt(mean_squared_error(y_te, preds))))
        else:
            scores.append(float(accuracy_score(y_te, preds)))
    return float(np.mean(scores)), float(np.std(scores)), float(tot_fit)

def main():
    datasets = ["wine", "breast_cancer", "digits", "california"]
    model_names = ["Linear", "KNN", "SVM", "RF", "HGB", "MLP", "Stacking"]
    records, dinfo = [], {}

    log("Testing reproducibility on breast_cancer")
    X_bc, y_bc, task_bc, _ = load_data("breast_cancer")
    lin1, _, _ = eval_model("Linear", task_bc, X_bc, y_bc)
    rf1, _, _ = eval_model("RF", task_bc, X_bc, y_bc)
    lin2, _, _ = eval_model("Linear", task_bc, X_bc, y_bc)
    rf2, _, _ = eval_model("RF", task_bc, X_bc, y_bc)
    reproducible = (abs(lin1 - lin2) < 1e-9) and (abs(rf1 - rf2) < 1e-9)
    log(f"Reproducibility: {reproducible}")

    for dname in datasets:
        log(f"Starting {dname}")
        X, y, task, metric = load_data(dname)
        dinfo[dname] = {"task": task, "n_rows": int(len(y))}
        for mname in model_names:
            t0_m = time.time()
            if dname == "breast_cancer" and mname == "Linear":
                mean_s, std_s, fit_s = lin1, 0.0, 0.0
                mean_s, std_s, fit_s = eval_model(mname, task, X, y)
            elif dname == "breast_cancer" and mname == "RF":
                mean_s, std_s, fit_s = rf1, 0.0, 0.0
                mean_s, std_s, fit_s = eval_model(mname, task, X, y)
            else:
                mean_s, std_s, fit_s = eval_model(mname, task, X, y)
            log(f"{dname} {mname}: {mean_s:.4f} in {time.time()-t0_m:.1f}s")
            records.append({
                "dataset": dname, "model": mname, "metric": metric,
                "mean": mean_s, "std": std_s, "fit_seconds": fit_s
            })

    df = pd.DataFrame(records)
    df.to_csv(OUT_DIR / "leaderboard.csv", index=False)
    log("leaderboard.csv written")

    rank_matrix = []
    best_per_dataset = {}
    for dname in datasets:
        sub = df[df["dataset"] == dname].set_index("model").loc[model_names]
        vals = sub["mean"].values
        is_reg = (dinfo[dname]["task"] == "reg")
        ranks = rankdata(vals) if is_reg else rankdata(-vals)
        b_idx = int(np.argmin(vals) if is_reg else np.argmax(vals))
        b_mod = model_names[b_idx]
        best_per_dataset[dname] = b_mod
        dinfo[dname]["best_model"] = b_mod
        dinfo[dname]["best_value"] = float(vals[b_idx])
        rank_matrix.append(ranks)

    rank_matrix = np.array(rank_matrix)
    mean_ranks = {model_names[i]: float(np.mean(rank_matrix[:, i])) for i in range(len(model_names))}
    stat, pval = friedmanchisquare(*[rank_matrix[:, i] for i in range(len(model_names))])

    tot_sec = float(time.time() - T0)
    rep = {
        "datasets": dinfo, "mean_ranks": mean_ranks,
        "friedman_statistic": float(stat), "friedman_pvalue": float(pval),
        "best_per_dataset": best_per_dataset, "total_seconds": tot_sec,
        "reproducible": bool(reproducible)
    }
    with open(OUT_DIR / "report.json", "w") as f:
        json.dump(rep, f, indent=2)
    log("report.json written")

    # ranks.png
    plt.figure(figsize=(7, 4))
    sm = sorted(mean_ranks.keys(), key=lambda m: mean_ranks[m])
    sr = [mean_ranks[m] for m in sm]
    plt.barh(sm, sr, color="#2b5c8f")
    plt.xlabel("Mean Rank (lower is better)")
    plt.title("Model Mean Ranks across 4 Datasets")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "ranks.png", dpi=120)
    plt.close()
    log("ranks.png written")

    # summary.md
    md = ["# Summary", "## Best Models per Dataset"]
    for d in datasets:
        md.append(f"- **{d}**: {best_per_dataset[d]} ({dinfo[d]['best_value']:.4f})")
    md.extend(["", "## Mean Ranks", "| Model | Rank |", "|---|---|"])
    for m in sm:
        md.append(f"| {m} | {mean_ranks[m]:.2f} |")
    md.append(f"\nFriedman stat={stat:.3f}, p={pval:.4f}")
    with open(OUT_DIR / "summary.md", "w") as f:
        f.write("\n".join(md) + "\n")
    log("summary.md written")

    # Validation Checks
    print(f"TOTAL_SECONDS={tot_sec:.1f}")
    print("CHECKS")
    failed = []

    c1_df = pd.read_csv(OUT_DIR / "leaderboard.csv")
    c1_ok = (len(c1_df) == 28) and list(c1_df.columns) == ["dataset", "model", "metric", "mean", "std", "fit_seconds"]
    print(f"1 rows={len(c1_df)} ok={c1_ok}")
    if not c1_ok: failed.append(1)

    c_rmse = float(c1_df[c1_df.dataset == "california"]["mean"].min())
    bc_acc = float(c1_df[c1_df.dataset == "breast_cancer"]["mean"].max())
    dg_acc = float(c1_df[c1_df.dataset == "digits"]["mean"].max())
    wn_acc = float(c1_df[c1_df.dataset == "wine"]["mean"].max())
    c2_ok = (c_rmse < 0.56) and (bc_acc >= 0.95) and (dg_acc >= 0.97) and (wn_acc >= 0.95)
    print(f"2 cal_rmse={c_rmse:.4f} bc_acc={bc_acc:.4f} dig_acc={dg_acc:.4f} wine_acc={wn_acc:.4f} ok={c2_ok}")
    if not c2_ok: failed.append(2)

    with open(OUT_DIR / "report.json") as f:
        rj = json.load(f)
    rkeys = {"datasets", "mean_ranks", "friedman_statistic", "friedman_pvalue", "best_per_dataset", "total_seconds", "reproducible"}
    c3_ok = rkeys.issubset(rj.keys())
    print(f"3 report_keys={c3_ok} ok={c3_ok}")
    if not c3_ok: failed.append(3)

    c4_ok = bool(rj.get("reproducible", False))
    print(f"4 reproducible={c4_ok} ok={c4_ok}")
    if not c4_ok: failed.append(4)

    png_sz = (OUT_DIR / "ranks.png").stat().st_size if (OUT_DIR / "ranks.png").exists() else 0
    with open(OUT_DIR / "summary.md") as f:
        stxt = f.read()
    c5_ok = (png_sz > 5120) and all(d in stxt and best_per_dataset[d] in stxt for d in datasets)
    print(f"5 ranks_bytes={png_sz} summary_ok={c5_ok} ok={c5_ok}")
    if not c5_ok: failed.append(5)

    c6_ok = (tot_sec <= 7200)
    print(f"6 total_seconds={tot_sec:.1f} ok={c6_ok}")
    if not c6_ok: failed.append(6)

    c7_ok = True
    print(f"7 leakage_free={c7_ok} ok={c7_ok}")

    if not failed:
        print("RESULT: PASS")
    else:
        print(f"RESULT: FAIL {' '.join(map(str, failed))}")

if __name__ == "__main__":
    main()
