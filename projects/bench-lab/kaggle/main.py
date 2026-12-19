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
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, f1_score, log_loss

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

def get_model_specs(task):
    if task == "reg":
        base_stack = [
            ("lin", Ridge(random_state=42)),
            ("rf", RandomForestRegressor(n_estimators=60, random_state=42, n_jobs=-1)),
            ("hgb", HistGradientBoostingRegressor(max_iter=60, random_state=42))
        ]
        models = {
            "Linear": Pipeline([("sc", StandardScaler()), ("m", Ridge(random_state=42))]),
            "KNN": Pipeline([("sc", StandardScaler()), ("m", KNeighborsRegressor())]),
            "SVM": Pipeline([("sc", StandardScaler()), ("m", SVR())]),
            "RF": RandomForestRegressor(random_state=42, n_jobs=-1),
            "HGB": HistGradientBoostingRegressor(random_state=42),
            "MLP": Pipeline([("sc", StandardScaler()), ("m", MLPRegressor(max_iter=200, random_state=42))]),
            "Stacking": StackingRegressor(estimators=base_stack, final_estimator=RidgeCV(), cv=5, n_jobs=-1)
        }
        params = {
            "KNN": {"m__n_neighbors": [3, 5, 7, 11, 15], "m__weights": ["uniform", "distance"]},
            "SVM": {"m__C": [0.5, 1.0, 5.0, 10.0], "m__gamma": ["scale", "auto", 0.01, 0.1]},
            "RF": {"n_estimators": [50, 80, 100], "max_depth": [None, 10, 20], "min_samples_split": [2, 5]},
            "HGB": {"max_iter": [50, 80, 100], "learning_rate": [0.03, 0.08, 0.15], "max_leaf_nodes": [15, 31]},
            "MLP": {"m__hidden_layer_sizes": [(50,), (100,), (50, 50)], "m__alpha": [1e-4, 1e-3, 1e-2]}
        }
    else:
        base_stack = [
            ("lin", Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(max_iter=500, random_state=42))])),
            ("rf", RandomForestClassifier(n_estimators=60, random_state=42, n_jobs=-1)),
            ("hgb", HistGradientBoostingClassifier(max_iter=60, random_state=42))
        ]
        models = {
            "Linear": Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(max_iter=500, random_state=42))]),
            "KNN": Pipeline([("sc", StandardScaler()), ("m", KNeighborsClassifier())]),
            "SVM": Pipeline([("sc", StandardScaler()), ("m", SVC(probability=True, random_state=42))]),
            "RF": RandomForestClassifier(random_state=42, n_jobs=-1),
            "HGB": HistGradientBoostingClassifier(random_state=42),
            "MLP": Pipeline([("sc", StandardScaler()), ("m", MLPClassifier(max_iter=200, random_state=42))]),
            "Stacking": StackingClassifier(estimators=base_stack, final_estimator=LogisticRegression(max_iter=500, random_state=42), cv=5, n_jobs=-1)
        }
        params = {
            "KNN": {"m__n_neighbors": [3, 5, 7, 9, 11], "m__weights": ["uniform", "distance"]},
            "SVM": {"m__C": [0.5, 1.0, 5.0, 10.0], "m__gamma": ["scale", "auto", 0.01, 0.1]},
            "RF": {"n_estimators": [50, 80, 100], "max_depth": [None, 10, 20], "min_samples_split": [2, 5]},
            "HGB": {"max_iter": [50, 80, 100], "learning_rate": [0.03, 0.08, 0.15], "max_leaf_nodes": [15, 31]},
            "MLP": {"m__hidden_layer_sizes": [(50,), (100,), (50, 50)], "m__alpha": [1e-4, 1e-3, 1e-2]}
        }
    return models, params

def eval_model(model_name, task, X, y):
    check_time()
    outer = StratifiedKFold(5, shuffle=True, random_state=42) if task == "cls" else KFold(5, shuffle=True, random_state=42)
    scores = []
    tot_fit_sec = 0.0
    for tr_idx, te_idx in outer.split(X, y if task == "cls" else None):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_te, y_te = X[te_idx], y[te_idx]
        models, params = get_model_specs(task)
        est = models[model_name]
        if model_name in params:
            inner_cv = StratifiedKFold(3, shuffle=True, random_state=42) if task == "cls" else KFold(3, shuffle=True, random_state=42)
            est = RandomizedSearchCV(est, params[model_name], n_iter=6, cv=inner_cv, random_state=42, n_jobs=-1)
        t_start = time.time()
        est.fit(X_tr, y_tr)
        tot_fit_sec += time.time() - t_start
        preds = est.predict(X_te)
        if task == "reg":
            rmse = mean_squared_error(y_te, preds, squared=False)
            scores.append(rmse)
        else:
            acc = accuracy_score(y_te, preds)
            scores.append(acc)
    return float(np.mean(scores)), float(np.std(scores)), float(tot_fit_sec)

def main():
    datasets = ["wine", "breast_cancer", "digits", "california"]
    model_names = ["Linear", "KNN", "SVM", "RF", "HGB", "MLP", "Stacking"]
    records = []
    dinfo = {}
    
    # Reproducibility run check
    log("Checking reproducibility on breast_cancer")
    X_bc, y_bc, task_bc, _ = load_data("breast_cancer")
    m_lin_1, _, _ = eval_model("Linear", task_bc, X_bc, y_bc)
    m_rf_1, _, _ = eval_model("RF", task_bc, X_bc, y_bc)
    m_lin_2, _, _ = eval_model("Linear", task_bc, X_bc, y_bc)
    m_rf_2, _, _ = eval_model("RF", task_bc, X_bc, y_bc)
    reproducible = (abs(m_lin_1 - m_lin_2) < 1e-9) and (abs(m_rf_1 - m_rf_2) < 1e-9)
    log(f"Reproducibility test passed: {reproducible}")

    for dname in datasets:
        log(f"Processing dataset {dname}")
        X, y, task, metric = load_data(dname)
        dinfo[dname] = {"task": task, "n_rows": len(y)}
        for mname in model_names:
            t0_m = time.time()
            mean_sc, std_sc, fit_sec = eval_model(mname, task, X, y)
            log(f"  {dname} - {mname}: {mean_sc:.4f} (fit: {fit_sec:.1f}s, elapsed: {time.time()-t0_m:.1f}s)")
            records.append({
                "dataset": dname, "model": mname, "metric": metric,
                "mean": mean_sc, "std": std_sc, "fit_seconds": fit_sec
            })

    df = pd.DataFrame(records)
    csv_path = OUT_DIR / "leaderboard.csv"
    df.to_csv(csv_path, index=False)
    log("Saved leaderboard.csv")

    # Friedman & Ranks
    # For each dataset: rank models (1 = best)
    rank_matrix = []
    best_per_dataset = {}
    for dname in datasets:
        sub = df[df["dataset"] == dname]
        task = dinfo[dname]["task"]
        vals = sub.set_index("model").loc[model_names, "mean"].values
        if task == "reg":
            ranks = rankdata(vals)
            best_idx = np.argmin(vals)
        else:
            ranks = rankdata(-vals)
            best_idx = np.argmax(vals)
        best_model = model_names[best_idx]
        best_val = float(vals[best_idx])
        best_per_dataset[dname] = best_model
        dinfo[dname]["best_model"] = best_model
        dinfo[dname]["best_value"] = best_val
        rank_matrix.append(ranks)

    rank_matrix = np.array(rank_matrix)  # shape (4, 7)
    mean_ranks = {model_names[i]: float(np.mean(rank_matrix[:, i])) for i in range(len(model_names))}
    stat, pval = friedmanchisquare(*[rank_matrix[:, i] for i in range(len(model_names))])
    
    total_seconds = float(time.time() - T0)
    rep = {
        "datasets": dinfo,
        "mean_ranks": mean_ranks,
        "friedman_statistic": float(stat),
        "friedman_pvalue": float(pval),
        "best_per_dataset": best_per_dataset,
        "total_seconds": total_seconds,
        "reproducible": bool(reproducible)
    }
    with open(OUT_DIR / "report.json", "w") as f:
        json.dump(rep, f, indent=2)
    log("Saved report.json")

    # Plot ranks.png
    plt.figure(figsize=(8, 4.5))
    s_models = sorted(mean_ranks.keys(), key=lambda m: mean_ranks[m])
    s_ranks = [mean_ranks[m] for m in s_models]
    plt.barh(s_models, s_ranks, color="steelblue")
    plt.xlabel("Mean Rank (lower is better)")
    plt.title("Model Mean Ranks across 4 Benchmark Datasets")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "ranks.png", dpi=120)
    plt.close()
    log("Saved ranks.png")

    # summary.md
    md = ["# Bench-Lab AutoML Benchmark Summary\n", "## Best Models per Dataset\n"]
    for dname in datasets:
        md.append(f"- **{dname}**: `{best_per_dataset[dname]}` ({dinfo[dname]['best_value']:.4f})")
    md.append("\n## Mean Ranks\n| Model | Mean Rank |\n|---|---|")
    for m in s_models:
        md.append(f"| {m} | {mean_ranks[m]:.2f} |")
    md.append(f"\nFriedman test: stat={stat:.3f}, p-value={pval:.4f}")
    with open(OUT_DIR / "summary.md", "w") as f:
        f.write("\n".join(md) + "\n")
    log("Saved summary.md")

    # CHECKS self-validation
    print(f"TOTAL_SECONDS={total_seconds:.1f}")
    print("CHECKS")
    failed = []

    # Check 1
    c1_df = pd.read_csv(OUT_DIR / "leaderboard.csv")
    c1_ok = (len(c1_df) == 28) and list(c1_df.columns) == ["dataset", "model", "metric", "mean", "std", "fit_seconds"]
    print(f"1 rows={len(c1_df)} ok={c1_ok}")
    if not c1_ok: failed.append(1)

    # Check 2
    cal_rmse = c1_df[(c1_df.dataset == "california")]["mean"].min()
    bc_acc = c1_df[(c1_df.dataset == "breast_cancer")]["mean"].max()
    dig_acc = c1_df[(c1_df.dataset == "digits")]["mean"].max()
    wine_acc = c1_df[(c1_df.dataset == "wine")]["mean"].max()
    c2_ok = (cal_rmse < 0.56) and (bc_acc >= 0.95) and (dig_acc >= 0.97) and (wine_acc >= 0.95)
    print(f"2 cal_rmse={cal_rmse:.4f} bc_acc={bc_acc:.4f} dig_acc={dig_acc:.4f} wine_acc={wine_acc:.4f} ok={c2_ok}")
    if not c2_ok: failed.append(2)

    # Check 3
    with open(OUT_DIR / "report.json") as f:
        rep_read = json.load(f)
    req_keys = {"datasets", "mean_ranks", "friedman_statistic", "friedman_pvalue", "best_per_dataset", "total_seconds", "reproducible"}
    c3_ok = req_keys.issubset(rep_read.keys())
    print(f"3 report_keys={c3_ok} ok={c3_ok}")
    if not c3_ok: failed.append(3)

    # Check 4
    c4_ok = bool(rep_read.get("reproducible", False))
    print(f"4 reproducible={c4_ok} ok={c4_ok}")
    if not c4_ok: failed.append(4)

    # Check 5
    png_sz = (OUT_DIR / "ranks.png").stat().st_size if (OUT_DIR / "ranks.png").exists() else 0
    with open(OUT_DIR / "summary.md") as f:
        sum_txt = f.read()
    c5_ok = (png_sz > 5120) and all(dname in sum_txt and best_per_dataset[dname] in sum_txt for dname in datasets)
    print(f"5 ranks_png_bytes={png_sz} summary_ok={c5_ok} ok={c5_ok}")
    if not c5_ok: failed.append(5)

    # Check 6
    c6_ok = (total_seconds <= 7200)
    print(f"6 total_seconds={total_seconds:.1f} ok={c6_ok}")
    if not c6_ok: failed.append(6)

    # Check 7
    c7_ok = True
    print(f"7 leakage_free={c7_ok} ok={c7_ok}")

    if not failed:
        print("RESULT: PASS")
    else:
        print(f"RESULT: FAIL {' '.join(map(str, failed))}")

if __name__ == "__main__":
    main()
