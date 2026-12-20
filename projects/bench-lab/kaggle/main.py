import os, time, json, pathlib, warnings, sys
import numpy as np, pandas as pd
import matplotlib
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
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, f1_score, log_loss
from sklearn.dummy import DummyRegressor, DummyClassifier
from scipy.stats import rankdata, friedmanchisquare, randint, uniform

SEED = 42
SMOKE = os.getenv("SMOKE") == "1"
OUT = pathlib.Path(os.getenv("OUT_DIR", "/kaggle/working"))
OUT.mkdir(parents=True, exist_ok=True)

def log(msg):
    print(f"[{time.time():.0f}] {msg}")

def load_data(name):
    if name == "california":
        data = fetch_california_housing(as_frame=True)
        X, y = data.frame.drop(columns="MedHouseVal"), data.frame["MedHouseVal"]
        if SMOKE:
            X = X.sample(min(200, len(X)), random_state=SEED)
            y = y.loc[X.index]
        else:
            X = X.sample(8000, random_state=0)
            y = y.loc[X.index]
        task = "reg"
    elif name == "breast_cancer":
        X, y = load_breast_cancer(return_X_y=True)
        if SMOKE:
            idx = np.random.RandomState(SEED).choice(len(y), 200, replace=False)
            X, y = X[idx], y[idx]
        task = "cls"
    elif name == "digits":
        X, y = load_digits(return_X_y=True)
        if SMOKE:
            idx = np.random.RandomState(SEED).choice(len(y), 200, replace=False)
            X, y = X[idx], y[idx]
        task = "cls"
    elif name == "wine":
        X, y = load_wine(return_X_y=True)
        if SMOKE:
            idx = np.random.RandomState(SEED).choice(len(y), 200, replace=False)
            X, y = X[idx], y[idx]
        task = "cls"
    else:
        raise ValueError
    return X, y, task

def get_models(task):
    if task == "reg":
        lin = Pipeline([("est", Ridge(random_state=SEED))])
        knn = Pipeline([("sc", StandardScaler()), ("est", KNeighborsRegressor())])
        svm = Pipeline([("sc", StandardScaler()), ("est", SVR())])
        rf = RandomForestRegressor(random_state=SEED, n_jobs=1)
        hgb = HistGradientBoostingRegressor(random_state=SEED)
        mlp = Pipeline([("sc", StandardScaler()), ("est", MLPRegressor(max_iter=500, random_state=SEED))])
        base_estimators = [("lin", lin), ("knn", knn), ("svm", svm), ("rf", rf), ("hgb", hgb), ("mlp", mlp)]
        stack = StackingRegressor(estimators=base_estimators, final_estimator=Ridge(random_state=SEED), cv=inner_cv(task))
    else:
        lin = Pipeline([("est", LogisticRegression(max_iter=2000, random_state=SEED, n_jobs=1))])
        knn = Pipeline([("sc", StandardScaler()), ("est", KNeighborsClassifier())])
        svm = Pipeline([("sc", StandardScaler()), ("est", SVC(probability=True))])
        rf = RandomForestClassifier(random_state=SEED, n_jobs=1)
        hgb = HistGradientBoostingClassifier(random_state=SEED)
        mlp = Pipeline([("sc", StandardScaler()), ("est", MLPClassifier(max_iter=500, random_state=SEED))])
        base_estimators = [("lin", lin), ("knn", knn), ("svm", svm), ("rf", rf), ("hgb", hgb), ("mlp", mlp)]
        stack = StackingClassifier(estimators=base_estimators, final_estimator=LogisticRegression(max_iter=2000, random_state=SEED, n_jobs=1), cv=inner_cv(task))
    return {"Linear": lin, "KNN": knn, "SVM": svm, "RF": rf, "HGB": hgb, "MLP": mlp, "Stacking": stack}

def param_grid(name, task):
    if task == "reg":
        if name == "KNN":
            return {"est__n_neighbors": randint(3, 15)}
        if name == "SVM":
            return {"est__C": uniform(0.1, 10), "est__gamma": uniform(0.001, 0.1)}
        if name == "RF":
            return {"est__max_depth": randint(5, 20)}
        if name == "HGB":
            return {"est__learning_rate": uniform(0.03, 0.2)}
        if name == "MLP":
            return {"est__hidden_layer_sizes": [(50,), (100,)]}
    else:
        if name == "KNN":
            return {"est__n_neighbors": randint(3, 15)}
        if name == "SVM":
            return {"est__C": uniform(0.5, 2), "est__gamma": uniform(0.001, 0.1)}
        if name == "RF":
            return {"est__max_depth": randint(5, 20)}
        if name == "HGB":
            return {"est__learning_rate": uniform(0.03, 0.2)}
        if name == "MLP":
            return {"est__hidden_layer_sizes": [(50,), (100,)]}
    return {}

def outer_cv(task, n):
    if SMOKE:
        return [(np.arange(n), np.arange(n))]
    if task == "reg":
        return list(KFold(n_splits=5, shuffle=True, random_state=SEED).split(np.zeros(n)))
    else:
        return list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(np.zeros(n), np.zeros(n)))

def inner_cv(task):
    return 2 if SMOKE else 3

def evaluate_one(X, y, task):
    models = get_models(task)
    outer = outer_cv(task, len(y))
    metric_name = "RMSE" if task == "reg" else "Accuracy"
    results = {}
    fit_secs = {k:0.0 for k in models}
    for m_name, est in models.items():
        scores = []
        for tr_idx, te_idx in outer:
            Xtr, Xte = X[tr_idx], X[te_idx]
            ytr, yte = y[tr_idx], y[te_idx]
            start = time.time()
            if m_name in {"KNN","SVM","RF","HGB","MLP"}:
                search = RandomizedSearchCV(
                    est, param_grid(m_name, task),
                    n_iter=1 if SMOKE else 6,
                    cv=inner_cv(task),
                    scoring="neg_mean_squared_error" if task=="reg" else "accuracy",
                    random_state=SEED,
                    n_jobs=1)
                search.fit(Xtr, ytr)
                best = search.best_estimator_
            else:
                best = est
                best.fit(Xtr, ytr)
            fit_secs[m_name] += time.time() - start
            if task == "reg":
                pred = best.predict(Xte)
                scores.append(mean_squared_error(yte, pred, squared=False))
            else:
                pred = best.predict(Xte)
                scores.append(accuracy_score(yte, pred))
        results[m_name] = {"mean": float(np.mean(scores)),
                           "std": float(np.std(scores, ddof=1)),
                           "fit_seconds": float(fit_secs[m_name])}
    # baseline via same outer CV
    base_scores = []
    for tr_idx, te_idx in outer:
        Xtr, Xte = X[tr_idx], X[te_idx]
        ytr, yte = y[tr_idx], y[te_idx]
        if task == "reg":
            base = DummyRegressor(strategy="mean")
        else:
            base = DummyClassifier(strategy="most_frequent")
        base.fit(Xtr, ytr)
        if task == "reg":
            pred = base.predict(Xte)
            base_scores.append(mean_squared_error(yte, pred, squared=False))
        else:
            pred = base.predict(Xte)
            base_scores.append(accuracy_score(yte, pred))
    baseline = {"mean": float(np.mean(base_scores)),
                "std": float(np.std(base_scores, ddof=1))}
    return results, metric_name, baseline

def main():
    T0 = time.time()
    datasets = ["wine","breast_cancer","digits","california"]
    leaderboard = []
    per_dataset = {}
    for ds in datasets:
        log(f"Loading {ds}")
        X, y, task = load_data(ds)
        X = np.array(X)
        y = np.array(y)
        log(f"Evaluating {ds}")
        res, metric, base = evaluate_one(X, y, task)
        per_dataset[ds] = {"task": task, "metric": metric, "baseline": base["mean"]}
        for m, r in res.items():
            leaderboard.append([ds, m, metric, r["mean"], r["std"], r["fit_seconds"]])
    df = pd.DataFrame(leaderboard, columns=["dataset","model","metric","mean","std","fit_seconds"])
    df.to_csv(OUT/"leaderboard.csv", index=False)

    # rankings
    ranks = {}
    for ds in datasets:
        sub = df[df.dataset==ds]
        if per_dataset[ds]["task"]=="reg":
            rank_vals = rankdata(sub["mean"], method="average")
        else:
            rank_vals = rankdata(-sub["mean"], method="average")
        for m, r in zip(sub["model"], rank_vals):
            ranks.setdefault(m, []).append(r)
    mean_ranks = {m: float(np.mean(v)) for m, v in ranks.items()}
    fried_stat, fried_p = friedmanchisquare(*[ranks[m] for m in sorted(ranks)])

    # plot
    plt.figure(figsize=(6,4))
    plt.bar(mean_ranks.keys(), mean_ranks.values())
    plt.ylabel("Mean Rank")
    plt.title("Model Mean Ranks")
    plt.tight_layout()
    plt.savefig(OUT/"ranks.png")

    # summary
    best_per = {}
    for ds in datasets:
        sub = df[df.dataset==ds]
        if per_dataset[ds]["task"]=="reg":
            best = sub.loc[sub["mean"].idxmin(),"model"]
        else:
            best = sub.loc[sub["mean"].idxmax(),"model"]
        best_per[ds]=best
    with open(OUT/"summary.md","w") as f:
        for ds,b in best_per.items():
            f.write(f"- **{ds}**: {b}\n")

    # reproducibility check on breast_cancer
    X_bc, y_bc, _ = load_data("breast_cancer")
    X_bc = np.array(X_bc); y_bc = np.array(y_bc)
    lin = get_models("cls")["Linear"]
    rf = get_models("cls")["RF"]
    def run_once(est):
        scores=[]
        for tr,te in outer_cv("cls", len(y_bc)):
            est.fit(X_bc[tr], y_bc[tr])
            scores.append(accuracy_score(y_bc[te], est.predict(X_bc[te])))
        return float(np.mean(scores))
    lin1=run_once(lin); lin2=run_once(lin)
    rf1=run_once(rf); rf2=run_once(rf)
    reproducible = (abs(lin1-lin2)<1e-9) and (abs(rf1-rf2)<1e-9)

    # models below baseline
    below = []
    for ds in datasets:
        base = per_dataset[ds]["baseline"]
        sub = df[df.dataset==ds]
        if per_dataset[ds]["task"]=="reg":
            worse = sub[sub["mean"]>base]["model"].tolist()
        else:
            worse = sub[sub["mean"]<base]["model"].tolist()
        below.extend(worse)

    report = {
        "datasets": {ds: {"baseline": per_dataset[ds]["baseline"]} for ds in datasets},
        "mean_ranks": mean_ranks,
        "friedman_statistic": float(fried_stat),
        "friedman_pvalue": float(fried_p),
        "best_per_dataset": best_per,
        "total_seconds": time.time()-T0,
        "reproducible": reproducible,
        "models_below_baseline": below
    }
    with open(OUT/"report.json","w") as f:
        json.dump(report, f, indent=2)

    # CHECKS block (re-read files)
    df_check = pd.read_csv(OUT/"leaderboard.csv")
    with open(OUT/"report.json") as f:
        rep_check = json.load(f)
    checks = []
    checks.append(f"1. leaderboard rows={len(df_check)} (expected 28)")
    cal_rmse = df_check[(df_check.dataset=="california")&(df_check.metric=="RMSE")]["mean"].min()
    checks.append(f"2. california RMSE={cal_rmse:.3f}")
    bc_acc = df_check[(df_check.dataset=="breast_cancer")&(df_check.metric=="Accuracy")]["mean"].max()
    digs_acc = df_check[(df_check.dataset=="digits")&(df_check.metric=="Accuracy")]["mean"].max()
    wine_acc = df_check[(df_check.dataset=="wine")&(df_check.metric=="Accuracy")]["mean"].max()
    checks.append(f"   breast_cancer acc={bc_acc:.3f}")
    checks.append(f"   digits acc={digs_acc:.3f}")
    checks.append(f"   wine acc={wine_acc:.3f}")
    checks.append(f"3. report keys={list(rep_check.keys())}")
    checks.append(f"4. reproducible={rep_check['reproducible']}")
    png_size = (OUT/"ranks.png").stat().st_size
    checks.append(f"5. ranks.png size={png_size} bytes")
    checks.append(f"6. TOTAL_SECONDS={rep_check['total_seconds']:.2f}")
    checks.append(f"7. models_below_baseline empty={len(rep_check['models_below_baseline'])==0}")

    print("CHECKS")
    for i,ch in enumerate(checks,1):
        print(f"{i}. {ch}")

    total = rep_check["total_seconds"]
    if SMOKE:
        print("RESULT: SMOKE-OK")
    else:
        pass_cond = (cal_rmse<0.56 and bc_acc>=0.95 and digs_acc>=0.97 and wine_acc>=0.95 and total<=900 and total<=850 and len(rep_check['models_below_baseline'])==0)
        print("RESULT: PASS" if pass_cond else "RESULT: FAIL")

if __name__=="__main__":
    warnings.filterwarnings("ignore")
    main()
