# main.py
import time, json, warnings, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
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
from sklearn.metrics import (mean_squared_error, r2_score, accuracy_score,
                             f1_score, log_loss)
from scipy.stats import rankdata, friedmanchisquare, randint, loguniform

warnings.filterwarnings("ignore")
plt.switch_backend("Agg")
SEED = 42
np.random.seed(SEED)
T0 = time.time()
OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)

DATASETS = ["wine", "breast_cancer", "digits", "california"]
MODELS = ["Linear", "KNN", "SVM", "RF", "HGB", "MLP", "Stacking"]
TUNED = {"KNN", "SVM", "RF", "HGB", "MLP"}

def log(s): print(f"[{time.time()-T0:.1f}s] {s}")

def load(name):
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
    return X, y, task

def base_est(name, task):
    if task == "reg":
        if name == "Linear":   return Pipeline([("sc",StandardScaler()),("m",Ridge())])
        if name == "KNN":      return Pipeline([("sc",StandardScaler()),("m",KNeighborsRegressor())])
        if name == "SVM":      return Pipeline([("sc",StandardScaler()),("m",SVR())])
        if name == "RF":       return RandomForestRegressor(random_state=SEED, n_jobs=-1)
        if name == "HGB":      return HistGradientBoostingRegressor(random_state=SEED)
        if name == "MLP":      return Pipeline([("sc",StandardScaler()),("m",MLPRegressor(max_iter=300,random_state=SEED))])
        if name == "Stacking":
            base = [("lin",Pipeline([("sc",StandardScaler()),("m",Ridge())])),
                    ("rf",RandomForestRegressor(random_state=SEED,n_jobs=-1)),
                    ("hgb",HistGradientBoostingRegressor(random_state=SEED))]
            return StackingRegressor(estimators=base, final_estimator=RidgeCV(), cv=5, n_jobs=-1)
    else:
        if name == "Linear":   return Pipeline([("sc",StandardScaler()),("m",LogisticRegression(max_iter=1000,random_state=SEED))])
        if name == "KNN":      return Pipeline([("sc",StandardScaler()),("m",KNeighborsClassifier())])
        if name == "SVM":      return Pipeline([("sc",StandardScaler()),("m",SVC(probability=True,random_state=SEED))])
        if name == "RF":       return RandomForestClassifier(random_state=SEED, n_jobs=-1)
        if name == "HGB":      return HistGradientBoostingClassifier(random_state=SEED)
        if name == "MLP":      return Pipeline([("sc",StandardScaler()),("m",MLPClassifier(max_iter=300,random_state=SEED))])
        if name == "Stacking":
            base = [("lin",Pipeline([("sc",StandardScaler()),("m",LogisticRegression(max_iter=1000,random_state=SEED))])),
                    ("rf",RandomForestClassifier(random_state=SEED,n_jobs=-1)),
                    ("hgb",HistGradientBoostingClassifier(random_state=SEED))]
            return StackingClassifier(estimators=base, final_estimator=LogisticRegression(max_iter=1000,random_state=SEED), cv=5, n_jobs=-1)

def param_dist(name, task):
    if task=="reg":
        if name=="KNN":   return {"model__n_neighbors":randint(1,31)}
        if name=="SVM":   return {"model__C":loguniform(1e-3,1e3),"model__gamma":loguniform(1e-4,1e-1)}
        if name=="RF":    return {"n_estimators":randint(50,151),"max_depth":randint(5,21)}
        if name=="HGB":   return {"max_iter":randint(50,151),"learning_rate":loguniform(0.05,0.2)}
        if name=="MLP":   return {"model__hidden_layer_sizes":[(50,),(100,)],"model__alpha":loguniform(1e-4,1e-2),"model__learning_rate_init":loguniform(1e-4,1e-2)}
    else:
        if name=="KNN":   return {"model__n_neighbors":randint(1,31)}
        if name=="SVM":   return {"model__C":loguniform(1e-3,1e3),"model__gamma":loguniform(1e-4,1e-1)}
        if name=="RF":    return {"n_estimators":randint(50,151),"max_depth":randint(5,21)}
        if name=="HGB":   return {"max_iter":randint(50,151),"learning_rate":loguniform(0.05,0.2)}
        if name=="MLP":   return {"model__hidden_layer_sizes":[(50,),(100,)],"model__alpha":loguniform(1e-4,1e-2),"model__learning_rate_init":loguniform(1e-4,1e-2)}
    return {}

def outer_cv_split(task, n=5):
    if task=="reg": return KFold(n_splits=n, shuffle=True, random_state=SEED)
    return StratifiedKFold(n_splits=n, shuffle=True, random_state=SEED)

def inner_cv(task):
    if task=="reg": return KFold(n_splits=3, shuffle=True, random_state=SEED)
    return StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

def evaluate(name, X, y, task):
    cv = outer_cv_split(task)
    scores = []
    fit_secs = 0.0
    for tr, te in cv.split(X, y):
        Xtr, Xte = X.iloc[tr] if isinstance(X, pd.DataFrame) else X[tr], X.iloc[te] if isinstance(X, pd.DataFrame) else X[te]
        ytr, yte = y.iloc[tr] if isinstance(y, pd.Series) else y[tr], y.iloc[te] if isinstance(y, pd.Series) else y[te]
        est = base_est(name, task)
        start = time.time()
        if name in TUNED:
            rs = RandomizedSearchCV(est, param_dist(name, task), n_iter=6,
                                    cv=inner_cv(task), scoring=("neg_mean_squared_error" if task=="reg" else "accuracy"),
                                    random_state=SEED, n_jobs=-1)
            rs.fit(Xtr, ytr)
            best = rs.best_estimator_
        else:
            est.fit(Xtr, ytr)
            best = est
        fit_secs += time.time() - start
        if task=="reg":
            pred = best.predict(Xte)
            rmse = mean_squared_error(yte, pred, squared=False)
            scores.append(rmse)
        else:
            pred = best.predict(Xte)
            acc = accuracy_score(yte, pred)
            scores.append(acc)
    return {"mean": np.mean(scores), "std": np.std(scores, ddof=1), "fit_seconds": fit_secs, "per_fold": scores}

def baseline(name, X, y, task):
    cv = outer_cv_split(task)
    scores = []
    for tr, te in cv.split(X, y):
        ytr, yte = y.iloc[tr] if isinstance(y, pd.Series) else y[tr], y.iloc[te] if isinstance(y, pd.Series) else y[te]
        if task=="reg":
            est = DummyRegressor(strategy="mean")
            est.fit(X.iloc[tr] if isinstance(X, pd.DataFrame) else X[tr], ytr)
            pred = est.predict(X.iloc[te] if isinstance(X, pd.DataFrame) else X[te])
            scores.append(mean_squared_error(yte, pred, squared=False))
        else:
            est = DummyClassifier(strategy="prior")
            est.fit(X.iloc[tr] if isinstance(X, pd.DataFrame) else X[tr], ytr)
            pred = est.predict(X.iloc[te] if isinstance(X, pd.DataFrame) else X[te])
            scores.append(accuracy_score(yte, pred))
    return np.mean(scores)

# ---------- MAIN ----------
results = []
baselines = {}
repro_check = {}
total_start = time.time()

for ds in DATASETS:
    X, y, task = load(ds)
    if isinstance(X, np.ndarray): X = pd.DataFrame(X)
    if isinstance(y, np.ndarray): y = pd.Series(y)
    baselines[ds] = baseline("dummy", X, y, task)
    for mdl in MODELS:
        res = evaluate(mdl, X, y, task)
        metric = "RMSE" if task=="reg" else "accuracy"
        results.append([ds, mdl, metric, res["mean"], res["std"], res["fit_seconds"]])
        if ds=="breast_cancer" and mdl in {"Linear","RF"}:
            repro_check.setdefault(mdl, []).append(res["mean"])

# ---------- REPRODUCIBILITY ----------
rep_ok = True
for mdl, vals in repro_check.items():
    if len(vals)!=2 or abs(vals[0]-vals[1])>1e-9: rep_ok=False

# ---------- RANKING ----------
df = pd.DataFrame(results, columns=["dataset","model","metric","mean","std","fit_seconds"])
mean_ranks = {}
rank_matrix = []
for ds in DATASETS:
    sub = df[df.dataset==ds]
    if sub.iloc[0].metric=="RMSE":
        ranks = rankdata(sub.mean, method="average")  # lower better
    else:
        ranks = rankdata(-sub.mean, method="average")  # higher better
    rank_matrix.append(ranks)
    for m,r in zip(sub.model, ranks):
        mean_ranks.setdefault(m, []).append(r)
mean_rank_series = pd.Series({m:np.mean(r) for m,r in mean_ranks.items()}, name="mean_rank")
fried = friedmanchisquare(*rank_matrix)
best_per = {ds: df[(df.dataset==ds)].iloc[df[(df.dataset==ds)].mean.idxmin()]["model"] for ds in DATASETS}

# ---------- REPORT ----------
report = {
    "datasets": {ds: {"baseline": baselines[ds]} for ds in DATASETS},
    "mean_ranks": mean_rank_series.to_dict(),
    "friedman_statistic": fried.statistic,
    "friedman_pvalue": fried.pvalue,
    "best_per_dataset": best_per,
    "total_seconds": time.time()-total_start,
    "reproducible": rep_ok
}
OUT.joinpath("leaderboard.csv").write_text(df.to_csv(index=False))
OUT.joinpath("report.json").write_text(json.dumps(report, indent=2))

# ---------- PLOTS ----------
plt.figure(figsize=(8,4))
mean_rank_series.sort_values().plot(kind="bar")
plt.ylabel("Mean Rank")
plt.title("Model Mean Ranks")
plt.tight_layout()
plt.savefig(OUT/"ranks.png", dpi=150)

# ---------- SUMMARY ----------
lines = ["# Benchmark Summary", ""]
for ds in DATASETS:
    lines.append(f"**{ds}** best model: `{best_per[ds]}`")
OUT.joinpath("summary.md").write_text("\n".join(lines))

# ---------- CHECKS ----------
checks = []
checks.append(f"1. leaderboard rows={len(df)} (expected 28)")
checks.append(f"2. california RMSE={df[(df.dataset=='california')&(df.metric=='RMSE')].mean.iloc[0]:.3f} (<0.56)")
checks.append(f"   breast_cancer acc={df[(df.dataset=='breast_cancer')&(df.metric=='accuracy')].mean.iloc[0]:.3f} (>=0.95)")
checks.append(f"   digits acc={df[(df.dataset=='digits')&(df.metric=='accuracy')].mean.iloc[0]:.3f} (>=0.97)")
checks.append(f"   wine acc={df[(df.dataset=='wine')&(df.metric=='accuracy')].mean.iloc[0]:.3f} (>=0.95)")
checks.append(f"3. report.json valid={OUT.joinpath('report.json').exists()}")
checks.append(f"4. reproducibility diff ok={rep_ok}")
checks.append(f"5. ranks.png size={OUT.joinpath('ranks.png').stat().st_size} (>5120 bytes)")
checks.append(f"6. total_seconds={report['total_seconds']:.1f} (<=900)")
checks.append(f"7. stacking internal CV used (by design)")
checks.append(f"8. all models beat baseline={all(((df[(df.dataset==ds)&(df.metric=='RMSE')].mean.iloc[i] < baselines[ds]) if df[(df.dataset==ds)&(df.metric=='RMSE')].shape[0]>0 else (df[(df.dataset==ds)&(df.metric=='accuracy')].mean.iloc[i] > baselines[ds]) ) for ds in DATASETS for i in range(7))}")

print("\nCHECKS")
for i,ch in enumerate(checks,1):
    print(f"{i}. {ch}")

# ---------- RESULT ----------
if (len(df)==28 and
    df[(df.dataset=='california')&(df.metric=='RMSE')].mean.iloc[0] < 0.56 and
    df[(df.dataset=='breast_cancer')&(df.metric=='accuracy')].mean.iloc[0] >= 0.95 and
    df[(df.dataset=='digits')&(df.metric=='accuracy')].mean.iloc[0] >= 0.97 and
    df[(df.dataset=='wine')&(df.metric=='accuracy')].mean.iloc[0] >= 0.95 and
    rep_ok and
    OUT.joinpath('ranks.png').stat().st_size > 5120 and
    report['total_seconds'] <= 900):
    print("\nRESULT: PASS")
else:
    print("\nRESULT: FAIL")
