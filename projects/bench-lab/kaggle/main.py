import os, json, time, numpy as np, pandas as pd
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
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SMOKE = os.getenv('SMOKE') == '1'
OUT = os.getenv('OUT_DIR', '/kaggle/working')
os.makedirs(OUT, exist_ok=True)
np.random.seed(42)

def log(msg):
    print(f"[{time.time():.0f}] {msg}")

def load_data(name):
    if name == 'california':
        data = fetch_california_housing(as_frame=True)
        X, y = data.frame.drop(columns='MedHouseVal'), data.frame['MedHouseVal']
        X = X.sample(8000, random_state=0) if not SMOKE else X.sample(300, random_state=0)
        y = y.loc[X.index]
        return X, y, 'reg'
    if name == 'breast_cancer':
        X, y = load_breast_cancer(return_X_y=True)
    elif name == 'digits':
        X, y = load_digits(return_X_y=True)
    elif name == 'wine':
        X, y = load_wine(return_X_y=True)
    else:
        raise ValueError
    X = pd.DataFrame(X)
    y = pd.Series(y)
    if SMOKE:
        X = X.sample(300, random_state=0)
        y = y.loc[X.index]
    return X, y, 'cls'

def get_models(task):
    if task == 'reg':
        return {
            'Linear': Pipeline([('sc', StandardScaler()), ('est', Ridge())]),
            'KNN': Pipeline([('sc', StandardScaler()), ('est', KNeighborsRegressor())]),
            'SVM': Pipeline([('sc', StandardScaler()), ('est', SVR())]),
            'RF': RandomForestRegressor(),
            'HGB': HistGradientBoostingRegressor(),
            'MLP': Pipeline([('sc', StandardScaler()), ('est', MLPRegressor(max_iter=200, early_stopping=True))]),
            'Stacking': StackingRegressor(estimators=[
                ('lin', Pipeline([('sc', StandardScaler()), ('est', Ridge())])),
                ('knn', Pipeline([('sc', StandardScaler()), ('est', KNeighborsRegressor())])),
                ('rf', RandomForestRegressor())
            ], final_estimator=Ridge())
        }
    else:
        return {
            'Linear': Pipeline([('sc', StandardScaler()), ('est', LogisticRegression(max_iter=1000, solver='lbfgs'))]),
            'KNN': Pipeline([('sc', StandardScaler()), ('est', KNeighborsClassifier())]),
            'SVM': Pipeline([('sc', StandardScaler()), ('est', SVC(probability=True))]),
            'RF': RandomForestClassifier(),
            'HGB': HistGradientBoostingClassifier(),
            'MLP': Pipeline([('sc', StandardScaler()), ('est', MLPClassifier(max_iter=200, early_stopping=True))]),
            'Stacking': StackingClassifier(estimators=[
                ('lin', Pipeline([('sc', StandardScaler()), ('est', LogisticRegression(max_iter=1000, solver='lbfgs'))])),
                ('knn', Pipeline([('sc', StandardScaler()), ('est', KNeighborsClassifier())])),
                ('rf', RandomForestClassifier())
            ], final_estimator=LogisticRegression(max_iter=1000, solver='lbfgs'))
        }

def param_grid(name, task):
    pref = 'est__'
    if task == 'reg':
        if name == 'KNN':
            return {f'{pref}n_neighbors':[3,5,7], f'{pref}weights':['uniform','distance']}
        if name == 'SVM':
            return {f'{pref}C':[0.1,1,10], f'{pref}gamma':['scale','auto']}
        if name == 'RF':
            return {f'{pref}n_estimators':[50,100], f'{pref}max_depth':[None,10,20]}
        if name == 'HGB':
            return {f'{pref}max_iter':[100,200], f'{pref}learning_rate':[0.05,0.1]}
        if name == 'MLP':
            return {f'{pref}hidden_layer_sizes':[(50,),(100,)], f'{pref}alpha':[1e-4,1e-3]}
    else:
        if name == 'KNN':
            return {f'{pref}n_neighbors':[3,5,7], f'{pref}weights':['uniform','distance']}
        if name == 'SVM':
            return {f'{pref}C':[0.1,1,10], f'{pref}gamma':['scale','auto']}
        if name == 'RF':
            return {f'{pref}n_estimators':[50,100], f'{pref}max_depth':[None,10,20]}
        if name == 'HGB':
            return {f'{pref}max_iter':[100,200], f'{pref}learning_rate':[0.05,0.1]}
        if name == 'MLP':
            return {f'{pref}hidden_layer_sizes':[(50,),(100,)], f'{pref}alpha':[1e-4,1e-3]}
    return {}

def outer_cv(task, y):
    n = 5 if not SMOKE else 1
    if task == 'cls':
        cv = StratifiedKFold(n_splits=n, shuffle=True, random_state=42)
    else:
        cv = KFold(n_splits=n, shuffle=True, random_state=42)
    return list(cv.split(np.zeros(len(y)), y))

def inner_cv(task):
    n = 3 if not SMOKE else 2
    if task == 'cls':
        return StratifiedKFold(n_splits=n, shuffle=True, random_state=42)
    else:
        return KFold(n_splits=n, shuffle=True, random_state=42)

def evaluate_one(X, y, task, name, est):
    splits = outer_cv(task, y)
    metric_vals, secs = [], []
    tuned = name in {'KNN','SVM','RF','HGB','MLP'}
    for tr, te in splits:
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ytr, yte = y.iloc[tr], y.iloc[te]
        start = time.time()
        if tuned:
            search = RandomizedSearchCV(
                est, param_grid(name, task), n_iter=6 if not SMOKE else 2,
                cv=inner_cv(task), random_state=42, n_jobs=1
            )
            search.fit(Xtr, ytr)
            model = search.best_estimator_
        else:
            model = est
            model.fit(Xtr, ytr)
        secs.append(time.time() - start)
        if task == 'reg':
            pred = model.predict(Xte)
            metric = mean_squared_error(yte, pred, squared=False)  # RMSE
        else:
            pred = model.predict(Xte)
            metric = accuracy_score(yte, pred)
        metric_vals.append(metric)
    return np.mean(metric_vals), np.std(metric_vals), sum(secs)

def baseline_one(X, y, task):
    splits = outer_cv(task, y)
    vals = []
    for tr, te in splits:
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ytr, yte = y.iloc[tr], y.iloc[te]
        if task == 'reg':
            model = DummyRegressor(strategy='mean')
            model.fit(Xtr, ytr)
            pred = model.predict(Xte)
            vals.append(mean_squared_error(yte, pred, squared=False))
        else:
            model = DummyClassifier(strategy='prior')
            model.fit(Xtr, ytr)
            pred = model.predict(Xte)
            vals.append(accuracy_score(yte, pred))
    return np.mean(vals)

def main():
    T0 = time.time()
    datasets = ['wine','breast_cancer','digits','california']
    rows = []
    per_dataset = {}
    for ds in datasets:
        X, y, task = load_data(ds)
        log(f"Loaded {ds} ({task})")
        base = baseline_one(X, y, task)
        per_dataset[ds] = {'baseline': base, 'task': task}
        models = get_models(task)
        for name, est in models.items():
            log(f"Eval {ds}-{name}")
            mean, std, secs = evaluate_one(X, y, task, name, est)
            metric = 'RMSE' if task == 'reg' else 'Accuracy'
            rows.append([ds, name, metric, mean, std, secs])
    df = pd.DataFrame(rows, columns=['dataset','model','metric','mean','std','fit_seconds'])
    df.to_csv(os.path.join(OUT,'leaderboard.csv'), index=False)

    # ranks
    ranks = {}
    for ds in datasets:
        sub = df[df.dataset==ds]
        if per_dataset[ds]['task']=='reg':
            r = rankdata(sub['mean'], method='average')
        else:
            r = rankdata(-sub['mean'], method='average')
        for m, rv in zip(sub['model'], r):
            ranks.setdefault(m, []).append(rv)
    mean_ranks = {m: float(np.mean(v)) for m, v in ranks.items()}
    fried_stat, fried_p = friedmanchisquare(*[ranks[m] for m in sorted(ranks)])
    plt.figure(figsize=(6,4))
    plt.bar(mean_ranks.keys(), mean_ranks.values())
    plt.ylabel('Mean Rank')
    plt.title('Model Mean Ranks')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT,'ranks.png'), dpi=150)

    # summary
    best_per = {}
    for ds in datasets:
        sub = df[df.dataset==ds]
        if per_dataset[ds]['task']=='reg':
            best = sub.loc[sub['mean'].idxmin(),'model']
        else:
            best = sub.loc[sub['mean'].idxmax(),'model']
        best_per[ds]=best
    with open(os.path.join(OUT,'summary.md'),'w') as f:
        for ds,b in best_per.items():
            f.write(f"- **{ds}**: {b}\n")

    # reproducibility
    X_bc, y_bc, _ = load_data('breast_cancer')
    lin = get_models('cls')['Linear']
    rf = get_models('cls')['RF']
    def run_once(est):
        scores=[]
        for tr,te in outer_cv('cls', y_bc):
            e = est if isinstance(est, Pipeline) else est
            e = clone(e)
            e.fit(X_bc.iloc[tr], y_bc.iloc[tr])
            scores.append(accuracy_score(y_bc.iloc[te], e.predict(X_bc.iloc[te])))
        return float(np.mean(scores))
    from sklearn.base import clone
    lin1, lin2 = run_once(lin), run_once(lin)
    rf1, rf2 = run_once(rf), run_once(rf)
    reproducible = (abs(lin1-lin2)<1e-9) and (abs(rf1-rf2)<1e-9)

    # models below baseline
    below=[]
    for ds in datasets:
        base=per_dataset[ds]['baseline']
        sub=df[df.dataset==ds]
        if per_dataset[ds]['task']=='reg':
            worse=sub[sub['mean']>base]['model'].tolist()
        else:
            worse=sub[sub['mean']<base]['model'].tolist()
        below.extend(worse)

    total_seconds = time.time()-T0
    report = {
        "datasets": {ds: {"baseline": per_dataset[ds]['baseline']} for ds in datasets},
        "mean_ranks": mean_ranks,
        "friedman_statistic": float(fried_stat),
        "friedman_pvalue": float(fried_p),
        "best_per_dataset": best_per,
        "total_seconds": total_seconds,
        "reproducible": reproducible,
        "models_below_baseline": below
    }
    with open(os.path.join(OUT,'report.json'),'w') as f:
        json.dump(report, f, indent=2)

    # CHECKS
    df_check = pd.read_csv(os.path.join(OUT,'leaderboard.csv'))
    with open(os.path.join(OUT,'report.json')) as f:
        rep_check = json.load(f)
    checks=[]
    checks.append(f"1. leaderboard rows={len(df_check)} (expected 28)")
    cal_rmse = df_check[(df_check.dataset=='california')&(df_check.metric=='RMSE')]['mean'].min()
    checks.append(f"2. california RMSE={cal_rmse:.3f}")
    bc_acc = df_check[(df_check.dataset=='breast_cancer')&(df_check.metric=='Accuracy')]['mean'].max()
    digs_acc = df_check[(df_check.dataset=='digits')&(df_check.metric=='Accuracy')]['mean'].max()
    wine_acc = df_check[(df_check.dataset=='wine')&(df_check.metric=='Accuracy')]['mean'].max()
    checks.append(f"3. breast_cancer acc={bc_acc:.3f}")
    checks.append(f"4. digits acc={digs_acc:.3f}")
    checks.append(f"5. wine acc={wine_acc:.3f}")
    checks.append(f"6. report keys={list(rep_check.keys())}")
    checks.append(f"7. reproducible={rep_check['reproducible']}")
    png_size = os.path.getsize(os.path.join(OUT,'ranks.png'))
    checks.append(f"8. ranks.png size={png_size} bytes")
    checks.append(f"9. TOTAL_SECONDS={rep_check['total_seconds']:.2f}")
    checks.append(f"10. models_below_baseline empty={len(rep_check['models_below_baseline'])==0}")

    print("CHECKS")
    for i,ch in enumerate(checks,1):
        print(f"{i}. {ch}")

    if SMOKE:
        print("RESULT: SMOKE-OK")
    else:
        pass_cond = (cal_rmse<0.56 and bc_acc>=0.95 and digs_acc>=0.97 and wine_acc>=0.95
                     and total_seconds<=1500 and len(below)==0)
        print("RESULT: PASS" if pass_cond else "RESULT: FAIL")

if __name__=="__main__":
    main()
