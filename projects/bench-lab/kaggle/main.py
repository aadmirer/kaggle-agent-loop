import os, json, time, warnings, itertools
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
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
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, f1_score, log_loss
from sklearn.base import clone
from scipy.stats import friedmanchisquare, rankdata

warnings.filterwarnings('ignore')
SMOKE = os.getenv('SMOKE') == '1'
OUT = os.getenv('OUT_DIR', '/kaggle/working')
os.makedirs(OUT, exist_ok=True)
SEED = 42
np.random.seed(SEED)

def log(msg):
    print(f"[{time.time():.0f}] {msg}")

def load_data(name):
    if name == 'california':
        data = fetch_california_housing(as_frame=True)
        X, y = data.frame.drop(columns='MedHouseVal'), data.frame['MedHouseVal']
        if SMOKE:
            X = X.sample(200, random_state=SEED)
            y = y.loc[X.index]
        else:
            X = X.sample(8000, random_state=0)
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
        idx = np.random.RandomState(SEED).choice(len(X), 200, replace=False)
        X, y = X.iloc[idx], y.iloc[idx]
    return X, y, 'cls'

def get_models(task):
    models = {}
    if task == 'reg':
        models['Linear'] = Pipeline([('scaler', StandardScaler()),
                                     ('est', Ridge(random_state=SEED))])
        models['KNN'] = Pipeline([('scaler', StandardScaler()),
                                  ('est', KNeighborsRegressor())])
        models['SVM'] = Pipeline([('scaler', StandardScaler()),
                                  ('est', SVR())])
        models['RF'] = Pipeline([('est', RandomForestRegressor(random_state=SEED, n_jobs=1))])
        models['HGB'] = Pipeline([('est', HistGradientBoostingRegressor(random_state=SEED))])
        models['MLP'] = Pipeline([('scaler', StandardScaler()),
                                  ('est', MLPRegressor(random_state=SEED, max_iter=200))])
        base_estimators = [('lin', models['Linear']), ('knn', models['KNN']), ('rf', models['RF'])]
        models['Stacking'] = StackingRegressor(estimators=base_estimators,
                                               final_estimator=Ridge(),
                                               cv=3, passthrough=False, n_jobs=1)
    else:
        models['Linear'] = Pipeline([('scaler', StandardScaler()),
                                     ('est', LogisticRegression(max_iter=1000, random_state=SEED))])
        models['KNN'] = Pipeline([('scaler', StandardScaler()),
                                  ('est', KNeighborsClassifier())])
        models['SVM'] = Pipeline([('scaler', StandardScaler()),
                                  ('est', SVC(probability=True, random_state=SEED))])
        models['RF'] = Pipeline([('est', RandomForestClassifier(random_state=SEED, n_jobs=1))])
        models['HGB'] = Pipeline([('est', HistGradientBoostingClassifier(random_state=SEED))])
        models['MLP'] = Pipeline([('scaler', StandardScaler()),
                                  ('est', MLPClassifier(random_state=SEED, max_iter=200))])
        base_estimators = [('lin', models['Linear']), ('knn', models['KNN']), ('rf', models['RF'])]
        models['Stacking'] = StackingClassifier(estimators=base_estimators,
                                                final_estimator=LogisticRegression(max_iter=1000, random_state=SEED),
                                                cv=3, passthrough=False, n_jobs=1)
    return models

def param_grid(name, task):
    pref = 'est__'
    if task == 'reg':
        if name == 'KNN':
            return {pref+'n_neighbors':[3,5,7],
                    pref+'weights':['uniform','distance']}
        if name == 'SVM':
            return {pref+'C':[0.1,1,10],
                    pref+'gamma':['scale','auto']}
        if name == 'RF':
            return {pref+'n_estimators':[50,100],
                    pref+'max_depth':[None,10,20]}
        if name == 'HGB':
            return {pref+'max_iter':[100,200],
                    pref+'learning_rate':[0.05,0.1]}
        if name == 'MLP':
            return {pref+'hidden_layer_sizes':[(50,),(100,)],
                    pref+'alpha':[1e-4,1e-3]}
    else:
        if name == 'KNN':
            return {pref+'n_neighbors':[3,5,7],
                    pref+'weights':['uniform','distance']}
        if name == 'SVM':
            return {pref+'C':[0.1,1,10],
                    pref+'gamma':['scale','auto']}
        if name == 'RF':
            return {pref+'n_estimators':[50,100],
                    pref+'max_depth':[None,10,20]}
        if name == 'HGB':
            return {pref+'max_iter':[100,200],
                    pref+'learning_rate':[0.05,0.1]}
        if name == 'MLP':
            return {pref+'hidden_layer_sizes':[(50,),(100,)],
                    pref+'alpha':[1e-4,1e-3]}
    return {}

def outer_cv(task, y):
    if task == 'cls':
        cv = StratifiedKFold(n_splits=5 if not SMOKE else 1, shuffle=False)
    else:
        cv = KFold(n_splits=5 if not SMOKE else 1, shuffle=False)
    return cv.split(y)

def evaluate_one(X, y, task, name, est):
    scores = []
    secs = []
    for tr_idx, te_idx in outer_cv(task, y):
        Xtr, Xte = X.iloc[tr_idx], X.iloc[te_idx]
        ytr, yte = y.iloc[tr_idx], y.iloc[te_idx]
        start = time.time()
        if name in {'KNN','SVM','RF','HGB','MLP'}:
            search = RandomizedSearchCV(est, param_grid(name, task),
                                        n_iter=6 if not SMOKE else 1,
                                        cv=3, scoring='neg_mean_squared_error' if task=='reg' else 'accuracy',
                                        random_state=SEED, n_jobs=1)
            search.fit(Xtr, ytr)
            best = clone(search.best_estimator_)
        else:
            best = clone(est)
            best.fit(Xtr, ytr)
        secs.append(time.time() - start)
        if task == 'reg':
            pred = best.predict(Xte)
            scores.append(mean_squared_error(yte, pred, squared=False))  # RMSE
        else:
            pred = best.predict(Xte)
            scores.append(accuracy_score(yte, pred))
    return float(np.mean(scores)), float(np.std(scores)), float(np.sum(secs))

def baseline_one(X, y, task):
    if task == 'reg':
        dummy = DummyRegressor(strategy='mean')
    else:
        dummy = DummyClassifier(strategy='most_frequent')
    scores = []
    for tr_idx, te_idx in outer_cv(task, y):
        Xtr, Xte = X.iloc[tr_idx], X.iloc[te_idx]
        ytr, yte = y.iloc[tr_idx], y.iloc[te_idx]
        dummy.fit(Xtr, ytr)
        if task == 'reg':
            pred = dummy.predict(Xte)
            scores.append(mean_squared_error(yte, pred, squared=False))
        else:
            pred = dummy.predict(Xte)
            scores.append(accuracy_score(yte, pred))
    return float(np.mean(scores))

def main():
    T0 = time.time()
    datasets = ['wine','breast_cancer','digits','california']
    rows = []
    per_dataset = {}
    for ds in datasets:
        X, y, task = load_data(ds)
        base_metric = baseline_one(X, y, task)
        per_dataset[ds] = {'task': task, 'baseline': base_metric}
        models = get_models(task)
        for name, est in models.items():
            log(f"Eval {ds} {name}")
            mean, std, secs = evaluate_one(X, y, task, name, est)
            metric = 'RMSE' if task == 'reg' else 'Accuracy'
            rows.append({'dataset': ds, 'model': name, 'metric': metric,
                         'mean': mean, 'std': std, 'fit_seconds': secs})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'leaderboard.csv'), index=False)

    # mean ranks
    rank_dict = {}
    for ds in datasets:
        sub = df[df.dataset == ds]
        if per_dataset[ds]['task'] == 'reg':
            ranks = rankdata(sub['mean'], method='average')
        else:
            ranks = rankdata(-sub['mean'], method='average')
        rank_dict[ds] = ranks
    mean_ranks = {model: np.mean([rank_dict[ds][i] for i, m in enumerate(df[df.dataset==ds].model.unique()) if m==model])
                  for model in df.model.unique()}
    # Friedman test
    rank_arrays = [rank_dict[ds] for ds in datasets]
    fried_stat, fried_p = friedmanchisquare(*rank_arrays)

    # plot ranks
    plt.figure(figsize=(6,4))
    plt.bar(mean_ranks.keys(), mean_ranks.values())
    plt.ylabel('Mean Rank')
    plt.title('Model Mean Ranks')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'ranks.png'), dpi=150)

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

    # reproducibility check
    X_bc, y_bc, _ = load_data('breast_cancer')
    lin = get_models('cls')['Linear']
    rf = get_models('cls')['RF']
    def run_once(est):
        scores=[]
        for tr,te in outer_cv('cls', y_bc):
            e = clone(est)
            e.fit(X_bc.iloc[tr], y_bc.iloc[tr])
            scores.append(accuracy_score(y_bc.iloc[te], e.predict(X_bc.iloc[te])))
        return float(np.mean(scores))
    lin1, lin2 = run_once(lin), run_once(lin)
    rf1, rf2 = run_once(rf), run_once(rf)
    reproducible = (abs(lin1-lin2)<1e-9) and (abs(rf1-rf2)<1e-9)

    # models below baseline
    below = []
    for ds in datasets:
        base = per_dataset[ds]['baseline']
        sub = df[df.dataset==ds]
        if per_dataset[ds]['task']=='reg':
            worse = sub[sub['mean']>base]['model'].tolist()
        else:
            worse = sub[sub['mean']<base]['model'].tolist()
        below.extend(worse)

    total_seconds = time.time() - T0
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
