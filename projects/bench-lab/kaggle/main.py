import time, json, sys, warnings, pathlib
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
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.metrics import mean_squared_error, accuracy_score
from scipy.stats import randint, uniform, friedmanchisquare, rankdata
warnings.filterwarnings("ignore")

OUT = pathlib.Path("/kaggle/working")
SEED = 42
np.random.seed(SEED)
DATASETS = ["wine", "breast_cancer", "digits", "california"]
MODELS = ["Linear", "KNN", "SVM", "RF", "HGB", "MLP", "Stacking"]
TUNABLE = {"KNN", "SVM", "RF", "HGB", "MLP"}

PARAMS = {
    "KNN": {"est__n_neighbors": randint(1, 31)},
    "SVM": {"est__C": uniform(0.1, 10), "est__gamma": uniform(0.001, 0.1)},
    "RF": {"n_estimators": randint(50, 151), "max_depth": randint(3, 21)},
    "HGB": {"learning_rate": uniform(0.01, 0.3), "max_iter": randint(50, 151)},
    "MLP": {"est__hidden_layer_sizes": [(50,), (100,), (50, 50)],
            "est__alpha": uniform(1
