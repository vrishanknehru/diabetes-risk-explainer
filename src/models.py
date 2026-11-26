"""Model pipelines and their hyperparameter search spaces."""
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src import config

# Ordered from simplest to most complex; used to break near-ties.
SIMPLICITY_ORDER = [
    "Logistic Regression", "Naive Bayes", "Decision Tree", "K-Nearest Neighbours",
    "SVM (RBF)", "Random Forest", "Gradient Boosting", "XGBoost",
]


def make_imputer(kind: str):
    if kind == "median":
        return SimpleImputer(strategy="median")
    if kind == "knn":
        return KNNImputer(n_neighbors=7)
    if kind == "iterative":
        return IterativeImputer(max_iter=20, random_state=config.SEED)
    raise ValueError(kind)


def make_pipeline(model, imputer: str = "median") -> Pipeline:
    # KNN imputation measures distances, so it needs features on a common scale first.
    steps = [("impute", make_imputer(imputer)), ("scale", StandardScaler())]
    if imputer == "knn":
        steps.reverse()
    return Pipeline(steps + [("model", model)])


def search_spaces() -> dict:
    """name -> (estimator, parameter distributions, number of random settings to try)."""
    seed = config.SEED
    weights = [None, "balanced"]
    return {
        "Dummy (majority class)": (DummyClassifier(strategy="prior"), {}, 1),
        "Logistic Regression": (
            LogisticRegression(max_iter=5000),
            {"model__C": loguniform(1e-3, 1e2), "model__class_weight": weights}, 40),
        "Naive Bayes": (
            GaussianNB(), {"model__var_smoothing": loguniform(1e-10, 1e-1)}, 25),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=seed),
            {"model__max_depth": randint(2, 9), "model__min_samples_leaf": randint(5, 60),
             "model__criterion": ["gini", "entropy"], "model__class_weight": weights}, 60),
        "K-Nearest Neighbours": (
            KNeighborsClassifier(),
            {"model__n_neighbors": randint(5, 61), "model__weights": ["uniform", "distance"],
             "model__p": [1, 2]}, 50),
        "SVM (RBF)": (
            SVC(kernel="rbf"),
            {"model__C": loguniform(1e-2, 1e2), "model__gamma": loguniform(1e-4, 1),
             "model__class_weight": weights}, 50),
        "Random Forest": (
            RandomForestClassifier(random_state=seed),
            {"model__n_estimators": randint(150, 500), "model__max_depth": randint(3, 12),
             "model__min_samples_leaf": randint(2, 25),
             "model__max_features": ["sqrt", "log2", None], "model__class_weight": weights}, 30),
        "Gradient Boosting": (
            HistGradientBoostingClassifier(random_state=seed, early_stopping=False),
            {"model__learning_rate": loguniform(5e-3, 2e-1), "model__max_iter": randint(50, 300),
             "model__max_depth": randint(2, 6), "model__min_samples_leaf": randint(10, 60),
             "model__l2_regularization": loguniform(1e-3, 10), "model__class_weight": weights}, 40),
        "XGBoost": (
            XGBClassifier(random_state=seed, n_jobs=1, eval_metric="logloss"),
            {"model__n_estimators": randint(50, 350), "model__max_depth": randint(2, 6),
             "model__learning_rate": loguniform(5e-3, 2e-1), "model__subsample": uniform(0.6, 0.4),
             "model__colsample_bytree": uniform(0.6, 0.4), "model__min_child_weight": randint(1, 12),
             "model__reg_lambda": loguniform(1e-2, 20), "model__scale_pos_weight": [1.0, 1.87]}, 50),
    }
