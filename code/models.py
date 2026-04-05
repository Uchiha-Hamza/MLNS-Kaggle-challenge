import numpy as np

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

try:
    import xgboost as xgb

    XGBOOST_AVAILABLE = True
except ImportError:
    xgb = None
    XGBOOST_AVAILABLE = False


MODEL_PRESETS = {
    "logreg": {
        "family": "linear",
        "description": "Standardized Logistic Regression",
    },
    "random_forest": {
        "family": "tree_ensemble",
        "description": "Random Forest with many trees",
    },
    "extra_trees": {
        "family": "tree_ensemble",
        "description": "Extra Trees for strong tabular baselines",
    },
    "hist_gb": {
        "family": "boosting",
        "description": "Histogram Gradient Boosting",
    },
    "linear_svm": {
        "family": "margin",
        "description": "Calibrated Linear SVM",
    },
    "stacking_ensemble": {
        "family": "ensemble",
        "description": "Stacking Classifier with LR Meta-model",
    },
}

if XGBOOST_AVAILABLE:
    MODEL_PRESETS["xgboost"] = {
        "family": "boosting",
        "description": "Regularized XGBoost",
    }


def list_model_presets():
    return sorted(MODEL_PRESETS.keys())


def create_model(model_name, random_state=42):
    if model_name == "logreg":
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=1.0,
                        class_weight="balanced",
                        max_iter=3000,
                        solver="liblinear",
                        random_state=random_state,
                    ),
                ),
            ]
        )

    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=500,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        )

    if model_name == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=700,
            max_depth=None,
            min_samples_leaf=1,
            max_features="sqrt",
            n_jobs=-1,
            random_state=random_state,
        )

    if model_name == "hist_gb":
        return HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_depth=6,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1e-2,
            random_state=random_state,
        )

    if model_name == "linear_svm":
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    CalibratedClassifierCV(
                        estimator=LinearSVC(
                            C=1.0,
                            dual="auto",
                            random_state=random_state,
                        ),
                        method="sigmoid",
                        cv=3,
                    ),
                ),
            ]
        )

    if model_name == "xgboost":
        if not XGBOOST_AVAILABLE:
            raise ImportError("xgboost is not installed in the active environment.")
        return xgb.XGBClassifier(
            n_estimators=450,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=3,
            reg_lambda=1.0,
            reg_alpha=0.0,
            random_state=random_state,
            eval_metric="logloss",
            n_jobs=-1,
        )

    if model_name == "stacking_ensemble":
        from sklearn.ensemble import StackingClassifier
        estimators = [
            ("hist_gb", create_model("hist_gb", random_state)),
            ("rf", create_model("random_forest", random_state)),
            ("et", create_model("extra_trees", random_state)),
        ]
        if XGBOOST_AVAILABLE:
            estimators.append(("xgb", create_model("xgboost", random_state)))
        
        return StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", random_state=random_state),
            cv=5,
            n_jobs=1
        )

    available = ", ".join(list_model_presets())
    raise ValueError(f"Unknown model '{model_name}'. Available: {available}")


def predict_scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict(X)


def score_predictions(y_true, scores, threshold=0.5):
    preds = (scores >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, scores),
        "accuracy": accuracy_score(y_true, preds),
        "positive_rate": float(preds.mean()),
    }


def tune_threshold(y_true, scores, num_thresholds=101):
    thresholds = np.linspace(0.0, 1.0, num_thresholds)
    best_threshold = 0.5
    best_accuracy = -1.0

    for threshold in thresholds:
        preds = (scores >= threshold).astype(int)
        acc = accuracy_score(y_true, preds)
        if acc > best_accuracy:
            best_accuracy = acc
            best_threshold = float(threshold)

    return best_threshold, best_accuracy
