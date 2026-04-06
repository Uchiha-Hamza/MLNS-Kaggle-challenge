import argparse
import copy
import random
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from data_loader import load_competition_data, build_training_graph
from features import extract_all_features, prepare_feature_cache


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
def get_hist_model(random_state: int = 42):
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_depth=6,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=1e-2,
        random_state=random_state,
    )


def get_xgb_model(random_state: int = 42):
    try:
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=800,
            max_depth=7,
            learning_rate=0.03,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_alpha=0.5,
            reg_lambda=2.0,
            objective="binary:logistic",
            eval_metric="auc",
            random_state=random_state,
            n_jobs=-1,
        )
    except ImportError:
        raise ImportError(
            "xgboost is required for this script. Please install it with: pip install xgboost"
        )


def get_mlp_model(random_state: int = 42):
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    return Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            batch_size=256,
            learning_rate_init=1e-3,
            max_iter=200,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=15,
            random_state=random_state,
        )),
    ])


def get_svm_model(random_state: int = 42):
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            C=1.0,
            kernel="rbf",
            gamma="scale",
            probability=True,
            random_state=random_state,
        )),
    ])


def get_model(model_type: str, random_state: int = 42):
    model_type = model_type.lower()

    if model_type == "xgb":
        return get_xgb_model(random_state)
    elif model_type == "hist":
        return get_hist_model(random_state)
    elif model_type == "mlp":
        return get_mlp_model(random_state)
    elif model_type == "svm":
        return get_svm_model(random_state)
    else:
        raise ValueError(
            f"Unknown model_type '{model_type}'. Use 'xgb', 'hist', 'mlp', or 'svm'."
        )


def build_node_id_maps(all_nodes: List[int]) -> Tuple[Dict[int, int], Dict[int, int]]:
    node_to_idx = {node_id: idx for idx, node_id in enumerate(all_nodes)}
    idx_to_node = {idx: node_id for idx, node_id in enumerate(all_nodes)}
    return node_to_idx, idx_to_node


def build_feature_matrix(
    all_nodes: List[int],
    node_features: Dict[int, np.ndarray],
) -> np.ndarray:
    feat_dim = len(next(iter(node_features.values())))
    X = np.zeros((len(all_nodes), feat_dim), dtype=np.float32)

    for i, node_id in enumerate(all_nodes):
        X[i] = node_features.get(node_id, np.zeros(feat_dim, dtype=np.float32))

    return X


def graph_to_edge_index(G, node_to_idx):
    edges = []
    for u, v in G.edges():
        ui = node_to_idx[u]
        vi = node_to_idx[v]
        edges.append((ui, vi))
        edges.append((vi, ui))

    if len(edges) == 0:
        return torch.empty((2, 0), dtype=torch.long)

    return torch.tensor(edges, dtype=torch.long).t().contiguous()


def pairs_to_index_tensor(
    pairs: List[Tuple[int, int]],
    node_to_idx: Dict[int, int],
) -> torch.Tensor:
    arr = np.asarray([(node_to_idx[u], node_to_idx[v]) for (u, v) in pairs], dtype=np.int64)
    return torch.from_numpy(arr).long().t().contiguous()





def cross_validate(
    base_path: str = "..",
    model_type: str = "xgb",
    n_splits: int = 5,
    seed: int = 42,
    feature_preset: str = "hybrid_kaggle_best",
):
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Feature preset: {feature_preset}")

    data = load_competition_data(base_path=base_path)
    pairs = data["train_edges"]
    y = data["train_labels"]
    node_features = data["node_features"]
    all_nodes = data["all_nodes"]

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    aucs = []
    aps = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(pairs, y), start=1):
        print(f"\n========== Fold {fold} ==========")

        train_pairs = [pairs[i] for i in train_idx]
        val_pairs = [pairs[i] for i in val_idx]
        y_train = y[train_idx]
        y_val = y[val_idx]

        G_train = build_training_graph(train_pairs, y_train, all_nodes=all_nodes)

        cache = prepare_feature_cache(G_train, node_features, feature_preset)

        X_train_base = extract_all_features(
            G_train, node_features, train_pairs, preset_name=feature_preset, cache=cache
        )
        X_val_base = extract_all_features(
            G_train, node_features, val_pairs, preset_name=feature_preset, cache=cache
        )


        X_train = X_train_base
        X_val = X_val_base
        clf = get_model(model_type, random_state=seed + fold)
        clf.fit(X_train, y_train)

        if hasattr(clf, "predict_proba"):
            val_scores = clf.predict_proba(X_val)[:, 1]
        else:
            val_scores = clf.decision_function(X_val)

        val_auc = roc_auc_score(y_val, val_scores)
        val_ap = average_precision_score(y_val, val_scores)

        aucs.append(val_auc)
        aps.append(val_ap)

        print(f"Fold {fold}: ROC-AUC={val_auc:.4f} | AP={val_ap:.4f}")

    print("\nCV summary")
    print(f"ROC-AUC: {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
    print(f"AP     : {np.mean(aps):.4f} ± {np.std(aps):.4f}")


def train_final_and_make_submission(
    base_path: str = "..",
    model_type: str = "xgb",
    seed: int = 42,
    feature_preset: str = "hybrid_kaggle_best",
    submission_title: str = "",
    threshold: float = 0.5,
):
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Feature preset: {feature_preset}")

    data = load_competition_data(base_path=base_path)
    train_pairs = data["train_edges"]
    y = data["train_labels"]
    test_pairs = data["test_edges"]
    node_features = data["node_features"]
    all_nodes = data["all_nodes"]

    fit_idx, val_idx = train_test_split(
        np.arange(len(train_pairs)),
        test_size=0.15,
        random_state=seed,
        stratify=y,
    )




    print("Building full training graph...")
    G_full = build_training_graph(train_pairs, y, all_nodes=all_nodes)

    print("Preparing full graph/text feature cache...")
    cache = prepare_feature_cache(G_full, node_features, feature_preset)



    print("Building hybrid train features...")
    X_train_base = extract_all_features(
        G_full, node_features, train_pairs, preset_name=feature_preset, cache=cache
    )

    X_train = X_train_base
    print("Training model...")
    clf = get_model(model_type, random_state=seed)
    clf.fit(X_train, y)

    print("Building hybrid test features...")
    X_test_base = extract_all_features(
        G_full, node_features, test_pairs, preset_name=feature_preset, cache=cache
    )

    X_test = X_test_base
    print("Predicting test set...")
    if hasattr(clf, "predict_proba"):
        test_proba = clf.predict_proba(X_test)[:, 1]
    else:
        test_proba = clf.decision_function(X_test)
    test_pred = (test_proba >= threshold).astype(int)

    proba_file = f"submission_{submission_title}_proba.csv"
    label_file = f"submission_{submission_title}.csv"

    df_proba = pd.DataFrame({
        "ID": np.arange(len(test_pairs)),
        "Predicted": test_proba,
    })
    df_proba.to_csv(proba_file, index=False)

    df_label = pd.DataFrame({
        "ID": np.arange(len(test_pairs)),
        "Predicted": test_pred,
    })
    df_label.to_csv(label_file, index=False)

    print(f"Saved probability submission to: {proba_file}")
    print(f"Saved hard-label submission to: {label_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="cv", choices=["cv", "submit"])
    parser.add_argument(
    "--model_type",
    type=str,
    default="xgb",
    choices=["xgb", "hist", "mlp", "svm"],
)
    parser.add_argument("--base_path", type=str, default="..")
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--feature_preset", type=str, default="hybrid_kaggle_best")

    parser.add_argument("--gcn_hidden_channels", type=int, default=256)
    parser.add_argument("--gcn_out_channels", type=int, default=128)
    parser.add_argument("--gcn_lr", type=float, default=1e-2)
    parser.add_argument("--gcn_weight_decay", type=float, default=1e-4)
    parser.add_argument("--gcn_epochs", type=int, default=120)
    parser.add_argument("--gcn_batch_size", type=int, default=2048)
    parser.add_argument("--gcn_patience", type=int, default=15)

    parser.add_argument("--submission_title", type=str, default="gcn_xgb_hybrid")
    parser.add_argument("--threshold", type=float, default=0.5)

    args = parser.parse_args()

    if args.mode == "cv":
        cross_validate(
            base_path=args.base_path,
            model_type=args.model_type,
            n_splits=args.n_splits,
            seed=args.seed,
            feature_preset=args.feature_preset
        )
    else:
        train_final_and_make_submission(
            base_path=args.base_path,
            model_type=args.model_type,
            seed=args.seed,
            feature_preset=args.feature_preset,
            submission_title=args.submission_title,
            threshold=args.threshold,
        )