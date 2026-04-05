import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from data_loader import build_training_graph
from features import extract_all_features, prepare_feature_cache
from models import (
    XGBOOST_AVAILABLE,
    create_model,
    predict_scores,
    score_predictions,
    tune_threshold,
)


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    feature_preset: str
    model_name: str
    cv_folds: int = 5


def build_experiment_suite(suite_name="extended", cv_folds=5):
    quick_features = [
        "graph_basic",
        "graph_structural",
        "text_compact",
        "hybrid_basic_text",
        "hybrid_structural_text",
    ]
    quick_models = ["logreg", "random_forest", "extra_trees"]

    extended_features = quick_features + [
        "graph_centrality",
        "text_full",
        "hybrid_centrality_text",
        "hybrid_structural_fulltext",
    ]
    extended_models = ["logreg", "random_forest", "extra_trees", "hist_gb"]

    full_features = extended_features + ["hybrid_centrality_fulltext"]
    full_models = extended_models + ["linear_svm"]
    if XGBOOST_AVAILABLE:
        full_models.append("xgboost")

    if suite_name == "quick":
        selected_features = quick_features
        selected_models = quick_models
    elif suite_name == "extended":
        selected_features = extended_features
        selected_models = extended_models
    elif suite_name == "full":
        selected_features = full_features
        selected_models = full_models
    elif suite_name == "kaggle_best":
        return [
            ExperimentConfig(
                name="kaggle_best_stacking",
                feature_preset="hybrid_kaggle_best",
                model_name="stacking_ensemble",
                cv_folds=cv_folds,
            )
        ]
    else:
        raise ValueError("Unknown suite. Use 'quick', 'extended', 'full', or 'kaggle_best'.")

    experiments = []
    for feature_preset in selected_features:
        for model_name in selected_models:
            experiments.append(
                ExperimentConfig(
                    name=f"{feature_preset}__{model_name}",
                    feature_preset=feature_preset,
                    model_name=model_name,
                    cv_folds=cv_folds,
                )
            )

    return experiments


def resolve_experiments(suite_name="extended", cv_folds=5, selected_names=None):
    experiments = build_experiment_suite(suite_name=suite_name, cv_folds=cv_folds)
    if not selected_names:
        return experiments

    selected = set(selected_names)
    filtered = [experiment for experiment in experiments if experiment.name in selected]
    missing = sorted(selected - {experiment.name for experiment in filtered})
    if missing:
        raise ValueError(f"Unknown experiment names: {', '.join(missing)}")
    return filtered


def _write_submission(predictions, output_path, submission_column="Predicted"):
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ID", submission_column])
        for idx, pred in enumerate(predictions):
            writer.writerow([idx, int(pred)])


def _write_score_dump(scores, predictions, output_path):
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ID", "Score", "Predicted"])
        for idx, (score, pred) in enumerate(zip(scores, predictions)):
            writer.writerow([idx, float(score), int(pred)])


def run_single_experiment(
    experiment,
    data_bundle,
    output_dir,
    submission_column="Predicted",
    random_state=42,
):
    train_edges = np.asarray(data_bundle["train_edges"], dtype=np.int32)
    train_labels = np.asarray(data_bundle["train_labels"], dtype=np.int32)
    test_edges = data_bundle["test_edges"]
    node_features = data_bundle["node_features"]
    all_nodes = data_bundle["all_nodes"]

    splitter = StratifiedKFold(
        n_splits=experiment.cv_folds,
        shuffle=True,
        random_state=random_state,
    )

    oof_scores = np.zeros(len(train_labels), dtype=np.float32)
    fold_metrics = []

    for fold_id, (fit_idx, valid_idx) in enumerate(splitter.split(train_edges, train_labels), start=1):
        fold_train_edges = [tuple(edge) for edge in train_edges[fit_idx]]
        fold_train_labels = train_labels[fit_idx].tolist()
        fold_valid_edges = [tuple(edge) for edge in train_edges[valid_idx]]
        fold_valid_labels = train_labels[valid_idx]

        G_fold = build_training_graph(
            fold_train_edges,
            fold_train_labels,
            all_nodes=all_nodes,
        )
        graph_cache = prepare_feature_cache(G_fold, node_features, experiment.feature_preset)

        X_fold_train = extract_all_features(
            G_fold,
            node_features,
            fold_train_edges,
            preset_name=experiment.feature_preset,
            cache=graph_cache,
        )
        X_fold_valid = extract_all_features(
            G_fold,
            node_features,
            fold_valid_edges,
            preset_name=experiment.feature_preset,
            cache=graph_cache,
        )

        model = create_model(experiment.model_name, random_state=random_state + fold_id)
        model.fit(X_fold_train, fold_train_labels)
        fold_scores = predict_scores(model, X_fold_valid)
        oof_scores[valid_idx] = fold_scores

        metrics_05 = score_predictions(fold_valid_labels, fold_scores, threshold=0.5)
        fold_metrics.append(metrics_05)

    threshold_05_metrics = score_predictions(train_labels, oof_scores, threshold=0.5)
    best_threshold, best_accuracy = tune_threshold(train_labels, oof_scores)
    best_threshold_metrics = score_predictions(train_labels, oof_scores, threshold=best_threshold)

    G_full = build_training_graph(
        data_bundle["train_edges"],
        train_labels.tolist(),
        all_nodes=all_nodes,
    )
    full_cache = prepare_feature_cache(G_full, node_features, experiment.feature_preset)
    X_full_train = extract_all_features(
        G_full,
        node_features,
        data_bundle["train_edges"],
        preset_name=experiment.feature_preset,
        cache=full_cache,
    )
    X_test = extract_all_features(
        G_full,
        node_features,
        test_edges,
        preset_name=experiment.feature_preset,
        cache=full_cache,
    )

    final_model = create_model(experiment.model_name, random_state=random_state)
    final_model.fit(X_full_train, train_labels)
    test_scores = predict_scores(final_model, X_test)
    test_predictions = (test_scores >= best_threshold).astype(int)

    output_dir = Path(output_dir)
    submissions_dir = output_dir / "submissions"
    score_dumps_dir = output_dir / "score_dumps"
    submissions_dir.mkdir(parents=True, exist_ok=True)
    score_dumps_dir.mkdir(parents=True, exist_ok=True)

    submission_path = submissions_dir / f"{experiment.name}.csv"
    score_dump_path = score_dumps_dir / f"{experiment.name}__scores.csv"
    _write_submission(test_predictions, submission_path, submission_column=submission_column)
    _write_score_dump(test_scores, test_predictions, score_dump_path)

    result_row = {
        "experiment": experiment.name,
        "feature_preset": experiment.feature_preset,
        "model_name": experiment.model_name,
        "cv_folds": experiment.cv_folds,
        "feature_dim": int(X_full_train.shape[1]),
        "oof_auc_threshold_05": round(float(threshold_05_metrics["roc_auc"]), 6),
        "oof_accuracy_threshold_05": round(float(threshold_05_metrics["accuracy"]), 6),
        "oof_auc_best_threshold": round(float(best_threshold_metrics["roc_auc"]), 6),
        "oof_accuracy_best_threshold": round(float(best_accuracy), 6),
        "best_threshold": round(float(best_threshold), 4),
        "test_positive_rate": round(float(test_predictions.mean()), 6),
        "submission_path": str(submission_path),
        "score_dump_path": str(score_dump_path),
    }

    return result_row, fold_metrics


def run_batch_experiments(
    experiments,
    data_bundle,
    output_dir,
    submission_column="Predicted",
    random_state=42,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    for index, experiment in enumerate(experiments, start=1):
        print(
            f"[{index}/{len(experiments)}] Running {experiment.name} "
            f"(features={experiment.feature_preset}, model={experiment.model_name})"
        )
        result_row, _ = run_single_experiment(
            experiment,
            data_bundle=data_bundle,
            output_dir=output_dir,
            submission_column=submission_column,
            random_state=random_state,
        )
        all_results.append(result_row)
        print(
            f"    OOF acc(best threshold)={result_row['oof_accuracy_best_threshold']:.4f}, "
            f"AUC={result_row['oof_auc_best_threshold']:.4f}, "
            f"threshold={result_row['best_threshold']:.2f}"
        )

    results_path = output_dir / "experiment_results.csv"
    fieldnames = [
        "experiment",
        "feature_preset",
        "model_name",
        "cv_folds",
        "feature_dim",
        "oof_auc_threshold_05",
        "oof_accuracy_threshold_05",
        "oof_auc_best_threshold",
        "oof_accuracy_best_threshold",
        "best_threshold",
        "test_positive_rate",
        "submission_path",
        "score_dump_path",
    ]

    sorted_results = sorted(
        all_results,
        key=lambda row: (row["oof_accuracy_best_threshold"], row["oof_auc_best_threshold"]),
        reverse=True,
    )
    with results_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sorted_results)

    print(f"\nSaved experiment summary to {results_path}")
    return sorted_results
