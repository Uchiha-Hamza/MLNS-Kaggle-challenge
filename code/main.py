import argparse

from data_loader import load_competition_data
from experiments import build_experiment_suite, resolve_experiments, run_batch_experiments


def parse_args():
    parser = argparse.ArgumentParser(
        description="Batch experiment runner for the Kaggle Graph ML challenge."
    )
    parser.add_argument(
        "--base-path",
        default="..",
        help="Base directory containing train.txt, test.txt, and node_information.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="../experiment_outputs",
        help="Directory where submissions and experiment summaries will be written",
    )
    parser.add_argument(
        "--suite",
        default="extended",
        choices=["quick", "extended", "full", "kaggle_best"],
        help="Predefined experiment suite size",
    )
    parser.add_argument(
        "--experiments",
        default="",
        help="Comma-separated experiment names to run instead of the full suite",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Number of folds for leakage-aware cross-validation",
    )
    parser.add_argument(
        "--submission-column",
        default="Predicted",
        help="Submission column name expected by Kaggle",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed used across models and CV",
    )
    parser.add_argument(
        "--list-experiments",
        action="store_true",
        help="Print experiment names for the selected suite and exit",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    selected_names = [name.strip() for name in args.experiments.split(",") if name.strip()]

    if args.list_experiments:
        for experiment in build_experiment_suite(args.suite, cv_folds=args.cv_folds):
            print(experiment.name)
        return

    print("### Kaggle Graph ML Challenge - Batch Experiment Runner ###\n")
    print("Loading competition data...")
    data_bundle = load_competition_data(args.base_path)
    print(
        f"Loaded {len(data_bundle['train_edges'])} training pairs, "
        f"{len(data_bundle['test_edges'])} test pairs, "
        f"and {len(data_bundle['node_features'])} nodes."
    )

    experiments = resolve_experiments(
        suite_name=args.suite,
        cv_folds=args.cv_folds,
        selected_names=selected_names,
    )
    print(f"Prepared {len(experiments)} experiment(s).")

    results = run_batch_experiments(
        experiments=experiments,
        data_bundle=data_bundle,
        output_dir=args.output_dir,
        submission_column=args.submission_column,
        random_state=args.random_state,
    )

    if args.suite == "kaggle_best":
        from gnn import train_gnn, prepare_pyg_data
        from data_loader import build_training_graph
        import pandas as pd
        from pathlib import Path
        import numpy as np

        print("\n--- Running Advanced GNN (GraphSAGE) ---")
        G = build_training_graph(data_bundle["train_edges"], data_bundle["train_labels"].tolist())
        pyg_data = prepare_pyg_data(
            G, 
            data_bundle["node_features"], 
            data_bundle["train_edges"], 
            data_bundle["train_labels"].tolist(), 
            data_bundle["test_edges"]
        )
        
        gnn_auc, gnn_test_preds, gnn_test_probs = train_gnn(pyg_data, epochs=150)
        print(f"GNN Training Finished. Final Train AUC: {gnn_auc:.4f}")

        stacking_dump_path = Path(args.output_dir) / "score_dumps" / "kaggle_best_stacking__scores.csv"
        df_stacking = pd.read_csv(stacking_dump_path)
        stack_probs = df_stacking["Score"].values

        print("\n--- Blending Stacking Ensemble & GraphSAGE ---")
        blend_probs = 0.6 * stack_probs + 0.4 * gnn_test_probs
        blend_preds = (blend_probs > 0.5).astype(int)

        blend_submission_path = Path(args.output_dir) / "submissions" / "kaggle_final_blend.csv"
        df_blend = pd.DataFrame({
            "ID": np.arange(len(blend_preds)),
            args.submission_column: blend_preds
        })
        df_blend.to_csv(blend_submission_path, index=False)
        print(f"Blended submission exported to {blend_submission_path}")
        print(f"Final blended positive rate: {blend_preds.mean():.4f}")

    print("\nTop 5 experiments by OOF accuracy:")
    for result in results[:5]:
        print(
            f"  - {result['experiment']}: "
            f"acc={result['oof_accuracy_best_threshold']:.4f}, "
            f"auc={result['oof_auc_best_threshold']:.4f}, "
            f"threshold={result['best_threshold']:.2f}"
        )


if __name__ == "__main__":
    main()
