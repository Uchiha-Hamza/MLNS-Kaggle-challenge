import numpy as np
import pandas as pd
from scipy.stats import rankdata, pearsonr
import argparse
import os


def load_predictions(path):
    """
    Load prediction probabilities from a CSV file.
    Supports both 'Predicted' and 'Predictions' column names.
    """
    df = pd.read_csv(path)
    col = "Predicted" if "Predicted" in df.columns else "Predictions"
    return df[col].values


def rank_normalize(scores):
    """
    Rank-normalize scores to [0,1] range.
    This helps combine predictions from different models.
    """
    return rankdata(scores) / len(scores)


def ensemble(paths, weights):
    """
    Ensemble multiple model predictions by weighted rank averaging.
    """
    assert len(paths) == len(weights), "Must provide one weight per model"
    assert abs(sum(weights) - 1.0) < 1e-6, "Weights must sum to 1"

    combined = np.zeros(len(load_predictions(paths[0])))
    for path, w in zip(paths, weights):
        scores    = load_predictions(path)
        combined += w * rank_normalize(scores)
    return combined


def print_correlations(paths, names):
    """
    Print pairwise rank correlations between model predictions.
    Useful for understanding model diversity.
    """
    print("\n Pairwise rank correlations ")
    all_scores = [rank_normalize(load_predictions(p)) for p in paths]
    for i in range(len(paths)):
        for j in range(i+1, len(paths)):
            r, _ = pearsonr(all_scores[i], all_scores[j])
            print(f"  {names[i]} vs {names[j]}: {r:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ensemble N models by rank averaging")
    parser.add_argument("--models", nargs="+", required=True,
                        help="Paths to model prediction CSV files")
    # ../experiment_outputs/submissions/submission_seal_epochs_15_pca_32.csv
    # ../experiment_outputs/submissions/stacked_100_models.csv
    # ../experiment_outputs/submissions/srw_proba.csv
    parser.add_argument("--weights", nargs="+", type=float, default=None,
                        help="Weights for each model (must sum to 1). "
                             "Defaults to equal weighting.")
    parser.add_argument("--output_dir",
                        default="../experiment_outputs/submissions/",
                        help="Directory to save ensemble output")
    parser.add_argument("--correlations", action="store_true",
                        help="Print pairwise rank correlations between models")
    args = parser.parse_args()

    # Default to equal weights if not specified
    n = len(args.models)
    weights = args.weights if args.weights is not None \
              else [1.0/n] * n

    if abs(sum(weights) - 1.0) > 1e-6:
        raise ValueError(f"Weights must sum to 1.0, got {sum(weights):.4f}")
    if len(weights) != n:
        raise ValueError(f"Got {n} models but {len(weights)} weights")

    # Extract model names from file paths
    names = [os.path.basename(p).replace(".csv", "") for p in args.models]

    if args.correlations:
        print_correlations(args.models, names)

    # Perform ensemble
    combined = ensemble(args.models, weights)

    # Create output filename based on model names and weights
    weight_str = "_".join([f"{n}_{int(w*100):03d}" for n, w in zip(names, weights)])
    fname      = os.path.join(args.output_dir, f"ensemble_{weight_str}.csv")
    os.makedirs(args.output_dir, exist_ok=True)

    # Save ensemble predictions
    pd.DataFrame({
        "ID":        np.arange(len(combined)),
        "Predicted": combined,
    }).to_csv(fname, index=False)

    print(f"\nModels:")
    for name, w in zip(names, weights):
        print(f"  {name:60s} weight={w:.2f}")
    print(f"\nSaved → {fname}")
    print(f"Score range: [{combined.min():.4f}, {combined.max():.4f}]")