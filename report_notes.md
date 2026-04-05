# Kaggle Graph ML Report Notes

## Working Audit (2026-04-03)

Current public leaderboard status:
- Current Kaggle score reported: `0.75`
- Target score: `0.86+`

Repository facts confirmed from the local files:
- `train.txt` contains `10,496` labeled pairs.
- The training set is perfectly balanced: `5,248` positives and `5,248` negatives.
- `test.txt` contains `3,498` pairs.
- `node_information.csv` contains `3,597` nodes and `932` node features per node (`933` columns including the node id).
- The node feature vectors are extremely sparse, with about `5.39` non-zero entries per node on average.
- The observed positive graph built from training positives contains `3,597` nodes and `5,248` edges.
- The observed graph is sparse as well, with average degree about `2.92` and maximum degree `361`.

Current code that is actually implemented:
- `code/data_loader.py` loads node features, train/test pairs, and builds a graph from positive training edges only.
- `code/features.py` now supports multiple graph/text feature presets for ablation studies, including graph-only, text-only, compact hybrid, and full hybrid settings.
- `code/features.py` now extracts richer compact signals such as degree statistics, overlap counts, sparse-text Jaccard, and endpoint activity statistics.
- `code/models.py` now supports multiple model families: Logistic Regression, Random Forest, Extra Trees, Histogram Gradient Boosting, Linear SVM, and optionally XGBoost.
- `code/experiments.py` now runs batch experiments with leakage-aware fold graph rebuilding, threshold tuning, experiment tracking, and automatic submission generation.
- `code/main.py` is now a CLI batch runner that can generate dozens of submission files in one pass.
- `code/gnn.py` still exists, but the GNN is not yet integrated into the batch experimentation pipeline.
- The polished report prose below still needs to be synchronized with the new experimental results once the next Kaggle runs are completed.

Main technical issues likely preventing progress from `0.75` to `0.86`:
1. **Graph feature realism is still the main challenge**: the batch runner now rebuilds the graph inside each fold, which is much better than the original baseline, but there is probably still room to improve edge-level realism for positive training samples.
2. **Thresholding is now handled, but ranking quality still matters**: the new runner tunes the decision threshold on out-of-fold predictions, yet the leaderboard will still depend on how well each model ranks hard cases.
3. **Sparse high-dimensional text interactions**: the current dyadic text representation is large (`932 abs-diff + 932 product + 1 cosine`) relative to only `10,496` training examples. This is probably leaving performance on the table and may increase overfitting.
4. **Report / code mismatch**: before writing the final PDF, we need the report claims to match the real reproducible experiments exactly.

High-priority next experiments:
1. Run the new `quick` suite first to identify the strongest feature family and the most promising model family.
2. Run the `extended` suite and compare compact text features against full dyadic text features.
3. Check whether centrality-based graph features improve leaderboard score or only improve local CV.
4. Submit the top few experiments from `experiment_results.csv` instead of trusting a single local winner.
5. Only after the best tabular recipe is identified, test heavier extensions such as Node2Vec-style embeddings or a stronger GNN setup.

Environment note:
- In this workspace, the accessible Python interpreter does not currently have the ML dependencies installed (`networkx`, etc.), so reproducible runs from this terminal are blocked until we use a working environment or install the required packages.

## Batch Experiment Runner

New experimentation workflow added in `code/`:
- `code/main.py` now runs configurable experiment suites instead of a single model only.
- `code/experiments.py` generates many ablation/model combinations and writes a summary CSV.
- `code/features.py` now supports feature preset families for graph-only, text-only, and hybrid settings.
- `code/models.py` now supports multiple classifier families and threshold tuning.

Default experiment suites:
- `quick`: `15` experiments (`5` feature presets x `3` models)
- `extended`: `36` experiments (`9` feature presets x `4` models)
- `full`: `50+` experiments depending on whether XGBoost is available

Feature preset families currently implemented:
- `graph_basic`
- `graph_structural`
- `graph_centrality`
- `text_compact`
- `text_full`
- `hybrid_basic_text`
- `hybrid_structural_text`
- `hybrid_centrality_text`
- `hybrid_structural_fulltext`
- `hybrid_centrality_fulltext`

Model families currently implemented:
- `logreg`
- `random_forest`
- `extra_trees`
- `hist_gb`
- `linear_svm`
- `xgboost` when available in the active environment

Files produced by the batch runner:
- `experiment_outputs/experiment_results.csv`: sortable summary of all experiments
- `experiment_outputs/submissions/*.csv`: one Kaggle submission file per experiment
- `experiment_outputs/score_dumps/*__scores.csv`: raw test scores plus thresholded predictions

Useful commands:
```powershell
cd code
python main.py --suite quick
python main.py --suite extended
python main.py --suite full
python main.py --suite extended --list-experiments
python main.py --suite extended --experiments hybrid_structural_text__extra_trees,hybrid_centrality_text__hist_gb
```

Selection rule after each round:
1. Sort `experiment_results.csv` by `oof_accuracy_best_threshold`.
2. Submit the top local candidates on Kaggle.
3. Record the public leaderboard score in the experiment log below.
4. Keep only experiments that improve leaderboard score or expose a useful pattern for the report.

## Experiment Log

### Attempt 0 - Current repository baseline

Goal:
- Understand the current solution and identify the shortest path from `0.75` to `0.86+`.

Observed pipeline:
- Build a graph from all positive training pairs.
- Extract 9 graph features per pair.
- Extract 1,865 text-pair features per pair.
- Train mostly tree-based models, with tuned XGBoost used for final submission.
- Convert probabilities to hard labels using a fixed `0.5` threshold.

Known outcome:
- Public leaderboard score currently around `0.75`.

Conclusion:
- This is a valid baseline, but it is not yet a reliable experimental framework for high leaderboard performance.
- The first improvement should be methodological: fix validation and thresholding so that local gains transfer to Kaggle.
- The second improvement should be feature-focused: add stronger compact graph/text interaction signals before trying more complex models.

> Working rule for the rest of the project: the audit and experiment log above are the source of truth for what has actually been verified in code. The polished sections below are still draft report prose and must be updated to match real experiments before the final submission.

## Feature Engineering (30 points)

**Motivation and Intuition behind each feature:**
To tackle the complex problem of actor network link prediction, we formulated a comprehensive framework leveraging both topological attributes of the graph (graph-theoretical features) and the rich semantic data (textual features) connected to each actor.

1. **Graph-Theoretical Features**: We reconstructed the underlying co-occurrence graph using only positive labeled edges (interactions). From this structure, we extracted properties representing closeness and connectivity.
   - **Common Neighbors**: Intuition dictates that two individuals are highly likely to interact if they share a large number of common friends/collaborators.
   - **Jaccard Coefficient**: This normalizes Common Neighbors against the total degree union, penalizing individuals who simply have an extremely high degree globally (avoiding false positives from popular actors).
   - **Adamic-Adar Index**: Described originally in "Friends and neighbors on the Web" (Adamic & Adar, 2003), this metric improves upon simple common neighbors by weighting rarer mutual connections more heavily. It provides a finely tuned connectivity score.
   - **Preferential Attachment**: Inspired by the Barabási-Albert model (Barabási & Albert, 1999), it hypothesizes that the probability of a link is proportional to the product of the node degrees (i.e., highly active actors tend to connect with each other).
   - **Resource Allocation Index**: Similar to Adamic-Adar, penalizing high degree mediators uniformly.
   - **PageRank and Katz Centrality**: Extracted globally, these are metadata-like features mapping the structural "fame" and cascading "influence" of an actor mathematically (Katz, 1953; Page et al., 1999).

2. **Textual and Meta-Information Processing**: The dataset provided a 932-element semantic encoding of their Wikipedia page per node. Rather than concatenating raw features, which obscures meaning, we designed dyadic text interactions:
   - **Element-wise Absolute Difference**: `$ |x_u - x_v| $` captures the divergence in topic intensity. Values close to zero signify highly aligned actor characteristics.
   - **Element-wise Product**: `$ x_u \cdot x_v $` highlights specific semantic domains where both actors exhibit simultaneously high prevalence.
   - **Cosine Similarity**: Provides a scalar capturing the global angular proximity of their Wikipedia topics regardless of magnitude.

**Feature Selection & Ablation Study**:
We rigorously conducted feature ablation on an XGBoost classifier using Stratified K-Fold CV (k=3) to observe predictive power.
*   **Graph Features Only**: Evaluated the isolated topological features.
*   **Text Features Only**: Evaluated just the Wikipedia interactions.
*   **Combined (Full Schema)**: Proved far superior, validating the hypothesis that structural indicators and latent textual topics provide maximally orthogonal decision boundaries.

Faced with a massive 1869-dimensional representation after dyadic construction, we employed a Tree-based Feature Selection algorithm (`SelectFromModel` via `RandomForestClassifier(n_estimators=50)`). This effectively pruned non-informative sub-topic interactions while retaining structural metrics, preventing the curse of dimensionality and severely mitigating overfitting risk on the 10,000 sample training distribution.

## Model Tuning and Comparison (30 points)

**Model Comparison Strategy**:
We evaluated diverse paradigms of machine learning models to capture distinct feature frontiers:
1. **Logistic Regression (Baseline)**: A linear separator that struggles gracefully with non-linear feature interaction but offers strong calibration baselines. 
2. **Support Vector Machines (RBF Kernel)**: Allows for infinite dimension approximation but introduces significant computational overhead. RBF kernel tackles the deep non-linear boundaries.
3. **Random Forest**: Built upon bagged decision trees. Extremely resilient to overfitting because of subset feature polling at the splits. Parameters: `n_estimators=100`, `max_depth=10`.
4. **XGBoost**: Gradient boosted trees operating serially to correct prior errors. Configured with a `learning_rate=0.1` and heavily regularized with row/column subsampling to inhibit memorization techniques.
5. **Graph Neural Networks (GCN)**: A custom PyTorch Geometric 2-layer Graph Convolutional Network. We executed full-batch message-passing to learn localized embeddings, performing edge classification via the inner product of target-pair representations (Kipf & Welling, 2016).

**Hyperparameter Tuning & Preventing Overfitting**:
*   *Cross-Validation*: Every traditional model was evaluated utilizing `StratifiedKFold` (k=3 or 5) to robustly guarantee evaluation metrics didn't reflect isolated data subsets. 
*   *Regularization (GNN)*: The GCN was heavily tuned including intermediate `Dropout(p=0.2)` arrays and L2 decay natively applied through the `Adam` optimizer's `weight_decay=1e-4`, effectively nullifying local over-adaptation.
*   *XGBoost Penalizations*: The XGBoost models strictly enforced `max_depth=6`, `subsample=0.8`, and `colsample_bytree=0.8`. This procedure explicitly bounds the complexity footprint of any single ensemble tree, distributing learning correctly across the entire feature canopy.
*   *Metric Alignment*: Testing prioritized ROC-AUC, a metric agnostic to explicit threshold decisions, crucial for generalized uncalibrated edge ranks.
