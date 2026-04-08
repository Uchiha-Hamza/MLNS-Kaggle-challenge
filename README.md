# Kaggle Actor Co-occurence Link Prediction

This repository contains implementations of several graph-based machine learning models for link prediction on the Kaggle challenge dataset.
## Project Structure

```
├── code/
│   ├── seal_model.py           # SEAL (Subgraph Enhanced Link Prediction) model
│   ├── srw_model.py            # Supervised Random Walk model
│   ├── bootstrap_model.py      # Bootstrap ensemble of HistGradientBoosting models
│   ├── ensemble_model.py       # Ensemble combiner for multiple model predictions
│   ├── data_loader.py          # Data loading utilities
│   ├── features.py             # Feature engineering functions
│   ├── experiments.py          # Experiment configuration and batch running
│   ├── models.py               # Traditional ML models (Random Forest, SVM, etc.)
│   └── ...
├── experiment_outputs/
│   ├── submissions/            # Generated submission files
│   └── score_dumps/            # Cross-validation scores for ensembling
├── node_information.csv        # Node features
├── train.txt                   # Training edges with labels
├── test.txt                    # Test edges for prediction
└── README.md                   # This file
```

## Prerequisites

- Python 3.8+
- PyTorch (with CUDA support for GPU acceleration)
- PyTorch Geometric
- NetworkX
- scikit-learn
- pandas, numpy
- tqdm

Install dependencies:
```bash
pip install torch torchvision torchaudio
pip install torch-geometric
pip install networkx scikit-learn pandas numpy tqdm matplotlib scipy
```

## Running Individual Models

### 1. SEAL Model (Graph Neural Network)

The SEAL model uses subgraph extraction with Double Radius Node Labeling (DRNL) and GraphSAGE convolutional layers.

**Command:**
```bash
cd code
python seal_model.py --epochs 15 --batch_size 32 --pca_components 32 --hidden_channels 128 --dropout 0.3
```

**Parameters:**
- `--epochs`: Number of training epochs (default: 15)
- `--batch_size`: Batch size for training/inference (default: 32)
- `--pca_components`: Number of PCA components for node feature compression (default: 32)
- `--hidden_channels`: Hidden layer size in GNN (default: 128)
- `--dropout`: Dropout rate (default: 0.3)

**Output:** `../experiment_outputs/submissions/submission_seal_epochs_15_pca_32.csv`

### 2. Supervised Random Walk (SRW) Model

The SRW model learns edge transition probabilities based on graph features and uses Personalized PageRank for scoring.

**Command:**
```bash
cd code
python srw_model.py
```

**Output:** `../experiment_outputs/submissions/srw_proba.csv`


### 3. Bootstrap Ensemble Model

This model trains 100 HistGradientBoosting classifiers on randomly subsampled graphs to create diverse predictions.

**Command:**
```bash
cd code
python bootstrap_model.py
```

**Output:** `../experiment_outputs/submissions/submission_stacked_100_models.csv`

## Ensembling Models

To combine predictions from multiple models, use the ensemble script:

**Basic equal-weight ensemble:**
```bash
cd code
python ensemble_model.py \
  --models ../experiment_outputs/submissions/submission_seal_epochs_15_pca_32.csv \
           ../experiment_outputs/submissions/srw_proba.csv \
           ../experiment_outputs/submissions/submission_stacked_100_models.csv
```

**Custom weighted ensemble:**
```bash
cd code
python ensemble_model.py \
  --models ../experiment_outputs/submissions/submission_seal_epochs_15_pca_32.csv \
           ../experiment_outputs/submissions/srw_proba.csv \
           ../experiment_outputs/submissions/submission_stacked_100_models.csv \
  --weights 0.4 0.3 0.3
```


**Output:** `../experiment_outputs/submissions/ensemble_{model_names}_{weights}.csv`


## Feature Engineering

The codebase includes comprehensive feature engineering:

- **Graph Basic**: Degree-based features
- **Graph Centrality**: PageRank, Katz centrality, clustering coefficient
- **Graph Structural**: Common neighbors, Adamic-Adar, Resource Allocation
- **Hybrid**: Combines graph features with text features from node_information.csv

Features are computed in `features.py` and used across different models.
