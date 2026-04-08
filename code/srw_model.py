# srw_model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import networkx as nx

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from data_loader import load_competition_data, build_training_graph


# Config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

RESTART_PROB = 0.05
MAX_PPR_ITERS_TRAIN = 20
MAX_PPR_ITERS_SCORE = 25
LR = 1e-2
WEIGHT_DECAY = 1e-3
N_EPOCHS_CV = 20
N_EPOCHS_FINAL = 30
SOURCE_SAMPLE_SIZE_CV = 40
SOURCE_SAMPLE_SIZE_FINAL = 60
NEG_PER_POS = 5 #originally 5, reduced for faster runs
MARGIN = 0.05
RANDOM_STATE = 42


# Load data
data       = load_competition_data(base_path="..")
pairs      = list(data["train_edges"])
y          = np.asarray(data["train_labels"])
all_nodes  = list(data["all_nodes"])
test_pairs = list(data["test_edges"])

node_to_idx = {n: i for i, n in enumerate(all_nodes)}
N = len(all_nodes)


# Fold-specific graph / feature builder
class FoldGraphData:
    """
    Holds everything derived from the graph built ONLY from the positive
    training edges of the current fold.
    """
    def __init__(self, G, src_idx, dst_idx, edge_feats):
        self.G = G
        self.src_idx = src_idx
        self.dst_idx = dst_idx
        self.edge_feats = edge_feats
        self.feat_dim = edge_feats.shape[1]
        self.num_directed_edges = src_idx.shape[0]


def build_fold_graph_data(train_pairs, train_labels):
    """
    Build graph and edge features using ONLY positive training edges
    from the current fold.
    """
    # Graph from positive training edges only
    pos_train_pairs = [
        (u, v) for (u, v), label in zip(train_pairs, train_labels) if label == 1
    ]

    G = build_training_graph(pos_train_pairs, np.ones(len(pos_train_pairs)), all_nodes=all_nodes)

    # Graph statistics on fold graph only
    degrees = dict(G.degree())

    try:
        pr = nx.pagerank(G, alpha=0.85)
    except Exception:
        pr = {n: 0.0 for n in G.nodes()}

    try:
        katz = nx.katz_centrality(G, alpha=0.005, max_iter=1000)
    except Exception:
        katz = {n: 0.0 for n in G.nodes()}

    # Precompute neighbor sets for common-neighbor feature
    neighbor_sets = {n: set(G.neighbors(n)) for n in G.nodes()}

    # Build directed edge list from fold graph
    undirected_edges = list(G.edges())
    src_list = [node_to_idx[u] for u, v in undirected_edges]
    dst_list = [node_to_idx[v] for u, v in undirected_edges]

    # Add both directions
    src_all = src_list + dst_list
    dst_all = dst_list + src_list

    src_idx = torch.tensor(src_all, dtype=torch.long, device=device)
    dst_idx = torch.tensor(dst_all, dtype=torch.long, device=device)

    # Edge features x_uv for edges present in the fold graph
    def make_edge_features(u_idx_list, v_idx_list):
        du = torch.tensor(
            [degrees.get(all_nodes[i], 0) for i in u_idx_list],
            dtype=torch.float32, device=device
        )
        dv = torch.tensor(
            [degrees.get(all_nodes[i], 0) for i in v_idx_list],
            dtype=torch.float32, device=device
        )
        pru = torch.tensor(
            [pr.get(all_nodes[i], 0.0) for i in u_idx_list],
            dtype=torch.float32, device=device
        )
        prv = torch.tensor(
            [pr.get(all_nodes[i], 0.0) for i in v_idx_list],
            dtype=torch.float32, device=device
        )
        ku = torch.tensor(
            [katz.get(all_nodes[i], 0.0) for i in u_idx_list],
            dtype=torch.float32, device=device
        )
        kv = torch.tensor(
            [katz.get(all_nodes[i], 0.0) for i in v_idx_list],
            dtype=torch.float32, device=device
        )

        cn = torch.tensor(
            [
                len(neighbor_sets.get(all_nodes[i], set()) & neighbor_sets.get(all_nodes[j], set()))
                for i, j in zip(u_idx_list, v_idx_list)
            ],
            dtype=torch.float32, device=device
        )

        ratio = torch.minimum(du, dv) / (torch.maximum(du, dv) + 1e-8)

        feats = torch.stack(
            [
                torch.log1p(du),
                torch.log1p(dv),
                torch.log1p(torch.maximum(du, dv)),
                torch.log1p(torch.minimum(du, dv)),
                pru,
                prv,
                torch.maximum(pru, prv),
                ku,
                kv,
                torch.maximum(ku, kv),
                cn,
                ratio,
            ],
            dim=1,
        )
        return feats

    edge_feats = make_edge_features(src_all, dst_all)

    print(
        f"Fold graph: {G.number_of_nodes()} nodes, "
        f"{G.number_of_edges()} undirected edges, "
        f"{src_idx.numel()} directed edges, "
        f"feat_dim={edge_feats.shape[1]}"
    )

    return FoldGraphData(G, src_idx, dst_idx, edge_feats)


# SRW model
class SRWModel(nn.Module):
    """
    Supervised Random Walk model:
        alpha_uv = exp(-beta^T x_uv)
        Q_uv     = alpha_uv / sum_w alpha_uw
    """
    def __init__(self, feat_dim, fold_data: FoldGraphData):
        super().__init__()
        self.beta = nn.Parameter(torch.zeros(feat_dim))
        self.fold_data = fold_data

    def edge_strengths(self):
        # (E,)
        return torch.exp(-(self.fold_data.edge_feats @ self.beta))

    def transition_weights(self):
        """
        Returns normalized transition weights per directed edge:
            q_uv = alpha_uv / sum_w alpha_uw
        aligned with fold_data.src_idx -> fold_data.dst_idx.
        """
        strengths = self.edge_strengths()
        row_sums = torch.zeros(N, device=device)
        row_sums.scatter_add_(0, self.fold_data.src_idx, strengths)
        row_sums = row_sums.clamp(min=1e-8)
        q = strengths / row_sums[self.fold_data.src_idx]
        return q

    def ppr_scores(self, source_idx, restart_prob=RESTART_PROB, max_iter=MAX_PPR_ITERS_TRAIN):
        """
        Personalized PageRank from one source:
            p_{t+1} = (1-c) Q^T p_t + c e_s
        """
        q = self.transition_weights()

        p = torch.zeros(N, device=device)
        p[source_idx] = 1.0

        for _ in range(max_iter):
            new_p = torch.zeros(N, device=device)
            new_p.scatter_add_(
                0,
                self.fold_data.dst_idx,
                q * p[self.fold_data.src_idx]
            )
            new_p = (1.0 - restart_prob) * new_p
            new_p[source_idx] += restart_prob
            p = new_p

        return p

    def forward(self, src, pos_dst, neg_dst, margin=MARGIN, restart_prob=RESTART_PROB):
        """
        Margin ranking loss:
            mean max(0, margin + p_neg - p_pos)^2
        """
        p = self.ppr_scores(src, restart_prob=restart_prob)

        pos_scores = p[pos_dst]   # shape (n_pos,)
        neg_scores = p[neg_dst]   # shape (n_neg,)

        diff = margin + neg_scores.unsqueeze(0) - pos_scores.unsqueeze(1)
        loss = F.relu(diff).pow(2).mean()
        return loss


# Negative sampling for training
def build_source_maps(train_pairs, train_labels):
    """
    Build:
      - src_to_pos: for each source, list of positive destinations from current fold
      - src_to_neg_labeled: labeled negatives from current fold
    We keep both directions because the graph is undirected.
    """
    src_to_pos = {}
    src_to_neg_labeled = {}

    for (u, v), label in zip(train_pairs, train_labels):
        ui = node_to_idx.get(u)
        vi = node_to_idx.get(v)
        if ui is None or vi is None:
            continue

        if label == 1:
            src_to_pos.setdefault(ui, []).append(vi)
            src_to_pos.setdefault(vi, []).append(ui)
        else:
            src_to_neg_labeled.setdefault(ui, []).append(vi)
            src_to_neg_labeled.setdefault(vi, []).append(ui)

    return src_to_pos, src_to_neg_labeled


def sample_negatives_for_source(src_i, pos_list, G, src_to_neg_labeled, max_neg_per_pos=NEG_PER_POS):
    """
    Prefer labeled negatives attached to this source.
    If not enough, augment with graph-based negatives (2-hop non-neighbors).
    """
    target_num = max_neg_per_pos * max(1, len(pos_list))
    negs = []

    # 1) Use labeled negatives from the training fold if available
    labeled = src_to_neg_labeled.get(src_i, [])
    if labeled:
        negs.extend(labeled[:target_num])

    # 2) If not enough, augment with 2-hop non-neighbors
    if len(negs) < target_num:
        src_node = all_nodes[src_i]
        neg_candidates = set()

        if G.has_node(src_node):
            for nb in G.neighbors(src_node):
                for nb2 in G.neighbors(nb):
                    nb2_i = node_to_idx.get(nb2)
                    if nb2_i is None:
                        continue
                    if nb2_i == src_i:
                        continue
                    if G.has_edge(src_node, nb2):
                        continue
                    neg_candidates.add(nb2_i)

        # Remove positives and already selected negatives
        pos_set = set(pos_list)
        neg_candidates = [z for z in neg_candidates if z not in pos_set and z not in set(negs)]

        if neg_candidates:
            needed = target_num - len(negs)
            negs.extend(neg_candidates[:needed])

    return negs


# Training
def train_srw_gpu(
    train_pairs,
    train_labels,
    n_epochs,
    lr,
    weight_decay,
    source_sample_size,
):
    fold_data = build_fold_graph_data(train_pairs, train_labels)
    model = SRWModel(fold_data.feat_dim, fold_data).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    src_to_pos, src_to_neg_labeled = build_source_maps(train_pairs, train_labels)
    sources = list(src_to_pos.keys())

    best_loss = float("inf")
    best_state = None

    for epoch in range(n_epochs):
        model.train()

        sampled_sources = np.random.choice(
            sources,
            size=min(source_sample_size, len(sources)),
            replace=False,
        )

        epoch_loss = 0.0
        used_sources = 0

        for src_i in sampled_sources:
            pos_dst = src_to_pos.get(src_i, [])
            if not pos_dst:
                continue

            neg_dst = sample_negatives_for_source(
                src_i=src_i,
                pos_list=pos_dst,
                G=fold_data.G,
                src_to_neg_labeled=src_to_neg_labeled,
                max_neg_per_pos=NEG_PER_POS,
            )
            if not neg_dst:
                continue

            pos_t = torch.tensor(pos_dst, dtype=torch.long, device=device)
            neg_t = torch.tensor(neg_dst, dtype=torch.long, device=device)

            opt.zero_grad()
            loss = model(src_i, pos_t, neg_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            epoch_loss += loss.item()
            used_sources += 1

        avg_loss = epoch_loss / max(used_sources, 1)
        beta_norm = model.beta.norm().item()
        print(
            f"Epoch {epoch+1:02d}/{n_epochs} | "
            f"loss={avg_loss:.6f} | "
            f"||beta||={beta_norm:.4f}"
        )

        if avg_loss < best_loss:
            best_loss = avg_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    return model


# Scoring
@torch.no_grad()
def score_pairs_gpu(model, pair_list, restart_prob=RESTART_PROB, max_iter=MAX_PPR_ITERS_SCORE):
    """
    Score candidate pairs by averaging:
        score(u,v) = 0.5 * (PPR_u(v) + PPR_v(u))

    This computes the full dense PPR matrix:
        P_{t+1} = (1-c) P_t Q + c I
    which is only suitable for moderate N.
    """
    model.eval()

    q = model.transition_weights()
    src_idx = model.fold_data.src_idx
    dst_idx = model.fold_data.dst_idx

    # P[i, j] = probability of being at j when starting from i
    P = torch.eye(N, device=device)

    eye_idx = torch.arange(N, device=device)

    for _ in range(max_iter):
        new_P = torch.zeros(N, N, device=device)
        new_P.index_add_(
            1,
            dst_idx,
            P[:, src_idx] * q.unsqueeze(0)
        )
        P = (1.0 - restart_prob) * new_P
        P[eye_idx, eye_idx] += restart_prob

    P = P.cpu().numpy()

    scores = []
    for u, v in pair_list:
        ui = node_to_idx.get(u, -1)
        vi = node_to_idx.get(v, -1)
        if ui >= 0 and vi >= 0:
            score = 0.5 * (P[ui, vi] + P[vi, ui])
        else:
            score = 0.0
        scores.append(score)

    return np.asarray(scores)


# Honest CV
print("\nRunning honest CV...")

tr_idx, va_idx = train_test_split(
    np.arange(len(pairs)),
    test_size=0.1,
    stratify=y,
    random_state=RANDOM_STATE,
)

tr_pairs_cv = [pairs[i] for i in tr_idx]
va_pairs_cv = [pairs[i] for i in va_idx]
y_tr_cv = y[tr_idx]
y_va_cv = y[va_idx]

model_cv = train_srw_gpu(
    train_pairs=tr_pairs_cv,
    train_labels=y_tr_cv,
    n_epochs=N_EPOCHS_CV,
    lr=LR,
    weight_decay=WEIGHT_DECAY,
    source_sample_size=SOURCE_SAMPLE_SIZE_CV,
)

val_scores = score_pairs_gpu(model_cv, va_pairs_cv)
val_auc = roc_auc_score(y_va_cv, val_scores)

print(f"\nHonest validation AUC: {val_auc:.4f}")


# Final training
print("\nTraining final model on all training data...")

model_final = train_srw_gpu(
    train_pairs=pairs,
    train_labels=y,
    n_epochs=N_EPOCHS_FINAL,
    lr=LR,
    weight_decay=WEIGHT_DECAY,
    source_sample_size=SOURCE_SAMPLE_SIZE_FINAL,
)

test_scores = score_pairs_gpu(model_final, test_pairs)

pd.DataFrame(
    {
        "ID": np.arange(len(test_pairs)),
        "Predicted": test_scores,
    }
).to_csv("../srw_proba.csv", index=False)

print("Saved ..experiment_outputs/submissions/srw_proba.csv")