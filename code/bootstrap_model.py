# stacked_model.py
# Bootstrap ensemble model for link prediction.
# Trains multiple HistGradientBoosting models on subsampled graphs
# to create diverse predictions, then averages them.
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.ensemble import HistGradientBoostingClassifier
from data_loader import load_competition_data, build_training_graph


def subsample_graph(G, alpha=0.75):
    """
    Create a subsampled version of the graph by keeping each edge
    with probability alpha. This introduces diversity for ensembling.
    """
    G2 = nx.Graph()
    G2.add_nodes_from(G.nodes())
    for u, v in G.edges():
        if np.random.random() < alpha:
            G2.add_edge(u, v)
    return G2

def make_features(G, pair_list):
    """
    Compute graph-based features for node pairs.
    Includes degree, centrality, and neighborhood features.
    """
    degrees  = dict(G.degree())
    pr       = nx.pagerank(G, alpha=0.85)
    try:
        katz = nx.katz_centrality(G, alpha=0.005, max_iter=1000)
    except:
        katz = {n: 0.0 for n in G.nodes()}
    clustering = nx.clustering(G)
    comps      = {n: cid for cid, c
                  in enumerate(nx.connected_components(G)) for n in c}
    comp_sizes = {}
    for c in nx.connected_components(G):
        for n in c: comp_sizes[n] = len(c)

    rows = []
    for u, v in pair_list:
        du,  dv  = degrees.get(u,0),      degrees.get(v,0)
        pru, prv = pr.get(u,0.0),         pr.get(v,0.0)
        ku,  kv  = katz.get(u,0.0),       katz.get(v,0.0)
        clu, clv = clustering.get(u,0.0), clustering.get(v,0.0)
        nu  = set(G.neighbors(u))
        nv  = set(G.neighbors(v))
        cn  = nu & nv
        uni = nu | nv
        adamic = sum(1/np.log(degrees[w]) for w in cn if degrees.get(w,0) > 1)
        ra     = sum(1/degrees[w]         for w in cn if degrees.get(w,0) > 0)
        nu_max_deg = max((degrees.get(w,0) for w in nu), default=0)
        nv_max_deg = max((degrees.get(w,0) for w in nv), default=0)
        nu_max_pr  = max((pr.get(w,0.0)   for w in nu), default=0.0)
        nv_max_pr  = max((pr.get(w,0.0)   for w in nv), default=0.0)
        rows.append([
            du, dv, du+dv, abs(du-dv), max(du,dv), min(du,dv),
            du*dv, np.log1p(du)*np.log1p(dv), np.sqrt(float(du*dv)),
            min(du,dv)/(max(du,dv)+1e-8),
            max(pru,prv), min(pru,prv), pru+prv, pru*prv*1e6,
            max(ku,kv), ku+kv, ku*kv,
            clu, clv, clu*clv,
            1.0 if comps.get(u,-1)==comps.get(v,-2) else 0.0,
            float(comp_sizes.get(u,1)), float(comp_sizes.get(v,1)),
            len(cn), len(cn)/(len(uni)+1e-8), adamic, ra,
            nu_max_deg, nv_max_deg, max(nu_max_deg,nv_max_deg),
            nu_max_pr,  nv_max_pr,  max(nu_max_pr,nv_max_pr),
        ])
    return np.array(rows, dtype=np.float32)


if __name__ == "__main__":
    # Load competition data
    data       = load_competition_data(base_path="..")
    pairs      = data["train_edges"]
    y          = data["train_labels"]
    all_nodes  = data["all_nodes"]
    node_feats = data["node_features"]
    test_pairs = data["test_edges"]
    np.random.seed(42)
    
    # Build full training graph
    G_prime    = build_training_graph(pairs, y, all_nodes=all_nodes)
    nodes_list = list(all_nodes)
    
    # Compute features for test pairs on full graph
    X_test     = make_features(G_prime, test_pairs)

    def sample_non_edges(G, n_pos):
        """
        Sample non-existing edges to use as negative examples.
        Ensures we don't sample actual existing edges.
        """
        non_edges, attempts = [], 0
        while len(non_edges) < n_pos and attempts < n_pos * 30:
            u = nodes_list[np.random.randint(len(nodes_list))]
            v = nodes_list[np.random.randint(len(nodes_list))]
            if u != v and not G.has_edge(u, v):
                non_edges.append((u, v))
            attempts += 1
        return non_edges

    print("Generating 100 stacked model predictions...")
    all_test_scores = []
    
    # Train 100 bootstrap models
    for repeat in range(100):
        # Subsample the graph for diversity
        G2            = subsample_graph(G_prime, alpha=0.75)
        # Get edges that were removed
        deleted       = [(u,v) for u,v in G_prime.edges()
                        if not G2.has_edge(u,v)]
        # Sample negative edges
        non_edges     = sample_non_edges(G_prime, len(deleted))
        # Create training pairs: removed edges (pos) + sampled non-edges (neg)
        tr_pairs_T    = deleted + non_edges
        y_T           = np.array([1]*len(deleted) + [0]*len(non_edges))
        # Compute features on subsampled graph
        X_tr          = make_features(G2, tr_pairs_T)

        # Train HistGradientBoosting model
        clf = HistGradientBoostingClassifier(
            learning_rate=0.05, max_depth=5, max_leaf_nodes=31,
            min_samples_leaf=20, l2_regularization=1e-2, random_state=repeat,
        )
        clf.fit(X_tr, y_T)
        
        # Predict on test pairs
        all_test_scores.append(clf.predict_proba(X_test)[:,1])

        if (repeat+1) % 10 == 0:
            print(f"  {repeat+1}/100 done")

    # Average predictions across all models
    stacked_scores = np.mean(all_test_scores, axis=0)

    # Save submission
    pd.DataFrame({
        "ID":        np.arange(len(test_pairs)),
        "Predicted": stacked_scores,
    }).to_csv("../experiment_outputs/submissions/submission_stacked_100_models.csv", index=False)
    print(f"Saved submission_stacked_100_models.csv")
    print(f"Score range: [{stacked_scores.min():.4f}, {stacked_scores.max():.4f}]")
        all_test_scores.append(clf.predict_proba(X_test)[:,1])

        if (repeat+1) % 10 == 0:
            print(f"  {repeat+1}/100 done")

    stacked_scores = np.mean(all_test_scores, axis=0)

    pd.DataFrame({
        "ID":        np.arange(len(test_pairs)),
        "Predicted": stacked_scores,
    }).to_csv("../experiment_outputs/submissions/submission_stacked_100_models.csv", index=False)
    print(f"Saved submission_stacked_100_models.csv")
    print(f"Score range: [{stacked_scores.min():.4f}, {stacked_scores.max():.4f}]")