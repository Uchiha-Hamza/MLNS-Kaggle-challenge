import pandas as pd
import networkx as nx
import numpy as np

def load_node_features(file_path="node_information.csv"):
    """
    Loads node textual features from the given CSV file.
    Returns a dictionary mapping node_id to its feature vector (numpy array).
    """
    df = pd.read_csv(file_path, header=None)
    node_features = {}
    for index, row in df.iterrows():
        node_id = int(row[0])
        features = row[1:].values.astype(np.float32)
        node_features[node_id] = features
    return node_features

def load_train_data(file_path="train.txt"):
    """
    Loads the training pairs and their labels.
    Returns:
        edges: list of tuples (u, v)
        labels: list of integers (1 or 0)
    """
    edges = []
    labels = []
    with open(file_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 3:
                u, v, label = int(parts[0]), int(parts[1]), int(parts[2])
                edges.append((u, v))
                labels.append(label)
    return edges, labels

def load_test_data(file_path="test.txt"):
    """
    Loads the test pairs.
    Returns:
        edges: list of tuples (u, v)
    """
    edges = []
    with open(file_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                u, v = int(parts[0]), int(parts[1])
                edges.append((u, v))
    return edges

def build_training_graph(train_edges, train_labels, all_nodes=None):
    """
    Builds a NetworkX graph using ONLY the positive edges from the training set.
    Optionally injects a full node list so isolated nodes remain addressable
    during feature extraction.
    """
    G = nx.Graph()
    if all_nodes is not None:
        G.add_nodes_from(all_nodes)
    for (u, v), label in zip(train_edges, train_labels):
        # Keep all nodes addressable even if they only appear in negative pairs.
        G.add_node(u)
        G.add_node(v)
        if label == 1:
            G.add_edge(u, v)
    return G

def load_competition_data(base_path=".."):
    """
    Loads the full competition bundle from a base directory and returns a dict
    that can be passed around by experiment runners.
    """
    node_features = load_node_features(f"{base_path}/node_information.csv")
    train_edges, train_labels = load_train_data(f"{base_path}/train.txt")
    test_edges = load_test_data(f"{base_path}/test.txt")
    return {
        "node_features": node_features,
        "train_edges": train_edges,
        "train_labels": np.asarray(train_labels, dtype=np.int32),
        "test_edges": test_edges,
        "all_nodes": sorted(node_features.keys()),
    }

if __name__ == "__main__":
    print("Loading data to test...")
    node_features = load_node_features("../node_information.csv")
    print(f"Loaded {len(node_features)} node features.")
    
    train_edges, train_labels = load_train_data("../train.txt")
    print(f"Loaded {len(train_edges)} training edges.")
    
    test_edges = load_test_data("../test.txt")
    print(f"Loaded {len(test_edges)} test edges.")
    
    G = build_training_graph(train_edges, train_labels)
    print(f"Built graph with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")
