import numpy as np
import networkx as nx


FEATURE_PRESETS = {
    "graph_basic": {
        "graph_blocks": ["basic_similarity", "degree_stats"],
        "text_blocks": [],
        "drop_pair_edge": True,
    },
    "graph_structural": {
        "graph_blocks": ["basic_similarity", "degree_stats", "clustering", "components"],
        "text_blocks": [],
        "drop_pair_edge": True,
    },
    "graph_centrality": {
        "graph_blocks": [
            "basic_similarity",
            "degree_stats",
            "clustering",
            "components",
            "pagerank",
            "katz",
        ],
        "text_blocks": [],
        "drop_pair_edge": True,
    },
    "text_compact": {
        "graph_blocks": [],
        "text_blocks": ["compact"],
        "drop_pair_edge": True,
    },
    "text_full": {
        "graph_blocks": [],
        "text_blocks": ["compact", "full_abs_diff", "full_product"],
        "drop_pair_edge": True,
    },
    "hybrid_basic_text": {
        "graph_blocks": ["basic_similarity", "degree_stats"],
        "text_blocks": ["compact"],
        "drop_pair_edge": True,
    },
    "hybrid_basic_svd": {
        "graph_blocks": ["basic_similarity", "degree_stats"],
        "text_blocks": ["compact", "svd_full"],
        "drop_pair_edge": True,
    },
    "hybrid_structural_text": {
        "graph_blocks": ["basic_similarity", "degree_stats", "clustering", "components"],
        "text_blocks": ["compact"],
        "drop_pair_edge": True,
    },
    "hybrid_centrality_text": {
        "graph_blocks": [
            "basic_similarity",
            "degree_stats",
            "clustering",
            "components",
            "pagerank",
            "katz",
        ],
        "text_blocks": ["compact"],
        "drop_pair_edge": True,
    },
    
    "hybrid_structural_fulltext": {
        "graph_blocks": ["basic_similarity", "degree_stats", "clustering", "components"],
        "text_blocks": ["compact", "full_abs_diff", "full_product"],
        "drop_pair_edge": True,
    },
    "hybrid_centrality_fulltext": {
        "graph_blocks": [
            "basic_similarity",
            "degree_stats",
            "clustering",
            "components",
            "pagerank",
            "katz",
        ],
        "text_blocks": ["compact", "full_abs_diff", "full_product"],
        "drop_pair_edge": True,
    },
    "hybrid_kaggle_best": {
        "graph_blocks": [
            "basic_similarity",
            "degree_stats",
            "clustering",
            "components",
            "pagerank",
            "katz",
        ],
        "text_blocks": ["compact", "svd_full"],
        "drop_pair_edge": True,
    },
}


def list_feature_presets():
    return sorted(FEATURE_PRESETS.keys())


def resolve_feature_preset(preset_name):
    if isinstance(preset_name, dict):
        return preset_name
    if preset_name not in FEATURE_PRESETS:
        available = ", ".join(list_feature_presets())
        raise ValueError(f"Unknown feature preset '{preset_name}'. Available: {available}")
    return FEATURE_PRESETS[preset_name]


def get_feature_names(node_feature_dim, preset_name):
    preset = resolve_feature_preset(preset_name)
    names = []

    for block in preset["graph_blocks"]:
        if block == "basic_similarity":
            names.extend(
                [
                    "common_neighbors",
                    "jaccard",
                    "adamic_adar",
                    "resource_allocation",
                    "preferential_attachment",
                ]
            )
        elif block == "degree_stats":
            names.extend(
                [
                    "degree_u",
                    "degree_v",
                    "degree_sum",
                    "degree_abs_diff",
                    "degree_ratio",
                    "cn_over_degree_u",
                    "cn_over_degree_v",
                ]
            )
        elif block == "clustering":
            names.extend(["clustering_u", "clustering_v"])
        elif block == "components":
            names.extend(["same_component", "component_size_u", "component_size_v"])
        elif block == "pagerank":
            names.extend(["pagerank_u", "pagerank_v"])
        elif block == "katz":
            names.extend(["katz_u", "katz_v"])

    for block in preset["text_blocks"]:
        if block == "compact":
            names.extend(
                [
                    "text_cosine",
                    "text_dot_product",
                    "text_l1",
                    "text_l2",
                    "active_keywords_u",
                    "active_keywords_v",
                    "active_keywords_sum",
                    "active_keywords_abs_diff",
                    "keyword_overlap_count",
                    "keyword_union_count",
                    "keyword_jaccard",
                    "keyword_overlap_ratio_u",
                    "keyword_overlap_ratio_v",
                    "shared_intensity_sum",
                    "union_intensity_sum",
                ]
            )
        elif block == "full_abs_diff":
            names.extend([f"text_abs_diff_{i}" for i in range(node_feature_dim)])
        elif block == "full_product":
            names.extend([f"text_product_{i}" for i in range(node_feature_dim)])
        elif block == "svd_full":
            svd_dim = 64
            names.extend([f"text_svd_abs_diff_{i}" for i in range(svd_dim)])
            names.extend([f"text_svd_product_{i}" for i in range(svd_dim)])

    return names


def prepare_graph_feature_cache(G, preset_name):
    # Keeping old function signature for backward compatibility, but adding proxy.
    return prepare_feature_cache(G, None, preset_name)

def prepare_feature_cache(G, node_features, preset_name):
    preset = resolve_feature_preset(preset_name)
    graph_blocks = set(preset["graph_blocks"])
    text_blocks = set(preset.get("text_blocks", []))
    cache = {}
    
    if G is not None:
        cache["degrees"] = dict(G.degree())

        if "clustering" in graph_blocks:
            cache["clustering"] = nx.clustering(G)

        if "components" in graph_blocks:
            component_id = {}
            component_size = {}
            for idx, nodes in enumerate(nx.connected_components(G)):
                size = len(nodes)
                for node in nodes:
                    component_id[node] = idx
                    component_size[node] = size
            cache["component_id"] = component_id
            cache["component_size"] = component_size

        if "pagerank" in graph_blocks:
            cache["pagerank"] = nx.pagerank(G, alpha=0.85)

        if "katz" in graph_blocks:
            try:
                cache["katz"] = nx.katz_centrality(G, alpha=0.005, beta=1.0, max_iter=1000)
            except nx.PowerIterationFailedConvergence:
                cache["katz"] = {node: 0.0 for node in G.nodes()}

    if "svd_full" in text_blocks and node_features is not None:
        from sklearn.decomposition import TruncatedSVD
        nodes = sorted(node_features.keys())
        X = np.vstack([node_features[n] for n in nodes])
        svd = TruncatedSVD(n_components=64, random_state=42)
        X_svd = svd.fit_transform(X)
        cache["text_svd"] = {n: X_svd[i] for i, n in enumerate(nodes)}
        cache["svd_dim"] = 64

    return cache


def _safe_ratio(num, den):
    if den == 0:
        return 0.0
    return float(num) / float(den)


def _pair_neighbors(G, u, v, drop_pair_edge):
    neighbors_u = set(G.neighbors(u)) if u in G else set()
    neighbors_v = set(G.neighbors(v)) if v in G else set()

    if drop_pair_edge and G.has_edge(u, v):
        neighbors_u.discard(v)
        neighbors_v.discard(u)

    return neighbors_u, neighbors_v


def extract_graph_features(G, edges, preset_name, cache=None):
    preset = resolve_feature_preset(preset_name)
    if not preset["graph_blocks"]:
        return np.zeros((len(edges), 0), dtype=np.float32)

    if cache is None:
        cache = prepare_graph_feature_cache(G, preset_name)

    graph_feature_names = get_feature_names(0, {"graph_blocks": preset["graph_blocks"], "text_blocks": []})
    features = np.zeros((len(edges), len(graph_feature_names)), dtype=np.float32)
    use_drop_pair_edge = preset.get("drop_pair_edge", True)

    for i, (u, v) in enumerate(edges):
        row = []
        neighbors_u, neighbors_v = _pair_neighbors(G, u, v, drop_pair_edge=use_drop_pair_edge)

        deg_u = len(neighbors_u)
        deg_v = len(neighbors_v)
        common_neighbors = neighbors_u & neighbors_v
        union_neighbors = neighbors_u | neighbors_v

        common_neighbors_count = len(common_neighbors)
        jaccard = _safe_ratio(common_neighbors_count, len(union_neighbors))

        adamic_adar = 0.0
        resource_allocation = 0.0
        for w in common_neighbors:
            degree_w = cache["degrees"].get(w, 0)
            if degree_w > 1:
                adamic_adar += 1.0 / np.log(degree_w)
            if degree_w > 0:
                resource_allocation += 1.0 / degree_w

        if "basic_similarity" in preset["graph_blocks"]:
            row.extend(
                [
                    common_neighbors_count,
                    jaccard,
                    adamic_adar,
                    resource_allocation,
                    deg_u * deg_v,
                ]
            )

        if "degree_stats" in preset["graph_blocks"]:
            row.extend(
                [
                    deg_u,
                    deg_v,
                    deg_u + deg_v,
                    abs(deg_u - deg_v),
                    _safe_ratio(min(deg_u, deg_v), max(deg_u, deg_v)),
                    _safe_ratio(common_neighbors_count, deg_u),
                    _safe_ratio(common_neighbors_count, deg_v),
                ]
            )

        if "clustering" in preset["graph_blocks"]:
            clustering = cache["clustering"]
            row.extend([clustering.get(u, 0.0), clustering.get(v, 0.0)])

        if "components" in preset["graph_blocks"]:
            component_id = cache["component_id"]
            component_size = cache["component_size"]
            row.extend(
                [
                    1.0 if component_id.get(u, -1) == component_id.get(v, -2) else 0.0,
                    float(component_size.get(u, 1)),
                    float(component_size.get(v, 1)),
                ]
            )

        if "pagerank" in preset["graph_blocks"]:
            pagerank = cache["pagerank"]
            row.extend([pagerank.get(u, 0.0), pagerank.get(v, 0.0)])

        if "katz" in preset["graph_blocks"]:
            katz = cache["katz"]
            row.extend([katz.get(u, 0.0), katz.get(v, 0.0)])

        features[i, :] = np.asarray(row, dtype=np.float32)

    return features


def extract_textual_features(node_features, edges, preset_name, cache=None):
    preset = resolve_feature_preset(preset_name)
    if not preset["text_blocks"]:
        return np.zeros((len(edges), 0), dtype=np.float32)

    node_feature_dim = len(next(iter(node_features.values())))
    text_feature_names = get_feature_names(node_feature_dim, {"graph_blocks": [], "text_blocks": preset["text_blocks"]})
    features = np.zeros((len(edges), len(text_feature_names)), dtype=np.float32)
    zero_vec = np.zeros(node_feature_dim, dtype=np.float32)

    for i, (u, v) in enumerate(edges):
        vec_u = node_features.get(u, zero_vec)
        vec_v = node_features.get(v, zero_vec)

        nonzero_u = vec_u != 0
        nonzero_v = vec_v != 0
        active_u = int(nonzero_u.sum())
        active_v = int(nonzero_v.sum())
        overlap_mask = nonzero_u & nonzero_v
        union_mask = nonzero_u | nonzero_v
        overlap_count = int(overlap_mask.sum())
        union_count = int(union_mask.sum())

        dot_product = float(np.dot(vec_u, vec_v))
        l1_distance = float(np.abs(vec_u - vec_v).sum())
        l2_distance = float(np.linalg.norm(vec_u - vec_v))
        norm_u = float(np.linalg.norm(vec_u))
        norm_v = float(np.linalg.norm(vec_v))
        cosine_similarity = 0.0
        if norm_u > 0 and norm_v > 0:
            cosine_similarity = dot_product / (norm_u * norm_v)

        row = []

        if "compact" in preset["text_blocks"]:
            row.extend(
                [
                    cosine_similarity,
                    dot_product,
                    l1_distance,
                    l2_distance,
                    active_u,
                    active_v,
                    active_u + active_v,
                    abs(active_u - active_v),
                    overlap_count,
                    union_count,
                    _safe_ratio(overlap_count, union_count),
                    _safe_ratio(overlap_count, active_u),
                    _safe_ratio(overlap_count, active_v),
                    float(np.minimum(vec_u, vec_v).sum()),
                    float(np.maximum(vec_u, vec_v).sum()),
                ]
            )

        if "full_abs_diff" in preset["text_blocks"]:
            row.extend(np.abs(vec_u - vec_v).tolist())

        if "full_product" in preset["text_blocks"]:
            row.extend((vec_u * vec_v).tolist())

        if "svd_full" in preset["text_blocks"]:
            if cache and "text_svd" in cache:
                svd_u = cache["text_svd"].get(u, np.zeros(64, dtype=np.float32))
                svd_v = cache["text_svd"].get(v, np.zeros(64, dtype=np.float32))
            else:
                svd_u = np.zeros(64, dtype=np.float32)
                svd_v = np.zeros(64, dtype=np.float32)
            row.extend(np.abs(svd_u - svd_v).tolist())
            row.extend((svd_u * svd_v).tolist())

        features[i, :] = np.asarray(row, dtype=np.float32)

    return features


def extract_all_features(G, node_features, edges, preset_name, cache=None):
    if cache is None:
        cache = prepare_feature_cache(G, node_features, preset_name)
    graph_feats = extract_graph_features(G, edges, preset_name=preset_name, cache=cache)
    text_feats = extract_textual_features(node_features, edges, preset_name=preset_name, cache=cache)
    return np.hstack([graph_feats, text_feats]).astype(np.float32, copy=False)
