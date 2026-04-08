import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
import scipy.sparse as sp
from tqdm import tqdm
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import SAGEConv, global_max_pool, global_mean_pool
from torch_geometric.utils import k_hop_subgraph, to_scipy_sparse_matrix
from sklearn.metrics import roc_auc_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, f1_score, average_precision_score
import argparse


# DRNL Node Labeling
# This function implements the Double Radius Node Labeling (DRNL) technique from the SEAL paper.
# It assigns labels to nodes in a subgraph based on their shortest path distances to the source and destination nodes.
# This helps the GNN to distinguish the roles of nodes in the link prediction task.
def drnl_node_labeling(sub_adj, src_idx, dst_idx):
    # Compute shortest paths from source and destination nodes
    dist_to_src = sp.csgraph.shortest_path(sub_adj, directed=False, unweighted=True, indices=src_idx)
    dist_to_dst = sp.csgraph.shortest_path(sub_adj, directed=False, unweighted=True, indices=dst_idx)
    
    # Convert to integers and cap at 100 to prevent overflow
    dist_to_src = dist_to_src.astype(int)
    dist_to_dst = dist_to_dst.astype(int)
  
    dist_to_src[dist_to_src > 100] = 100
    dist_to_dst[dist_to_dst > 100] = 100
    
    # Calculate the DRNL label: combines distances in a way that captures structural roles
    d = dist_to_src + dist_to_dst
    d_over_2 = d // 2
    val = 1 + torch.tensor(np.minimum(dist_to_src, dist_to_dst), dtype=torch.long) + \
          torch.tensor(d_over_2 * (d_over_2 + d % 2 - 1), dtype=torch.long)
          
    # Set labels for source and destination nodes to 1
    val[src_idx] = 1
    val[dst_idx] = 1
    # Set unreachable nodes to 0
    val[(dist_to_src == 100) | (dist_to_dst == 100)] = 0
    
    return val

# Subgraph Extraction
# This function extracts k-hop subgraphs around each node pair for link prediction.
# It uses PyTorch Geometric's k_hop_subgraph to get the local neighborhood,
# removes the target edge if present, and applies DRNL labeling.
def extract_seal_subgraphs(pairs, labels, edge_index, x_features, adj, num_nodes, k_hop=1):
    data_list = []
    
    for idx, (u, v) in enumerate(tqdm(pairs, desc=f"Extracting Subgraphs")):
        # Extract k-hop subgraph around nodes u and v
        sub_nodes, sub_edge_index, mapping, _ = k_hop_subgraph(
            [u, v], k_hop, edge_index, relabel_nodes=True, num_nodes=num_nodes
        )
        
        # Remove the direct edge between u and v if it exists (for link prediction)
        mask = ~(((sub_edge_index[0] == mapping[0]) & (sub_edge_index[1] == mapping[1])) | 
                 ((sub_edge_index[0] == mapping[1]) & (sub_edge_index[1] == mapping[0])))
        sub_edge_index = sub_edge_index[:, mask]
        
        # Create adjacency matrix for the subgraph
        sub_adj = to_scipy_sparse_matrix(sub_edge_index, num_nodes=len(sub_nodes)).tocsr()
        # Apply DRNL labeling
        z = drnl_node_labeling(sub_adj, mapping[0].item(), mapping[1].item())
        # Get node features for the subgraph
        sub_x = x_features[sub_nodes]
        
        # Prepare label if available (for training)
        y = torch.tensor([labels[idx]], dtype=torch.float) if labels is not None else None
        # Create PyTorch Geometric Data object
        data = Data(x=sub_x, z=z, edge_index=sub_edge_index, y=y)
        data_list.append(data)
        
    return data_list





class SEALModel(nn.Module):
    """
    SEAL (Subgraph Enhanced Link Prediction) Model.
    This model uses GraphSAGE convolutional layers to learn representations
    of subgraphs extracted around node pairs, combined with DRNL node labels.
    It predicts link existence using global pooling and MLP classification.
    """
    def __init__(self, node_features_dim, hidden_channels=128, max_z=500, dropout=0.3):
        super().__init__()
        # Embedding for DRNL node labels
        self.z_embedding = nn.Embedding(max_z, hidden_channels)
        # Linear layer for node features
        self.lin_x       = nn.Linear(node_features_dim, hidden_channels)
        self.dropout     = dropout

        # GraphSAGE convolutional layers with residual connections
        self.conv1 = SAGEConv(hidden_channels * 2, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels,     hidden_channels)
        self.conv3 = SAGEConv(hidden_channels,     hidden_channels)

        # Projection for residual connection
        self.res_proj = nn.Linear(hidden_channels * 2, hidden_channels)

        # Batch normalization layers
        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.bn2 = nn.BatchNorm1d(hidden_channels)
        self.bn3 = nn.BatchNorm1d(hidden_channels)

        # Final MLP classifier
        self.mlp = nn.Sequential(
            nn.Linear(hidden_channels * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x, z, edge_index, batch):
        # Clamp DRNL labels to valid range
        z   = torch.clamp(z, 0, 499)
        # Concatenate node features with DRNL embeddings
        h0  = torch.cat([self.z_embedding(z), self.lin_x(x).relu()], dim=-1)

        # First convolutional layer with batch norm and dropout
        h1  = self.bn1(self.conv1(h0, edge_index).relu())
        h1  = F.dropout(h1, p=self.dropout, training=self.training)

        # Second layer with residual connection
        h2  = self.bn2(self.conv2(h1, edge_index).relu())
        h2  = h2 + h1  # Residual
        h2  = F.dropout(h2, p=self.dropout, training=self.training)

        # Third layer with residual connection
        h3  = self.bn3(self.conv3(h2, edge_index).relu())
        h3  = h3 + h2  # Residual

        # Global pooling: max and mean pool, then concatenate
        h_pool = torch.cat([global_max_pool(h3, batch),
                             global_mean_pool(h3, batch)], dim=1)
        # Final classification
        return self.mlp(h_pool)
    


if __name__ == "__main__":
    
    argparser = argparse.ArgumentParser(description="Train SEAL model for link prediction")
    argparser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    argparser.add_argument("--batch_size", type=int, default=32, help ="Batch size for training and inference")
    argparser.add_argument("--pca_components", type=int, default=32, help="Number of PCA components")
    argparser.add_argument("--hidden_channels", type=int, default=128, help="Hidden channels in SEAL model")
    argparser.add_argument("--dropout", type=float, default=0.3, help="Dropout rate in SEAL model")
    args = argparser.parse_args()

    print("Performing PCA...")
    node_info = pd.read_csv("../node_information.csv", header=None).sort_values(0)
    node_ids = node_info[0].values.astype(int)

    x_raw_np = node_info.iloc[:, 1:].values

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_raw_np)

    pca_components = args.pca_components
    pca = PCA(n_components=pca_components, random_state=42)
    x_pca = pca.fit_transform(x_scaled)

    x_compressed = torch.tensor(x_pca, dtype=torch.float)
    x_compressed = F.normalize(x_compressed, p=2, dim=-1)

    num_total_nodes = 7600
    x_features = torch.zeros((num_total_nodes, pca_components))
    x_features[node_ids] = x_compressed

    # Load training and test data
    train_df = pd.read_csv("../train.txt", sep=r'\s+', header=None, names=["src", "dst", "label"])
    test_df = pd.read_csv("../test.txt", sep=r'\s+', header=None, names=["src", "dst"])

    # Build graph from positive training edges only
    true_links = train_df[train_df['label'] == 1]
    edge_index = torch.tensor(true_links[['src', 'dst']].values.T, dtype=torch.long)
    edge_index = torch.cat([edge_index, edge_index[[1, 0]]], dim=1)  # Add both directions

    # Create adjacency matrix
    adj = to_scipy_sparse_matrix(edge_index, num_nodes=num_total_nodes).tocsr()

    print("\n Building Train Subgraphs...")
    train_pairs = train_df[['src', 'dst']].values
    train_labels = train_df['label'].values
    # Extract subgraphs for training data
    train_dataset = extract_seal_subgraphs(train_pairs, train_labels, edge_index, x_features, adj, num_total_nodes, k_hop=1)

    print("\n Building Test Subgraphs...")
    test_pairs = test_df[['src', 'dst']].values
    # Extract subgraphs for test data (no labels)
    test_dataset = extract_seal_subgraphs(test_pairs, None, edge_index, x_features, adj, num_total_nodes, k_hop=1)

    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # Set up device and model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    model = SEALModel(node_features_dim=x_features.size(1), max_z=500, hidden_channels=args.hidden_channels, dropout=args.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss()

    # Training history
    history = {'loss': [], 'auc': []}
    epochs = args.epochs

    print("Starting training loop...")
    for epoch in range(1, epochs + 1): 
        model.train()
        total_loss = 0
        all_preds = []
        all_labels = []
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}"):
            batch = batch.to(device)
            optimizer.zero_grad()
            
            # Forward pass
            logits = model(batch.x, batch.z, batch.edge_index, batch.batch)
            loss = criterion(logits.view(-1), batch.y)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * batch.num_graphs
            # Collect predictions and labels for AUC calculation
            all_preds.extend(torch.sigmoid(logits).detach().cpu().numpy().flatten())
            all_labels.extend(batch.y.detach().cpu().numpy())
            
        epoch_loss = total_loss / len(train_dataset)
        epoch_auc = roc_auc_score(all_labels, all_preds)
        

        history['loss'].append(epoch_loss)
        history['auc'].append(epoch_auc)
        
        print(f"✅ Epoch {epoch} | Loss: {epoch_loss:.4f} | Train AUC: {epoch_auc:.4f}")

    # Inference on test set
    model.eval()
    test_preds = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Test Inference"):
            batch = batch.to(device)
            logits = model(batch.x, batch.z, batch.edge_index, batch.batch)
            probs = torch.sigmoid(logits).detach().cpu().numpy().flatten()
            test_preds.extend(probs)

    # Save submission
    submission = pd.DataFrame({'ID': range(len(test_preds)), 'Predicted': test_preds})
    submission.to_csv(f'../experiment_outputs/submissions/submission_seal_epochs_{epoch}_pca_{pca_components}.csv', index=False)
    print(f"File 'submission_seal_epochs_{epoch}_pca_{pca_components}.csv' saved successfully.")

