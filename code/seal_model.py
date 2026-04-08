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

def drnl_node_labeling(sub_adj, src_idx, dst_idx):

    dist_to_src = sp.csgraph.shortest_path(sub_adj, directed=False, unweighted=True, indices=src_idx)
    dist_to_dst = sp.csgraph.shortest_path(sub_adj, directed=False, unweighted=True, indices=dst_idx)
    
    dist_to_src = dist_to_src.astype(int)
    dist_to_dst = dist_to_dst.astype(int)
  
    dist_to_src[dist_to_src > 100] = 100
    dist_to_dst[dist_to_dst > 100] = 100
    
   
    d = dist_to_src + dist_to_dst
    d_over_2 = d // 2
    val = 1 + torch.tensor(np.minimum(dist_to_src, dist_to_dst), dtype=torch.long) + \
          torch.tensor(d_over_2 * (d_over_2 + d % 2 - 1), dtype=torch.long)
          
    val[src_idx] = 1
    val[dst_idx] = 1
    val[(dist_to_src == 100) | (dist_to_dst == 100)] = 0
    
    return val

# Subgraph Extraction
def extract_seal_subgraphs(pairs, labels, edge_index, x_features, adj, num_nodes, k_hop=1):
    data_list = []
    
    for idx, (u, v) in enumerate(tqdm(pairs, desc=f"Extracting Subgraphs")):
        sub_nodes, sub_edge_index, mapping, _ = k_hop_subgraph(
            [u, v], k_hop, edge_index, relabel_nodes=True, num_nodes=num_nodes
        )
        
        mask = ~(((sub_edge_index[0] == mapping[0]) & (sub_edge_index[1] == mapping[1])) | 
                 ((sub_edge_index[0] == mapping[1]) & (sub_edge_index[1] == mapping[0])))
        sub_edge_index = sub_edge_index[:, mask]
        
        sub_adj = to_scipy_sparse_matrix(sub_edge_index, num_nodes=len(sub_nodes)).tocsr()
        z = drnl_node_labeling(sub_adj, mapping[0].item(), mapping[1].item())
        sub_x = x_features[sub_nodes]
        
        y = torch.tensor([labels[idx]], dtype=torch.float) if labels is not None else None
        data = Data(x=sub_x, z=z, edge_index=sub_edge_index, y=y)
        data_list.append(data)
        
    return data_list





class SEALModel(nn.Module):
    def __init__(self, node_features_dim, hidden_channels=128, max_z=500, dropout=0.3):
        super().__init__()
        self.z_embedding = nn.Embedding(max_z, hidden_channels)
        self.lin_x       = nn.Linear(node_features_dim, hidden_channels)
        self.dropout     = dropout

        self.conv1 = SAGEConv(hidden_channels * 2, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels,     hidden_channels)
        self.conv3 = SAGEConv(hidden_channels,     hidden_channels)

        # project concatenated input down to hidden for residual
        self.res_proj = nn.Linear(hidden_channels * 2, hidden_channels)

        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.bn2 = nn.BatchNorm1d(hidden_channels)
        self.bn3 = nn.BatchNorm1d(hidden_channels)

        self.mlp = nn.Sequential(
            nn.Linear(hidden_channels * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x, z, edge_index, batch):
        z   = torch.clamp(z, 0, 499)
        h0  = torch.cat([self.z_embedding(z), self.lin_x(x).relu()], dim=-1)

        # layer 1
        h1  = self.bn1(self.conv1(h0, edge_index).relu())
        h1  = F.dropout(h1, p=self.dropout, training=self.training)

        # layer 2 + residual from layer 1
        h2  = self.bn2(self.conv2(h1, edge_index).relu())
        h2  = h2 + h1                                      # residual
        h2  = F.dropout(h2, p=self.dropout, training=self.training)

        # layer 3 + residual from layer 2
        h3  = self.bn3(self.conv3(h2, edge_index).relu())
        h3  = h3 + h2                                      # residual

        h_pool = torch.cat([global_max_pool(h3, batch),
                             global_mean_pool(h3, batch)], dim=1)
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

    pca_components = argparser.parse_args().pca_components
    pca = PCA(n_components=pca_components, random_state=42)
    x_pca = pca.fit_transform(x_scaled)

    x_compressed = torch.tensor(x_pca, dtype=torch.float)
    x_compressed = F.normalize(x_compressed, p=2, dim=-1)

    num_total_nodes = 7600
    x_features = torch.zeros((num_total_nodes, pca_components))
    x_features[node_ids] = x_compressed

    train_df = pd.read_csv("../train.txt", sep=r'\s+', header=None, names=["src", "dst", "label"])
    test_df = pd.read_csv("../test.txt", sep=r'\s+', header=None, names=["src", "dst"])

    true_links = train_df[train_df['label'] == 1]
    edge_index = torch.tensor(true_links[['src', 'dst']].values.T, dtype=torch.long)
    edge_index = torch.cat([edge_index, edge_index[[1, 0]]], dim=1)

    adj = to_scipy_sparse_matrix(edge_index, num_nodes=num_total_nodes).tocsr()

    print("\n Building Train Subgraphs...")
    train_pairs = train_df[['src', 'dst']].values
    train_labels = train_df['label'].values
    train_dataset = extract_seal_subgraphs(train_pairs, train_labels, edge_index, x_features, adj, num_total_nodes, k_hop=1)

    print("\n Building Test Subgraphs...")
    test_pairs = test_df[['src', 'dst']].values
    test_dataset = extract_seal_subgraphs(test_pairs, None, edge_index, x_features, adj, num_total_nodes, k_hop=1)


    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    model = SEALModel(node_features_dim=x_features.size(1), max_z=500, hidden_channels=args.hidden_channels, dropout=args.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss()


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
            
            logits = model(batch.x, batch.z, batch.edge_index, batch.batch)
            loss = criterion(logits.view(-1), batch.y)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * batch.num_graphs
            all_preds.extend(torch.sigmoid(logits).detach().cpu().numpy().flatten())
            all_labels.extend(batch.y.detach().cpu().numpy())
            
        epoch_loss = total_loss / len(train_dataset)
        epoch_auc = roc_auc_score(all_labels, all_preds)
        

        history['loss'].append(epoch_loss)
        history['auc'].append(epoch_auc)
        
        print(f"✅ Epoch {epoch} | Loss: {epoch_loss:.4f} | Train AUC: {epoch_auc:.4f}")

    model.eval()
    test_preds = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Test Inference"):
            batch = batch.to(device)
            logits = model(batch.x, batch.z, batch.edge_index, batch.batch)
            probs = torch.sigmoid(logits).detach().cpu().numpy().flatten()
            test_preds.extend(probs)

    submission = pd.DataFrame({'ID': range(len(test_preds)), 'Predicted': test_preds})
    submission.to_csv(f'../experiment_outputs/submissions/submission_seal_epochs_{epoch}_pca_{pca_components}.csv', index=False)
    print(f"File 'submission_seal_epochs_{epoch}_pca_{pca_components}.csv' saved successfully.")

