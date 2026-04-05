import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from torch_geometric.data import Data
from sklearn.metrics import roc_auc_score, accuracy_score
import numpy as np

class SAGELinkPredictor(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)
        
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(out_channels, out_channels // 2),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(out_channels // 2, 1)
        )

    def encode(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        x = F.dropout(x, p=0.3, training=self.training)
        return self.conv2(x, edge_index)

    def decode(self, z, edge_label_index):
        h = z[edge_label_index[0]] * z[edge_label_index[1]]
        return self.mlp(h).squeeze(-1)

def prepare_pyg_data(G, node_features, train_edges, train_labels, test_edges):
    """
    Prepares data into a PyTorch Geometric Data object.
    
    Args:
        G: NetworkX graph containing ONLY the positive training edges.
        node_features: dictionary {node_id: array}
        train_edges: list of (u, v) pairs
        train_labels: list of labels (1 or 0)
        test_edges: list of (u, v) pairs
    """
    num_nodes = G.number_of_nodes()
    # The max node ID might not be num_nodes - 1, but we assume it's dense or we need to take max
    # Actually, node max id could be larger. Let's find max id.
    max_id = max(max([u, v]) for u, v in train_edges + test_edges)
    num_features = len(next(iter(node_features.values())))
    
    x = torch.zeros((max_id + 1, num_features), dtype=torch.float)
    for node_id, feat in node_features.items():
        if node_id <= max_id:
            x[node_id] = torch.tensor(feat, dtype=torch.float)
            
    # Message passing edges (only positive edges)
    # We should make the graph undirected by adding backward edges too
    pos_edges = [(u, v) for (u, v), l in zip(train_edges, train_labels) if l == 1]
    pos_edges_bidirectional = pos_edges + [(v, u) for u, v in pos_edges]
    edge_index = torch.tensor(pos_edges_bidirectional, dtype=torch.long).t().contiguous()
    
    # Supervision edges (both pos and neg)
    train_edge_label_index = torch.tensor(train_edges, dtype=torch.long).t().contiguous()
    train_edge_label = torch.tensor(train_labels, dtype=torch.float)
    
    test_edge_label_index = torch.tensor(test_edges, dtype=torch.long).t().contiguous()
    
    data = Data(x=x, edge_index=edge_index)
    data.train_edge_label_index = train_edge_label_index
    data.train_edge_label = train_edge_label
    data.test_edge_label_index = test_edge_label_index
    
    return data

def train_gnn(data, epochs=150, hidden_channels=128, out_channels=64, lr=0.01):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SAGELinkPredictor(data.x.size(1), hidden_channels, out_channels).to(device)
    data = data.to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = torch.nn.BCEWithLogitsLoss()
    
    print(f"Training GNN on {device}...")
    model.train()
    
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        z = model.encode(data.x, data.edge_index)
        
        # We use all training edges for the loss
        out = model.decode(z, data.train_edge_label_index)
        loss = criterion(out, data.train_edge_label)
        loss.backward()
        optimizer.step()
        
        if epoch % 20 == 0 or epoch == epochs:
            # Predict
            probs = out.sigmoid().cpu().detach().numpy()
            y_true = data.train_edge_label.cpu().numpy()
            auc = roc_auc_score(y_true, probs)
            acc = accuracy_score(y_true, (probs > 0.5).astype(int))
            print(f"Epoch: {epoch:03d}, Loss: {loss:.4f}, Train AUC: {auc:.4f}, Train Acc: {acc:.4f}")
            
    # Evaluation on full train set to return the score
    model.eval()
    with torch.no_grad():
        z = model.encode(data.x, data.edge_index)
        out = model.decode(z, data.train_edge_label_index)
        probs = out.sigmoid().cpu().numpy()
        final_auc = roc_auc_score(data.train_edge_label.cpu().numpy(), probs)
        
        
        # Now predict for test set
        test_out = model.decode(z, data.test_edge_label_index)
        test_probs = test_out.sigmoid().cpu().numpy()
        test_preds = (test_probs > 0.5).astype(int)
        
    return final_auc, test_preds, test_probs
