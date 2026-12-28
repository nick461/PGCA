import torch
import torch.nn as nn


class GINLayer(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.LeakyReLU(),
        )

    def forward(self, node_features: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        batch_size, num_nodes = node_features.shape[:2]
        agg = torch.matmul(adj, node_features)
        out = (1.0 + self.eps) * node_features + agg
        out = out.reshape(batch_size * num_nodes, -1)
        out = self.mlp(out)
        return out.reshape(batch_size, num_nodes, -1)


class GINGraphClassifier(nn.Module):
    def __init__(
        self,
        num_nodes: int,
        num_classes: int,
        hidden_dim: int = 128,
        node_dim: int = 32,
        num_layers: int = 3,
        dropout: float = 0.15,
        adj_top_percent: float = 100.0,
    ):
        super().__init__()
        del node_dim
        self.num_nodes = int(num_nodes)
        self.adj_top_percent = float(adj_top_percent)
        layers = []
        in_dim = self.num_nodes
        for _ in range(max(1, int(num_layers))):
            layers.append(GINLayer(in_dim, hidden_dim, hidden_dim, dropout))
            in_dim = hidden_dim
        self.layers = nn.ModuleList(layers)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def _normalize_adj(self, dense_graph: torch.Tensor) -> torch.Tensor:
        adj = 0.5 * (dense_graph + dense_graph.transpose(-1, -2))
        eye = torch.eye(adj.shape[-1], dtype=adj.dtype, device=adj.device).unsqueeze(0)
        adj = adj * (1.0 - eye)
        if self.adj_top_percent < 100.0:
            num_nodes = adj.shape[-1]
            offdiag_mask = ~torch.eye(num_nodes, dtype=torch.bool, device=adj.device)
            values = adj[:, offdiag_mask].abs()
            keep_ratio = max(0.0, min(1.0, self.adj_top_percent / 100.0))
            threshold = torch.quantile(values.detach(), 1.0 - keep_ratio, dim=1, keepdim=True)
            keep = values >= threshold
            sparse_adj = torch.zeros_like(adj)
            sparse_values = adj[:, offdiag_mask] * keep.to(adj.dtype)
            sparse_adj[:, offdiag_mask] = sparse_values
            adj = 0.5 * (sparse_adj + sparse_adj.transpose(-1, -2))
        adj = adj + eye
        degree = adj.abs().sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return adj / degree

    def forward(self, dense_graph: torch.Tensor) -> torch.Tensor:
        adj = self._normalize_adj(dense_graph)
        h = 0.5 * (dense_graph + dense_graph.transpose(-1, -2))
        for layer in self.layers:
            h = self.dropout(layer(h, adj))
        return self.head(h.mean(dim=1))


GraphVectorProbe = GINGraphClassifier
