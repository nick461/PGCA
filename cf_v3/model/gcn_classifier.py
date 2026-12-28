import torch
import torch.nn as nn


class GCNLayer(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, dropout: float):
        super().__init__()
        self.linear = nn.Linear(int(input_dim), int(output_dim), bias=False)
        self.norm = nn.BatchNorm1d(int(output_dim))
        self.act = nn.LeakyReLU()
        self.dropout = nn.Dropout(float(dropout))

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = torch.matmul(adj, x)
        h = self.linear(h)
        batch_size, num_nodes, hidden_dim = h.shape
        h = self.norm(h.reshape(batch_size * num_nodes, hidden_dim)).reshape(batch_size, num_nodes, hidden_dim)
        h = self.act(h)
        h = self.dropout(h)
        return h


class DenseGCNGraphClassifier(nn.Module):
    def __init__(
        self,
        num_nodes: int,
        num_classes: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        adj_top_percent: float = 100.0,
        use_node_embedding: bool = True,
        node_embedding_dim: int | None = None,
    ):
        super().__init__()
        self.num_nodes = int(num_nodes)
        self.adj_top_percent = float(adj_top_percent)
        self.use_node_embedding = bool(use_node_embedding)
        emb_dim = int(node_embedding_dim) if node_embedding_dim is not None else int(hidden_dim)
        self.node_embedding = nn.Embedding(self.num_nodes, emb_dim) if self.use_node_embedding else None
        input_dim = emb_dim if self.use_node_embedding else self.num_nodes
        layers = []
        for layer_idx in range(max(1, int(num_layers))):
            in_dim = input_dim if layer_idx == 0 else int(hidden_dim)
            layers.append(GCNLayer(in_dim, int(hidden_dim), dropout))
        self.layers = nn.ModuleList(layers)
        self.readout = nn.Sequential(
            nn.LayerNorm(int(hidden_dim)),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), int(num_classes)),
        )

    def _normalize_adj(self, dense_graph: torch.Tensor) -> torch.Tensor:
        adj = 0.5 * (dense_graph + dense_graph.transpose(-1, -2))
        eye = torch.eye(adj.shape[-1], dtype=adj.dtype, device=adj.device).unsqueeze(0)
        adj = adj * (1.0 - eye)
        if self.adj_top_percent < 100.0:
            num_nodes = adj.shape[-1]
            mask = ~torch.eye(num_nodes, dtype=torch.bool, device=adj.device)
            values = adj[:, mask]
            keep_ratio = max(0.0, min(1.0, self.adj_top_percent / 100.0))
            if keep_ratio <= 0.0:
                adj = torch.zeros_like(adj)
            elif keep_ratio < 1.0:
                keep_count = max(1, int(round(values.shape[1] * keep_ratio)))
                top_idx = values.abs().topk(keep_count, dim=1).indices
                keep = torch.zeros_like(values, dtype=torch.bool).scatter_(1, top_idx, True)
                sparse_values = values * keep.to(adj.dtype)
                sparse_adj = torch.zeros_like(adj)
                sparse_adj[:, mask] = sparse_values
                adj = 0.5 * (sparse_adj + sparse_adj.transpose(-1, -2))
        adj = adj + eye
        degree = adj.sum(dim=-1, keepdim=True).clamp_min(1.0e-6)
        deg_inv_sqrt = degree.pow(-0.5)
        return deg_inv_sqrt * adj * deg_inv_sqrt.transpose(-1, -2)

    def forward(self, dense_graph: torch.Tensor) -> torch.Tensor:
        adj = self._normalize_adj(dense_graph)
        if self.use_node_embedding:
            node_idx = torch.arange(self.num_nodes, device=dense_graph.device)
            h = self.node_embedding(node_idx).unsqueeze(0).expand(dense_graph.shape[0], -1, -1)
        else:
            h = 0.5 * (dense_graph + dense_graph.transpose(-1, -2))
        for layer in self.layers:
            h = layer(h, adj)
        h = h.mean(dim=1)
        return self.readout(h)
