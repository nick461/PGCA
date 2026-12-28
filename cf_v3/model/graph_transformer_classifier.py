import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.graph_ops import hard_topk_adjacency


class AttentionEncoderLayer(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        ff_multiplier: float,
        dropout: float,
    ):
        super().__init__()
        ff_dim = max(int(hidden_dim), int(round(float(ff_multiplier) * int(hidden_dim))))
        self.norm1 = nn.LayerNorm(int(hidden_dim))
        self.attn = nn.MultiheadAttention(
            embed_dim=int(hidden_dim),
            num_heads=max(1, int(num_heads)),
            dropout=float(dropout),
            batch_first=True,
        )
        self.dropout1 = nn.Dropout(float(dropout))
        self.norm2 = nn.LayerNorm(int(hidden_dim))
        self.ff = nn.Sequential(
            nn.Linear(int(hidden_dim), ff_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(ff_dim, int(hidden_dim)),
        )
        self.dropout2 = nn.Dropout(float(dropout))

    def forward(
        self,
        tokens: torch.Tensor,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        normed = self.norm1(tokens)
        attn_out, attn_weights = self.attn(
            normed,
            normed,
            normed,
            need_weights=bool(return_attention),
            average_attn_weights=False,
        )
        tokens = tokens + self.dropout1(attn_out)
        tokens = tokens + self.dropout2(self.ff(self.norm2(tokens)))
        return tokens, attn_weights if return_attention else None


class BNTSoftClusterPool(nn.Module):
    """
    BNT-style soft clustering readout.

    The assignment encoder follows the Brain Network Transformer idea: encode the
    full node-feature matrix, compute soft ROI-to-cluster assignments, and pool
    node representations into a smaller set of latent brain modules.
    """

    def __init__(
        self,
        input_nodes: int,
        hidden_dim: int,
        output_nodes: int,
        assignment_hidden_dim: int = 32,
        freeze_centers: bool = True,
        project_assignment: bool = True,
        orthogonal_centers: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.input_nodes = int(input_nodes)
        self.hidden_dim = int(hidden_dim)
        self.output_nodes = max(1, int(output_nodes))
        self.project_assignment = bool(project_assignment)
        encoder_hidden = max(1, int(assignment_hidden_dim))
        flat_dim = self.input_nodes * self.hidden_dim
        self.assignment_encoder = nn.Sequential(
            nn.Linear(flat_dim, encoder_hidden),
            nn.LeakyReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(encoder_hidden, encoder_hidden),
            nn.LeakyReLU(),
            nn.Linear(encoder_hidden, flat_dim),
        )
        centers = torch.empty(self.output_nodes, self.hidden_dim)
        nn.init.xavier_uniform_(centers)
        if bool(orthogonal_centers) and self.output_nodes <= self.hidden_dim:
            basis = torch.empty(self.hidden_dim, self.output_nodes)
            nn.init.orthogonal_(basis)
            centers = basis.transpose(0, 1).contiguous()
        centers = F.normalize(centers, p=2, dim=-1)
        self.cluster_centers = nn.Parameter(centers, requires_grad=not bool(freeze_centers))

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, node_count, hidden_dim = tokens.shape
        if node_count != self.input_nodes or hidden_dim != self.hidden_dim:
            raise ValueError(
                "BNTSoftClusterPool was built for "
                f"[*, {self.input_nodes}, {self.hidden_dim}], got {tuple(tokens.shape)}"
            )
        encoded = self.assignment_encoder(tokens.reshape(batch_size, -1))
        encoded = encoded.view(batch_size, node_count, hidden_dim)
        if self.project_assignment:
            centers = F.normalize(self.cluster_centers, p=2, dim=-1)
            assignment_scores = torch.matmul(encoded, centers.transpose(0, 1)).pow(2)
            assignment = assignment_scores.softmax(dim=-1)
        else:
            dist_sq = (encoded.unsqueeze(2) - self.cluster_centers.unsqueeze(0).unsqueeze(0)).pow(2).sum(dim=-1)
            numerator = (1.0 + dist_sq).pow(-1.0)
            assignment = numerator / numerator.sum(dim=-1, keepdim=True).clamp_min(1.0e-6)
        pooled = torch.bmm(assignment.transpose(1, 2), tokens)
        return pooled, assignment


class BNTPoolingEncoder(nn.Module):
    def __init__(
        self,
        input_nodes: int,
        hidden_dim: int,
        num_heads: int,
        ff_multiplier: float,
        dropout: float,
        output_nodes: int | None = None,
        assignment_hidden_dim: int = 32,
        freeze_centers: bool = True,
        project_assignment: bool = True,
        orthogonal_centers: bool = True,
    ):
        super().__init__()
        self.encoder = AttentionEncoderLayer(
            hidden_dim=int(hidden_dim),
            num_heads=max(1, int(num_heads)),
            ff_multiplier=float(ff_multiplier),
            dropout=float(dropout),
        )
        self.pool = None
        if output_nodes is not None:
            self.pool = BNTSoftClusterPool(
                input_nodes=int(input_nodes),
                hidden_dim=int(hidden_dim),
                output_nodes=int(output_nodes),
                assignment_hidden_dim=int(assignment_hidden_dim),
                freeze_centers=bool(freeze_centers),
                project_assignment=bool(project_assignment),
                orthogonal_centers=bool(orthogonal_centers),
                dropout=float(dropout),
            )

    def forward(
        self,
        tokens: torch.Tensor,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        tokens, attn = self.encoder(tokens, return_attention=return_attention)
        assignment = None
        if self.pool is not None:
            tokens, assignment = self.pool(tokens)
        return tokens, attn, assignment


class BNTGraphTransformerClassifier(nn.Module):
    def __init__(
        self,
        num_nodes: int,
        num_classes: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        ff_multiplier: float = 4.0,
        dropout: float = 0.15,
        sparse_top_percent: float = 30.0,
        cluster_count: int = 100,
        assignment_hidden_dim: int = 32,
        readout_dim: int = 8,
        fc_hidden_dim: int = 256,
        fc_mid_dim: int = 32,
        freeze_centers: bool = True,
        project_assignment: bool = True,
        orthogonal_centers: bool = True,
        use_roi_embedding: bool = False,
        input_projection: str = "auto",
    ):
        super().__init__()
        self.num_nodes = int(num_nodes)
        self.num_layers = max(1, int(num_layers))
        self.sparse_top_percent = float(sparse_top_percent)
        self.architecture_name = "bnt_sparse_transformer"
        requested_projection = str(input_projection).strip().lower()
        if requested_projection not in {"auto", "identity", "linear"}:
            raise ValueError(
                "input_projection must be one of auto, identity, or linear, "
                f"got {input_projection!r}"
            )
        if requested_projection == "identity" and int(hidden_dim) != self.num_nodes:
            raise ValueError(
                "identity BNT input projection requires "
                f"hidden_dim == num_nodes, got {hidden_dim} and {self.num_nodes}"
            )
        use_identity_projection = requested_projection != "linear" and int(hidden_dim) == self.num_nodes
        self.input_projection = "identity" if use_identity_projection else "linear"
        self.input_proj = nn.Identity() if use_identity_projection else nn.Linear(self.num_nodes, int(hidden_dim))
        self.use_roi_embedding = bool(use_roi_embedding)
        self.roi_embedding = (
            nn.Embedding(self.num_nodes, int(hidden_dim)) if self.use_roi_embedding else None
        )
        pooled_nodes = max(1, min(int(cluster_count), self.num_nodes))
        self.bnt_cluster_count = int(pooled_nodes)
        current_nodes = self.num_nodes
        layers = []
        for layer_idx in range(self.num_layers):
            output_nodes = pooled_nodes if layer_idx == self.num_layers - 1 else None
            layers.append(
                BNTPoolingEncoder(
                    input_nodes=current_nodes,
                    hidden_dim=int(hidden_dim),
                    num_heads=max(1, int(num_heads)),
                    ff_multiplier=float(ff_multiplier),
                    dropout=float(dropout),
                    output_nodes=output_nodes,
                    assignment_hidden_dim=int(assignment_hidden_dim),
                    freeze_centers=bool(freeze_centers),
                    project_assignment=bool(project_assignment),
                    orthogonal_centers=bool(orthogonal_centers),
                )
            )
            if output_nodes is not None:
                current_nodes = int(output_nodes)
        self.encoder_layers = nn.ModuleList(layers)
        self.readout_nodes = int(current_nodes)
        self.dim_reduction = nn.Sequential(
            nn.Linear(int(hidden_dim), int(readout_dim)),
            nn.LeakyReLU(),
            nn.Dropout(float(dropout)),
        )
        self.head = nn.Sequential(
            nn.Linear(self.readout_nodes * int(readout_dim), int(fc_hidden_dim)),
            nn.LeakyReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(fc_hidden_dim), int(fc_mid_dim)),
            nn.LeakyReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(fc_mid_dim), int(num_classes)),
        )

    def _prepare_graph(self, dense_graph: torch.Tensor) -> torch.Tensor:
        return hard_topk_adjacency(
            dense_graph,
            top_percent=self.sparse_top_percent,
            self_loop=False,
        )

    def forward(
        self,
        dense_graph: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        graph = self._prepare_graph(dense_graph)
        batch_size = graph.shape[0]
        tokens = self.input_proj(graph)
        if self.roi_embedding is not None:
            roi_ids = torch.arange(self.num_nodes, dtype=torch.long, device=graph.device)
            tokens = tokens + self.roi_embedding(roi_ids).unsqueeze(0)
        attention_layers = []
        self.last_assignments = []
        for layer in self.encoder_layers:
            tokens, attn, assignment = layer(tokens, return_attention=return_attention)
            if attn is not None:
                attention_layers.append(attn)
            if assignment is not None:
                self.last_assignments.append(assignment)
        reduced = self.dim_reduction(tokens)
        logits = self.head(reduced.reshape(batch_size, -1))
        if not return_attention:
            return logits
        return logits, torch.stack(attention_layers, dim=1)
