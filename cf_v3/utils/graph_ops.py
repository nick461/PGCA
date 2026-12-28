from typing import Tuple

import torch


def offdiag_mask(num_nodes: int, device: torch.device) -> torch.Tensor:
    mask = torch.ones(num_nodes, num_nodes, dtype=torch.bool, device=device)
    mask.fill_diagonal_(False)
    return mask


def _squeeze_graph_channel(x: torch.Tensor) -> torch.Tensor:
    if x.dim() == 4:
        return x.squeeze(1)
    return x


def postprocess_cf_graph(x: torch.Tensor) -> torch.Tensor:
    x = _squeeze_graph_channel(x)
    x = 0.5 * (x + x.transpose(-1, -2))
    num_nodes = x.shape[-1]
    eye = torch.eye(num_nodes, dtype=x.dtype, device=x.device).unsqueeze(0)
    offdiag = (x * (1.0 - eye)).clamp(-1.0, 1.0)
    return offdiag + eye


def postprocess_graph_noise(x: torch.Tensor) -> torch.Tensor:
    x = _squeeze_graph_channel(x)
    x = 0.5 * (x + x.transpose(-1, -2))
    eye = torch.eye(x.shape[-1], dtype=x.dtype, device=x.device).unsqueeze(0)
    return x * (1.0 - eye)


def project_cf_residual(
    source_graph: torch.Tensor,
    cf_graph: torch.Tensor,
    top_percent: float,
    target_anchor: torch.Tensor = None,
    anchor_weight: float = 1.0,
) -> torch.Tensor:
    """Keep a sparse set of undirected counterfactual residual edges.

    ``top_percent=100`` is an identity projection.  Selecting residual edges,
    rather than edges by their absolute graph value, makes the edit budget
    directly interpretable and preserves graph validity after projection.  If a
    target anchor is supplied, edges are ranked by the reduction in absolute
    distance to that anchor, with residual magnitude as a deterministic tie
    breaker.  The anchor is treated as a ranking reference only; it is never
    copied into the generated graph.
    """
    source_dense = postprocess_cf_graph(source_graph)
    cf_dense = postprocess_cf_graph(cf_graph)
    keep_ratio = max(0.0, min(1.0, float(top_percent) / 100.0))
    if keep_ratio >= 1.0:
        return cf_dense
    batch_size, num_nodes, _ = source_dense.shape
    triu = torch.triu_indices(num_nodes, num_nodes, offset=1, device=source_dense.device)
    residual = cf_dense - source_dense
    residual_values = residual[:, triu[0], triu[1]]
    keep_count = int(round(residual_values.shape[1] * keep_ratio))
    if keep_count <= 0:
        return source_dense
    if target_anchor is None:
        score = residual_values.abs()
    else:
        anchor_dense = postprocess_cf_graph(target_anchor).to(source_dense.device)
        if anchor_dense.shape[0] != source_dense.shape[0]:
            if anchor_dense.shape[0] == 1:
                anchor_dense = anchor_dense.expand(source_dense.shape[0], -1, -1)
            else:
                raise ValueError(
                    "target_anchor batch must match source_graph batch or contain one graph"
                )
        if anchor_dense.shape[-2:] != source_dense.shape[-2:]:
            raise ValueError("target_anchor node dimensions must match source_graph")
        anchor_values = anchor_dense[:, triu[0], triu[1]]
        before = (source_dense[:, triu[0], triu[1]] - anchor_values).abs()
        after = (source_dense[:, triu[0], triu[1]] + residual_values - anchor_values).abs()
        anchor_gain = before - after
        weight = max(0.0, float(anchor_weight))
        # Magnitude only breaks ties and keeps the zero-anchor-weight path
        # behavior-compatible with the original residual selector.
        score = weight * anchor_gain + (1.0e-6 * residual_values.abs())
    selected = score.topk(keep_count, dim=1).indices
    mask_values = torch.zeros_like(residual_values).scatter_(1, selected, 1.0)
    mask = torch.zeros(batch_size, num_nodes, num_nodes, dtype=residual.dtype, device=residual.device)
    mask[:, triu[0], triu[1]] = mask_values
    mask = mask + mask.transpose(-1, -2)
    return postprocess_cf_graph(source_dense + residual * mask)


def hard_topk_adjacency(
    dense_graph: torch.Tensor,
    top_percent: float,
    self_loop: bool = False,
) -> torch.Tensor:
    dense_graph = _squeeze_graph_channel(dense_graph)
    adj = 0.5 * (dense_graph + dense_graph.transpose(-1, -2))
    batch_size, num_nodes, _ = adj.shape
    eye = torch.eye(num_nodes, dtype=adj.dtype, device=adj.device).unsqueeze(0)
    adj = adj * (1.0 - eye)
    keep_ratio = max(0.0, min(1.0, float(top_percent) / 100.0))
    if keep_ratio < 1.0:
        mask = offdiag_mask(num_nodes, adj.device)
        values = adj[:, mask]
        if keep_ratio <= 0.0:
            keep = torch.zeros_like(values, dtype=torch.bool)
        else:
            keep_count = max(1, int(round(values.shape[1] * keep_ratio)))
            top_idx = values.abs().topk(keep_count, dim=1).indices
            keep = torch.zeros_like(values, dtype=torch.bool).scatter_(1, top_idx, True)
        sparse_values = values * keep.to(adj.dtype)
        sparse_adj = torch.zeros_like(adj)
        sparse_adj[:, mask] = sparse_values
        adj = 0.5 * (sparse_adj + sparse_adj.transpose(-1, -2))
    if self_loop:
        adj = adj + eye.expand(batch_size, -1, -1)
    return adj


def soft_topk_adjacency(
    dense_graph: torch.Tensor,
    sparsity: float,
    temperature: float,
    self_loop: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    batch_size, num_nodes, _ = dense_graph.shape
    mask = offdiag_mask(num_nodes, dense_graph.device)
    values = dense_graph[:, mask]
    quantile = max(0.0, min(1.0, 1.0 - float(sparsity) / 100.0))
    threshold = torch.quantile(values.detach(), quantile, dim=1, keepdim=True)
    gate = torch.sigmoid((values - threshold) / max(float(temperature), 1e-6))
    soft_values = values * gate
    soft_adj = torch.zeros_like(dense_graph)
    soft_adj[:, mask] = soft_values
    soft_adj = 0.5 * (soft_adj + soft_adj.transpose(-1, -2))
    if self_loop:
        eye = torch.eye(num_nodes, dtype=soft_adj.dtype, device=dense_graph.device).unsqueeze(0)
        soft_adj = soft_adj * (1.0 - eye) + eye
    return soft_adj, gate
