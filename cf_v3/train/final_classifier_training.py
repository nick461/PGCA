import argparse
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from eval.metrics import classifier_metrics, weighted_mean_loss
from model.graph_transformer_classifier import BNTGraphTransformerClassifier
from utils.common import adni_group_key, group_stratified_train_test_split, mean_rows, scalar, scheduled_weight, stratify_labels_or_none
from utils.graph_ops import hard_topk_adjacency


def _select_inner_val_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    tiebreak: str = "nearest_half",
) -> tuple[float, float]:
    """Choose a binary threshold from inner-validation BACC only."""
    unique = np.unique(np.asarray(probabilities, dtype=float))
    midpoints = (unique[:-1] + unique[1:]) / 2.0 if len(unique) > 1 else unique
    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], midpoints)))
    scored = [
        (float(balanced_accuracy_score(labels, probabilities >= threshold)), float(threshold))
        for threshold in candidates
    ]
    best_bacc = max(score for score, _ in scored)
    ties = [value for score, value in scored if np.isclose(score, best_bacc)]
    if str(tiebreak).lower() == "spe":
        def val_spe(threshold: float) -> float:
            pred = probabilities >= threshold
            true_neg = float(np.sum((labels == 0) & (~pred)))
            false_pos = float(np.sum((labels == 0) & pred))
            return true_neg / max(true_neg + false_pos, 1.0)
        threshold = max(ties, key=lambda value: (val_spe(value), -abs(value - 0.5), -value))
    else:
        threshold = min(ties, key=lambda value: (abs(value - 0.5), value))
    return threshold, best_bacc


def _split_final_classifier_train_val_with_effect(
    graphs: torch.Tensor,
    labels: torch.Tensor,
    sample_weights: torch.Tensor,
    effect_prior: torch.Tensor,
    effect_edge_prior: torch.Tensor,
    effect_mask: torch.Tensor,
    args: argparse.Namespace,
    sample_ids: Optional[np.ndarray] = None,
) -> Tuple[TensorDataset, torch.Tensor, torch.Tensor, torch.Tensor]:
    val_size = float(getattr(args, "final_classifier_val_size", 0.0))
    if val_size <= 0.0 or len(labels) < 4:
        train_ds = TensorDataset(
            graphs.cpu(),
            labels.cpu(),
            sample_weights.cpu().float(),
            effect_prior.cpu().float(),
            effect_edge_prior.cpu().float(),
            effect_mask.cpu().float(),
            graphs.cpu(),
        )
        return train_ds, graphs.cpu(), labels.cpu(), sample_weights.cpu().float()

    indices = np.arange(len(labels))
    val_seed = int(getattr(args, "final_classifier_val_seed", args.random_seed))
    if sample_ids is not None and len(sample_ids) == len(labels):
        train_idx, val_idx = group_stratified_train_test_split(
            indices,
            labels.cpu().numpy(),
            np.asarray([adni_group_key(item) for item in sample_ids], dtype=object),
            test_size=val_size,
            random_state=val_seed,
        )
    else:
        train_idx, val_idx = train_test_split(
            indices,
            test_size=val_size,
            random_state=val_seed,
            stratify=stratify_labels_or_none(labels),
        )
    train_ds = TensorDataset(
        graphs[train_idx].cpu(),
        labels[train_idx].cpu(),
        sample_weights[train_idx].cpu().float(),
        effect_prior[train_idx].cpu().float(),
        effect_edge_prior[train_idx].cpu().float(),
        effect_mask[train_idx].cpu().float(),
        graphs[train_idx].cpu(),
    )
    return (
        train_ds,
        graphs[val_idx].cpu(),
        labels[val_idx].cpu(),
        sample_weights[val_idx].cpu().float(),
    )


def _normalized_distribution(values: torch.Tensor, eps: float = 1.0e-6) -> torch.Tensor:
    values = values.clamp_min(0.0)
    return (values + eps) / (values.sum(dim=-1, keepdim=True) + eps * values.shape[-1])


def _normalized_edge_distribution(matrix: torch.Tensor, eps: float = 1.0e-6) -> torch.Tensor:
    matrix = matrix.abs()
    matrix = 0.5 * (matrix + matrix.transpose(-1, -2))
    num_nodes = matrix.shape[-1]
    eye = torch.eye(num_nodes, dtype=matrix.dtype, device=matrix.device).unsqueeze(0)
    matrix = matrix * (1.0 - eye)
    flat = matrix.reshape(matrix.shape[0], -1)
    offdiag = (1.0 - eye).reshape(1, -1).bool()
    probs = torch.zeros_like(flat)
    scores = flat[:, offdiag.squeeze(0)].clamp_min(0.0)
    denom = scores.sum(dim=-1, keepdim=True) + eps * scores.shape[-1]
    probs[:, offdiag.squeeze(0)] = (scores + eps) / denom
    return probs


def _cf_node_effect_prior(
    source_graphs: torch.Tensor,
    cf_graphs: torch.Tensor,
    eps: float = 1.0e-6,
    prior_topk: int = 0,
    effect_top_percent: float = 100.0,
) -> torch.Tensor:
    diff = (cf_graphs.float() - source_graphs.float()).abs()
    diff = hard_topk_adjacency(diff, top_percent=effect_top_percent, self_loop=False)
    node_effect = diff.sum(dim=-1)
    if int(prior_topk) > 0:
        k = max(1, min(int(prior_topk), node_effect.shape[-1]))
        keep_idx = node_effect.topk(k, dim=-1).indices
        mask = torch.zeros_like(node_effect).scatter_(dim=-1, index=keep_idx, value=1.0)
        node_effect = node_effect * mask
    return _normalized_distribution(node_effect, eps=eps).cpu()


def _cf_edge_effect_prior(
    source_graphs: torch.Tensor,
    cf_graphs: torch.Tensor,
    eps: float = 1.0e-6,
    prior_top_percent: float = 100.0,
    effect_top_percent: float = 100.0,
) -> torch.Tensor:
    diff = (cf_graphs.float() - source_graphs.float()).abs()
    diff = hard_topk_adjacency(diff, top_percent=effect_top_percent, self_loop=False)
    if float(prior_top_percent) < 100.0:
        diff = hard_topk_adjacency(diff, top_percent=prior_top_percent, self_loop=False)
    return _normalized_edge_distribution(diff, eps=eps).cpu()


def _attention_roi_distribution(
    attention: torch.Tensor,
    eps: float = 1.0e-6,
) -> torch.Tensor:
    roi_scores = attention.mean(dim=(1, 2, 3))
    return _normalized_distribution(roi_scores, eps=eps)


def _js_divergence(probs: torch.Tensor, target: torch.Tensor, eps: float = 1.0e-6) -> torch.Tensor:
    probs = _normalized_distribution(probs, eps=eps)
    target = _normalized_distribution(target, eps=eps)
    midpoint = 0.5 * (probs + target)
    return 0.5 * (
        F.kl_div((midpoint + eps).log(), probs, reduction="none").sum(dim=-1)
        + F.kl_div((midpoint + eps).log(), target, reduction="none").sum(dim=-1)
    )


def _js_divergence_from_probs(probs: torch.Tensor, target: torch.Tensor, eps: float = 1.0e-6) -> torch.Tensor:
    probs = probs.clamp_min(0.0)
    target = target.clamp_min(0.0)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(eps)
    target = target / target.sum(dim=-1, keepdim=True).clamp_min(eps)
    midpoint = 0.5 * (probs + target)
    probs_term = torch.where(
        probs > 0.0,
        probs * ((probs + eps).log() - (midpoint + eps).log()),
        torch.zeros_like(probs),
    )
    target_term = torch.where(
        target > 0.0,
        target * ((target + eps).log() - (midpoint + eps).log()),
        torch.zeros_like(target),
    )
    return 0.5 * (probs_term.sum(dim=-1) + target_term.sum(dim=-1))


def _triangular_discrimination_from_probs(
    probs: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1.0e-6,
) -> torch.Tensor:
    """Return one-half triangular discrimination, bounded in [0, 1]."""
    probs = probs.clamp_min(0.0)
    target = target.clamp_min(0.0)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(eps)
    target = target / target.sum(dim=-1, keepdim=True).clamp_min(eps)
    return 0.5 * (probs - target).square().div((probs + target).clamp_min(eps)).sum(dim=-1)


def _squared_hellinger_distance_from_probs(
    probs: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1.0e-6,
) -> torch.Tensor:
    """Return squared Hellinger distance, bounded in [0, 1]."""
    probs = probs.clamp_min(0.0)
    target = target.clamp_min(0.0)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(eps)
    target = target / target.sum(dim=-1, keepdim=True).clamp_min(eps)
    coefficient = (probs.clamp_min(eps) * target.clamp_min(eps)).sqrt().sum(dim=-1)
    return (1.0 - coefficient).clamp_min(0.0)


def _attribution_alignment_distance(
    probs: torch.Tensor,
    target: torch.Tensor,
    distance: str,
    eps: float,
) -> torch.Tensor:
    if distance == "js":
        return _js_divergence_from_probs(probs, target, eps=eps)
    if distance == "triangular":
        return _triangular_discrimination_from_probs(probs, target, eps=eps)
    if distance == "hellinger":
        return _squared_hellinger_distance_from_probs(probs, target, eps=eps)
    raise ValueError(f"Unsupported final_attribution_causal_distance: {distance!r}")


def _topk_overlap(probs: torch.Tensor, target: torch.Tensor, topk: int) -> torch.Tensor:
    k = max(1, min(int(topk), probs.shape[-1]))
    pred_idx = probs.topk(k, dim=-1).indices
    target_idx = target.topk(k, dim=-1).indices
    matches = pred_idx.unsqueeze(-1).eq(target_idx.unsqueeze(-2)).any(dim=-1).float()
    return matches.mean(dim=-1)


def _attribution_alignment_loss(
    dense: torch.Tensor,
    logits: torch.Tensor,
    labels: torch.Tensor,
    edge_prior: torch.Tensor,
    sample_weights: torch.Tensor,
    effect_mask: torch.Tensor,
    distance: str,
    eps: float,
) -> torch.Tensor:
    active_weight = sample_weights * effect_mask
    if float(active_weight.detach().sum().cpu().item()) <= 0.0:
        return torch.zeros((), dtype=logits.dtype, device=logits.device)
    selected_logits = logits.gather(1, labels.view(-1, 1)).squeeze(1)
    grads = torch.autograd.grad(
        selected_logits.sum(),
        dense,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    attribution = _normalized_edge_distribution(grads, eps=eps)
    target = edge_prior.clamp_min(0.0)
    target = target / target.sum(dim=-1, keepdim=True).clamp_min(eps)
    alignment_per_sample = _attribution_alignment_distance(
        attribution,
        target,
        distance=distance,
        eps=eps,
    )
    return weighted_mean_loss(alignment_per_sample, active_weight)


@torch.no_grad()
def _attention_causal_metrics(
    classifier: BNTGraphTransformerClassifier,
    cf_graphs: Optional[torch.Tensor],
    cf_effect_prior: Optional[torch.Tensor],
    prefix: str,
    device: torch.device,
    topk: int,
    eps: float,
) -> Dict[str, float]:
    if cf_graphs is None or cf_effect_prior is None or len(cf_graphs) == 0:
        return {}
    classifier.eval()
    batch_size = 16
    rows = []
    for start in range(0, len(cf_graphs), batch_size):
        dense = cf_graphs[start : start + batch_size].to(device)
        prior = cf_effect_prior[start : start + batch_size].to(device)
        _, attention = classifier(dense, return_attention=True)
        attn_dist = _attention_roi_distribution(attention, eps=eps)
        js = _js_divergence(attn_dist, prior, eps=eps)
        overlap = _topk_overlap(attn_dist, prior, topk=topk)
        cosine = F.cosine_similarity(attn_dist, prior, dim=-1)
        entropy = -(attn_dist * (attn_dist + eps).log()).sum(dim=-1)
        rows.append(
            {
                "js": scalar(js.mean()),
                "topk_overlap": scalar(overlap.mean()),
                "cosine": scalar(cosine.mean()),
                "attention_entropy": scalar(entropy.mean()),
            }
        )
    row = mean_rows(rows)
    return {
        f"{prefix}_attention_causal_js": row.get("js", 0.0),
        f"{prefix}_attention_causal_topk_overlap": row.get("topk_overlap", 0.0),
        f"{prefix}_attention_causal_cosine": row.get("cosine", 0.0),
        f"{prefix}_attention_entropy": row.get("attention_entropy", 0.0),
    }


def build_final_classifier(args: argparse.Namespace, num_classes: int):
    arch = str(getattr(args, "final_classifier_arch", "bnt_transformer"))
    if arch not in {"bnt", "bnt_transformer", "bnt_sparse_transformer"}:
        raise ValueError("Final stage only supports BNT transformer classifiers")
    return BNTGraphTransformerClassifier(
        num_nodes=int(args.nodes),
        num_classes=int(num_classes),
        hidden_dim=int(args.final_classifier_hidden_dim),
        num_layers=int(getattr(args, "final_transformer_layers", 2)),
        num_heads=int(getattr(args, "final_transformer_heads", 4)),
        ff_multiplier=float(getattr(args, "final_transformer_ff_multiplier", 4.0)),
        dropout=float(getattr(args, "final_transformer_dropout", 0.15)),
        sparse_top_percent=float(getattr(args, "final_sparse_top_percent", 30.0)),
        cluster_count=int(getattr(args, "final_bnt_cluster_count", 100)),
        assignment_hidden_dim=int(getattr(args, "final_bnt_assignment_hidden_dim", 32)),
        readout_dim=int(getattr(args, "final_bnt_readout_dim", 8)),
        fc_hidden_dim=int(getattr(args, "final_bnt_fc_hidden_dim", 256)),
        fc_mid_dim=int(getattr(args, "final_bnt_fc_mid_dim", 32)),
        freeze_centers=bool(getattr(args, "final_bnt_freeze_centers", True)),
        project_assignment=bool(getattr(args, "final_bnt_project_assignment", True)),
        orthogonal_centers=bool(getattr(args, "final_bnt_orthogonal_centers", True)),
        use_roi_embedding=bool(getattr(args, "final_bnt_use_roi_embedding", False)),
        input_projection=str(getattr(args, "final_bnt_input_projection", "auto")),
    )


def _batch_class_balanced_weights(y: torch.Tensor, num_classes: int) -> torch.Tensor:
    counts = torch.bincount(y.detach().cpu(), minlength=int(num_classes)).float().to(y.device)
    inv = torch.where(counts > 0, counts.sum() / counts.clamp_min(1.0), torch.zeros_like(counts))
    weights = inv[y]
    return weights / weights.mean().clamp_min(1.0e-6)


def _dataset_class_balanced_weights(y: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Return fixed inverse-frequency weights for one full training branch."""
    return _batch_class_balanced_weights(y, num_classes)


@torch.no_grad()
def _cf_direction_metrics(
    classifier: BNTGraphTransformerClassifier,
    source_graphs: torch.Tensor,
    cf_graphs: torch.Tensor,
    target_labels: torch.Tensor,
    prefix: str,
    device: torch.device,
) -> Dict[str, float]:
    """Measure whether each source class crosses the intended CF direction.

    CF labels encode the target class.  Keeping the two source directions
    separate makes an aggregate CF CE trend interpretable when class-0-to-1
    and class-1-to-0 edits have different transfer quality.
    """
    if len(target_labels) == 0:
        return {}
    classifier.eval()
    source_logits = classifier(source_graphs.to(device))
    cf_logits = classifier(cf_graphs.to(device))
    if source_logits.shape[1] != 2 or cf_logits.shape[1] != 2:
        return {}
    target = target_labels.to(device)
    source_labels = 1 - target
    target_mask = F.one_hot(target, num_classes=2).bool()
    source_target_logits = source_logits.gather(1, target.view(-1, 1)).squeeze(1)
    cf_target_logits = cf_logits.gather(1, target.view(-1, 1)).squeeze(1)
    source_other_logits = source_logits.masked_fill(target_mask, -torch.inf).max(dim=1).values
    cf_other_logits = cf_logits.masked_fill(target_mask, -torch.inf).max(dim=1).values
    source_target_probability = source_logits.softmax(dim=1).gather(1, target.view(-1, 1)).squeeze(1)
    cf_target_probability = cf_logits.softmax(dim=1).gather(1, target.view(-1, 1)).squeeze(1)
    cf_target_success = cf_logits.argmax(dim=1).eq(target)

    def summarise(mask: torch.Tensor, name: str) -> Dict[str, float]:
        if not mask.any():
            return {}
        source_probability = source_target_probability[mask]
        cf_probability = cf_target_probability[mask]
        source_margin = source_target_logits[mask] - source_other_logits[mask]
        cf_margin = cf_target_logits[mask] - cf_other_logits[mask]
        return {
            f"{name}_pairs": float(mask.sum().item()),
            f"{name}_source_target_probability": scalar(source_probability.mean()),
            f"{name}_cf_target_probability": scalar(cf_probability.mean()),
            f"{name}_target_probability_gain": scalar((cf_probability - source_probability).mean()),
            f"{name}_source_target_margin": scalar(source_margin.mean()),
            f"{name}_cf_target_margin": scalar(cf_margin.mean()),
            f"{name}_target_margin_gain": scalar((cf_margin - source_margin).mean()),
            f"{name}_target_success": scalar(cf_target_success[mask].float().mean()),
        }

    output = summarise(torch.ones_like(source_labels, dtype=torch.bool), prefix)
    for source_label in range(2):
        target_label = 1 - source_label
        output.update(
            summarise(
                source_labels.eq(source_label),
                f"{prefix}_source_{source_label}_to_{target_label}",
            )
        )
    return output


def train_final_classifier(
    train_graphs: torch.Tensor,
    train_labels: torch.Tensor,
    original_train_graphs: torch.Tensor,
    original_train_labels: torch.Tensor,
    cf_train_graphs: Optional[torch.Tensor],
    cf_train_labels: Optional[torch.Tensor],
    test_graphs: torch.Tensor,
    test_labels: torch.Tensor,
    num_classes: int,
    args: argparse.Namespace,
    metric_prefix: str = "final_cf_aug",
    train_sample_weights: Optional[torch.Tensor] = None,
    cf_train_sample_weights: Optional[torch.Tensor] = None,
    val_graphs: Optional[torch.Tensor] = None,
    val_labels: Optional[torch.Tensor] = None,
    val_sample_weights: Optional[torch.Tensor] = None,
    cf_source_graphs: Optional[torch.Tensor] = None,
    effect_pairing_source: str = "",
    train_sample_ids: Optional[np.ndarray] = None,
    cf_target_anchor_graphs: Optional[torch.Tensor] = None,
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    epochs = int(args.final_classifier_epochs)
    if epochs <= 0:
        return {}, []
    device = torch.device(args.device)
    classifier = build_final_classifier(args, num_classes).to(device)
    sparse_top_percent = float(getattr(args, "final_sparse_top_percent", 30.0))
    train_graphs = hard_topk_adjacency(train_graphs.cpu().float(), sparse_top_percent, self_loop=False)
    original_train_graphs = hard_topk_adjacency(
        original_train_graphs.cpu().float(),
        sparse_top_percent,
        self_loop=False,
    )
    test_graphs = hard_topk_adjacency(test_graphs.cpu().float(), sparse_top_percent, self_loop=False)
    train_labels = train_labels.cpu().long()
    original_train_labels = original_train_labels.cpu().long()
    test_labels = test_labels.cpu().long()
    if train_sample_weights is None:
        train_sample_weights = torch.ones(len(train_labels), dtype=torch.float32)
    train_sample_weights = train_sample_weights.cpu().float()
    class_balance_enabled = bool(getattr(args, "final_classifier_class_balance", True))
    class_balance_mode = str(getattr(args, "final_classifier_class_balance_mode", "batch"))
    if class_balance_mode not in {"batch", "dataset"}:
        raise ValueError(
            "final_classifier_class_balance_mode must be 'batch' or 'dataset', "
            f"got {class_balance_mode!r}"
        )
    if class_balance_enabled and class_balance_mode == "dataset":
        train_sample_weights = train_sample_weights * _dataset_class_balanced_weights(
            train_labels, num_classes
        ).cpu()

    attention_causal_weight = float(getattr(args, "final_attention_causal_weight", 0.0))
    attention_causal_eps = float(getattr(args, "final_attention_causal_eps", 1.0e-6))
    attention_causal_topk = int(getattr(args, "final_attention_causal_eval_topk", 20))
    attention_causal_warmup = int(getattr(args, "final_attention_causal_warmup_epochs", 0))
    attention_causal_ramp = int(getattr(args, "final_attention_causal_ramp_epochs", 0))
    attention_causal_prior_topk = int(getattr(args, "final_attention_causal_prior_topk", 0))
    attribution_causal_weight = float(getattr(args, "final_attribution_causal_weight", 0.0))
    attribution_causal_warmup = int(getattr(args, "final_attribution_causal_warmup_epochs", 0))
    attribution_causal_ramp = int(getattr(args, "final_attribution_causal_ramp_epochs", 0))
    attribution_causal_top_percent = float(getattr(args, "final_attribution_causal_top_percent", 100.0))
    attribution_gradient_point = str(getattr(args, "final_attribution_gradient_point", "cf"))
    attribution_causal_distance = str(getattr(args, "final_attribution_causal_distance", "js"))
    cf_classification_weight = max(
        float(getattr(args, "final_cf_classification_weight", 1.0)),
        0.0,
    )
    cf_directional_weight = max(
        float(getattr(args, "final_cf_directional_weight", 0.0)),
        0.0,
    )
    cf_directional_margin = float(getattr(args, "final_cf_directional_margin", 0.0))
    cf_directional_target0_multiplier = max(
        float(getattr(args, "final_cf_directional_target0_multiplier", 1.0)),
        0.0,
    )
    cf_label_smoothing = min(
        1.0,
        max(0.0, float(getattr(args, "final_cf_label_smoothing", 0.0))),
    )
    cf_directional_dropout_free = bool(
        getattr(args, "final_cf_directional_dropout_free", False)
    )
    effect_sparse_top_percent = float(
        getattr(args, "final_effect_sparse_top_percent", sparse_top_percent)
    )
    real_effect_prior = torch.zeros(
        (len(train_labels), int(args.nodes)),
        dtype=torch.float32,
    )
    edge_dim = int(args.nodes) * int(args.nodes)
    real_effect_edge_prior = torch.zeros(
        (len(train_labels), edge_dim),
        dtype=torch.float32,
    )
    real_effect_mask = torch.zeros(len(train_labels), dtype=torch.float32)
    cf_effect_prior = None
    cf_effect_edge_prior = None
    cf_effect_mask = None
    cf_has_data = (
        cf_train_graphs is not None
        and cf_train_labels is not None
        and len(cf_train_labels) > 0
    )
    if cf_has_data:
        cf_train_graphs = cf_train_graphs.cpu().float()
        cf_train_labels = cf_train_labels.cpu().long()
        if cf_train_sample_weights is None:
            cf_train_sample_weights = torch.full(
                (len(cf_train_labels),),
                max(float(getattr(args, "final_cf_sample_weight", 1.0)), 0.0),
                dtype=torch.float32,
            )
        cf_train_sample_weights = cf_train_sample_weights.cpu().float()
        if len(cf_train_sample_weights) != len(cf_train_labels):
            raise ValueError("cf_train_sample_weights must match cf_train_labels")
        if class_balance_enabled and class_balance_mode == "dataset":
            cf_train_sample_weights = cf_train_sample_weights * _dataset_class_balanced_weights(
                cf_train_labels, num_classes
            ).cpu()
    else:
        cf_train_graphs = None
        cf_train_labels = None
        cf_train_sample_weights = None
    if cf_source_graphs is not None:
        cf_source_graphs = cf_source_graphs.cpu().float()
    if cf_target_anchor_graphs is not None:
        cf_target_anchor_graphs = cf_target_anchor_graphs.cpu().float()
    if cf_has_data:
        if cf_source_graphs is None and len(original_train_graphs) >= len(cf_train_labels):
            cf_source_graphs = original_train_graphs[: len(cf_train_labels)].cpu().float()
            if not effect_pairing_source:
                effect_pairing_source = "fallback_ordered"
        cf_residual_scale = float(getattr(args, "final_cf_residual_scale", 1.0))
        if (
            cf_source_graphs is not None
            and len(cf_source_graphs) == len(cf_train_labels)
            and abs(cf_residual_scale - 1.0) > 1.0e-8
        ):
            cf_train_graphs = cf_source_graphs + cf_residual_scale * (cf_train_graphs - cf_source_graphs)
        anchor_blend = min(
            1.0,
            max(0.0, float(getattr(args, "final_cf_anchor_blend", 0.0))),
        )
        if anchor_blend > 0.0:
            if cf_target_anchor_graphs is None:
                raise ValueError("final_cf_anchor_blend requires cf_target_anchor_graphs")
            if cf_target_anchor_graphs.shape != cf_train_graphs.shape:
                raise ValueError("cf_target_anchor_graphs must match cf_train_graphs")
            # Correct only the already scaled diffusion residual toward the
            # same phenotype-matched target anchor used during sampling.
            cf_train_graphs = cf_train_graphs + anchor_blend * (
                cf_target_anchor_graphs - cf_train_graphs
            )
        cf_train_graphs = hard_topk_adjacency(
            cf_train_graphs,
            sparse_top_percent,
            self_loop=False,
        )
    if cf_source_graphs is not None:
        cf_source_graphs = hard_topk_adjacency(
            cf_source_graphs,
            sparse_top_percent,
            self_loop=False,
        )
    uses_external_val = val_graphs is not None and val_labels is not None
    if uses_external_val:
        if val_sample_weights is None:
            val_sample_weights = torch.ones(len(val_labels), dtype=torch.float32)
        real_train_ds = TensorDataset(
            train_graphs.cpu(),
            train_labels.cpu(),
            train_sample_weights.cpu().float(),
            real_effect_prior.cpu().float(),
            real_effect_edge_prior.cpu().float(),
            real_effect_mask.cpu().float(),
            train_graphs.cpu(),
        )
        val_graphs = hard_topk_adjacency(val_graphs.cpu().float(), sparse_top_percent, self_loop=False)
        val_labels = val_labels.cpu().long()
        val_sample_weights = val_sample_weights.cpu().float()
    else:
        real_train_ds, val_graphs, val_labels, val_sample_weights = _split_final_classifier_train_val_with_effect(
            train_graphs,
            train_labels,
            train_sample_weights,
            real_effect_prior,
            real_effect_edge_prior,
            real_effect_mask,
            args,
            sample_ids=train_sample_ids,
        )
    if cf_has_data and cf_source_graphs is not None and len(cf_source_graphs) == len(cf_train_labels):
        cf_effect_prior = _cf_node_effect_prior(
            cf_source_graphs,
            cf_train_graphs,
            eps=attention_causal_eps,
            prior_topk=attention_causal_prior_topk,
            effect_top_percent=effect_sparse_top_percent,
        )
        cf_effect_edge_prior = _cf_edge_effect_prior(
            cf_source_graphs,
            cf_train_graphs,
            eps=attention_causal_eps,
            prior_top_percent=attribution_causal_top_percent,
            effect_top_percent=effect_sparse_top_percent,
        )
        cf_effect_mask = torch.ones(len(cf_train_labels), dtype=torch.float32)
        if not effect_pairing_source:
            effect_pairing_source = "explicit"
    real_loader = DataLoader(real_train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    cf_loader = None
    if cf_has_data and cf_train_sample_weights is not None and float(cf_train_sample_weights.sum().item()) > 0.0:
        if cf_effect_prior is None:
            cf_effect_prior = torch.zeros((len(cf_train_labels), int(args.nodes)), dtype=torch.float32)
        if cf_effect_edge_prior is None:
            cf_effect_edge_prior = torch.zeros((len(cf_train_labels), edge_dim), dtype=torch.float32)
        if cf_effect_mask is None:
            cf_effect_mask = torch.zeros(len(cf_train_labels), dtype=torch.float32)
        cf_ds = TensorDataset(
            cf_train_graphs.cpu(),
            cf_train_labels.cpu(),
            cf_train_sample_weights.cpu().float(),
            cf_effect_prior.cpu().float(),
            cf_effect_edge_prior.cpu().float(),
            cf_effect_mask.cpu().float(),
            cf_source_graphs.cpu() if cf_source_graphs is not None else cf_train_graphs.cpu(),
        )
        cf_loader = DataLoader(cf_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    optimizer = torch.optim.AdamW(
        classifier.parameters(),
        lr=float(args.final_classifier_lr),
        weight_decay=float(args.final_classifier_weight_decay),
    )
    max_grad_norm = float(getattr(args, "final_classifier_max_grad_norm", 1.0))
    loss_gradient_audit_interval = max(
        0,
        int(getattr(args, "final_classifier_loss_gradient_audit_interval", 0)),
    )
    loss_gradient_audit_batches = max(
        1,
        int(getattr(args, "final_classifier_loss_gradient_audit_batches", 1)),
    )
    gradient_balance_enabled = bool(
        getattr(args, "final_classifier_gradient_balance_enabled", False)
    )
    gradient_balance_refresh_interval = max(
        0,
        int(
            getattr(
                args,
                "final_classifier_gradient_balance_refresh_interval_batches",
                0,
            )
        ),
    )
    gradient_balance_ratios = {
        "cf_ce": max(
            0.0,
            float(getattr(args, "final_classifier_gradient_balance_cf_ce_ratio", 0.0)),
        ),
        "cf_attention": max(
            0.0,
            float(getattr(args, "final_classifier_gradient_balance_attention_ratio", 0.0)),
        ),
        "cf_attribution": max(
            0.0,
            float(getattr(args, "final_classifier_gradient_balance_attribution_ratio", 0.0)),
        ),
    }
    gradient_balance_min_scale = max(
        0.0,
        float(getattr(args, "final_classifier_gradient_balance_min_scale", 0.0)),
    )
    gradient_balance_max_scales = {
        "cf_ce": max(
            gradient_balance_min_scale,
            float(getattr(args, "final_classifier_gradient_balance_cf_ce_max_scale", 1.0)),
        ),
        "cf_attention": max(
            gradient_balance_min_scale,
            float(getattr(args, "final_classifier_gradient_balance_attention_max_scale", 1.0)),
        ),
        "cf_attribution": max(
            gradient_balance_min_scale,
            float(getattr(args, "final_classifier_gradient_balance_attribution_max_scale", 1.0)),
        ),
    }
    cf_pcgrad_enabled = bool(getattr(args, "final_classifier_cf_pcgrad_enabled", False))
    cf_pcgrad_conflict_threshold = float(
        getattr(args, "final_classifier_cf_pcgrad_conflict_threshold", 0.0)
    )
    trainable_parameters = tuple(
        parameter for parameter in classifier.parameters() if parameter.requires_grad
    )
    history = []
    use_early_stopping = bool(getattr(args, "final_classifier_early_stopping", False))
    patience = max(1, int(getattr(args, "final_classifier_patience", epochs)))
    min_improvement = float(getattr(args, "final_classifier_min_improvement", 0.0))
    restore_best = bool(getattr(args, "final_classifier_restore_best", True))
    save_last_checkpoint = bool(getattr(args, "final_classifier_save_last_checkpoint", False))
    monitor_test_during_training = bool(
        getattr(args, "final_classifier_monitor_test_during_training", True)
    )
    best_state = None
    best_epoch = 0
    best_val_bacc = -float("inf")
    stale_epochs = 0
    early_stopped = False
    checkpoint_dir = None
    save_checkpoints = not bool(getattr(args, "no_save_checkpoints", False))
    if save_checkpoints:
        output_dir = str(getattr(args, "output_dir", "."))
        checkpoint_dir = f"{output_dir}/checkpoints"
        import os

        os.makedirs(checkpoint_dir, exist_ok=True)

    def batch_loss(
        dense: torch.Tensor,
        y: torch.Tensor,
        weight: torch.Tensor,
        effect_prior: torch.Tensor,
        effect_edge_prior: torch.Tensor,
        effect_mask: torch.Tensor,
        attribution_graph: torch.Tensor,
        effective_attention_weight: float,
        effective_attribution_weight: float,
        classification_weight: float,
        directional_weight: float,
        label_smoothing: float,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        dense = dense.to(device)
        y = y.to(device)
        weight = weight.to(device)
        effect_prior = effect_prior.to(device)
        effect_edge_prior = effect_edge_prior.to(device)
        effect_mask = effect_mask.to(device)
        active_effect = float(effect_mask.sum().detach().cpu().item()) > 0.0
        need_attribution = effective_attribution_weight > 0.0 and active_effect
        need_attention = (effective_attention_weight > 0.0 or need_attribution) and active_effect
        attention = None
        if need_attribution and attribution_gradient_point != "source":
            dense = dense.detach().requires_grad_(True)
        if need_attention:
            logits, attention = classifier(dense, return_attention=True)
        else:
            logits = classifier(dense)
        loss_per_sample = F.cross_entropy(
            logits,
            y,
            reduction="none",
            label_smoothing=float(label_smoothing),
        )
        if class_balance_enabled and class_balance_mode == "batch":
            weight = weight * _batch_class_balanced_weights(y, num_classes)
        ce_loss = weighted_mean_loss(loss_per_sample, weight)
        alignment_loss = torch.zeros((), dtype=ce_loss.dtype, device=ce_loss.device)
        attribution_loss = torch.zeros((), dtype=ce_loss.dtype, device=ce_loss.device)
        directional_loss = torch.zeros((), dtype=ce_loss.dtype, device=ce_loss.device)
        if attention is not None:
            attn_dist = _attention_roi_distribution(attention, eps=attention_causal_eps)
            alignment_per_sample = _js_divergence(
                attn_dist,
                effect_prior,
                eps=attention_causal_eps,
            )
            alignment_loss = weighted_mean_loss(
                alignment_per_sample,
                weight * effect_mask,
            )
        if need_attribution:
            attribution_dense = dense
            attribution_logits = logits
            if attribution_gradient_point == "source":
                attribution_dense = attribution_graph.to(device).detach().requires_grad_(True)
                # The attention-return path avoids the fused kernel whose second
                # derivative is unavailable when backpropagating the attribution loss.
                attribution_logits, _ = classifier(attribution_dense, return_attention=True)
            attribution_loss = _attribution_alignment_loss(
                attribution_dense,
                attribution_logits,
                y,
                effect_edge_prior,
                weight,
                effect_mask,
                distance=attribution_causal_distance,
                eps=attention_causal_eps,
            )
        if directional_weight > 0.0:
            directional_logits = logits
            if cf_directional_dropout_free:
                was_training = classifier.training
                classifier.eval()
                try:
                    directional_logits = classifier(dense)
                    source_logits = classifier(attribution_graph.to(device))
                finally:
                    classifier.train(was_training)
            else:
                source_logits = classifier(attribution_graph.to(device))
            target_logits = directional_logits.gather(1, y.view(-1, 1)).squeeze(1)
            target_mask = F.one_hot(y, num_classes=num_classes).bool()
            strongest_other = directional_logits.masked_fill(target_mask, -torch.inf).max(dim=1).values
            source_target_logits = source_logits.gather(1, y.view(-1, 1)).squeeze(1)
            source_other = source_logits.masked_fill(target_mask, -torch.inf).max(dim=1).values
            target_margin_change = (target_logits - strongest_other) - (
                source_target_logits - source_other
            )
            directional_per_sample = F.softplus(
                float(cf_directional_margin) - target_margin_change
            )
            # Target label 0 corresponds to the source-class-1 -> target-class-0 CF branch.
            directional_sample_weight = weight
            if cf_directional_target0_multiplier != 1.0:
                directional_sample_weight = weight * torch.where(
                    y.eq(0),
                    torch.full_like(weight, cf_directional_target0_multiplier),
                    torch.ones_like(weight),
                )
            directional_loss = weighted_mean_loss(
                directional_per_sample,
                directional_sample_weight,
            )
        classification_term = classification_weight * ce_loss
        attention_term = effective_attention_weight * alignment_loss
        attribution_term = effective_attribution_weight * attribution_loss
        directional_term = directional_weight * directional_loss
        total_loss = classification_term + attention_term + attribution_term + directional_term
        return total_loss, {
            "ce_loss": ce_loss,
            "attention_alignment_loss": alignment_loss,
            "attribution_alignment_loss": attribution_loss,
            "directional_loss": directional_loss,
            "classification_term": classification_term,
            "attention_term": attention_term,
            "attribution_term": attribution_term,
            "directional_term": directional_term,
            "total_loss": total_loss,
        }

    def gradient_components(loss: torch.Tensor) -> Optional[Tuple[Optional[torch.Tensor], ...]]:
        if not loss.requires_grad:
            return None
        gradients = torch.autograd.grad(
            loss,
            trainable_parameters,
            retain_graph=True,
            create_graph=False,
            allow_unused=True,
        )
        return tuple(None if gradient is None else gradient.detach() for gradient in gradients)

    def gradient_norm(gradients: Optional[Tuple[Optional[torch.Tensor], ...]]) -> float:
        if gradients is None:
            return 0.0
        norm_sq = torch.zeros((), dtype=torch.float64, device=device)
        for gradient in gradients:
            if gradient is not None:
                norm_sq = norm_sq + gradient.detach().double().pow(2).sum()
        return float(norm_sq.sqrt().detach().cpu().item())

    def gradient_cosine(
        first: Optional[Tuple[Optional[torch.Tensor], ...]],
        second: Optional[Tuple[Optional[torch.Tensor], ...]],
    ) -> Tuple[float, float]:
        if first is None or second is None:
            return 0.0, 0.0
        dot = torch.zeros((), dtype=torch.float64, device=device)
        first_sq = torch.zeros((), dtype=torch.float64, device=device)
        second_sq = torch.zeros((), dtype=torch.float64, device=device)
        for first_gradient, second_gradient in zip(first, second):
            if first_gradient is not None:
                first_sq = first_sq + first_gradient.detach().double().pow(2).sum()
            if second_gradient is not None:
                second_sq = second_sq + second_gradient.detach().double().pow(2).sum()
            if first_gradient is not None and second_gradient is not None:
                dot = dot + (first_gradient.detach().double() * second_gradient.detach().double()).sum()
        denom = first_sq.sqrt() * second_sq.sqrt()
        if float(denom.detach().cpu().item()) <= 0.0:
            return 0.0, 0.0
        return float((dot / denom).detach().cpu().item()), 1.0

    def cf_objective_terms(
        real_components: Dict[str, torch.Tensor],
        cf_components: Optional[Dict[str, torch.Tensor]],
        cf_weight: float,
        component_scales: Optional[Dict[str, float]] = None,
    ) -> Dict[str, torch.Tensor]:
        zero = torch.zeros_like(real_components["classification_term"])
        scales = component_scales or {}
        terms = {
            "real_ce": real_components["classification_term"],
            "cf_ce": zero,
            "cf_attention": zero,
            "cf_attribution": zero,
            "cf_directional": zero,
        }
        if cf_components is not None:
            terms.update(
                {
                    "cf_ce": float(cf_weight)
                    * float(scales.get("cf_ce", 1.0))
                    * cf_components["classification_term"],
                    "cf_attention": float(cf_weight)
                    * float(scales.get("cf_attention", 1.0))
                    * cf_components["attention_term"],
                    "cf_attribution": float(cf_weight)
                    * float(scales.get("cf_attribution", 1.0))
                    * cf_components["attribution_term"],
                    "cf_directional": float(cf_weight)
                    * float(scales.get("cf_directional", 1.0))
                    * cf_components["directional_term"],
                }
            )
        return terms

    def gradient_balance(
        real_components: Dict[str, torch.Tensor],
        cf_components: Optional[Dict[str, torch.Tensor]],
        cf_weight: float,
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        scales = {
            "cf_ce": 1.0,
            "cf_attention": 1.0,
            "cf_attribution": 1.0,
            "cf_directional": 1.0,
        }
        if cf_components is None:
            return scales, {}
        terms = cf_objective_terms(real_components, cf_components, cf_weight)
        real_gradient_norm = gradient_norm(gradient_components(terms["real_ce"]))
        row = {
            "train_gradient_balance_active": 1.0,
            "train_gradient_balance_real_ce_gradient_norm": real_gradient_norm,
        }
        for name in ("cf_ce", "cf_attention", "cf_attribution"):
            component_gradient_norm = gradient_norm(gradient_components(terms[name]))
            target_gradient_norm = gradient_balance_ratios[name] * real_gradient_norm
            if component_gradient_norm > 0.0 and target_gradient_norm > 0.0:
                scales[name] = min(
                    gradient_balance_max_scales[name],
                    max(
                        gradient_balance_min_scale,
                        target_gradient_norm / component_gradient_norm,
                    ),
                )
            row[f"train_gradient_balance_{name}_gradient_norm"] = component_gradient_norm
            row[f"train_gradient_balance_{name}_target_gradient_norm"] = target_gradient_norm
            row[f"train_gradient_balance_{name}_scale"] = scales[name]
            row[f"train_gradient_balance_{name}_estimated_gradient_norm"] = (
                component_gradient_norm * scales[name]
            )
        return scales, row

    def cf_pcgrad_adjustment(
        real_components: Dict[str, torch.Tensor],
        cf_components: Optional[Dict[str, torch.Tensor]],
        cf_weight: float,
        component_scales: Dict[str, float],
    ) -> Tuple[Optional[Tuple[Optional[torch.Tensor], ...]], float, Dict[str, float]]:
        if cf_components is None:
            return None, 0.0, {}
        terms = cf_objective_terms(
            real_components,
            cf_components,
            cf_weight,
            component_scales=component_scales,
        )
        real_gradients = gradient_components(terms["real_ce"])
        cf_gradients = gradient_components(terms["cf_ce"])
        if real_gradients is None or cf_gradients is None:
            return None, 0.0, {}
        dot = torch.zeros((), dtype=torch.float64, device=device)
        real_norm_sq = torch.zeros((), dtype=torch.float64, device=device)
        cf_norm_sq = torch.zeros((), dtype=torch.float64, device=device)
        for real_gradient, cf_gradient in zip(real_gradients, cf_gradients):
            if real_gradient is not None:
                real_norm_sq = real_norm_sq + real_gradient.detach().double().pow(2).sum()
            if cf_gradient is not None:
                cf_norm_sq = cf_norm_sq + cf_gradient.detach().double().pow(2).sum()
            if real_gradient is not None and cf_gradient is not None:
                dot = dot + (real_gradient.detach().double() * cf_gradient.detach().double()).sum()
        real_norm = float(real_norm_sq.sqrt().detach().cpu().item())
        cf_norm = float(cf_norm_sq.sqrt().detach().cpu().item())
        denom = real_norm * cf_norm
        cosine = float(dot.detach().cpu().item()) / denom if denom > 0.0 else 0.0
        active = (
            cosine < min(cf_pcgrad_conflict_threshold, 0.0)
            and float(dot.detach().cpu().item()) < 0.0
            and float(real_norm_sq.detach().cpu().item()) > 0.0
        )
        coefficient = (
            -float(dot.detach().cpu().item()) / float(real_norm_sq.detach().cpu().item())
            if active
            else 0.0
        )
        row = {
            "train_cf_pcgrad_active": float(active),
            "train_cf_pcgrad_real_ce_gradient_norm": real_norm,
            "train_cf_pcgrad_cf_ce_gradient_norm": cf_norm,
            "train_cf_pcgrad_real_vs_cf_ce_gradient_cosine": cosine,
            "train_cf_pcgrad_projection_fraction": max(0.0, -cosine) if active else 0.0,
            "train_cf_pcgrad_correction_gradient_norm": abs(coefficient) * real_norm,
        }
        return real_gradients if active else None, coefficient, row

    def loss_component_rows(
        prefix: str,
        components: Dict[str, torch.Tensor],
        branch_weight: float,
        component_scales: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        scales = component_scales or {}
        output = {
            f"train_{prefix}_ce_loss": scalar(components["ce_loss"]),
            f"train_{prefix}_attention_alignment_loss": scalar(components["attention_alignment_loss"]),
            f"train_{prefix}_attribution_alignment_loss": scalar(components["attribution_alignment_loss"]),
            f"train_{prefix}_directional_loss": scalar(components["directional_loss"]),
        }
        component_names = {
            "classification": "cf_ce",
            "attention": "cf_attention",
            "attribution": "cf_attribution",
            "directional": "cf_directional",
        }
        total_contribution = torch.zeros_like(components["total_loss"])
        for name, scale_key in component_names.items():
            contribution = (
                float(branch_weight)
                * float(scales.get(scale_key, 1.0))
                * components[f"{name}_term"]
            )
            output[f"train_{prefix}_{name}_contribution"] = scalar(contribution)
            total_contribution = total_contribution + contribution
        output[f"train_{prefix}_total_contribution"] = scalar(total_contribution)
        return output

    def loss_gradient_audit(
        real_components: Dict[str, torch.Tensor],
        cf_components: Optional[Dict[str, torch.Tensor]],
        cf_weight: float,
        total_loss: torch.Tensor,
        component_scales: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        terms = cf_objective_terms(
            real_components,
            cf_components,
            cf_weight,
            component_scales=component_scales,
        )
        gradients = {name: gradient_components(term) for name, term in terms.items()}
        total_gradients = gradient_components(total_loss)
        output = {
            "train_loss_gradient_audit": 1.0,
            "train_audit_total_gradient_norm": gradient_norm(total_gradients),
        }
        component_norm_sum = 0.0
        for name, term in terms.items():
            component_norm = gradient_norm(gradients[name])
            component_norm_sum += component_norm
            output[f"train_audit_{name}_contribution"] = scalar(term)
            output[f"train_audit_{name}_gradient_norm"] = component_norm
        output["train_audit_component_gradient_norm_sum"] = component_norm_sum
        output["train_audit_gradient_cancellation_ratio"] = output[
            "train_audit_total_gradient_norm"
        ] / max(component_norm_sum, 1.0e-12)
        for first, second in (
            ("real_ce", "cf_ce"),
            ("real_ce", "cf_attention"),
            ("real_ce", "cf_attribution"),
            ("real_ce", "cf_directional"),
            ("cf_ce", "cf_attention"),
            ("cf_ce", "cf_attribution"),
            ("cf_ce", "cf_directional"),
            ("cf_attention", "cf_attribution"),
            ("cf_attention", "cf_directional"),
            ("cf_attribution", "cf_directional"),
        ):
            cosine, valid = gradient_cosine(gradients[first], gradients[second])
            key = f"train_audit_{first}_vs_{second}_gradient_cosine"
            output[key] = cosine
            output[f"{key}_valid"] = valid
        return output

    for epoch in range(epochs):
        classifier.train()
        losses = []
        effective_attention_weight = scheduled_weight(
            attention_causal_weight,
            epoch,
            attention_causal_warmup,
            attention_causal_ramp,
        )
        effective_attribution_weight = scheduled_weight(
            attribution_causal_weight,
            epoch,
            attribution_causal_warmup,
            attribution_causal_ramp,
        )
        cf_iter = iter(cf_loader) if cf_loader is not None else None
        gradient_balance_scales = {
            "cf_ce": 1.0,
            "cf_attention": 1.0,
            "cf_attribution": 1.0,
            "cf_directional": 1.0,
        }
        for batch_idx, real_batch in enumerate(real_loader):
            if args.max_train_batches and batch_idx >= args.max_train_batches:
                break
            real_loss, real_components = batch_loss(
                *real_batch,
                effective_attention_weight=effective_attention_weight,
                effective_attribution_weight=effective_attribution_weight,
                classification_weight=1.0,
                directional_weight=0.0,
                label_smoothing=0.0,
            )
            cf_weight = 0.0
            cf_components = None
            if cf_iter is not None:
                try:
                    cf_batch = next(cf_iter)
                except StopIteration:
                    cf_iter = iter(cf_loader)
                    cf_batch = next(cf_iter)
                _, cf_components = batch_loss(
                    *cf_batch,
                    effective_attention_weight=effective_attention_weight,
                    effective_attribution_weight=effective_attribution_weight,
                    classification_weight=cf_classification_weight,
                    directional_weight=cf_directional_weight,
                    label_smoothing=cf_label_smoothing,
                )
                cf_weight = float(cf_batch[2].float().mean().item())
            refresh_gradient_balance = (
                gradient_balance_enabled
                and cf_components is not None
                and (
                    batch_idx == 0
                    or (
                        gradient_balance_refresh_interval > 0
                        and batch_idx % gradient_balance_refresh_interval == 0
                    )
                )
            )
            gradient_balance_row = {}
            if refresh_gradient_balance:
                gradient_balance_scales, gradient_balance_row = gradient_balance(
                    real_components,
                    cf_components,
                    cf_weight,
                )
            cf_terms = cf_objective_terms(
                real_components,
                cf_components,
                cf_weight,
                component_scales=gradient_balance_scales,
            )
            loss = real_loss + sum(
                cf_terms[name]
                for name in ("cf_ce", "cf_attention", "cf_attribution", "cf_directional")
            )
            pcgrad_real_gradients = None
            pcgrad_coefficient = 0.0
            pcgrad_row = {}
            if cf_pcgrad_enabled:
                (
                    pcgrad_real_gradients,
                    pcgrad_coefficient,
                    pcgrad_row,
                ) = cf_pcgrad_adjustment(
                    real_components,
                    cf_components,
                    cf_weight,
                    gradient_balance_scales,
                )
            audit_batch = (
                loss_gradient_audit_interval > 0
                and (epoch + 1) % loss_gradient_audit_interval == 0
                and batch_idx < loss_gradient_audit_batches
            )
            audit_row = (
                loss_gradient_audit(
                    real_components,
                    cf_components,
                    cf_weight,
                    loss,
                    component_scales=gradient_balance_scales,
                )
                if audit_batch
                else {}
            )
            optimizer.zero_grad()
            loss.backward()
            if pcgrad_real_gradients is not None:
                for parameter, real_gradient in zip(trainable_parameters, pcgrad_real_gradients):
                    if real_gradient is None:
                        continue
                    correction = real_gradient * pcgrad_coefficient
                    if parameter.grad is None:
                        parameter.grad = correction.clone()
                    else:
                        parameter.grad.add_(correction)
            grad_norm = torch.nn.utils.clip_grad_norm_(classifier.parameters(), max_grad_norm)
            post_clip_grad_norm_sq = torch.zeros((), dtype=torch.float64, device=device)
            for parameter in trainable_parameters:
                if parameter.grad is not None:
                    post_clip_grad_norm_sq = post_clip_grad_norm_sq + parameter.grad.detach().double().pow(2).sum()
            post_clip_grad_norm = float(post_clip_grad_norm_sq.sqrt().detach().cpu().item())
            optimizer.step()
            loss_row = {
                "train_loss": scalar(loss),
                "train_cf_objective_weight": cf_weight,
                "train_cf_directional_weight": float(cf_directional_weight),
                "train_cf_directional_target0_multiplier": float(cf_directional_target0_multiplier),
                "train_cf_directional_dropout_free": float(cf_directional_dropout_free),
                "train_cf_label_smoothing": float(cf_label_smoothing),
                "train_classifier_class_balance_mode_dataset": float(
                    class_balance_enabled and class_balance_mode == "dataset"
                ),
                "train_attention_causal_effective_weight": float(effective_attention_weight),
                "train_attribution_causal_effective_weight": float(effective_attribution_weight),
                "grad_norm": float(grad_norm.detach().cpu().item()),
                "train_grad_norm_preclip": float(grad_norm.detach().cpu().item()),
                "train_grad_norm_postclip": post_clip_grad_norm,
                "train_grad_clip_fraction": min(
                    1.0,
                    max_grad_norm / max(float(grad_norm.detach().cpu().item()), 1.0e-12),
                ),
                "train_grad_was_clipped": float(
                    float(grad_norm.detach().cpu().item()) > max_grad_norm
                ),
            }
            loss_row.update(loss_component_rows("real", real_components, branch_weight=1.0))
            if cf_components is not None:
                loss_row.update(
                    loss_component_rows(
                        "cf",
                        cf_components,
                        branch_weight=cf_weight,
                        component_scales=gradient_balance_scales,
                    )
                )
                for name, scale in gradient_balance_scales.items():
                    loss_row[f"train_gradient_balance_{name}_scale"] = float(scale)
            loss_row.update(gradient_balance_row)
            loss_row.update(pcgrad_row)
            loss_row.update(audit_row)
            losses.append(loss_row)
        row = mean_rows(losses)
        row["epoch"] = epoch + 1
        val_name = f"{metric_prefix}_val"
        val_metrics = classifier_metrics(
            classifier,
            val_graphs,
            val_labels,
            val_name,
            device,
            sample_weights=val_sample_weights,
        )
        row.update(val_metrics)
        # This diagnostic compares real training fit to the inner validation
        # split. It is evaluated without gradients and excludes outer-test data.
        row.update(
            classifier_metrics(
                classifier,
                original_train_graphs,
                original_train_labels,
                f"{metric_prefix}_train",
                device,
            )
        )
        if cf_has_data and cf_train_graphs is not None and cf_train_labels is not None:
            row.update(
                classifier_metrics(
                    classifier,
                    cf_train_graphs,
                    cf_train_labels,
                    f"{metric_prefix}_cf_train",
                    device,
                    sample_weights=cf_train_sample_weights,
                )
            )
            if cf_source_graphs is not None and len(cf_source_graphs) == len(cf_train_labels):
                row.update(
                    _cf_direction_metrics(
                        classifier,
                        cf_source_graphs,
                        cf_train_graphs,
                        cf_train_labels,
                        f"{metric_prefix}_cf_direction",
                        device,
                    )
                )
        if cf_effect_prior is not None and (epoch + 1) % 10 == 0:
            row.update(
                _attention_causal_metrics(
                    classifier,
                    cf_train_graphs,
                    cf_effect_prior,
                    f"{metric_prefix}_train_cf",
                    device,
                    topk=attention_causal_topk,
                    eps=attention_causal_eps,
                )
            )
        current_val_bacc = float(val_metrics.get(f"{val_name}_bacc", 0.0))
        if current_val_bacc > best_val_bacc + min_improvement:
            best_val_bacc = current_val_bacc
            best_epoch = epoch + 1
            stale_epochs = 0
            best_state = {key: value.detach().cpu().clone() for key, value in classifier.state_dict().items()}
            if checkpoint_dir is not None:
                torch.save(
                    {
                        "epoch": int(best_epoch),
                        "metric_prefix": metric_prefix,
                        "best_val_bacc": float(best_val_bacc),
                        "model_state_dict": best_state,
                        "args": vars(args),
                    },
                    f"{checkpoint_dir}/{metric_prefix}_best.pt",
                )
        else:
            stale_epochs += 1
        if (epoch + 1) % 10 == 0 or epoch == 0 or epoch + 1 == epochs:
            message = (
                f"[{metric_prefix}] epoch={epoch + 1}/{epochs} "
                f"loss={row.get('train_loss', 0.0):.5f} "
                f"val_bacc={current_val_bacc:.4f} best_val_bacc={best_val_bacc:.4f}"
            )
            if monitor_test_during_training:
                test_name = f"{metric_prefix}_test"
                test_metrics = classifier_metrics(classifier, test_graphs, test_labels, test_name, device)
                row.update(test_metrics)
                message += (
                    f" test_acc={test_metrics.get(f'{test_name}_acc', 0.0):.4f} "
                    f"test_bacc={test_metrics.get(f'{test_name}_bacc', 0.0):.4f}"
                )
            print(message)
        history.append(row)
        if use_early_stopping and stale_epochs >= patience:
            early_stopped = True
            print(
                f"[{metric_prefix}] early stopping at epoch={epoch + 1}; "
                f"best_epoch={best_epoch} best_val_bacc={best_val_bacc:.4f}"
            )
            break
    last_epoch = len(history)
    last_metrics = {}
    if monitor_test_during_training:
        last_metrics.update(
            classifier_metrics(
                classifier,
                test_graphs,
                test_labels,
                f"{metric_prefix}_last_test",
                device,
            )
        )
    last_val_metrics = classifier_metrics(
        classifier,
        val_graphs,
        val_labels,
        f"{metric_prefix}_last_val",
        device,
        sample_weights=val_sample_weights,
    )
    last_metrics.update(last_val_metrics)
    selection_metrics: Dict[str, float] = {}
    current_state = {
        key: value.detach().cpu().clone()
        for key, value in classifier.state_dict().items()
    }
    if checkpoint_dir is not None and save_last_checkpoint:
        torch.save(
            {
                "epoch": int(last_epoch),
                "metric_prefix": metric_prefix,
                "model_state_dict": current_state,
                "args": vars(args),
            },
            f"{checkpoint_dir}/{metric_prefix}_last.pt",
        )
    if monitor_test_during_training and best_state is not None:
        classifier.load_state_dict(best_state)
        selection_metrics.update(
            classifier_metrics(
                classifier,
                test_graphs,
                test_labels,
                f"{metric_prefix}_val_best_test",
                device,
            )
        )
    classifier.load_state_dict(current_state)
    if restore_best and best_state is not None:
        classifier.load_state_dict(best_state)
    selected_threshold = None
    if (
        bool(getattr(args, "final_classifier_val_threshold", False))
        and val_graphs is not None
        and val_labels is not None
    ):
        classifier.eval()
        with torch.no_grad():
            val_probs = classifier(val_graphs.to(device)).softmax(dim=1)
        if val_probs.shape[1] == 2:
            selected_threshold, _ = _select_inner_val_threshold(
                val_labels.detach().cpu().numpy(),
                val_probs[:, 1].detach().cpu().numpy(),
                tiebreak=str(getattr(args, "final_classifier_val_threshold_tiebreak", "nearest_half")),
            )
    metrics = {}
    metrics.update(
        classifier_metrics(
            classifier,
            original_train_graphs,
            original_train_labels,
            f"{metric_prefix}_train",
            device,
            positive_threshold=selected_threshold,
        )
    )
    metrics.update(
        classifier_metrics(
            classifier,
            test_graphs,
            test_labels,
            f"{metric_prefix}_test",
            device,
            positive_threshold=selected_threshold,
        )
    )
    if selected_threshold is not None:
        thresholded_val = classifier_metrics(
            classifier,
            val_graphs,
            val_labels,
            f"{metric_prefix}_thresholded_val",
            device,
            sample_weights=val_sample_weights,
            positive_threshold=selected_threshold,
        )
        metrics.update(thresholded_val)
        metrics[f"{metric_prefix}_selected_threshold"] = float(selected_threshold)
    metrics.update(last_metrics)
    metrics.update(selection_metrics)
    if bool(getattr(args, "final_classifier_return_model", False)):
        return metrics, history, classifier
    return metrics, history
