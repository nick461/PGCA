import argparse
from contextlib import nullcontext
from typing import Dict, Optional

import torch
import torch.nn.functional as F

from model.diffusion import GraphDiffusion
from model.gin_classifier import GraphVectorProbe
from utils.common import scalar
from utils.graph_ops import postprocess_cf_graph


def sampling_eval_stats(prefix: str, args: argparse.Namespace) -> Dict[str, float]:
    init_is_source = 1.0 if str(getattr(args, "sampling_init", "noise")) == "source_noisy" else 0.0
    update_is_x0_direct = 1.0 if str(getattr(args, "sampling_update", "ddim")) == "x0_direct" else 0.0
    return {
        f"{prefix}_sampling_init_is_source_noisy": init_is_source,
        f"{prefix}_sampling_update_is_x0_direct": update_is_x0_direct,
        f"{prefix}_sampling_t_start_frac": float(getattr(args, "sampling_t_start_frac", 1.0)),
        f"{prefix}_source_init_noise_scale": float(getattr(args, "source_init_noise_scale", 1.0)),
    }


def soundness_score_from_metrics(metrics: Dict[str, float], args: argparse.Namespace, prefix: str = "") -> float:
    key_prefix = f"{prefix}_" if prefix else ""
    effectiveness = float(metrics.get(f"{key_prefix}effectiveness_acc", 0.0))
    reversibility = float(metrics.get(f"{key_prefix}reversibility_mae", 0.0))
    composition_path = float(metrics.get(f"{key_prefix}composition_path_mae", 0.0))
    composition_null = float(metrics.get(f"{key_prefix}composition_null_mae", 0.0))
    target_probability = float(metrics.get(f"{key_prefix}target_probability", 0.0))
    target_prob_excess = max(
        target_probability - float(getattr(args, "soundness_target_prob_high", 0.90)),
        0.0,
    )
    return (
        effectiveness
        - float(getattr(args, "soundness_rev_weight", 1.0)) * reversibility
        - float(getattr(args, "soundness_comp_weight", 1.0)) * composition_path
        - float(getattr(args, "soundness_null_weight", 0.5)) * composition_null
        - float(getattr(args, "soundness_target_prob_penalty_weight", 0.0)) * target_prob_excess
    )


def _offdiag_flat(graphs: torch.Tensor) -> torch.Tensor:
    mask = ~torch.eye(graphs.shape[-1], dtype=torch.bool, device=graphs.device)
    return graphs[:, mask]


def _mean_pairwise_mae(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Mean graph MAE for all pairs without materializing graph-pair tensors."""
    if len(left) == 0 or len(right) == 0:
        return left.new_tensor(0.0)
    left_flat = _offdiag_flat(left)
    right_flat = _offdiag_flat(right)
    return torch.cdist(left_flat, right_flat, p=1).mean() / float(left_flat.shape[1])


def _energy_distance(samples: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    if len(samples) == 0 or len(reference) == 0:
        return samples.new_tensor(0.0)
    return (
        2.0 * _mean_pairwise_mae(samples, reference)
        - _mean_pairwise_mae(samples, samples)
        - _mean_pairwise_mae(reference, reference)
    )


def target_distribution_quality_metrics(
    source_dense: torch.Tensor,
    cf_dense: torch.Tensor,
    target_labels: torch.Tensor,
    reference_graphs: torch.Tensor,
    reference_labels: torch.Tensor,
    args: argparse.Namespace,
    prefix: str,
) -> Dict[str, float]:
    """Measure whether generated graphs move toward empirical target-class data.

    The reference set must be disjoint from the evaluated source graphs.  In the
    UM Stage-I protocol it is the fit split, while the generated samples come
    from the held-out validation split.
    """
    if len(source_dense) == 0 or len(reference_graphs) == 0:
        return {}
    source_dense = postprocess_cf_graph(source_dense)
    cf_dense = postprocess_cf_graph(cf_dense)
    reference_graphs = postprocess_cf_graph(reference_graphs).to(source_dense.device)
    reference_labels = reference_labels.to(source_dense.device)
    target_labels = target_labels.to(source_dense.device)

    source_nearest = []
    cf_nearest = []
    source_energy = []
    cf_energy = []
    energy_weights = []
    for label in torch.unique(target_labels).tolist():
        query_mask = target_labels == int(label)
        target_reference = reference_graphs[reference_labels == int(label)]
        if not query_mask.any() or len(target_reference) == 0:
            continue
        source_group = source_dense[query_mask]
        cf_group = cf_dense[query_mask]
        source_distances = torch.cdist(_offdiag_flat(source_group), _offdiag_flat(target_reference), p=1)
        cf_distances = torch.cdist(_offdiag_flat(cf_group), _offdiag_flat(target_reference), p=1)
        edge_count = float(_offdiag_flat(source_group).shape[1])
        source_nearest.append(source_distances.min(dim=1).values / edge_count)
        cf_nearest.append(cf_distances.min(dim=1).values / edge_count)
        source_energy.append(_energy_distance(source_group, target_reference))
        cf_energy.append(_energy_distance(cf_group, target_reference))
        energy_weights.append(float(query_mask.sum().item()))
    if not source_nearest:
        return {}

    source_nearest_values = torch.cat(source_nearest)
    cf_nearest_values = torch.cat(cf_nearest)
    weights = source_dense.new_tensor(energy_weights)
    source_energy_value = torch.stack(source_energy).mul(weights).sum() / weights.sum().clamp_min(1.0)
    cf_energy_value = torch.stack(cf_energy).mul(weights).sum() / weights.sum().clamp_min(1.0)
    changes = (_offdiag_flat(cf_dense) - _offdiag_flat(source_dense)).abs()
    threshold = max(0.0, float(getattr(args, "stage1_sparse_edit_threshold", 0.01)))
    temperature = max(1.0e-6, float(getattr(args, "sparse_edit_temperature", 0.02)))
    return {
        f"{prefix}_target_nearest_mae_source": scalar(source_nearest_values.mean()),
        f"{prefix}_target_nearest_mae_cf": scalar(cf_nearest_values.mean()),
        f"{prefix}_target_nearest_mae_gain": scalar((source_nearest_values - cf_nearest_values).mean()),
        f"{prefix}_target_closer_fraction": scalar((cf_nearest_values < source_nearest_values).float().mean()),
        f"{prefix}_target_energy_source": scalar(source_energy_value),
        f"{prefix}_target_energy_cf": scalar(cf_energy_value),
        f"{prefix}_target_energy_gain": scalar(source_energy_value - cf_energy_value),
        f"{prefix}_edit_mae": scalar(changes.mean()),
        f"{prefix}_edit_fraction_gt_threshold": scalar((changes > threshold).float().mean()),
        f"{prefix}_edit_activity": scalar((-torch.expm1(-changes / temperature)).mean()),
    }


def stage1_selection_score_from_metrics(
    metrics: Dict[str, float],
    args: argparse.Namespace,
    prefix: str,
) -> float:
    """Combine soundness with target-fidelity criteria for Stage-I selection."""
    soundness_score = float(metrics.get(f"{prefix}_soundness_score", -float("inf")))
    required_quality_keys = (
        f"{prefix}_target_closer_fraction",
        f"{prefix}_target_nearest_mae_gain",
        f"{prefix}_target_energy_gain",
        f"{prefix}_edit_fraction_gt_threshold",
    )
    if any(key not in metrics for key in required_quality_keys):
        return soundness_score
    target_quality_score = (
        float(metrics[f"{prefix}_target_closer_fraction"])
        + float(getattr(args, "stage1_target_proximity_gain_weight", 10.0))
        * float(metrics[f"{prefix}_target_nearest_mae_gain"])
        + float(getattr(args, "stage1_target_energy_gain_weight", 5.0))
        * float(metrics[f"{prefix}_target_energy_gain"])
        - float(getattr(args, "stage1_dense_edit_penalty_weight", 0.0))
        * float(metrics[f"{prefix}_edit_fraction_gt_threshold"])
    )
    mode = str(getattr(args, "stage1_selection_mode", "soundness"))
    if mode == "target_quality":
        return target_quality_score
    if mode == "hybrid":
        return (
            float(getattr(args, "stage1_selection_soundness_weight", 1.0)) * soundness_score
            + float(getattr(args, "stage1_selection_target_quality_weight", 1.0)) * target_quality_score
        )
    return soundness_score


def _sample_cf(
    diffusion: GraphDiffusion,
    source_dense: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    steps: int,
) -> torch.Tensor:
    condition = F.one_hot(labels, num_classes=num_classes).float()
    return diffusion.sample_cf_graph(source_dense, condition, steps, num_samples=1)


def _probe_probs(
    probe: GraphVectorProbe,
    dense_graph: torch.Tensor,
    args: argparse.Namespace,
) -> torch.Tensor:
    del args
    return probe(dense_graph).softmax(dim=1)


def counterfactual_soundness_metrics(
    diffusion: GraphDiffusion,
    probe: Optional[GraphVectorProbe],
    source_dense: torch.Tensor,
    source_labels: torch.Tensor,
    target_labels: torch.Tensor,
    num_classes: int,
    args: argparse.Namespace,
    prefix: str,
    cf_dense: Optional[torch.Tensor] = None,
    eval_steps: Optional[int] = None,
    rng_seed: Optional[int] = None,
    target_reference_graphs: Optional[torch.Tensor] = None,
    target_reference_labels: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    if probe is None or len(source_dense) == 0:
        return {}
    diffusion.eval()
    probe.eval()
    steps = max(
        2,
        int(
            eval_steps
            if eval_steps is not None
            else getattr(args, "soundness_eval_sampling_steps", 0)
            or getattr(args, "pretrain_eval_sampling_steps", 0)
            or getattr(args, "diffusion_sampling_steps", 20)
        ),
    )
    key_prefix = f"{prefix}_" if prefix else ""
    cuda_devices = [source_dense.get_device()] if source_dense.is_cuda else []
    rng_context = (
        torch.random.fork_rng(devices=cuda_devices)
        if rng_seed is not None
        else nullcontext()
    )
    with rng_context:
        if rng_seed is not None:
            torch.manual_seed(int(rng_seed))
            if cuda_devices:
                torch.cuda.manual_seed_all(int(rng_seed))
        with torch.no_grad():
            if cf_dense is None:
                cf_dense = _sample_cf(diffusion, source_dense, target_labels, num_classes, steps)
            null_dense = _sample_cf(diffusion, source_dense, source_labels, num_classes, steps)
            reverse_dense = _sample_cf(diffusion, cf_dense, source_labels, num_classes, steps)

            cf_probs = _probe_probs(probe, cf_dense, args)
            cf_pred = cf_probs.argmax(dim=1)
            target_probs = cf_probs.gather(1, target_labels.view(-1, 1)).squeeze(1)
            effectiveness = (cf_pred == target_labels).float()

            reverse_probs = _probe_probs(probe, reverse_dense, args)
            reverse_pred = reverse_probs.argmax(dim=1)
            source_probs = reverse_probs.gather(1, source_labels.view(-1, 1)).squeeze(1)
            source_recovery = (reverse_pred == source_labels).float()

            reversibility_mae = (reverse_dense - source_dense).abs().mean()
            composition_null_mae = (null_dense - source_dense).abs().mean()
            composition_path_mae = (reverse_dense - null_dense).abs().mean()

    metrics = {
        **sampling_eval_stats(prefix, args),
        f"{key_prefix}effectiveness_acc": scalar(effectiveness.mean()),
        f"{key_prefix}effectiveness_error": scalar(1.0 - effectiveness.mean()),
        f"{key_prefix}target_probability": scalar(target_probs.mean()),
        f"{key_prefix}target_probability_excess": scalar(
            (target_probs - float(getattr(args, "soundness_target_prob_high", 0.90))).clamp_min(0.0).mean()
        ),
        f"{key_prefix}reversibility_mae": scalar(reversibility_mae),
        f"{key_prefix}source_recovery_acc": scalar(source_recovery.mean()),
        f"{key_prefix}source_probability": scalar(source_probs.mean()),
        f"{key_prefix}composition_null_mae": scalar(composition_null_mae),
        f"{key_prefix}composition_path_mae": scalar(composition_path_mae),
        f"{key_prefix}eval_samples": float(len(source_dense)),
        f"{key_prefix}eval_sampling_steps": float(steps),
    }
    if rng_seed is not None:
        metrics[f"{key_prefix}eval_rng_seed"] = float(rng_seed)
    if (target_reference_graphs is None) != (target_reference_labels is None):
        raise ValueError("Target-reference graphs and labels must be supplied together")
    if target_reference_graphs is not None and target_reference_labels is not None:
        metrics.update(
            target_distribution_quality_metrics(
                source_dense,
                cf_dense,
                target_labels,
                target_reference_graphs,
                target_reference_labels,
                args,
                prefix,
            )
        )
    metrics[f"{key_prefix}soundness_score"] = soundness_score_from_metrics(metrics, args, prefix)
    if f"{key_prefix}target_closer_fraction" in metrics:
        metrics[f"{key_prefix}selection_score"] = stage1_selection_score_from_metrics(
            metrics,
            args,
            prefix,
        )
    return metrics
