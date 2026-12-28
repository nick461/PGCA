import argparse
from typing import Dict, Optional

import torch
import torch.nn.functional as F

from eval.soundness import counterfactual_soundness_metrics, sampling_eval_stats
from model.diffusion import GraphDiffusion
from model.gin_classifier import GraphVectorProbe
from utils.common import class_ratio, scalar
from utils.graph_ops import postprocess_cf_graph


def pretrain_soundness_metrics(
    diffusion: GraphDiffusion,
    probe: Optional[GraphVectorProbe],
    graphs: torch.Tensor,
    source_labels: torch.Tensor,
    target_labels: torch.Tensor,
    num_classes: int,
    args: argparse.Namespace,
    prefix: str = "pretrain",
    eval_samples: Optional[int] = None,
    rng_seed: Optional[int] = None,
    target_reference_graphs: Optional[torch.Tensor] = None,
    target_reference_labels: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    if probe is None or len(graphs) == 0:
        return {}
    requested_samples = (
        int(getattr(args, "pretrain_eval_samples", 16))
        if eval_samples is None
        else int(eval_samples)
    )
    eval_size = len(graphs) if requested_samples <= 0 else min(requested_samples, len(graphs))
    if eval_size <= 0:
        return {}
    device = torch.device(args.device)
    diffusion.eval()
    probe.eval()
    source_dense = graphs[:eval_size].to(device)
    source_y = source_labels[:eval_size].to(device)
    target_y = target_labels[:eval_size].to(device)
    metrics = counterfactual_soundness_metrics(
        diffusion,
        probe,
        source_dense,
        source_y,
        target_y,
        num_classes,
        args,
        prefix=prefix,
        rng_seed=rng_seed,
        target_reference_graphs=target_reference_graphs,
        target_reference_labels=target_reference_labels,
    )
    metrics.update(
        {
            f"{prefix}_effectiveness_success_ratio": metrics.get(f"{prefix}_effectiveness_acc", 0.0),
            f"{prefix}_effectiveness_target_probability": metrics.get(f"{prefix}_target_probability", 0.0),
            f"{prefix}_reversibility_source_recovery_ratio": metrics.get(f"{prefix}_source_recovery_acc", 0.0),
            f"{prefix}_reversibility_source_probability": metrics.get(f"{prefix}_source_probability", 0.0),
            f"{prefix}_composition_path_consistency_mae": metrics.get(f"{prefix}_composition_path_mae", 0.0),
            f"{prefix}_soundness_eval_samples": metrics.get(f"{prefix}_eval_samples", float(eval_size)),
        }
    )
    return {
        **metrics,
        f"{prefix}_soundness_eval_samples": float(eval_size),
    }


def reconstruction_metrics(
    diffusion: GraphDiffusion,
    probe: Optional[GraphVectorProbe],
    graphs: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    args: argparse.Namespace,
) -> Dict[str, float]:
    eval_size = min(int(getattr(args, "reconstruction_eval_samples", 16)), len(graphs))
    if eval_size <= 0:
        return {}
    device = torch.device(args.device)
    diffusion.eval()
    if probe is not None:
        probe.eval()
    source_dense = graphs[:eval_size].to(device)
    source_y = labels[:eval_size].to(device)
    condition = F.one_hot(source_y, num_classes=num_classes).float()
    steps = max(2, int(getattr(args, "pretrain_eval_sampling_steps", 0) or args.diffusion_sampling_steps))
    with torch.no_grad():
        reconstructed = diffusion.sample_cf_graph(
            source_dense,
            condition,
            steps,
            num_samples=1,
        )
        reconstruction_mae = (reconstructed - source_dense).abs().mean()
        metrics = {
            **sampling_eval_stats("reconstruction", args),
            "reconstruction_mae": scalar(reconstruction_mae),
            "reconstruction_eval_samples": float(eval_size),
        }
        if probe is not None:
            probs = probe(reconstructed).softmax(dim=1)
            pred = probs.argmax(dim=1)
            source_probs = probs.gather(1, source_y.view(-1, 1)).squeeze(1)
            metrics.update(
                {
                    "reconstruction_probe_recovery_ratio": scalar((pred == source_y).float().mean()),
                    "reconstruction_source_probability": scalar(source_probs.mean()),
                }
            )
    return metrics


def _offdiag_flat(graphs: torch.Tensor) -> torch.Tensor:
    mask = ~torch.eye(graphs.shape[-1], dtype=torch.bool, device=graphs.device)
    return graphs[:, mask]


def _nearest_class_mae(
    queries: torch.Tensor,
    reference_graphs: torch.Tensor,
    reference_labels: torch.Tensor,
    query_labels: torch.Tensor,
) -> torch.Tensor:
    maes = []
    reference_graphs = postprocess_cf_graph(reference_graphs)
    for query, label in zip(queries, query_labels):
        candidates = reference_graphs[reference_labels == label]
        if len(candidates) == 0:
            maes.append((query - reference_graphs).abs().mean())
        else:
            per_candidate = (candidates - query.unsqueeze(0)).abs().mean(dim=(1, 2))
            maes.append(per_candidate.min())
    return torch.stack(maes)


def pseudo_cf_target_quality_metrics(
    probe: Optional[GraphVectorProbe],
    source_graphs: torch.Tensor,
    source_labels: torch.Tensor,
    pseudo_cf_graphs: torch.Tensor,
    target_labels: torch.Tensor,
    num_classes: int,
    args: argparse.Namespace,
    prefix: str = "pseudo_target",
) -> Dict[str, object]:
    eval_size = int(getattr(args, "pseudo_target_quality_eval_samples", 0))
    if eval_size <= 0 or len(source_graphs) == 0:
        return {}
    eval_size = min(eval_size, len(source_graphs), len(pseudo_cf_graphs))
    device = torch.device(args.device)
    source_dense = postprocess_cf_graph(source_graphs[:eval_size]).to(device)
    pseudo_dense = postprocess_cf_graph(pseudo_cf_graphs[:eval_size]).to(device)
    source_y = source_labels[:eval_size].to(device)
    target_y = target_labels[:eval_size].to(device)
    metrics: Dict[str, object] = {
        f"{prefix}_eval_samples": float(eval_size),
        f"{prefix}_mae_to_source": scalar((pseudo_dense - source_dense).abs().mean()),
        f"{prefix}_l2_to_source": scalar((pseudo_dense - source_dense).pow(2).mean().sqrt()),
        f"{prefix}_offdiag_abs_mean": scalar(_offdiag_flat(pseudo_dense).abs().mean()),
        f"{prefix}_diag_mean": scalar(torch.diagonal(pseudo_dense, dim1=-2, dim2=-1).mean()),
        f"{prefix}_target_class_balance": class_ratio(target_y.detach().cpu().tolist(), num_classes),
    }
    nearest_target_class_mae = _nearest_class_mae(
        pseudo_dense,
        postprocess_cf_graph(source_graphs).to(device),
        source_labels.to(device),
        target_y,
    )
    metrics[f"{prefix}_mae_to_same_class"] = scalar(nearest_target_class_mae.mean())
    metrics[f"{prefix}_nearest_same_class_mae"] = scalar(nearest_target_class_mae.mean())
    if probe is not None:
        probe.eval()
        with torch.no_grad():
            probs = probe(pseudo_dense).softmax(dim=1)
            pred = probs.argmax(dim=1)
            target_probs = probs.gather(1, target_y.view(-1, 1)).squeeze(1)
            source_probs = probs.gather(1, source_y.view(-1, 1)).squeeze(1)
        metrics.update(
            {
                f"{prefix}_success_ratio": scalar((pred == target_y).float().mean()),
                f"{prefix}_target_probability": scalar(target_probs.mean()),
                f"{prefix}_source_probability": scalar(source_probs.mean()),
                f"{prefix}_pred_class_balance": class_ratio(pred.detach().cpu().tolist(), num_classes),
            }
        )
    return metrics
