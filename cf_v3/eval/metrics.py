import argparse
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)

from model.gin_classifier import GraphVectorProbe
from utils.common import scalar
from utils.graph_ops import offdiag_mask


def graph_stats(
    generated: torch.Tensor,
    source: torch.Tensor,
    gate: torch.Tensor,
    probs: torch.Tensor,
    source_labels: torch.Tensor,
    target_labels: torch.Tensor,
    args: argparse.Namespace,
    extra_stats: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    mask = offdiag_mask(generated.shape[-1], generated.device)
    offdiag = generated[:, mask]
    source_offdiag = source[:, mask]
    change = generated - source
    change_offdiag = offdiag - source_offdiag
    pred = probs.argmax(dim=1)
    target_probs = probs.gather(1, target_labels.view(-1, 1)).squeeze(1)
    source_probs = probs.gather(1, source_labels.view(-1, 1)).squeeze(1)
    target_gap = target_probs - source_probs
    stats = {
        "generated_mae": scalar(change.abs().mean()),
        "generated_density": scalar((offdiag.abs() > 1e-6).float().mean()),
        "generated_sat_ratio": scalar((offdiag.abs() > 0.98).float().mean()),
        "generated_mean": scalar(offdiag.mean()),
        "generated_std": scalar(offdiag.std(unbiased=False)),
        "generated_min": scalar(offdiag.min()),
        "generated_max": scalar(offdiag.max()),
        "generated_abs_mean": scalar(offdiag.abs().mean()),
        "generated_change_abs_mean": scalar(change_offdiag.abs().mean()),
        "source_mean": scalar(source_offdiag.mean()),
        "source_std": scalar(source_offdiag.std(unbiased=False)),
        "source_abs_mean": scalar(source_offdiag.abs().mean()),
        "per_sample_gate_fraction": scalar(gate.mean(dim=1).mean()),
        "target_probability": scalar(target_probs.mean()),
        "source_probability": scalar(source_probs.mean()),
        "target_gap": scalar(target_gap.mean()),
        "cf_target_success_ratio": scalar((pred == target_labels).float().mean()),
        "cf_pred_class_1_ratio": scalar((pred == 1).float().mean()) if probs.shape[1] == 2 else 0.0,
    }
    if extra_stats:
        stats.update(extra_stats)
    return stats


def weighted_mean_loss(loss_per_sample: torch.Tensor, sample_weights: Optional[torch.Tensor]) -> torch.Tensor:
    if sample_weights is None:
        return loss_per_sample.mean()
    weights = sample_weights.float()
    weight_sum = weights.sum()
    if scalar(weight_sum) <= 1e-12:
        return loss_per_sample.mean()
    return (loss_per_sample * weights).sum() / weight_sum


def classifier_metrics(
    classifier: GraphVectorProbe,
    graphs: torch.Tensor,
    labels: torch.Tensor,
    name: str,
    device: torch.device,
    sample_weights: Optional[torch.Tensor] = None,
    positive_threshold: Optional[float] = None,
) -> Dict[str, float]:
    classifier.eval()
    labels_device = labels.to(device)
    sample_weights_device = sample_weights.to(device) if sample_weights is not None else None
    with torch.no_grad():
        logits = classifier(graphs.to(device))
        probs = logits.softmax(dim=1)
        if positive_threshold is None or probs.shape[1] != 2:
            pred = probs.argmax(dim=1)
        else:
            pred = (probs[:, 1] >= float(positive_threshold)).long()
        hard_loss_per_sample = F.cross_entropy(logits, labels_device, reduction="none")
        loss = weighted_mean_loss(hard_loss_per_sample, sample_weights_device)
    pred_cpu = pred.detach().cpu()
    labels_cpu = labels.detach().cpu()
    probs_cpu = probs.detach().cpu()
    label_np = labels_cpu.numpy()
    pred_np = pred_cpu.numpy()
    metrics = {
        f"{name}_loss": scalar(loss),
        f"{name}_acc": float(accuracy_score(label_np, pred_np)),
        f"{name}_bacc": float(balanced_accuracy_score(label_np, pred_np)),
        f"{name}_recall_macro": float(recall_score(label_np, pred_np, average="macro", zero_division=0)),
        f"{name}_f1_macro": float(f1_score(label_np, pred_np, average="macro", zero_division=0)),
        f"{name}_confidence_mean": float(probs.max(dim=1).values.detach().cpu().mean().item()),
    }
    if probs.shape[1] == 2:
        metrics[f"{name}_pred_class_1_ratio"] = scalar((pred == 1).float().mean())
        metrics[f"{name}_true_class_1_ratio"] = scalar((labels_device == 1).float().mean())
        cm = confusion_matrix(label_np, pred_np, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        sensitivity = tp / max(tp + fn, 1)
        specificity = tn / max(tn + fp, 1)
        metrics[f"{name}_sen"] = float(sensitivity)
        metrics[f"{name}_sensitivity"] = float(sensitivity)
        metrics[f"{name}_spe"] = float(specificity)
        metrics[f"{name}_specificity"] = float(specificity)
        metrics[f"{name}_recall"] = float(sensitivity)
        metrics[f"{name}_f1"] = float(f1_score(label_np, pred_np, pos_label=1, zero_division=0))
        metrics[f"{name}_tp"] = float(tp)
        metrics[f"{name}_tn"] = float(tn)
        metrics[f"{name}_fp"] = float(fp)
        metrics[f"{name}_fn"] = float(fn)
        metrics[f"{name}_pre"] = float(tp / max(tp + fp, 1))
        if len(np.unique(label_np)) == 2:
            metrics[f"{name}_auc"] = float(roc_auc_score(label_np, probs_cpu[:, 1].numpy()))
        else:
            metrics[f"{name}_auc"] = 0.0
    elif len(np.unique(label_np)) > 1:
        metrics[f"{name}_auc_ovr_macro"] = float(
            roc_auc_score(label_np, probs_cpu.numpy(), multi_class="ovr", average="macro")
        )
    if sample_weights_device is not None:
        metrics[f"{name}_sample_weight_mean"] = scalar(sample_weights_device.float().mean())
        metrics[f"{name}_sample_weight_sum"] = scalar(sample_weights_device.float().sum())
    return metrics
