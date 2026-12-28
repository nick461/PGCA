import argparse
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from eval.soundness import stage1_selection_score_from_metrics
from eval.um_guided_metrics import pretrain_soundness_metrics, reconstruction_metrics
from model.diffusion import GraphDiffusion
from model.gin_classifier import GraphVectorProbe
from utils.common import adni_group_key, group_stratified_train_test_split, mean_rows, scalar, scheduled_weight
from utils.graph_ops import postprocess_cf_graph, postprocess_graph_noise, soft_topk_adjacency


def train_probe(
    probe: GraphVectorProbe,
    graphs: torch.Tensor,
    labels: torch.Tensor,
    args: argparse.Namespace,
    sample_ids: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    device = torch.device(args.device)
    indices = np.arange(len(labels))
    if sample_ids is not None and len(sample_ids) == len(labels):
        group_labels = np.asarray([adni_group_key(item) for item in sample_ids], dtype=object)
        train_idx, val_idx = group_stratified_train_test_split(
            indices,
            labels.cpu().numpy(),
            group_labels,
            test_size=0.2,
            random_state=args.random_seed,
        )
    else:
        train_idx, val_idx = train_test_split(
            indices,
            test_size=0.2,
            random_state=args.random_seed,
            stratify=labels.cpu().numpy() if len(torch.unique(labels)) > 1 else None,
        )
    train_ds = TensorDataset(graphs[train_idx].cpu(), labels[train_idx].cpu())
    val_graphs = graphs[val_idx].to(device)
    val_labels = labels[val_idx].to(device)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    optimizer = torch.optim.AdamW(
        probe.parameters(),
        lr=args.probe_lr,
        weight_decay=float(getattr(args, "probe_weight_decay", args.weight_decay)),
    )
    best_state = None
    best_bacc = -1.0
    for epoch in range(int(args.probe_epochs)):
        probe.train()
        for batch_idx, (dense, y) in enumerate(loader):
            if args.max_train_batches and batch_idx >= args.max_train_batches:
                break
            dense = dense.to(device)
            y = y.to(device)
            logits = probe(dense)
            loss = F.cross_entropy(logits, y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
            optimizer.step()
        probe.eval()
        with torch.no_grad():
            pred = probe(val_graphs).argmax(dim=1)
            bacc = balanced_accuracy_score(val_labels.cpu().numpy(), pred.cpu().numpy())
        if bacc >= best_bacc:
            best_bacc = float(bacc)
            best_state = {key: value.detach().cpu().clone() for key, value in probe.state_dict().items()}
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"[probe] epoch={epoch + 1}/{args.probe_epochs} val_bacc={bacc:.4f}")
    if best_state is not None:
        probe.load_state_dict(best_state)
    probe.eval()
    for param in probe.parameters():
        param.requires_grad_(False)
    with torch.no_grad():
        logits = probe(graphs.to(device))
        pred = logits.argmax(dim=1).cpu()
        prob = logits.softmax(dim=1).cpu()
    return {
        "um_probe_acc": float(accuracy_score(labels.cpu().numpy(), pred.numpy())),
        "um_probe_bacc": float(balanced_accuracy_score(labels.cpu().numpy(), pred.numpy())),
        "um_probe_conf_mean": float(prob.max(dim=1).values.mean().item()),
        "um_probe_val_best_bacc": float(best_bacc),
    }


def diffusion_training_loss(
    diffusion: GraphDiffusion,
    source_dense: torch.Tensor,
    target_cf_graphs: torch.Tensor,
    condition: torch.Tensor,
    args: argparse.Namespace,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    batch_size = target_cf_graphs.shape[0]
    x0_graph = postprocess_cf_graph(target_cf_graphs)
    x0_ch = x0_graph.unsqueeze(1)
    source_ch = source_dense.unsqueeze(1)
    t = torch.randint(0, diffusion.num_timesteps, (batch_size,), device=x0_graph.device)
    noise = postprocess_graph_noise(torch.randn_like(x0_graph)).unsqueeze(1)
    train_start = str(getattr(args, "diffusion_train_start", "target_noisy"))
    if train_start == "source_noisy":
        xt = diffusion.q_sample(source_ch, t, noise=noise)
        target_noise = (xt - diffusion.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1) * x0_ch) / diffusion.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1).clamp_min(1e-6)
    else:
        xt = diffusion.q_sample(x0_ch, t, noise=noise)
        target_noise = noise
    offdiag = (1.0 - torch.eye(x0_graph.shape[-1], dtype=x0_graph.dtype, device=x0_graph.device)).view(1, 1, x0_graph.shape[-1], x0_graph.shape[-1])
    weights = offdiag
    pred_x0, pred_noise, _ = diffusion.predict_x0_and_noise(xt, t, condition, source=source_ch)
    pred_type = str(getattr(args, "diffusion_prediction_type", "epsilon"))
    if pred_type == "x0":
        loss_value = (weights * (pred_x0 - x0_ch).pow(2)).sum() / weights.sum().clamp_min(1.0)
    else:
        loss_value = (weights * (pred_noise - target_noise).pow(2)).sum() / weights.sum().clamp_min(1.0)
    stats = {
        "diffusion_loss": scalar(loss_value),
        "diffusion_noise_loss": scalar((weights * (pred_noise - target_noise).pow(2)).sum() / weights.sum().clamp_min(1.0)),
        "diffusion_x0_loss": scalar((weights * (pred_x0 - x0_ch).pow(2)).sum() / weights.sum().clamp_min(1.0)),
        "diffusion_train_start_is_source_noisy": 1.0 if train_start == "source_noisy" else 0.0,
        "diffusion_prediction_type_is_x0": 1.0 if pred_type == "x0" else 0.0,
    }
    return loss_value, stats


def _stage1_soundness_scale(args: argparse.Namespace, epoch: int) -> float:
    return scheduled_weight(
        1.0,
        epoch,
        int(getattr(args, "stage1_soundness_warmup_epochs", 0)),
        int(getattr(args, "stage1_soundness_ramp_epochs", 0)),
    )


def train_reconstruction_diffusion(
    diffusion: GraphDiffusion,
    graphs: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    args: argparse.Namespace,
    probe: Optional[GraphVectorProbe] = None,
) -> List[Dict[str, float]]:
    epochs = int(getattr(args, "reconstruction_epochs", 0))
    if epochs <= 0:
        return []
    device = torch.device(args.device)
    ds = TensorDataset(graphs.cpu(), labels.cpu())
    loader = DataLoader(ds, batch_size=args.diffusion_batch_size, shuffle=True, num_workers=0)
    optimizer = torch.optim.AdamW(diffusion.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    history = []
    for epoch in range(epochs):
        diffusion.train()
        rows = []
        for batch_idx, (source_dense, source_y) in enumerate(loader):
            if args.max_train_batches and batch_idx >= args.max_train_batches:
                break
            source_dense = source_dense.to(device)
            source_y = source_y.to(device)
            condition = F.one_hot(source_y, num_classes=num_classes).float()
            loss, stats = diffusion_training_loss(
                diffusion,
                source_dense,
                source_dense,
                condition,
                args,
            )
            optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(diffusion.parameters(), 1.0)
            optimizer.step()
            stats = dict(stats)
            stats["reconstruction_loss"] = stats.get("diffusion_loss", scalar(loss))
            stats["reconstruction_noise_loss"] = stats.get("diffusion_noise_loss", scalar(loss))
            stats["reconstruction_grad_norm"] = float(grad_norm.detach().cpu().item())
            rows.append(stats)
        row = mean_rows(rows)
        row["epoch"] = epoch + 1
        eval_interval = max(1, int(getattr(args, "reconstruction_eval_interval", 1)))
        if (epoch + 1) % eval_interval == 0 or epoch + 1 == epochs:
            row.update(
                reconstruction_metrics(
                    diffusion,
                    probe,
                    graphs,
                    labels,
                    num_classes,
                    args,
                )
            )
        history.append(row)
        print(
            f"[diffusion:reconstruction] epoch={epoch + 1}/{epochs} "
            f"loss={row.get('reconstruction_loss', row.get('diffusion_loss', 0.0)):.5f} "
            f"mae={row.get('reconstruction_mae', 0.0):.4f} "
            f"recover={row.get('reconstruction_probe_recovery_ratio', 0.0):.3f}"
        )
    return history


def train_diffusion(
    diffusion: GraphDiffusion,
    graphs: torch.Tensor,
    target_cf_graphs: torch.Tensor,
    target_labels: torch.Tensor,
    num_classes: int,
    args: argparse.Namespace,
    probe: Optional[GraphVectorProbe] = None,
    source_labels: Optional[torch.Tensor] = None,
    validation_graphs: Optional[torch.Tensor] = None,
    validation_source_labels: Optional[torch.Tensor] = None,
    validation_target_labels: Optional[torch.Tensor] = None,
) -> List[Dict[str, float]]:
    device = torch.device(args.device)
    if source_labels is None:
        ds = TensorDataset(graphs.cpu(), target_cf_graphs.cpu(), target_labels.cpu())
    else:
        ds = TensorDataset(
            graphs.cpu(),
            target_cf_graphs.cpu(),
            target_labels.cpu(),
            source_labels.cpu(),
        )
    loader = DataLoader(ds, batch_size=args.diffusion_batch_size, shuffle=True, num_workers=0)
    optimizer = torch.optim.AdamW(diffusion.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    history = []
    restore_best = bool(getattr(args, "diffusion_restore_best_soundness", True))
    best_state = None
    best_epoch = 0
    best_score = -float("inf")
    has_validation = all(
        value is not None and len(value) > 0
        for value in (validation_graphs, validation_source_labels, validation_target_labels)
    )
    if any(value is not None for value in (validation_graphs, validation_source_labels, validation_target_labels)) and not has_validation:
        raise ValueError("Stage-I validation graphs and labels must be supplied together")
    for epoch in range(int(args.epochs)):
        diffusion.train()
        rows = []
        for batch_idx, batch in enumerate(loader):
            if args.max_train_batches and batch_idx >= args.max_train_batches:
                break
            if len(batch) == 4:
                source_dense, target_cf, target_y, source_y = batch
                source_y = source_y.to(device)
            else:
                source_dense, target_cf, target_y = batch
                source_y = None
            source_dense = source_dense.to(device)
            target_cf = target_cf.to(device)
            target_y = target_y.to(device)
            cond = F.one_hot(target_y, num_classes=num_classes).float()
            loss, stats = diffusion_training_loss(diffusion, source_dense, target_cf, cond, args)
            pair_w = float(getattr(args, "pair_loss_weight", 1.0))
            loss = pair_w * loss
            stats["pair_loss_weight"] = pair_w
            soundness_scale = _stage1_soundness_scale(args, epoch)
            rev_loss, rev_stats = cf_reversibility_training_loss(
                diffusion,
                source_dense,
                source_y,
                target_y,
                num_classes,
                args,
            )
            rev_loss = soundness_scale * rev_loss
            loss = loss + rev_loss
            optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(diffusion.parameters(), 1.0)
            optimizer.step()
            stats.update(rev_stats)
            stats["stage1_soundness_scale"] = float(soundness_scale)
            stats["cf_reversibility_scheduled_loss"] = scalar(rev_loss)
            stats["diffusion_total_loss"] = scalar(loss)
            stats["diffusion_grad_norm"] = float(grad_norm.detach().cpu().item())
            rows.append(stats)
        row = mean_rows(rows)
        row["epoch"] = epoch + 1
        eval_interval = max(1, int(getattr(args, "pretrain_eval_interval", 1)))
        if probe is not None and source_labels is not None and ((epoch + 1) % eval_interval == 0 or epoch + 1 == int(args.epochs)):
            row.update(
                pretrain_soundness_metrics(
                    diffusion,
                    probe,
                    graphs,
                    source_labels,
                    target_labels,
                    num_classes,
                    args,
                )
            )
            selection_key = "pretrain_soundness_score"
            if has_validation:
                row.update(
                    pretrain_soundness_metrics(
                        diffusion,
                        probe,
                        validation_graphs,
                        validation_source_labels,
                        validation_target_labels,
                        num_classes,
                        args,
                        prefix="stage1_validation",
                        eval_samples=int(getattr(args, "stage1_validation_eval_samples", 0)),
                        rng_seed=int(
                            getattr(
                                args,
                                "stage1_validation_eval_seed",
                                getattr(args, "stage1_validation_seed", args.random_seed),
                            )
                        ),
                        target_reference_graphs=graphs,
                        target_reference_labels=source_labels,
                    )
                )
                selection_key = "stage1_validation_selection_score"
                row[selection_key] = stage1_selection_score_from_metrics(
                    row,
                    args,
                    prefix="stage1_validation",
                )
            score = float(row.get(selection_key, -float("inf")))
            if score > best_score:
                best_score = score
                best_epoch = epoch + 1
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in diffusion.state_dict().items()
                }
        row["diffusion_best_soundness_epoch"] = float(best_epoch)
        row["diffusion_best_soundness_score"] = float(best_score) if best_state is not None else 0.0
        row["diffusion_selection_uses_stage1_validation"] = 1.0 if has_validation else 0.0
        history.append(row)
        train_site = str(getattr(args, "diffusion_train_site", "UM")).lower()
        print(
            f"[diffusion:{train_site}] epoch={epoch + 1}/{args.epochs} "
            f"loss={row.get('diffusion_total_loss', row.get('diffusion_loss', 0.0)):.5f} "
            f"snd_scale={row.get('stage1_soundness_scale', 0.0):.2f} "
            f"rev_train={row.get('cf_reversibility_mae', 0.0):.4f} "
            f"grad={row.get('diffusion_grad_norm', 0.0):.4f} "
            f"eff={row.get('pretrain_effectiveness_success_ratio', 0.0):.3f} "
            f"rev_mae={row.get('pretrain_reversibility_mae', 0.0):.4f} "
            f"best_epoch={best_epoch}"
        )
    if restore_best and best_state is not None:
        diffusion.load_state_dict(best_state)
        print(
            f"[diffusion] restored best soundness epoch={best_epoch} "
            f"score={best_score:.4f}"
        )
    return history


def cf_reversibility_training_loss(
    diffusion: GraphDiffusion,
    source_dense: torch.Tensor,
    source_labels: Optional[torch.Tensor],
    target_labels: torch.Tensor,
    num_classes: int,
    args: argparse.Namespace,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    weight = float(getattr(args, "cf_reversibility_weight", 0.0))
    comp_weight = float(getattr(args, "cf_composition_weight", 0.0))
    null_weight = float(getattr(args, "cf_null_weight", 0.0))
    if weight <= 0.0 and comp_weight <= 0.0 and null_weight <= 0.0:
        return source_dense.new_tensor(0.0), {}
    if source_labels is None:
        return source_dense.new_tensor(0.0), {}
    steps = max(
        2,
        min(
            int(getattr(args, "cf_reversibility_sampling_steps", 4)),
            int(args.diffusion_sampling_steps),
        ),
    )
    target_cond = F.one_hot(target_labels, num_classes=num_classes).float()
    source_cond = F.one_hot(source_labels, num_classes=num_classes).float()
    cf_dense = diffusion.sample_cf_graph(
        source_dense,
        target_cond,
        steps,
        num_samples=1,
    )
    reverse_dense = diffusion.sample_cf_graph(
        cf_dense,
        source_cond,
        steps,
        num_samples=1,
    )
    reverse_mae = (reverse_dense - source_dense).abs().mean()
    cf_mae = (cf_dense - source_dense).abs().mean()
    null_dense = diffusion.sample_cf_graph(
        source_dense,
        source_cond,
        steps,
        num_samples=1,
    )
    null_mae = (null_dense - source_dense).abs().mean()
    composition_mae = (reverse_dense - null_dense).abs().mean()
    loss = weight * reverse_mae + comp_weight * composition_mae + null_weight * null_mae
    return loss, {
        "cf_reversibility_loss": scalar(loss),
        "cf_reversibility_mae": scalar(reverse_mae),
        "cf_reversibility_forward_mae": scalar(cf_mae),
        "cf_composition_path_mae": scalar(composition_mae),
        "cf_composition_null_mae": scalar(null_mae),
        "cf_reversibility_weight": float(weight),
        "cf_composition_weight": float(comp_weight),
        "cf_null_weight": float(null_weight),
        "cf_reversibility_sampling_steps": float(steps),
    }


def semantic_losses(
    probe: GraphVectorProbe,
    cf_dense: torch.Tensor,
    source_dense: torch.Tensor,
    target_cf: Optional[torch.Tensor],
    source_labels: torch.Tensor,
    target_labels: torch.Tensor,
    args: argparse.Namespace,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    _, gate = soft_topk_adjacency(cf_dense, args.graph_sparsity, args.soft_topk_temperature)
    logits = probe(cf_dense)
    probs = logits.softmax(dim=1)
    source_probs = probs.gather(1, source_labels.view(-1, 1)).squeeze(1)
    target_probs = probs.gather(1, target_labels.view(-1, 1)).squeeze(1)
    target_gap = target_probs - source_probs
    objective = str(getattr(args, "guidance_objective", "ce"))
    ce_loss = F.cross_entropy(logits, target_labels)
    low = max(0.0, min(1.0, float(getattr(args, "guidance_target_prob_low", 0.60))))
    high = max(low, min(1.0, float(getattr(args, "guidance_target_prob_high", 0.85))))
    under_loss = (low - target_probs).clamp_min(0.0).pow(2).mean()
    over_loss = (target_probs - high).clamp_min(0.0).pow(2).mean()
    under_weight = float(getattr(args, "guidance_underconf_weight", 1.0))
    over_weight = float(getattr(args, "guidance_overconf_weight", 1.0))
    if objective == "prob_band":
        semantic_loss = under_weight * under_loss + over_weight * over_loss
    elif objective == "ce_cap":
        semantic_loss = ce_loss + over_weight * over_loss
    else:
        semantic_loss = ce_loss
    graph_change = cf_dense - source_dense
    proximity = graph_change.abs().mean()
    if target_cf is None:
        target_fidelity = cf_dense.new_tensor(0.0)
    else:
        target_fidelity = (cf_dense - target_cf).abs().mean()
    sparse_temperature = max(1.0e-6, float(getattr(args, "sparse_edit_temperature", 0.02)))
    sparse_activity = (-torch.expm1(-graph_change.abs() / sparse_temperature)).mean()
    minimal_change_weight = float(getattr(args, "minimal_change_weight", 0.0))
    target_fidelity_weight = float(getattr(args, "target_fidelity_weight", 0.0))
    sparse_edit_weight = float(getattr(args, "sparse_edit_weight", 0.0))
    loss = (
        float(args.classification_weight) * semantic_loss
        + minimal_change_weight * proximity
        + target_fidelity_weight * target_fidelity
        + sparse_edit_weight * sparse_activity
    )
    stats = {
        "cf_ce": scalar(ce_loss),
        "cf_semantic_loss": scalar(semantic_loss),
        "cf_underconf_loss": scalar(under_loss),
        "cf_overconf_loss": scalar(over_loss),
        "cf_target_prob": scalar(target_probs.mean()),
        "cf_source_prob": scalar(source_probs.mean()),
        "target_gap": scalar(target_gap.mean()),
        "per_sample_gate_fraction": scalar(gate.mean(dim=1).mean()),
        "minimal_change_mae": scalar(proximity),
        "minimal_change_weight": float(minimal_change_weight),
        "target_fidelity_mae": scalar(target_fidelity),
        "target_fidelity_weight": float(target_fidelity_weight),
        "sparse_edit_activity": scalar(sparse_activity),
        "sparse_edit_weight": float(sparse_edit_weight),
        "sparse_edit_temperature": float(sparse_temperature),
    }
    return loss, stats


def soundness_finetune_losses(
    diffusion: GraphDiffusion,
    cf_dense: torch.Tensor,
    source_dense: torch.Tensor,
    source_labels: torch.Tensor,
    target_labels: torch.Tensor,
    num_classes: int,
    args: argparse.Namespace,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    cycle_weight = float(getattr(args, "soundness_cycle_weight", 0.0))
    path_weight = float(getattr(args, "soundness_path_weight", 0.0))
    null_weight = float(getattr(args, "soundness_null_train_weight", 0.0))
    if cycle_weight <= 0.0 and path_weight <= 0.0 and null_weight <= 0.0:
        zero = cf_dense.new_tensor(0.0)
        return zero, {}

    steps = max(2, min(int(getattr(args, "soundness_train_sampling_steps", 4)), int(args.diffusion_sampling_steps)))
    source_cond = F.one_hot(source_labels, num_classes=num_classes).float()
    reverse_dense = diffusion.sample_cf_graph(
        cf_dense,
        source_cond,
        steps,
        num_samples=1,
    )
    cycle_loss = (reverse_dense - source_dense).abs().mean()
    total = cycle_weight * cycle_loss
    stats = {
        "soundness_train_cycle_mae": scalar(cycle_loss),
        "soundness_train_sampling_steps": float(steps),
    }

    if path_weight > 0.0 or null_weight > 0.0:
        null_dense = diffusion.sample_cf_graph(
            source_dense,
            source_cond,
            steps,
            num_samples=1,
        )
        null_loss = (null_dense - source_dense).abs().mean()
        total = total + null_weight * null_loss
        stats["soundness_train_null_mae"] = scalar(null_loss)
        path_loss = (reverse_dense - null_dense).abs().mean()
        total = total + path_weight * path_loss
        stats["soundness_train_path_mae"] = scalar(path_loss)
    return total, stats


def finetune_diffusion_with_frozen_probe(
    diffusion: GraphDiffusion,
    probe: GraphVectorProbe,
    graphs: torch.Tensor,
    labels: torch.Tensor,
    target_cf_graphs: torch.Tensor,
    pseudo_target_labels: torch.Tensor,
    num_classes: int,
    args: argparse.Namespace,
    validation_graphs: Optional[torch.Tensor] = None,
    validation_source_labels: Optional[torch.Tensor] = None,
    validation_target_labels: Optional[torch.Tensor] = None,
) -> List[Dict[str, float]]:
    if int(args.finetune_epochs) <= 0:
        return []
    device = torch.device(args.device)
    ds = TensorDataset(graphs.cpu(), labels.cpu(), target_cf_graphs.cpu(), pseudo_target_labels.cpu())
    loader = DataLoader(ds, batch_size=args.diffusion_batch_size, shuffle=True, num_workers=0)
    optimizer = torch.optim.AdamW(diffusion.parameters(), lr=args.learning_rate * 0.5, weight_decay=args.weight_decay)
    history = []
    has_validation = all(
        value is not None and len(value) > 0
        for value in (validation_graphs, validation_source_labels, validation_target_labels)
    )
    if any(value is not None for value in (validation_graphs, validation_source_labels, validation_target_labels)) and not has_validation:
        raise ValueError("Stage-I validation graphs and labels must be supplied together")
    best_state = None
    best_epoch = 0
    best_score = -float("inf")
    for epoch in range(int(args.finetune_epochs)):
        diffusion.train()
        rows = []
        for batch_idx, (source_dense, source_labels, target_cf, pseudo_target_labels_batch) in enumerate(loader):
            if args.max_train_batches and batch_idx >= args.max_train_batches:
                break
            source_dense = source_dense.to(device)
            source_labels = source_labels.to(device)
            target_cf = target_cf.to(device)
            pseudo_target_labels_batch = pseudo_target_labels_batch.to(device)
            target_labels = pseudo_target_labels_batch
            cond = F.one_hot(target_labels, num_classes=num_classes).float()
            diff_loss, diff_stats = diffusion_training_loss(
                diffusion,
                source_dense,
                target_cf,
                cond,
                args,
            )
            cf_dense = diffusion.sample_cf_graph(
                source_dense,
                cond,
                max(2, min(8, int(args.diffusion_sampling_steps))),
                num_samples=1,
                target_anchor=target_cf,
            )
            sem_loss, sem_stats = semantic_losses(
                probe,
                cf_dense,
                source_dense,
                target_cf,
                source_labels,
                target_labels,
                args,
            )
            soundness_scale = _stage1_soundness_scale(args, epoch)
            soundness_loss, soundness_stats = soundness_finetune_losses(
                diffusion,
                cf_dense,
                source_dense,
                source_labels,
                target_labels,
                num_classes,
                args,
            )
            soundness_loss = soundness_scale * soundness_loss
            pair_w = float(getattr(args, "pair_loss_weight", 1.0))
            loss = pair_w * diff_loss + sem_loss + soundness_loss
            optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(diffusion.parameters(), 1.0)
            optimizer.step()
            row = {
                **diff_stats,
                **sem_stats,
                **soundness_stats,
                "stage1_soundness_scale": float(soundness_scale),
                "soundness_train_loss": scalar(soundness_loss),
                "total_loss": scalar(loss),
                "generator_grad_norm": float(grad_norm.detach().cpu().item()),
            }
            rows.append(row)
        row = mean_rows(rows)
        row["epoch"] = epoch + 1
        if has_validation:
            row.update(
                pretrain_soundness_metrics(
                    diffusion,
                    probe,
                    validation_graphs,
                    validation_source_labels,
                    validation_target_labels,
                    num_classes,
                    args,
                    prefix="stage1_validation_finetune",
                    eval_samples=int(getattr(args, "stage1_validation_eval_samples", 0)),
                    rng_seed=int(
                        getattr(
                            args,
                            "stage1_validation_eval_seed",
                            getattr(args, "stage1_validation_seed", args.random_seed),
                        )
                        ),
                    target_reference_graphs=graphs,
                    target_reference_labels=labels,
                )
            )
            row["stage1_validation_finetune_selection_score"] = stage1_selection_score_from_metrics(
                row,
                args,
                prefix="stage1_validation_finetune",
            )
            score = float(row.get("stage1_validation_finetune_selection_score", -float("inf")))
            if score > best_score:
                best_score = score
                best_epoch = epoch + 1
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in diffusion.state_dict().items()
                }
        row["finetune_best_stage1_validation_epoch"] = float(best_epoch)
        row["finetune_best_stage1_validation_score"] = (
            float(best_score) if best_state is not None else 0.0
        )
        history.append(row)
        print(
            f"[diffusion:frozen_probe_ft] epoch={epoch + 1}/{args.finetune_epochs} "
            f"loss={row.get('total_loss', 0.0):.5f} tprob={row.get('cf_target_prob', 0.0):.3f} "
            f"mae={row.get('minimal_change_mae', 0.0):.4f} "
            f"snd_scale={row.get('stage1_soundness_scale', 0.0):.2f} "
            f"val_snd={row.get('stage1_validation_finetune_soundness_score', 0.0):.4f}"
        )
    if has_validation and bool(getattr(args, "diffusion_restore_best_soundness", True)) and best_state is not None:
        diffusion.load_state_dict(best_state)
        print(
            f"[diffusion:frozen_probe_ft] restored best validation epoch={best_epoch} "
            f"score={best_score:.4f}"
        )
    return history
