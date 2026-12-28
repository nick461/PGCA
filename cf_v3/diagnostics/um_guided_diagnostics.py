import argparse
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from eval.um_guided_metrics import _offdiag_flat
from model.diffusion import GraphDiffusion
from model.gin_classifier import GraphVectorProbe
from utils.common import float_list, int_list, mean_rows, scalar
from utils.graph_ops import postprocess_cf_graph, postprocess_graph_noise


def _residual_alignment_stats(
    generated: torch.Tensor,
    source_dense: torch.Tensor,
    target_dense: torch.Tensor,
    prefix: str = "",
) -> Dict[str, float]:
    key_prefix = f"{prefix}_" if prefix else ""
    generated_delta = _offdiag_flat(generated - source_dense)
    target_delta = _offdiag_flat(target_dense - source_dense)
    residual_error = generated_delta - target_delta
    generated_norm = generated_delta.norm(dim=1)
    target_norm = target_delta.norm(dim=1)
    error_norm = residual_error.norm(dim=1)
    cosine = F.cosine_similarity(generated_delta, target_delta, dim=1, eps=1e-8)
    projection = (generated_delta * target_delta).sum(dim=1) / target_norm.pow(2).clamp_min(1e-8)
    mae_to_target_per = (generated - target_dense).abs().mean(dim=(1, 2))
    mae_to_source_per = (generated - source_dense).abs().mean(dim=(1, 2))
    source_to_target_per = (target_dense - source_dense).abs().mean(dim=(1, 2))
    return {
        f"{key_prefix}residual_cosine_mean": scalar(cosine.mean()),
        f"{key_prefix}residual_cosine_median": scalar(cosine.median()),
        f"{key_prefix}residual_cosine_positive_ratio": scalar((cosine > 0.0).float().mean()),
        f"{key_prefix}residual_cosine_negative_ratio": scalar((cosine < 0.0).float().mean()),
        f"{key_prefix}residual_projection_mean": scalar(projection.mean()),
        f"{key_prefix}residual_projection_positive_ratio": scalar((projection > 0.0).float().mean()),
        f"{key_prefix}residual_norm_ratio_mean": scalar((generated_norm / target_norm.clamp_min(1e-8)).mean()),
        f"{key_prefix}residual_error_norm_ratio_mean": scalar((error_norm / target_norm.clamp_min(1e-8)).mean()),
        f"{key_prefix}generated_mae_to_target": scalar(mae_to_target_per.mean()),
        f"{key_prefix}generated_mae_to_source": scalar(mae_to_source_per.mean()),
        f"{key_prefix}source_mae_to_target": scalar(source_to_target_per.mean()),
        f"{key_prefix}target_closer_ratio": scalar((mae_to_target_per < mae_to_source_per).float().mean()),
        f"{key_prefix}target_mae_improvement": scalar((source_to_target_per - mae_to_target_per).mean()),
    }


def reconstruction_sampling_sweep(
    diffusion: GraphDiffusion,
    probe: Optional[GraphVectorProbe],
    graphs: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    args: argparse.Namespace,
) -> List[Dict[str, float]]:
    eval_size = int(getattr(args, "reconstruction_sampling_sweep_samples", 0))
    if eval_size <= 0 or len(graphs) == 0:
        return []
    eval_size = min(eval_size, len(graphs))
    steps_list = int_list(getattr(args, "reconstruction_sampling_sweep_steps", "20,40,80"), [20, 40, 80])
    frac_list = float_list(
        getattr(args, "reconstruction_sampling_sweep_t_start_fracs", "0.3,0.5,0.7"),
        [0.3, 0.5, 0.7],
    )
    noise_list = float_list(
        getattr(args, "reconstruction_sampling_sweep_noise_scales", "0.1,0.25,0.35"),
        [0.1, 0.25, 0.35],
    )
    device = torch.device(args.device)
    diffusion.eval()
    if probe is not None:
        probe.eval()
    source_dense = graphs[:eval_size].to(device)
    source_y = labels[:eval_size].to(device)
    condition = F.one_hot(source_y, num_classes=num_classes).float()
    rows: List[Dict[str, float]] = []
    with torch.no_grad():
        for steps in steps_list:
            for frac in frac_list:
                for noise_scale in noise_list:
                    reconstructed = diffusion.sample_cf_graph(
                        source_dense,
                        condition,
                        max(2, int(steps)),
                        num_samples=1,
                        sampling_init="source_noisy",
                        sampling_t_start_frac=float(frac),
                        source_init_noise_scale=float(noise_scale),
                    )
                    row = {
                        "sampling_steps": float(steps),
                        "sampling_t_start_frac": float(frac),
                        "source_init_noise_scale": float(noise_scale),
                        "reconstruction_mae": scalar((reconstructed - source_dense).abs().mean()),
                        "reconstruction_l2": scalar((reconstructed - source_dense).pow(2).mean().sqrt()),
                        "generated_sat_ratio": scalar((_offdiag_flat(reconstructed).abs() > 0.98).float().mean()),
                        "eval_samples": float(eval_size),
                    }
                    if probe is not None:
                        probs = probe(reconstructed).softmax(dim=1)
                        pred = probs.argmax(dim=1)
                        source_probs = probs.gather(1, source_y.view(-1, 1)).squeeze(1)
                        row.update(
                            {
                                "probe_recovery_ratio": scalar((pred == source_y).float().mean()),
                                "source_probability": scalar(source_probs.mean()),
                            }
                        )
                    rows.append(row)
    return rows


def cf_denoising_diagnostic(
    diffusion: GraphDiffusion,
    probe: Optional[GraphVectorProbe],
    source_graphs: torch.Tensor,
    target_cf_graphs: torch.Tensor,
    source_labels: torch.Tensor,
    target_labels: torch.Tensor,
    num_classes: int,
    args: argparse.Namespace,
) -> List[Dict[str, float]]:
    eval_size = int(getattr(args, "cf_denoising_eval_samples", 0))
    if eval_size <= 0 or len(source_graphs) == 0:
        return []
    eval_size = min(eval_size, len(source_graphs), len(target_cf_graphs), len(target_labels))
    t_fracs = float_list(
        getattr(args, "cf_denoising_t_fracs", "0.1,0.3,0.5,0.7"),
        [0.1, 0.3, 0.5, 0.7],
    )
    device = torch.device(args.device)
    diffusion.eval()
    if probe is not None:
        probe.eval()
    source_dense = postprocess_cf_graph(source_graphs[:eval_size]).to(device)
    target_dense = postprocess_cf_graph(target_cf_graphs[:eval_size]).to(device)
    source_y = source_labels[:eval_size].to(device)
    target_y = target_labels[:eval_size].to(device)
    condition = F.one_hot(target_y, num_classes=num_classes).float()
    source_ch = source_dense.unsqueeze(1)
    target_ch = target_dense.unsqueeze(1)
    rows: List[Dict[str, float]] = []
    with torch.no_grad():
        for frac in t_fracs:
            t_idx = max(
                0,
                min(
                    diffusion.num_timesteps - 1,
                    int(round(float(frac) * (diffusion.num_timesteps - 1))),
                ),
            )
            t = torch.full((eval_size,), t_idx, device=device, dtype=torch.long)
            noise = postprocess_graph_noise(torch.randn_like(target_dense)).unsqueeze(1)
            for start_mode, start_ch in (
                ("target_noisy", target_ch),
                ("source_noisy", source_ch),
            ):
                xt = diffusion.q_sample(start_ch, t, noise=noise)
                pred_x0_raw, pred_noise, model_out = diffusion.predict_x0_and_noise(
                    xt, t, condition, source=source_ch
                )
                pred_x0 = postprocess_cf_graph(pred_x0_raw)
                mae_to_target_per = (pred_x0 - target_dense).abs().mean(dim=(1, 2))
                mae_to_source_per = (pred_x0 - source_dense).abs().mean(dim=(1, 2))
                row = {
                    "start_mode": start_mode,
                    "start_mode_is_source_noisy": 1.0 if start_mode == "source_noisy" else 0.0,
                    "t_frac": float(frac),
                    "t_index": float(t_idx),
                    "eval_samples": float(eval_size),
                    "noise_mse": scalar((pred_noise - noise).pow(2).mean()),
                    "x0_mse": scalar((pred_x0 - target_dense).pow(2).mean()),
                    "prediction_type_is_x0": 1.0 if diffusion.prediction_type() == "x0" else 0.0,
                    "pred_x0_mae_to_target": scalar(mae_to_target_per.mean()),
                    "pred_x0_mae_to_source": scalar(mae_to_source_per.mean()),
                    "pred_x0_target_closer_ratio": scalar((mae_to_target_per < mae_to_source_per).float().mean()),
                    "pred_x0_change_mae": scalar((pred_x0 - source_dense).abs().mean()),
                    "target_change_mae": scalar((target_dense - source_dense).abs().mean()),
                    "pred_x0_sat_ratio": scalar((_offdiag_flat(pred_x0).abs() > 0.98).float().mean()),
                }
                if probe is not None:
                    probs = probe(pred_x0).softmax(dim=1)
                    pred = probs.argmax(dim=1)
                    target_probs = probs.gather(1, target_y.view(-1, 1)).squeeze(1)
                    source_probs = probs.gather(1, source_y.view(-1, 1)).squeeze(1)
                    row.update(
                        {
                            "pred_x0_effectiveness_acc": scalar((pred == target_y).float().mean()),
                            "pred_x0_target_probability": scalar(target_probs.mean()),
                            "pred_x0_source_probability": scalar(source_probs.mean()),
                        }
                    )
                rows.append(row)
    return rows


def cf_sampling_sweep(
    diffusion: GraphDiffusion,
    probe: Optional[GraphVectorProbe],
    source_graphs: torch.Tensor,
    target_cf_graphs: torch.Tensor,
    source_labels: torch.Tensor,
    target_labels: torch.Tensor,
    num_classes: int,
    args: argparse.Namespace,
) -> List[Dict[str, float]]:
    eval_size = int(getattr(args, "cf_sampling_sweep_samples", 0))
    if eval_size <= 0 or len(source_graphs) == 0:
        return []
    eval_size = min(eval_size, len(source_graphs), len(target_cf_graphs), len(target_labels))
    steps_list = int_list(getattr(args, "cf_sampling_sweep_steps", "20,40,80"), [20, 40, 80])
    frac_list = float_list(
        getattr(args, "cf_sampling_sweep_t_start_fracs", "0.3,0.5,0.7"),
        [0.3, 0.5, 0.7],
    )
    noise_list = float_list(
        getattr(args, "cf_sampling_sweep_noise_scales", "0.1,0.25,0.35"),
        [0.1, 0.25, 0.35],
    )
    device = torch.device(args.device)
    diffusion.eval()
    if probe is not None:
        probe.eval()
    source_dense = postprocess_cf_graph(source_graphs[:eval_size]).to(device)
    target_dense = postprocess_cf_graph(target_cf_graphs[:eval_size]).to(device)
    source_y = source_labels[:eval_size].to(device)
    target_y = target_labels[:eval_size].to(device)
    condition = F.one_hot(target_y, num_classes=num_classes).float()
    rows: List[Dict[str, float]] = []
    with torch.no_grad():
        source_to_target_mae = (target_dense - source_dense).abs().mean()
        for steps in steps_list:
            for frac in frac_list:
                for noise_scale in noise_list:
                    generated = diffusion.sample_cf_graph(
                        source_dense,
                        condition,
                        max(2, int(steps)),
                        num_samples=1,
                        sampling_init="source_noisy",
                        sampling_t_start_frac=float(frac),
                        source_init_noise_scale=float(noise_scale),
                    )
                    mae_to_target_per = (generated - target_dense).abs().mean(dim=(1, 2))
                    mae_to_source_per = (generated - source_dense).abs().mean(dim=(1, 2))
                    row = {
                        "sampling_steps": float(steps),
                        "sampling_t_start_frac": float(frac),
                        "source_init_noise_scale": float(noise_scale),
                        "eval_samples": float(eval_size),
                        "generated_mae_to_source": scalar(mae_to_source_per.mean()),
                        "generated_mae_to_target": scalar(mae_to_target_per.mean()),
                        "source_to_target_mae": scalar(source_to_target_mae),
                        "target_closer_ratio": scalar((mae_to_target_per < mae_to_source_per).float().mean()),
                        "generated_sat_ratio": scalar((_offdiag_flat(generated).abs() > 0.98).float().mean()),
                    }
                    if probe is not None:
                        probs = probe(generated).softmax(dim=1)
                        pred = probs.argmax(dim=1)
                        target_probs = probs.gather(1, target_y.view(-1, 1)).squeeze(1)
                        source_probs = probs.gather(1, source_y.view(-1, 1)).squeeze(1)
                        row.update(
                            {
                                "effectiveness_acc": scalar((pred == target_y).float().mean()),
                                "target_probability": scalar(target_probs.mean()),
                                "source_probability": scalar(source_probs.mean()),
                            }
                        )
                    rows.append(row)
    return rows


def cf_residual_alignment_diagnostic(
    diffusion: GraphDiffusion,
    probe: Optional[GraphVectorProbe],
    source_graphs: torch.Tensor,
    target_cf_graphs: torch.Tensor,
    source_labels: torch.Tensor,
    target_labels: torch.Tensor,
    num_classes: int,
    args: argparse.Namespace,
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    eval_size = int(getattr(args, "cf_residual_alignment_samples", 0))
    if eval_size <= 0 or len(source_graphs) == 0:
        return {}, []
    eval_size = min(eval_size, len(source_graphs), len(target_cf_graphs), len(target_labels))
    steps_list = int_list(getattr(args, "cf_residual_alignment_steps", "1,20"), [1, 20])
    frac_list = float_list(
        getattr(args, "cf_residual_alignment_t_start_fracs", "0.1,0.3,0.5"),
        [0.1, 0.3, 0.5],
    )
    noise_list = float_list(
        getattr(args, "cf_residual_alignment_noise_scales", "0.05,0.1"),
        [0.05, 0.1],
    )
    device = torch.device(args.device)
    diffusion.eval()
    if probe is not None:
        probe.eval()
    source_dense = postprocess_cf_graph(source_graphs[:eval_size]).to(device)
    target_dense = postprocess_cf_graph(target_cf_graphs[:eval_size]).to(device)
    source_y = source_labels[:eval_size].to(device)
    target_y = target_labels[:eval_size].to(device)
    condition = F.one_hot(target_y, num_classes=num_classes).float()
    rows: List[Dict[str, float]] = []
    with torch.no_grad():
        for steps in steps_list:
            for frac in frac_list:
                for noise_scale in noise_list:
                    generated = diffusion.sample_cf_graph(
                        source_dense,
                        condition,
                        max(2, int(steps)),
                        num_samples=1,
                        sampling_init="source_noisy",
                        sampling_t_start_frac=float(frac),
                        source_init_noise_scale=float(noise_scale),
                    )
                    row: Dict[str, float] = {
                        "eval_samples": float(eval_size),
                        "sampling_steps": float(steps),
                        "sampling_t_start_frac": float(frac),
                        "source_init_noise_scale": float(noise_scale),
                    }
                    row.update(_residual_alignment_stats(generated, source_dense, target_dense))
                    if probe is not None:
                        probs = probe(generated).softmax(dim=1)
                        pred = probs.argmax(dim=1)
                        target_probs = probs.gather(1, target_y.view(-1, 1)).squeeze(1)
                        source_probs = probs.gather(1, source_y.view(-1, 1)).squeeze(1)
                        row.update(
                            {
                                "effectiveness_acc": scalar((pred == target_y).float().mean()),
                                "target_probability": scalar(target_probs.mean()),
                                "source_probability": scalar(source_probs.mean()),
                            }
                        )
                    rows.append(row)
    best_row = max(
        rows,
        key=lambda row: (
            float(row.get("effectiveness_acc", 0.0)),
            float(row.get("target_mae_improvement", -1e9)),
            float(row.get("residual_cosine_mean", -1e9)),
        ),
    )
    summary = {f"best_{key}": value for key, value in best_row.items()}
    summary.update(mean_rows(rows))
    return summary, rows


def probe_gradient_alignment_diagnostic(
    probe: Optional[GraphVectorProbe],
    source_graphs: torch.Tensor,
    target_cf_graphs: torch.Tensor,
    source_labels: torch.Tensor,
    target_labels: torch.Tensor,
    args: argparse.Namespace,
) -> Dict[str, float]:
    eval_size = int(getattr(args, "probe_gradient_alignment_samples", 0))
    if probe is None or eval_size <= 0 or len(source_graphs) == 0:
        return {}
    eval_size = min(eval_size, len(source_graphs), len(target_cf_graphs), len(target_labels))
    device = torch.device(args.device)
    probe.eval()
    source_dense = postprocess_cf_graph(source_graphs[:eval_size]).to(device)
    target_dense = postprocess_cf_graph(target_cf_graphs[:eval_size]).to(device)
    source_y = source_labels[:eval_size].to(device)
    target_y = target_labels[:eval_size].to(device)

    x = source_dense.detach().clone().requires_grad_(True)
    logits = probe(x)
    target_loss = F.cross_entropy(logits, target_y)
    grad = torch.autograd.grad(target_loss, x, retain_graph=False)[0]
    target_direction = -postprocess_graph_noise(grad)

    with torch.no_grad():
        pseudo_delta = _offdiag_flat(target_dense - source_dense)
        grad_delta = _offdiag_flat(target_direction)
        cosine = F.cosine_similarity(grad_delta, pseudo_delta, dim=1, eps=1e-8)
        grad_norm = grad_delta.norm(dim=1)
        pseudo_norm = pseudo_delta.norm(dim=1)
        projection = (grad_delta * pseudo_delta).sum(dim=1) / pseudo_norm.pow(2).clamp_min(1e-8)
        logits_source = logits.detach()
        probs_source = logits_source.softmax(dim=1)
        source_target_probs = probs_source.gather(1, target_y.view(-1, 1)).squeeze(1)
        source_source_probs = probs_source.gather(1, source_y.view(-1, 1)).squeeze(1)
        pseudo_probs = probe(target_dense).softmax(dim=1)
        pseudo_pred = pseudo_probs.argmax(dim=1)
        pseudo_target_probs = pseudo_probs.gather(1, target_y.view(-1, 1)).squeeze(1)
    return {
        "probe_gradient_alignment_eval_samples": float(eval_size),
        "probe_gradient_target_ce": scalar(target_loss),
        "probe_gradient_cosine_mean": scalar(cosine.mean()),
        "probe_gradient_cosine_median": scalar(cosine.median()),
        "probe_gradient_cosine_positive_ratio": scalar((cosine > 0.0).float().mean()),
        "probe_gradient_cosine_negative_ratio": scalar((cosine < 0.0).float().mean()),
        "probe_gradient_projection_mean": scalar(projection.mean()),
        "probe_gradient_projection_positive_ratio": scalar((projection > 0.0).float().mean()),
        "probe_gradient_norm_mean": scalar(grad_norm.mean()),
        "pseudo_residual_norm_mean": scalar(pseudo_norm.mean()),
        "source_probe_target_probability": scalar(source_target_probs.mean()),
        "source_probe_source_probability": scalar(source_source_probs.mean()),
        "pseudo_probe_target_probability": scalar(pseudo_target_probs.mean()),
        "pseudo_probe_success_ratio": scalar((pseudo_pred == target_y).float().mean()),
    }


def _sample_with_fixed_seed(
    diffusion: GraphDiffusion,
    source_dense: torch.Tensor,
    condition: torch.Tensor,
    steps: int,
    args: argparse.Namespace,
    seed: int,
) -> torch.Tensor:
    device = source_dense.device
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(seed))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
        return diffusion.sample_cf_graph(
            source_dense,
            condition,
            max(2, int(steps)),
            num_samples=1,
            sampling_init=str(getattr(args, "sampling_init", "source_noisy")),
            sampling_t_start_frac=float(getattr(args, "sampling_t_start_frac", 1.0)),
            source_init_noise_scale=float(getattr(args, "source_init_noise_scale", 1.0)),
        )


def condition_contrast_metrics(
    diffusion: GraphDiffusion,
    probe: Optional[GraphVectorProbe],
    source_graphs: torch.Tensor,
    target_cf_graphs: torch.Tensor,
    source_labels: torch.Tensor,
    target_labels: torch.Tensor,
    num_classes: int,
    args: argparse.Namespace,
) -> Dict[str, float]:
    eval_size = int(getattr(args, "condition_contrast_eval_samples", 0))
    if eval_size <= 0 or len(source_graphs) == 0:
        return {}
    eval_size = min(eval_size, len(source_graphs), len(target_cf_graphs), len(target_labels))
    steps = max(2, int(getattr(args, "condition_contrast_eval_steps", 0) or getattr(args, "soundness_eval_sampling_steps", 0) or getattr(args, "diffusion_sampling_steps", 20)))
    seed = int(getattr(args, "condition_contrast_seed", getattr(args, "random_seed", 42)))
    device = torch.device(args.device)
    diffusion.eval()
    if probe is not None:
        probe.eval()
    source_dense = postprocess_cf_graph(source_graphs[:eval_size]).to(device)
    target_dense = postprocess_cf_graph(target_cf_graphs[:eval_size]).to(device)
    source_y = source_labels[:eval_size].to(device)
    target_y = target_labels[:eval_size].to(device)
    source_cond = F.one_hot(source_y, num_classes=num_classes).float()
    target_cond = F.one_hot(target_y, num_classes=num_classes).float()
    with torch.no_grad():
        null_dense = _sample_with_fixed_seed(diffusion, source_dense, source_cond, steps, args, seed)
        cf_dense = _sample_with_fixed_seed(diffusion, source_dense, target_cond, steps, args, seed)
        metrics = {
            "condition_contrast_eval_samples": float(eval_size),
            "condition_contrast_sampling_steps": float(steps),
            "condition_contrast_output_mae": scalar((cf_dense - null_dense).abs().mean()),
            "condition_contrast_cf_mae_to_source": scalar((cf_dense - source_dense).abs().mean()),
            "condition_contrast_null_mae_to_source": scalar((null_dense - source_dense).abs().mean()),
            "condition_contrast_cf_mae_to_target": scalar((cf_dense - target_dense).abs().mean()),
            "condition_contrast_null_mae_to_target": scalar((null_dense - target_dense).abs().mean()),
            "condition_contrast_target_mae_to_source": scalar((target_dense - source_dense).abs().mean()),
            "condition_contrast_cf_source_cosine": scalar(_graph_source_cosine(cf_dense, source_dense).mean()),
            "condition_contrast_null_source_cosine": scalar(_graph_source_cosine(null_dense, source_dense).mean()),
        }
        if probe is not None:
            cf_probs = probe(cf_dense).softmax(dim=1)
            null_probs = probe(null_dense).softmax(dim=1)
            cf_pred = cf_probs.argmax(dim=1)
            null_pred = null_probs.argmax(dim=1)
            metrics.update(
                {
                    "condition_contrast_cf_effectiveness_acc": scalar((cf_pred == target_y).float().mean()),
                    "condition_contrast_null_recovery_acc": scalar((null_pred == source_y).float().mean()),
                    "condition_contrast_cf_target_probability": scalar(cf_probs.gather(1, target_y.view(-1, 1)).squeeze(1).mean()),
                    "condition_contrast_null_source_probability": scalar(null_probs.gather(1, source_y.view(-1, 1)).squeeze(1).mean()),
                }
            )
    return metrics


def _graph_source_cosine(generated: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    return F.cosine_similarity(_offdiag_flat(generated), _offdiag_flat(source), dim=1, eps=1e-8)


def source_condition_ablation_metrics(
    diffusion: GraphDiffusion,
    probe: Optional[GraphVectorProbe],
    graphs: torch.Tensor,
    source_labels: torch.Tensor,
    target_labels: torch.Tensor,
    num_classes: int,
    args: argparse.Namespace,
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    eval_size = int(getattr(args, "source_ablation_eval_samples", 0))
    if eval_size <= 0 or len(graphs) == 0:
        return {}, []
    eval_size = min(eval_size, len(graphs), len(target_labels))
    steps = max(2, int(getattr(args, "source_ablation_eval_steps", 0) or getattr(args, "soundness_eval_sampling_steps", 0) or getattr(args, "diffusion_sampling_steps", 20)))
    device = torch.device(args.device)
    diffusion.eval()
    if probe is not None:
        probe.eval()
    source_dense = graphs[:eval_size].to(device)
    source_y = source_labels[:eval_size].to(device)
    target_y = target_labels[:eval_size].to(device)
    target_cond = F.one_hot(target_y, num_classes=num_classes).float()
    source_cond = F.one_hot(source_y, num_classes=num_classes).float()
    source_variants = {
        "normal": source_dense,
        "zero": torch.zeros_like(source_dense),
        "shuffled": source_dense[torch.arange(eval_size, device=device).roll(1)],
    }
    rows: List[Dict[str, float]] = []
    generated_by_mode: Dict[str, torch.Tensor] = {}
    recon_by_mode: Dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for mode, cond_source in source_variants.items():
            cf_dense = diffusion.sample_cf_graph(
                cond_source,
                target_cond,
                steps,
                num_samples=1,
            )
            recon_dense = diffusion.sample_cf_graph(
                cond_source,
                source_cond,
                steps,
                num_samples=1,
            )
            reverse_dense = diffusion.sample_cf_graph(
                cf_dense,
                source_cond,
                steps,
                num_samples=1,
            )
            generated_by_mode[mode] = cf_dense
            recon_by_mode[mode] = recon_dense
            row = {
                "mode": mode,
                "eval_samples": float(eval_size),
                "sampling_steps": float(steps),
                "cf_mae_to_source": scalar((cf_dense - source_dense).abs().mean()),
                "cf_source_cosine": scalar(_graph_source_cosine(cf_dense, source_dense).mean()),
                "reconstruction_mae": scalar((recon_dense - source_dense).abs().mean()),
                "reconstruction_source_cosine": scalar(_graph_source_cosine(recon_dense, source_dense).mean()),
                "reversibility_mae": scalar((reverse_dense - source_dense).abs().mean()),
                "cf_sat_ratio": scalar((_offdiag_flat(cf_dense).abs() > 0.98).float().mean()),
            }
            if probe is not None:
                cf_probs = probe(cf_dense).softmax(dim=1)
                cf_pred = cf_probs.argmax(dim=1)
                target_probs = cf_probs.gather(1, target_y.view(-1, 1)).squeeze(1)
                recon_probs = probe(recon_dense).softmax(dim=1)
                recon_pred = recon_probs.argmax(dim=1)
                reverse_probs = probe(reverse_dense).softmax(dim=1)
                reverse_pred = reverse_probs.argmax(dim=1)
                row.update(
                    {
                        "cf_effectiveness_acc": scalar((cf_pred == target_y).float().mean()),
                        "cf_target_probability": scalar(target_probs.mean()),
                        "reconstruction_probe_recovery_ratio": scalar((recon_pred == source_y).float().mean()),
                        "reverse_source_recovery_acc": scalar((reverse_pred == source_y).float().mean()),
                    }
                )
            rows.append(row)
        summary: Dict[str, float] = {}
        for row in rows:
            mode = str(row["mode"])
            for key, value in row.items():
                if key == "mode":
                    continue
                summary[f"source_ablation_{mode}_{key}"] = float(value)
        for mode in ("zero", "shuffled"):
            if "normal" in generated_by_mode and mode in generated_by_mode:
                summary[f"source_ablation_cf_normal_vs_{mode}_mae"] = scalar(
                    (generated_by_mode["normal"] - generated_by_mode[mode]).abs().mean()
                )
                summary[f"source_ablation_reconstruction_normal_vs_{mode}_mae"] = scalar(
                    (recon_by_mode["normal"] - recon_by_mode[mode]).abs().mean()
                )
    return summary, rows
