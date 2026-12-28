import argparse
import math
from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from model.diffusion import GraphDiffusion
from model.gin_classifier import GraphVectorProbe
from utils.common import mean_rows, scalar
from utils.graph_ops import postprocess_cf_graph, postprocess_graph_noise, project_cf_residual, soft_topk_adjacency


def _guidance_loss(
    logits: torch.Tensor,
    target_probs: torch.Tensor,
    target_labels: torch.Tensor,
    args: argparse.Namespace,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    objective = str(getattr(args, "guidance_objective", "ce"))
    ce_loss = F.cross_entropy(logits, target_labels)
    low = float(getattr(args, "guidance_target_prob_low", 0.60))
    high = float(getattr(args, "guidance_target_prob_high", 0.85))
    low = max(0.0, min(1.0, low))
    high = max(low, min(1.0, high))
    under_loss = (low - target_probs).clamp_min(0.0).pow(2).mean()
    over_loss = (target_probs - high).clamp_min(0.0).pow(2).mean()
    under_weight = float(getattr(args, "guidance_underconf_weight", 1.0))
    over_weight = float(getattr(args, "guidance_overconf_weight", 1.0))
    if objective == "prob_band":
        loss = under_weight * under_loss + over_weight * over_loss
    elif objective == "ce_cap":
        loss = ce_loss + over_weight * over_loss
    else:
        loss = ce_loss
    return loss, {
        "guidance_ce_loss": scalar(ce_loss),
        "guidance_underconf_loss": scalar(under_loss),
        "guidance_overconf_loss": scalar(over_loss),
        "guidance_target_prob_low": float(low),
        "guidance_target_prob_high": float(high),
    }


def guided_sample(
    diffusion: GraphDiffusion,
    probe: GraphVectorProbe,
    source_dense: torch.Tensor,
    source_labels: torch.Tensor,
    target_labels: torch.Tensor,
    num_classes: int,
    args: argparse.Namespace,
    target_anchor: torch.Tensor = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    device = source_dense.device
    batch_size = source_dense.shape[0]
    condition = F.one_hot(target_labels, num_classes=num_classes).float()
    sampling_t_start = diffusion.num_timesteps - 1
    if args.sampling_init == "source_noisy":
        frac = max(0.0, min(1.0, float(args.sampling_t_start_frac)))
        sampling_t_start = max(1, min(diffusion.num_timesteps - 1, int(round(frac * (diffusion.num_timesteps - 1)))))
    if args.diffusion_sampling_steps >= sampling_t_start + 1:
        timesteps = list(range(sampling_t_start, -1, -1))
    else:
        timesteps = torch.linspace(sampling_t_start, 0, steps=int(args.diffusion_sampling_steps), device=device).long().tolist()
        timesteps = sorted(set(int(t) for t in timesteps), reverse=True)
    if args.sampling_init == "source_noisy":
        init_t = torch.full((batch_size,), sampling_t_start, device=device, dtype=torch.long)
        init_noise = float(args.source_init_noise_scale) * torch.randn((batch_size, 1, diffusion.num_nodes, diffusion.num_nodes), device=device)
        init_noise = postprocess_graph_noise(init_noise).unsqueeze(1)
        source_start = source_dense.unsqueeze(1)
        x_t = diffusion.q_sample(source_start, init_t, noise=init_noise).detach()
    else:
        x_t = torch.randn((batch_size, 1, diffusion.num_nodes, diffusion.num_nodes), device=device)
        x_t = postprocess_graph_noise(x_t).unsqueeze(1)
    start_t = int(float(args.guidance_cls_start_frac) * diffusion.num_timesteps)
    end_t = int(float(args.guidance_cls_end_frac) * diffusion.num_timesteps)
    diag_rows = [
        {
            "sampling_t_start": float(sampling_t_start),
            "sampling_t_start_frac": float(args.sampling_t_start_frac),
            "source_init_noise_scale": float(args.source_init_noise_scale),
            "sampling_update_is_x0_direct": 1.0
            if str(getattr(args, "sampling_update", "ddim")) == "x0_direct"
            else 0.0,
        }
    ]
    diffusion.model.eval()
    if str(getattr(args, "sampling_update", "ddim")) == "x0_direct":
        t_tensor = torch.full((batch_size,), int(sampling_t_start), device=device, dtype=torch.long)
        with torch.no_grad():
            pred_x0, _, _ = diffusion.predict_x0_and_noise(
                x_t,
                t_tensor,
                condition,
                source=source_dense.unsqueeze(1),
            )
            generated = postprocess_cf_graph(pred_x0)
        diag = mean_rows(diag_rows)
        generated = project_cf_residual(
            source_dense,
            generated,
            float(getattr(args, "cf_edit_top_percent", 100.0)),
            target_anchor=target_anchor,
            anchor_weight=float(getattr(args, "cf_edit_anchor_weight", 1.0)),
        )
        diag["generated_change_mae"] = scalar((generated - source_dense).abs().mean())
        return generated, diag

    for idx, t in enumerate(timesteps):
        t_tensor = torch.full((batch_size,), int(t), device=device, dtype=torch.long)
        x_t = x_t.detach().requires_grad_(True)
        pred_x0, pred_noise, _ = diffusion.predict_x0_and_noise(
            x_t,
            t_tensor,
            condition,
            source=source_dense.unsqueeze(1),
        )
        if end_t <= t <= start_t:
            cf_dense = postprocess_cf_graph(pred_x0)
            cf_soft, gate = soft_topk_adjacency(cf_dense, args.graph_sparsity, args.soft_topk_temperature)
            logits = probe(cf_dense)
            probs = logits.softmax(dim=1)
            target_probs = probs.gather(1, target_labels.view(-1, 1)).squeeze(1)
            source_probs = probs.gather(1, source_labels.view(-1, 1)).squeeze(1)
            cls_loss, loss_stats = _guidance_loss(logits, target_probs, target_labels, args)
            guide_loss = float(args.guidance_cls_weight) * cls_loss
            grad = torch.autograd.grad(guide_loss, x_t, retain_graph=False)[0]
            grad_flat = grad.flatten(1)
            graph_change_flat = (cf_dense - source_dense).flatten(1).detach()
            grad_cos = F.cosine_similarity(grad_flat.detach(), graph_change_flat, dim=1, eps=1e-8).mean()
            step_scale = float(args.guidance_scale) * math.sqrt(max(float(1.0 - diffusion.alphas_cumprod[int(t)].item()), 1e-8))
            grad_rms = grad.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt().clamp_min(1e-6)
            x_t = postprocess_graph_noise(x_t - step_scale * grad / grad_rms).unsqueeze(1).detach()
            diag_rows.append(
                {
                    "guidance_cls_loss": scalar(cls_loss),
                    "guidance_grad_norm": scalar(grad_flat.norm(dim=1).mean()),
                    "gradient_graph_change_cosine": scalar(grad_cos),
                    "target_prob": scalar(target_probs.mean()),
                    "source_prob": scalar(source_probs.mean()),
                    "guidance_active_fraction": 1.0,
                    "per_sample_gate_fraction": scalar(gate.mean(dim=1).mean()),
                    "guidance_objective_is_prob_band": 1.0 if str(getattr(args, "guidance_objective", "ce")) == "prob_band" else 0.0,
                    "guidance_objective_is_ce_cap": 1.0 if str(getattr(args, "guidance_objective", "ce")) == "ce_cap" else 0.0,
                    **loss_stats,
                }
            )
            pred_x0, pred_noise, _ = diffusion.predict_x0_and_noise(
                x_t,
                t_tensor,
                condition,
                source=source_dense.unsqueeze(1),
            )
        if idx == len(timesteps) - 1:
            x_t = pred_x0.detach()
        else:
            t_next = timesteps[idx + 1]
            alpha_next = diffusion.alphas_cumprod[t_next].view(1, 1, 1, 1)
            x_t = postprocess_graph_noise(torch.sqrt(alpha_next) * pred_x0 + torch.sqrt(1.0 - alpha_next) * pred_noise).unsqueeze(1).detach()
    generated = postprocess_cf_graph(x_t)
    diag = mean_rows(diag_rows)
    generated = project_cf_residual(
        source_dense,
        generated,
        float(getattr(args, "cf_edit_top_percent", 100.0)),
        target_anchor=target_anchor,
        anchor_weight=float(getattr(args, "cf_edit_anchor_weight", 1.0)),
    )
    diag["generated_change_mae"] = scalar((generated - source_dense).abs().mean())
    return generated, diag
