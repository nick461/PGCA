import csv
import json
import os
import random
import sys
from types import SimpleNamespace
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from eval.metrics import graph_stats
from eval.soundness import (
    counterfactual_soundness_metrics,
    soundness_score_from_metrics,
    stage1_selection_score_from_metrics,
)
from model.diffusion import GraphDiffusion
from model.gin_classifier import GraphVectorProbe
from sampling.guided_cf import guided_sample
from diagnostics.um_guided_diagnostics import (
    cf_denoising_diagnostic,
    cf_residual_alignment_diagnostic,
    cf_sampling_sweep,
    condition_contrast_metrics,
    probe_gradient_alignment_diagnostic,
    reconstruction_sampling_sweep,
    source_condition_ablation_metrics,
)
from eval.um_guided_metrics import pseudo_cf_target_quality_metrics
from train.diffusion_training import (
    finetune_diffusion_with_frozen_probe,
    train_diffusion,
    train_probe,
    train_reconstruction_diffusion,
)
from train.final_classifier_training import build_final_classifier, train_final_classifier
from utils.common import adni_group_key, class_ratio, group_stratified_train_test_split, mean_rows, normalize_output_dir, scalar, set_seed
from utils.config import parse_config_args, save_yaml_config
from utils.data import compute_corr_graphs, load_mat, load_sample_ids, prepare_features
from utils.graph_ops import soft_topk_adjacency
from utils.phenotype_matching import build_pseudo_cf_targets


def write_csv(path: str, rows: List[Dict[str, float]]) -> None:
    if not rows:
        return
    keys = sorted({key for row in rows for key in row})
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def probe_cf_metrics(
    probe: GraphVectorProbe,
    cf_dense: torch.Tensor,
    source_labels: torch.Tensor,
    target_labels: torch.Tensor,
    prefix: str,
) -> Tuple[Dict[str, float], torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        probs = probe(cf_dense).softmax(dim=1)
        pred = probs.argmax(dim=1)
        target_probs = probs.gather(1, target_labels.view(-1, 1)).squeeze(1)
        source_probs = probs.gather(1, source_labels.view(-1, 1)).squeeze(1)
        success = pred == target_labels
    metrics = {
        f"{prefix}_target_probability": scalar(target_probs.mean()),
        f"{prefix}_source_probability": scalar(source_probs.mean()),
        f"{prefix}_success_ratio": scalar(success.float().mean()),
        f"{prefix}_pred_class_1_ratio": scalar((pred == 1).float().mean()) if probs.shape[1] > 1 else 0.0,
    }
    return metrics, pred, probs


def interpolate_cf_targets(
    source_graphs: torch.Tensor,
    pseudo_cf_graphs: torch.Tensor,
    args,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    alpha = max(0.0, min(1.0, float(getattr(args, "cf_target_interpolation_alpha", 1.0))))
    interpolated = source_graphs.cpu() + alpha * (pseudo_cf_graphs.cpu() - source_graphs.cpu())
    interpolated = 0.5 * (interpolated + interpolated.transpose(-1, -2))
    eye = torch.eye(interpolated.shape[-1], dtype=interpolated.dtype).unsqueeze(0)
    interpolated = interpolated * (1.0 - eye) + eye
    stats = {
        "cf_target_interpolation_alpha": float(alpha),
        "cf_target_interpolated_mae_to_source": scalar((interpolated - source_graphs.cpu()).abs().mean()),
        "cf_target_interpolated_mae_to_original_target": scalar((interpolated - pseudo_cf_graphs.cpu()).abs().mean()),
        "cf_target_original_mae_to_source": scalar((pseudo_cf_graphs.cpu() - source_graphs.cpu()).abs().mean()),
    }
    return interpolated.float(), stats


def bnt_teacher_target_probability_weights(
    final_fit_graphs: torch.Tensor,
    final_fit_labels: torch.Tensor,
    final_val_graphs: torch.Tensor,
    final_val_labels: torch.Tensor,
    cf_source_graphs: torch.Tensor,
    cf_graphs: torch.Tensor,
    cf_target_labels: torch.Tensor,
    num_classes: int,
    args,
) -> Tuple[torch.Tensor, Dict[str, object], List[Dict[str, float]], List[Dict[str, float]]]:
    """Score CF label reliability with an inner-selected, real-data BNT teacher."""
    base_weight = max(float(args.final_cf_sample_weight), 0.0)
    uniform = torch.full((len(cf_target_labels),), base_weight, dtype=torch.float32)
    mode = str(getattr(args, "final_cf_semantic_weighting", "none"))
    if mode != "bnt_teacher_target_probability":
        return uniform, {"mode": mode, "enabled": False}, [], []
    if num_classes != 2:
        raise ValueError("BNT teacher semantic weighting currently requires binary labels")
    if int(args.final_classifier_epochs) <= 0:
        return uniform, {"mode": mode, "enabled": False, "reason": "no_final_epochs"}, [], []

    rng_state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    teacher = None
    try:
        # Restore the calling RNG state after teacher fitting so the final BNT
        # keeps the same initialization and minibatch order as the base run.
        set_seed(int(args.random_seed))
        teacher_config = dict(vars(args))
        teacher_config.update(
            {
                "final_classifier_return_model": True,
                "final_classifier_monitor_test_during_training": False,
                "no_save_checkpoints": True,
                "output_dir": os.path.join(args.output_dir, "semantic_teacher"),
            }
        )
        _, teacher_history, teacher = train_final_classifier(
            final_fit_graphs.cpu(),
            final_fit_labels.cpu(),
            final_fit_graphs.cpu(),
            final_fit_labels.cpu(),
            None,
            None,
            final_val_graphs.cpu(),
            final_val_labels.cpu(),
            num_classes,
            SimpleNamespace(**teacher_config),
            metric_prefix="semantic_teacher",
            train_sample_weights=torch.ones(len(final_fit_labels), dtype=torch.float32),
            val_graphs=final_val_graphs.cpu(),
            val_labels=final_val_labels.cpu(),
            val_sample_weights=torch.ones(len(final_val_labels), dtype=torch.float32),
        )
        teacher.eval()
        residual_scale = float(getattr(args, "final_cf_residual_scale", 1.0))
        effective_cf = cf_source_graphs.cpu().float() + residual_scale * (
            cf_graphs.cpu().float() - cf_source_graphs.cpu().float()
        )
        with torch.no_grad():
            probabilities = teacher(effective_cf.to(args.device)).softmax(dim=1).cpu()
        target_probability = probabilities.gather(
            1,
            cf_target_labels.cpu().long().view(-1, 1),
        ).squeeze(1)
        weights = base_weight * target_probability.float()
        source_labels = 1 - cf_target_labels.cpu().long()
        selected_row = max(
            teacher_history,
            key=lambda row: float(row.get("semantic_teacher_val_bacc", -float("inf"))),
        )
        summary: Dict[str, object] = {
            "mode": mode,
            "enabled": True,
            "teacher_training": "real final-fit only; checkpoint selected by inner validation BACC",
            "teacher_outer_test_read": False,
            "teacher_selected_epoch": int(selected_row.get("epoch", 0)),
            "teacher_selected_val_bacc": float(selected_row.get("semantic_teacher_val_bacc", 0.0)),
            "base_cf_sample_weight": base_weight,
            "effective_cf_weight_mean": scalar(weights.mean()),
            "effective_cf_weight_sum": scalar(weights.sum()),
            "teacher_target_probability_mean": scalar(target_probability.mean()),
            "teacher_target_probability_ge_half": scalar((target_probability >= 0.5).float().mean()),
            "residual_scale_before_teacher_scoring": residual_scale,
        }
        weight_rows = []
        for index in range(len(weights)):
            weight_rows.append(
                {
                    "cf_pair_index": float(index),
                    "source_label": float(source_labels[index].item()),
                    "target_label": float(cf_target_labels[index].item()),
                    "teacher_target_probability": scalar(target_probability[index]),
                    "final_cf_sample_weight": scalar(weights[index]),
                }
            )
        for source_label in range(2):
            mask = source_labels.eq(source_label)
            direction = f"source_{source_label}_to_{1 - source_label}"
            summary[f"{direction}_pairs"] = int(mask.sum().item())
            summary[f"{direction}_teacher_target_probability"] = scalar(
                target_probability[mask].mean()
            )
            summary[f"{direction}_effective_cf_weight_sum"] = scalar(weights[mask].sum())
        return weights.cpu(), summary, teacher_history, weight_rows
    finally:
        del teacher
        random.setstate(rng_state["python"])
        np.random.set_state(rng_state["numpy"])
        torch.set_rng_state(rng_state["torch"])
        if rng_state["cuda"] is not None:
            torch.cuda.set_rng_state_all(rng_state["cuda"])


def train_inner_bnt_sampling_teacher(
    final_fit_graphs: torch.Tensor,
    final_fit_labels: torch.Tensor,
    final_val_graphs: torch.Tensor,
    final_val_labels: torch.Tensor,
    num_classes: int,
    args,
) -> Tuple[torch.nn.Module | None, Dict[str, object], List[Dict[str, float]]]:
    """Fit a frozen real-NYU BNT used only for DDIM sampling guidance."""
    if not bool(getattr(args, "final_cf_sampling_teacher_guidance", False)):
        return None, {"enabled": False}, []
    if str(getattr(args, "sampling_update", "x0_direct")) != "ddim":
        raise ValueError("Target-domain BNT sampling guidance requires sampling_update=ddim")
    if num_classes != 2:
        raise ValueError("Target-domain BNT sampling guidance currently requires binary labels")
    teacher_epochs = int(getattr(args, "final_cf_sampling_teacher_epochs", 0))
    if teacher_epochs <= 0:
        raise ValueError("final_cf_sampling_teacher_epochs must be positive when guidance is enabled")

    rng_state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    try:
        set_seed(int(args.random_seed))
        teacher_config = dict(vars(args))
        teacher_config.update(
            {
                "final_classifier_epochs": teacher_epochs,
                "final_classifier_return_model": True,
                "final_classifier_monitor_test_during_training": False,
                "no_save_checkpoints": True,
                "output_dir": os.path.join(args.output_dir, "sampling_teacher"),
            }
        )
        _, history, teacher = train_final_classifier(
            final_fit_graphs.cpu(),
            final_fit_labels.cpu(),
            final_fit_graphs.cpu(),
            final_fit_labels.cpu(),
            None,
            None,
            final_val_graphs.cpu(),
            final_val_labels.cpu(),
            num_classes,
            SimpleNamespace(**teacher_config),
            metric_prefix="sampling_teacher",
            train_sample_weights=torch.ones(len(final_fit_labels), dtype=torch.float32),
            val_graphs=final_val_graphs.cpu(),
            val_labels=final_val_labels.cpu(),
            val_sample_weights=torch.ones(len(final_val_labels), dtype=torch.float32),
        )
        teacher.eval()
        selected = max(
            history,
            key=lambda row: float(row.get("sampling_teacher_val_bacc", -float("inf"))),
        )
        summary: Dict[str, object] = {
            "enabled": True,
            "sampling_update": "ddim",
            "teacher_training": "real final-fit only; checkpoint selected by inner validation BACC",
            "teacher_outer_test_read": False,
            "teacher_epochs": teacher_epochs,
            "teacher_selected_epoch": int(selected.get("epoch", 0)),
            "teacher_selected_val_bacc": float(selected.get("sampling_teacher_val_bacc", 0.0)),
        }
        return teacher, summary, history
    finally:
        random.setstate(rng_state["python"])
        np.random.set_state(rng_state["numpy"])
        torch.set_rng_state(rng_state["torch"])
        if rng_state["cuda"] is not None:
            torch.cuda.set_rng_state_all(rng_state["cuda"])


def main() -> None:
    args = parse_config_args(PROJECT_ROOT)
    diffusion_train_site = (
        str(getattr(args, "diffusion_train_site", "UM")).strip().upper()
    )
    main_site = str(getattr(args, "main_site", "NYU")).strip().upper()
    args.diffusion_train_site = diffusion_train_site
    args.main_site = main_site
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    args.output_dir = normalize_output_dir(args.output_dir)
    set_seed(args.random_seed)
    os.makedirs(args.output_dir, exist_ok=True)
    save_yaml_config(vars(args), os.path.join(args.output_dir, "resolved_config.yaml"))
    device = torch.device(args.device)
    ucla_data_path = str(getattr(args, "ucla_data_path", "") or "")
    site_paths = {
        "UM": str(getattr(args, "um_data_path", "") or ""),
        "NYU": str(getattr(args, "nyu_data_path", "") or ""),
        "UCLA": ucla_data_path,
        "ADNI": str(getattr(args, "adni_data_path", "") or ""),
    }

    def load_site(site: str) -> Dict[str, object]:
        path = site_paths[site]
        if not path:
            raise ValueError(f"Missing data path for site {site}")
        features_np, labels_np = load_mat(path)
        features_np = prepare_features(features_np, args.nodes)
        graphs = compute_corr_graphs(torch.from_numpy(features_np)).float()
        labels = torch.from_numpy(labels_np).long()
        sample_ids = load_sample_ids(path)
        return {
            "graphs": graphs,
            "labels": labels,
            "sample_ids": sample_ids,
            "dataset_name": site.lower(),
            "data_path": path,
        }

    requested_sites = {
        str(getattr(args, "diffusion_train_site", "UM")).strip().upper(),
        str(getattr(args, "main_site", "NYU")).strip().upper(),
    }
    site_data = {}
    for site in sorted(requested_sites):
        site_data[site] = load_site(site)
    num_classes = int(max(int(site_data[site]["labels"].max().item()) for site in requested_sites) + 1)
    pretrain_data = site_data[diffusion_train_site]
    main_data = site_data[main_site]
    main_graphs_all = main_data["graphs"]
    main_labels_all = main_data["labels"]
    main_sample_ids_all = np.asarray(main_data["sample_ids"]) if len(main_data.get("sample_ids", [])) else None
    main_dataset_name = str(main_data["dataset_name"])
    main_indices = np.arange(len(main_labels_all))
    stratify = (
        main_labels_all.numpy() if len(torch.unique(main_labels_all)) > 1 else None
    )
    split_seed = int(getattr(args, "split_seed", args.random_seed))
    fixed_split_path = str(getattr(args, "fixed_split_path", "") or "").strip()
    if fixed_split_path:
        split_payload = torch.load(fixed_split_path, map_location="cpu", weights_only=False)
        if not isinstance(split_payload, dict) or not all(key in split_payload for key in ("train_idx", "test_idx")):
            raise ValueError("fixed_split_path must contain train_idx and test_idx")
        train_idx = np.asarray(split_payload["train_idx"], dtype=np.int64).reshape(-1)
        test_idx = np.asarray(split_payload["test_idx"], dtype=np.int64).reshape(-1)
        if not len(train_idx) or not len(test_idx) or train_idx.min() < 0 or test_idx.min() < 0 or train_idx.max() >= len(main_indices) or test_idx.max() >= len(main_indices) or set(train_idx.tolist()) & set(test_idx.tolist()):
            raise ValueError("fixed split has empty, overlapping, or out-of-range indices")
    elif main_site == "ADNI" and main_sample_ids_all is not None and len(main_sample_ids_all) == len(main_labels_all):
        train_idx, test_idx = group_stratified_train_test_split(
            main_indices,
            main_labels_all.cpu().numpy(),
            np.asarray([adni_group_key(item) for item in main_sample_ids_all], dtype=object),
            test_size=float(args.nyu_test_size),
            random_state=split_seed,
        )
    else:
        train_idx, test_idx = train_test_split(
            main_indices,
            test_size=float(args.nyu_test_size),
            random_state=split_seed,
            stratify=stratify,
        )
    train_graphs = main_graphs_all[train_idx]
    train_labels = main_labels_all[train_idx]
    test_graphs = main_graphs_all[test_idx]
    test_labels = main_labels_all[test_idx]
    final_val_size = float(getattr(args, "final_classifier_val_size", 0.0))
    final_val_seed = int(getattr(args, "final_classifier_val_seed", args.random_seed))
    final_train_indices = np.arange(len(train_labels))
    if final_val_size > 0.0 and len(train_labels) >= 4:
        if main_site == "ADNI" and main_sample_ids_all is not None and len(main_sample_ids_all) == len(main_labels_all):
            train_sample_ids = main_sample_ids_all[train_idx]
            final_fit_idx, final_val_idx = group_stratified_train_test_split(
                final_train_indices,
                train_labels.cpu().numpy(),
                np.asarray([adni_group_key(item) for item in train_sample_ids], dtype=object),
                test_size=final_val_size,
                random_state=final_val_seed,
            )
        else:
            final_fit_idx, final_val_idx = train_test_split(
                final_train_indices,
                test_size=final_val_size,
                random_state=final_val_seed,
                stratify=train_labels.cpu().numpy()
                if len(torch.unique(train_labels)) > 1
                else None,
            )
    else:
        final_fit_idx = final_train_indices
        final_val_idx = final_train_indices
    final_fit_graphs = train_graphs[final_fit_idx]
    final_fit_labels = train_labels[final_fit_idx]
    final_val_real_graphs = train_graphs[final_val_idx]
    final_val_real_labels = train_labels[final_val_idx]
    use_main_train_for_diffusion = diffusion_train_site == main_site
    stage1_validation_size = float(getattr(args, "stage1_validation_size", 0.0))
    if not 0.0 <= stage1_validation_size < 0.5:
        raise ValueError("stage1_validation_size must be in [0.0, 0.5)")
    if use_main_train_for_diffusion:
        pretrain_graphs = final_fit_graphs
        pretrain_labels = final_fit_labels
        pretrain_dataset_name = main_dataset_name
        pretrain_sample_indices = train_idx[final_fit_idx]
    else:
        pretrain_graphs = pretrain_data["graphs"]
        pretrain_labels = pretrain_data["labels"]
        pretrain_dataset_name = str(pretrain_data["dataset_name"])
        pretrain_sample_indices = None
    if use_main_train_for_diffusion and main_sample_ids_all is not None:
        pretrain_site_sample_ids = main_sample_ids_all[pretrain_sample_indices]
    else:
        pretrain_site_sample_ids = (
            np.asarray(pretrain_data["sample_ids"])
            if len(pretrain_data.get("sample_ids", []))
            else None
        )
    probe_sample_ids = pretrain_site_sample_ids
    stage1_validation_graphs = None
    stage1_validation_labels = None
    stage1_validation_target_labels = None
    stage1_validation_metadata = {
        "enabled": False,
        "site": diffusion_train_site,
        "fit_size": int(len(pretrain_labels)),
        "validation_size": 0,
        "validation_fraction": 0.0,
        "selection_metric": "pretrain_soundness_score",
        "selection_scope": "outer_train_final_fit"
        if use_main_train_for_diffusion
        else "external_site",
    }
    if stage1_validation_size > 0.0:
        stage1_indices = np.arange(len(pretrain_labels))
        stage1_fit_idx, stage1_val_idx = train_test_split(
            stage1_indices,
            test_size=stage1_validation_size,
            random_state=int(getattr(args, "stage1_validation_seed", args.random_seed)),
            stratify=pretrain_labels.cpu().numpy(),
        )
        stage1_validation_graphs = pretrain_graphs[stage1_val_idx]
        stage1_validation_labels = pretrain_labels[stage1_val_idx]
        stage1_validation_target_labels = (
            (num_classes - 1) - stage1_validation_labels
            if num_classes == 2
            else (stage1_validation_labels + 1) % num_classes
        )
        pretrain_graphs = pretrain_graphs[stage1_fit_idx]
        pretrain_labels = pretrain_labels[stage1_fit_idx]
        if pretrain_sample_indices is not None:
            pretrain_sample_indices = pretrain_sample_indices[stage1_fit_idx]
        else:
            pretrain_sample_indices = stage1_fit_idx
        if pretrain_site_sample_ids is not None:
            pretrain_site_sample_ids = pretrain_site_sample_ids[stage1_fit_idx]
            probe_sample_ids = pretrain_site_sample_ids
        stage1_validation_metadata = {
            "enabled": True,
            "site": diffusion_train_site,
            "fit_size": int(len(pretrain_labels)),
            "validation_size": int(len(stage1_validation_labels)),
            "validation_fraction": float(stage1_validation_size),
            "validation_seed": int(getattr(args, "stage1_validation_seed", args.random_seed)),
            "validation_eval_seed": int(
                getattr(
                    args,
                    "stage1_validation_eval_seed",
                    getattr(args, "stage1_validation_seed", args.random_seed),
                )
            ),
            "fit_class_balance": class_ratio(pretrain_labels.cpu().tolist(), num_classes),
            "validation_class_balance": class_ratio(
                stage1_validation_labels.cpu().tolist(), num_classes
            ),
            "selection_metric": "stage1_validation_selection_score",
            "selection_mode": str(getattr(args, "stage1_selection_mode", "soundness")),
            "selection_soundness_weight": float(
                getattr(args, "stage1_selection_soundness_weight", 1.0)
            ),
            "selection_target_quality_weight": float(
                getattr(args, "stage1_selection_target_quality_weight", 1.0)
            ),
            "selection_scope": "outer_train_final_fit"
            if use_main_train_for_diffusion
            else "external_site",
        }
    stage1_available_fit_size = int(len(pretrain_labels))
    stage1_fit_size = int(getattr(args, "stage1_fit_size", 0))
    if stage1_fit_size < 0:
        raise ValueError("stage1_fit_size must be non-negative")
    if stage1_fit_size > stage1_available_fit_size:
        raise ValueError(
            "stage1_fit_size cannot exceed the available Stage-I fit set "
            f"({stage1_fit_size} > {stage1_available_fit_size})"
        )
    if 0 < stage1_fit_size < stage1_available_fit_size:
        if stage1_fit_size < num_classes:
            raise ValueError("stage1_fit_size must retain at least one sample per class")
        stage1_subsample_idx, _ = train_test_split(
            np.arange(stage1_available_fit_size),
            train_size=stage1_fit_size,
            random_state=int(getattr(args, "stage1_fit_seed", args.random_seed)),
            stratify=pretrain_labels.cpu().numpy(),
        )
        pretrain_graphs = pretrain_graphs[stage1_subsample_idx]
        pretrain_labels = pretrain_labels[stage1_subsample_idx]
        if pretrain_sample_indices is not None:
            pretrain_sample_indices = pretrain_sample_indices[stage1_subsample_idx]
        if pretrain_site_sample_ids is not None:
            pretrain_site_sample_ids = pretrain_site_sample_ids[stage1_subsample_idx]
            probe_sample_ids = pretrain_site_sample_ids
    stage1_validation_metadata.update(
        {
            "available_fit_size": stage1_available_fit_size,
            "fit_size": int(len(pretrain_labels)),
            "fit_subsample_size": stage1_fit_size,
            "fit_subsample_seed": int(
                getattr(args, "stage1_fit_seed", args.random_seed)
            ),
        }
    )
    pretrain_lower = diffusion_train_site.lower()
    stage1_checkpoint_dir = str(getattr(args, "stage1_checkpoint_dir", "") or "").strip()
    stage1_checkpoint_path = os.path.abspath(stage1_checkpoint_dir) if stage1_checkpoint_dir else ""
    if stage1_checkpoint_path and not os.path.isdir(stage1_checkpoint_path):
        raise FileNotFoundError(f"Stage-I checkpoint directory not found: {stage1_checkpoint_path}")

    probe_arch = str(getattr(args, "probe_arch", "gin")).strip().lower()
    if probe_arch == "bnt":
        probe = build_final_classifier(args, num_classes).to(device)
    else:
        probe = GraphVectorProbe(
            args.nodes,
            num_classes,
            hidden_dim=int(args.gin_hidden_dim),
            node_dim=int(args.gin_node_dim),
            num_layers=int(args.gin_layers),
            dropout=float(args.gin_dropout),
            adj_top_percent=float(getattr(args, "gin_adj_top_percent", 100.0)),
        ).to(device)
    if stage1_checkpoint_path:
        probe_path = os.path.join(stage1_checkpoint_path, f"frozen_{pretrain_lower}_probe.pth")
        if not os.path.isfile(probe_path):
            raise FileNotFoundError(f"Missing Stage-I probe checkpoint: {probe_path}")
        probe_payload = torch.load(probe_path, map_location=device, weights_only=False)
        probe.load_state_dict(probe_payload["probe"])
        probe_stats = dict(probe_payload.get("stats", {}))
        probe_stats["stage1_checkpoint_reused"] = True
        probe_stats["stage1_checkpoint_dir"] = stage1_checkpoint_path
    else:
        probe_stats = train_probe(
            probe,
            pretrain_graphs,
            pretrain_labels,
            args,
            sample_ids=probe_sample_ids,
        )
    probe_stats = dict(probe_stats)
    probe_stats.update(
        {
            "probe_train_site": diffusion_train_site,
            "probe_arch": probe_arch,
            "probe_sparse_top_percent": float(
                getattr(args, "final_sparse_top_percent", 100.0)
                if probe_arch == "bnt"
                else getattr(args, "gin_adj_top_percent", 100.0)
            ),
            "probe_train_size": int(len(pretrain_labels)),
            "probe_train_acc": float(probe_stats.get("um_probe_acc", 0.0)),
            "probe_train_bacc": float(probe_stats.get("um_probe_bacc", 0.0)),
            "probe_train_conf_mean": float(probe_stats.get("um_probe_conf_mean", 0.0)),
            "probe_train_val_best_bacc": float(
                probe_stats.get("um_probe_val_best_bacc", 0.0)
            ),
        }
    )
    pretrain_pseudo_cf_graphs, pretrain_pseudo_target_labels, cf_target_stats = (
        build_pseudo_cf_targets(
            pretrain_graphs,
            pretrain_labels,
            args,
            dataset_name=pretrain_dataset_name,
            sample_indices=pretrain_sample_indices,
            sample_ids=pretrain_site_sample_ids,
            project_root=PROJECT_ROOT,
            probe=probe,
            num_classes=num_classes,
        )
    )
    cf_target_stats = dict(cf_target_stats)
    cf_target_stats.update(
        {
            "cf_target_site": diffusion_train_site,
            "cf_target_dataset_name": pretrain_dataset_name,
        }
    )
    pretrain_training_cf_graphs, cf_target_interpolation_stats = interpolate_cf_targets(
        pretrain_graphs,
        pretrain_pseudo_cf_graphs,
        args,
    )
    cf_target_stats.update(cf_target_interpolation_stats)
    pretrain_pseudo_target_quality = pseudo_cf_target_quality_metrics(
        probe,
        pretrain_graphs,
        pretrain_labels,
        pretrain_pseudo_cf_graphs,
        pretrain_pseudo_target_labels,
        num_classes,
        args,
        prefix="pretrain_pseudo_target",
    )
    probe_gradient_alignment = probe_gradient_alignment_diagnostic(
        probe,
        pretrain_graphs,
        pretrain_training_cf_graphs,
        pretrain_labels,
        pretrain_pseudo_target_labels,
        args,
    )

    diffusion = GraphDiffusion(
        args,
        feature_dim=args.nodes,
        condition_dim=num_classes,
        hidden_dim=args.diffusion_hidden_dim,
        num_timesteps=args.diffusion_timesteps,
        noise_schedule=args.diffusion_noise_schedule,
        device=device,
    ).to(device)
    if stage1_checkpoint_path:
        diffusion_path = os.path.join(stage1_checkpoint_path, f"{pretrain_lower}_diffusion_guided.pth")
        if not os.path.isfile(diffusion_path):
            raise FileNotFoundError(f"Missing Stage-I diffusion checkpoint: {diffusion_path}")
        diffusion_payload = torch.load(diffusion_path, map_location=device, weights_only=False)
        diffusion.load_state_dict(diffusion_payload["diffusion"])
        reconstruction_history = []
        reconstruction_sampling_sweep_rows = []
        pretrain_history = []
    else:
        reconstruction_history = train_reconstruction_diffusion(
            diffusion,
            pretrain_graphs,
            pretrain_labels,
            num_classes,
            args,
            probe=probe,
        )
        reconstruction_sampling_sweep_rows = reconstruction_sampling_sweep(
            diffusion,
            probe,
            pretrain_graphs,
            pretrain_labels,
            num_classes,
            args,
        )
        pretrain_history = train_diffusion(
            diffusion,
            pretrain_graphs,
            pretrain_training_cf_graphs,
            pretrain_pseudo_target_labels,
            num_classes,
            args,
            probe=probe,
            source_labels=pretrain_labels,
            validation_graphs=stage1_validation_graphs,
            validation_source_labels=stage1_validation_labels,
            validation_target_labels=stage1_validation_target_labels,
        )
    pretrain_restored_best = {}
    if pretrain_history:
        pretrain_restored_best = counterfactual_soundness_metrics(
            diffusion,
            probe,
            pretrain_graphs[: int(getattr(args, "pretrain_eval_samples", 16))].to(device),
            pretrain_labels[: int(getattr(args, "pretrain_eval_samples", 16))].to(device),
            pretrain_pseudo_target_labels[: int(getattr(args, "pretrain_eval_samples", 16))].to(device),
            num_classes,
            args,
            prefix="pretrain_restored",
        )
    stage1_validation_metrics = {}
    if stage1_validation_graphs is not None:
        stage1_validation_metrics = counterfactual_soundness_metrics(
            diffusion,
            probe,
            stage1_validation_graphs.to(device),
            stage1_validation_labels.to(device),
            stage1_validation_target_labels.to(device),
            num_classes,
            args,
            prefix="stage1_validation",
            rng_seed=int(
                getattr(
                    args,
                    "stage1_validation_eval_seed",
                    getattr(args, "stage1_validation_seed", args.random_seed),
                )
            ),
            target_reference_graphs=pretrain_graphs,
            target_reference_labels=pretrain_labels,
        )
    retain_pretrain_state = bool(
        getattr(args, "stage1_keep_pretrain_if_finetune_degrades", False)
    )
    pre_finetune_state = None
    pre_finetune_selection_score = None
    if (
        retain_pretrain_state
        and not stage1_checkpoint_path
        and stage1_validation_metrics
    ):
        pre_finetune_state = {
            key: value.detach().cpu().clone()
            for key, value in diffusion.state_dict().items()
        }
        pre_finetune_selection_score = stage1_selection_score_from_metrics(
            stage1_validation_metrics,
            args,
            prefix="stage1_validation",
        )
    stage1_finetune_guard = {
        "enabled": retain_pretrain_state,
        "pretrain_selection_score": pre_finetune_selection_score,
        "post_finetune_selection_score": None,
        "restored_pretrain": False,
    }
    if stage1_checkpoint_path:
        cf_denoising_rows = []
        cf_sampling_sweep_rows = []
        cf_residual_alignment_summary, cf_residual_alignment_rows = {}, []
        condition_contrast_summary = {}
        finetune_history = []
    else:
        cf_denoising_rows = cf_denoising_diagnostic(
            diffusion,
            probe,
            pretrain_graphs,
            pretrain_training_cf_graphs,
            pretrain_labels,
            pretrain_pseudo_target_labels,
            num_classes,
            args,
        )
        cf_sampling_sweep_rows = cf_sampling_sweep(
            diffusion,
            probe,
            pretrain_graphs,
            pretrain_training_cf_graphs,
            pretrain_labels,
            pretrain_pseudo_target_labels,
            num_classes,
            args,
        )
        cf_residual_alignment_summary, cf_residual_alignment_rows = cf_residual_alignment_diagnostic(
            diffusion,
            probe,
            pretrain_graphs,
            pretrain_training_cf_graphs,
            pretrain_labels,
            pretrain_pseudo_target_labels,
            num_classes,
            args,
        )
        condition_contrast_summary = condition_contrast_metrics(
            diffusion,
            probe,
            pretrain_graphs,
            pretrain_training_cf_graphs,
            pretrain_labels,
            pretrain_pseudo_target_labels,
            num_classes,
            args,
        )
        finetune_history = finetune_diffusion_with_frozen_probe(
            diffusion,
            probe,
            pretrain_graphs,
            pretrain_labels,
            pretrain_training_cf_graphs,
            pretrain_pseudo_target_labels,
            num_classes,
            args,
            validation_graphs=stage1_validation_graphs,
            validation_source_labels=stage1_validation_labels,
            validation_target_labels=stage1_validation_target_labels,
        )
    stage1_validation_final_metrics = {}
    if stage1_validation_graphs is not None:
        stage1_validation_final_metrics = counterfactual_soundness_metrics(
            diffusion,
            probe,
            stage1_validation_graphs.to(device),
            stage1_validation_labels.to(device),
            stage1_validation_target_labels.to(device),
            num_classes,
            args,
            prefix="stage1_validation_final",
            rng_seed=int(
                getattr(
                    args,
                    "stage1_validation_eval_seed",
                    getattr(args, "stage1_validation_seed", args.random_seed),
                )
            ),
            target_reference_graphs=pretrain_graphs,
            target_reference_labels=pretrain_labels,
        )
    if pre_finetune_state is not None and stage1_validation_final_metrics:
        post_finetune_selection_score = stage1_selection_score_from_metrics(
            stage1_validation_final_metrics,
            args,
            prefix="stage1_validation_final",
        )
        stage1_finetune_guard["post_finetune_selection_score"] = (
            post_finetune_selection_score
        )
        if post_finetune_selection_score < pre_finetune_selection_score:
            diffusion.load_state_dict(pre_finetune_state)
            stage1_finetune_guard["restored_pretrain"] = True
            stage1_validation_final_metrics = counterfactual_soundness_metrics(
                diffusion,
                probe,
                stage1_validation_graphs.to(device),
                stage1_validation_labels.to(device),
                stage1_validation_target_labels.to(device),
                num_classes,
                args,
                prefix="stage1_validation_final",
                rng_seed=int(
                    getattr(
                        args,
                        "stage1_validation_eval_seed",
                        getattr(args, "stage1_validation_seed", args.random_seed),
                    )
                ),
                target_reference_graphs=pretrain_graphs,
                target_reference_labels=pretrain_labels,
            )
    source_ablation_summary, source_ablation_rows = source_condition_ablation_metrics(
        diffusion,
        probe,
        pretrain_graphs,
        pretrain_labels,
        pretrain_pseudo_target_labels,
        num_classes,
        args,
    )

    if not args.no_save_checkpoints and not stage1_checkpoint_path:
        torch.save(
            {"probe": probe.state_dict(), "stats": probe_stats, "args": vars(args)},
            os.path.join(args.output_dir, f"frozen_{pretrain_lower}_probe.pth"),
        )
        torch.save(
            {"diffusion": diffusion.state_dict(), "args": vars(args)},
            os.path.join(args.output_dir, f"{pretrain_lower}_diffusion_guided.pth"),
        )

    site_roles = {
        "diffusion_train_site": diffusion_train_site,
        "main_site": main_site,
        "diffusion_train_dataset_name": pretrain_dataset_name,
        "main_dataset_name": main_dataset_name,
        "diffusion_train_size": int(len(pretrain_labels)),
        "main_size": int(len(main_labels_all)),
        "diffusion_uses_main_final_fit_only": bool(use_main_train_for_diffusion),
        "diffusion_train_data_path": str(pretrain_data["data_path"]),
        "main_data_path": str(main_data["data_path"]),
    }

    summary: Dict[str, object] = {
        "args": vars(args),
        "framework": "phenotype-matched source-conditioned direct-CF diffusion",
        "site_roles": site_roles,
        "probe": probe_stats,
        "cf_target": cf_target_stats,
        "pretrain_cf_target": cf_target_stats,
        "pretrain_pseudo_target_quality": pretrain_pseudo_target_quality,
        "probe_gradient_alignment": probe_gradient_alignment,
        "reconstruction_sampling_sweep": reconstruction_sampling_sweep_rows,
        "cf_denoising_diagnostic": cf_denoising_rows,
        "cf_sampling_sweep": cf_sampling_sweep_rows,
        "cf_residual_alignment": cf_residual_alignment_summary,
        "condition_contrast": condition_contrast_summary,
        "source_condition_ablation": source_ablation_summary,
        "phenotype_matching_coverage": cf_target_stats.get(
            "phenotype_matching_coverage", 0.0
        ),
        "phenotype_k": cf_target_stats.get("phenotype_k", float(args.phenotype_k)),
        "cf_target_mae_to_source": cf_target_stats.get("cf_target_mae_to_source", 0.0),
        "reconstruction_last": reconstruction_history[-1] if reconstruction_history else {},
        "pretrain_last": pretrain_history[-1] if pretrain_history else {},
        "pretrain_restored_best": pretrain_restored_best,
        "stage1_validation": {
            **stage1_validation_metadata,
            "restored_checkpoint_metrics": stage1_validation_metrics,
            "post_finetune_metrics": stage1_validation_final_metrics,
            "finetune_guard": stage1_finetune_guard,
        },
        "finetune_last": finetune_history[-1] if finetune_history else {},
        "main_split": {},
    }
    for key, value in (pretrain_history[-1] if pretrain_history else {}).items():
        if (
            key.startswith("pretrain_effectiveness_")
            or key.startswith("pretrain_reversibility_")
            or key.startswith("pretrain_composition_")
            or key in {
                "pretrain_soundness_score",
                "pretrain_target_probability",
                "pretrain_source_probability",
                "pretrain_source_recovery_acc",
            }
        ):
            summary[key] = value

    main_split = {
        "site": main_site,
        "train_size": int(len(train_labels)),
        "test_size": int(len(test_labels)),
        "test_fraction": float(args.nyu_test_size),
        "split_seed": int(split_seed),
        "fixed_split_path": fixed_split_path,
        "diffusion_train_scope": "final_fit" if use_main_train_for_diffusion else "external_site",
        "final_fit_excluded_from_test": bool(set(train_idx[final_fit_idx].tolist()).isdisjoint(test_idx.tolist())),
        "final_val_excluded_from_diffusion": bool(
            not use_main_train_for_diffusion
            or set(train_idx[final_val_idx].tolist()).isdisjoint(pretrain_sample_indices.tolist())
        ),
        "train_class_balance": class_ratio(train_labels.cpu().tolist(), num_classes),
        "test_class_balance": class_ratio(test_labels.cpu().tolist(), num_classes),
    }
    summary["main_split"] = main_split
    final_fit_pseudo_cf_graphs, final_fit_pseudo_target_labels, final_fit_cf_target_stats = build_pseudo_cf_targets(
        final_fit_graphs,
        final_fit_labels,
        args,
        dataset_name=main_dataset_name,
        sample_indices=train_idx[final_fit_idx],
        sample_ids=np.asarray(main_data["sample_ids"]) if len(main_data.get("sample_ids", [])) else None,
        project_root=PROJECT_ROOT,
        probe=probe,
        num_classes=num_classes,
    )
    main_fit_pseudo_target_quality = pseudo_cf_target_quality_metrics(
        probe,
        final_fit_graphs,
        final_fit_labels,
        final_fit_pseudo_cf_graphs,
        final_fit_pseudo_target_labels,
        num_classes,
        args,
        prefix="main_fit_pseudo_target",
    )
    summary["main_fit_cf_target"] = {
        **dict(final_fit_cf_target_stats),
        "cf_target_site": main_site,
        "cf_target_dataset_name": main_dataset_name,
    }
    summary["main_fit_pseudo_target_quality"] = main_fit_pseudo_target_quality
    summary["final_real_val_split"] = {
        "fit_size": int(len(final_fit_labels)),
        "val_real_size": int(len(final_val_real_labels)),
        "val_real_only": True,
        "val_fraction": float(final_val_size),
        "val_seed": int(final_val_seed),
        "fit_class_balance": class_ratio(final_fit_labels.cpu().tolist(), num_classes),
        "val_class_balance": class_ratio(
            final_val_real_labels.cpu().tolist(), num_classes
        ),
    }
    sampling_teacher, sampling_teacher_summary, sampling_teacher_history = (
        train_inner_bnt_sampling_teacher(
            final_fit_graphs,
            final_fit_labels,
            final_val_real_graphs,
            final_val_real_labels,
            num_classes,
            args,
        )
    )
    summary["final_cf_sampling_teacher"] = sampling_teacher_summary
    rows = []
    pred_labels_all = []
    target_labels_all = []
    cf_train_graph_batches = []
    cf_train_label_batches = []
    cf_source_graph_batches = []
    cf_source_label_batches = []
    cf_target_anchor_batches = []
    ds = TensorDataset(
        final_fit_graphs.cpu(),
        final_fit_labels.cpu(),
        final_fit_pseudo_cf_graphs.cpu(),
    )
    loader = DataLoader(
        ds, batch_size=args.sampling_batch_size, shuffle=False, num_workers=0
    )
    for batch_idx, (source_dense_cpu, source_labels_cpu, pseudo_cf_cpu) in enumerate(
        loader
    ):
        if args.max_sample_batches and batch_idx >= args.max_sample_batches:
            break
        source_dense = source_dense_cpu.to(device)
        source_labels = source_labels_cpu.to(device)
        pseudo_cf_target = pseudo_cf_cpu.to(device)
        target_labels = (
            (num_classes - 1) - source_labels
            if num_classes == 2
            else (source_labels + 1) % num_classes
        )
        sampling_guide = sampling_teacher if sampling_teacher is not None else probe
        generated, guide_stats = guided_sample(
            diffusion,
            sampling_guide,
            source_dense,
            source_labels,
            target_labels,
            num_classes,
            args,
            target_anchor=pseudo_cf_target,
        )
        _, gate = soft_topk_adjacency(
            generated, args.graph_sparsity, args.soft_topk_temperature
        )
        cf_probe_stats, pred, guidance_probs = probe_cf_metrics(
            probe,
            generated,
            source_labels,
            target_labels,
            "cf_probe",
        )
        stats = graph_stats(
            generated,
            source_dense,
            gate,
            guidance_probs,
            source_labels,
            target_labels,
            args,
            extra_stats=guide_stats,
        )
        stats["generated_to_pseudo_cf_mae"] = scalar(
            (generated - pseudo_cf_target).abs().mean()
        )
        stats["source_to_pseudo_cf_mae"] = scalar(
            (source_dense - pseudo_cf_target).abs().mean()
        )
        stats.update(cf_probe_stats)
        if sampling_teacher is not None:
            teacher_cf_stats, _, _ = probe_cf_metrics(
                sampling_teacher,
                generated,
                source_labels,
                target_labels,
                "cf_sampling_teacher",
            )
            stats.update(teacher_cf_stats)
        soundness_stats = counterfactual_soundness_metrics(
            diffusion,
            probe,
            source_dense,
            source_labels,
            target_labels,
            num_classes,
            args,
            prefix="guided",
            cf_dense=generated,
        )
        stats.update(soundness_stats)
        stats["split_id"] = 0.0
        stats["batch"] = float(batch_idx)
        rows.append(stats)
        cf_train_graph_batches.append(generated.detach().cpu())
        cf_train_label_batches.append(target_labels.detach().cpu())
        cf_source_graph_batches.append(source_dense.detach().cpu())
        cf_source_label_batches.append(source_labels.detach().cpu())
        cf_target_anchor_batches.append(pseudo_cf_target.detach().cpu())
        pred_labels_all.extend(pred.detach().cpu().tolist())
        target_labels_all.extend(target_labels.detach().cpu().tolist())
    train_cf_summary = mean_rows(rows)
    train_cf_summary["cf_target_class_balance"] = class_ratio(
        target_labels_all, num_classes
    )
    train_cf_summary["cf_predicted_class_balance"] = class_ratio(
        pred_labels_all, num_classes
    )
    train_cf_summary["main_site"] = main_site
    summary["main_train_guided_cf"] = train_cf_summary
    write_csv(os.path.join(args.output_dir, "guided_cf_metrics.csv"), rows)
    write_csv(
        os.path.join(args.output_dir, "reconstruction_sampling_sweep.csv"),
        reconstruction_sampling_sweep_rows,
    )
    write_csv(
        os.path.join(args.output_dir, "cf_denoising_diagnostic.csv"),
        cf_denoising_rows,
    )
    write_csv(
        os.path.join(args.output_dir, "cf_sampling_sweep.csv"),
        cf_sampling_sweep_rows,
    )
    write_csv(
        os.path.join(args.output_dir, "cf_residual_alignment.csv"),
        cf_residual_alignment_rows,
    )
    write_csv(
        os.path.join(args.output_dir, "source_condition_ablation.csv"),
        source_ablation_rows,
    )
    soundness_rows = [
        {
            key.removeprefix("guided_"): value
            for key, value in row.items()
            if key.startswith("guided_") or key in {"split_id", "batch"}
        }
        for row in rows
    ]
    write_csv(os.path.join(args.output_dir, "soundness_metrics.csv"), soundness_rows)

    summary["aggregate_guided_cf"] = train_cf_summary
    summary["soundness"] = {
        key.removeprefix("guided_"): value
        for key, value in train_cf_summary.items()
        if key.startswith("guided_")
    }
    if summary["soundness"]:
        summary["soundness"]["soundness_score"] = soundness_score_from_metrics(
            summary["soundness"],
            args,
            prefix="",
        )
        summary["soundness_score"] = summary["soundness"]["soundness_score"]
        for key, value in summary["soundness"].items():
            summary[f"soundness_{key}"] = value
    for key in ("generated_mae", "generated_change_mae"):
        summary[key] = summary["aggregate_guided_cf"].get(key, 0.0)
    final_classifier_history = []
    summary["final_classifier"] = {}
    cf_train_graphs = torch.cat(cf_train_graph_batches, dim=0)
    cf_train_labels = torch.cat(cf_train_label_batches, dim=0)
    cf_source_graphs = torch.cat(cf_source_graph_batches, dim=0)
    cf_source_labels = torch.cat(cf_source_label_batches, dim=0)
    cf_target_anchor_graphs = torch.cat(cf_target_anchor_batches, dim=0)
    final_cf_anchor_blend = min(
        1.0,
        max(0.0, float(getattr(args, "final_cf_anchor_blend", 0.0))),
    )
    summary["final_cf_anchor_correction"] = {
        "blend": final_cf_anchor_blend,
        "applied_after_residual_scale": True,
        "anchor_source": "phenotype-matched final-fit opposite-class anchor",
        "uses_outer_test": False,
    }
    original_sample_weights = torch.ones(len(final_fit_labels), dtype=torch.float32)
    val_real_sample_weights = torch.ones(
        len(final_val_real_labels), dtype=torch.float32
    )
    cf_sample_weights = torch.full(
        (len(cf_train_labels),),
        max(float(args.final_cf_sample_weight), 0.0),
        dtype=torch.float32,
    )
    semantic_teacher_history: List[Dict[str, float]] = []
    semantic_teacher_weight_rows: List[Dict[str, float]] = []
    (
        cf_sample_weights,
        semantic_teacher_summary,
        semantic_teacher_history,
        semantic_teacher_weight_rows,
    ) = bnt_teacher_target_probability_weights(
        final_fit_graphs,
        final_fit_labels,
        final_val_real_graphs,
        final_val_real_labels,
        cf_source_graphs,
        cf_train_graphs,
        cf_train_labels,
        num_classes,
        args,
    )
    summary["final_cf_semantic_teacher"] = semantic_teacher_summary
    write_csv(
        os.path.join(args.output_dir, "final_cf_semantic_teacher_weights.csv"),
        semantic_teacher_weight_rows,
    )
    if int(args.final_classifier_epochs) > 0:
        classifier_training_seed = getattr(args, "final_classifier_training_seed", None)
        if classifier_training_seed is not None:
            try:
                classifier_training_seed = int(classifier_training_seed)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "final_classifier_training_seed must be an integer or null, "
                    f"got {classifier_training_seed!r}"
                ) from exc
            # Stage-I fitting and generated-CF construction consume RNG state.
            # An explicit restart makes an inner-only classifier screen and the
            # end-to-end invocation replay the same Stage-II trajectory.
            set_seed(classifier_training_seed)
            summary["final_classifier_training_rng"] = {
                "reset_applied": True,
                "seed": classifier_training_seed,
            }
        final_fit_sample_ids = (
            np.asarray(main_data["sample_ids"])[train_idx][final_fit_idx]
            if len(main_data.get("sample_ids", []))
            else None
        )
        final_metrics, final_classifier_history = train_final_classifier(
            final_fit_graphs.cpu(),
            final_fit_labels.cpu(),
            final_fit_graphs.cpu(),
            final_fit_labels.cpu(),
            cf_train_graphs,
            cf_train_labels,
            test_graphs.cpu(),
            test_labels.cpu(),
            num_classes,
            args,
            metric_prefix="final_cf_aug",
            train_sample_weights=original_sample_weights,
            cf_train_sample_weights=cf_sample_weights,
            val_graphs=final_val_real_graphs.cpu(),
            val_labels=final_val_real_labels.cpu(),
            val_sample_weights=val_real_sample_weights,
            cf_source_graphs=cf_source_graphs,
            cf_target_anchor_graphs=cf_target_anchor_graphs,
            effect_pairing_source="explicit",
            train_sample_ids=final_fit_sample_ids,
        )
        summary["final_classifier"] = final_metrics
    if args.save_cf_tensors:
        torch.save(
            {
                "train_graphs": train_graphs.cpu(),
                "train_labels": train_labels.cpu(),
                "final_fit_graphs": final_fit_graphs.cpu(),
                "final_fit_labels": final_fit_labels.cpu(),
                "final_val_real_graphs": final_val_real_graphs.cpu(),
                "final_val_real_labels": final_val_real_labels.cpu(),
                "test_graphs": test_graphs.cpu(),
                "test_labels": test_labels.cpu(),
                "train_sample_ids": (
                    np.asarray(main_data["sample_ids"])[train_idx].tolist()
                    if len(main_data.get("sample_ids", []))
                    else None
                ),
                "cf_train_graphs": cf_train_graphs.cpu(),
                "cf_train_labels": cf_train_labels.cpu(),
                "cf_source_graphs": cf_source_graphs.cpu(),
                "cf_source_labels": cf_source_labels.cpu(),
                "cf_target_anchor_graphs": cf_target_anchor_graphs.cpu(),
                "cf_target_labels": cf_train_labels.cpu(),
                "cf_pairing_source": "explicit_generated",
                "train_idx": torch.as_tensor(train_idx, dtype=torch.long),
                "test_idx": torch.as_tensor(test_idx, dtype=torch.long),
                "final_fit_idx": torch.as_tensor(final_fit_idx, dtype=torch.long),
                "final_val_idx": torch.as_tensor(final_val_idx, dtype=torch.long),
                "main_site": main_site,
                "diffusion_train_site": diffusion_train_site,
                "args": vars(args),
            },
            os.path.join(args.output_dir, "final_train_tensors.pt"),
        )
    with open(os.path.join(args.output_dir, "reconstruction_history.json"), "w") as handle:
        json.dump(reconstruction_history, handle, indent=2)
    with open(os.path.join(args.output_dir, "pretrain_history.json"), "w") as handle:
        json.dump(pretrain_history, handle, indent=2)
    with open(os.path.join(args.output_dir, "finetune_history.json"), "w") as handle:
        json.dump(finetune_history, handle, indent=2)
    with open(
        os.path.join(args.output_dir, "final_classifier_history.json"), "w"
    ) as handle:
        json.dump(final_classifier_history, handle, indent=2)
    with open(
        os.path.join(args.output_dir, "final_cf_semantic_teacher_history.json"), "w"
    ) as handle:
        json.dump(semantic_teacher_history, handle, indent=2)
    with open(
        os.path.join(args.output_dir, "final_cf_sampling_teacher_history.json"), "w"
    ) as handle:
        json.dump(sampling_teacher_history, handle, indent=2)
    with open(os.path.join(args.output_dir, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
    print(f"[done] output_dir={args.output_dir}")


if __name__ == "__main__":
    main()
