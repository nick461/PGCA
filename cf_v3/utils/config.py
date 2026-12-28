import argparse
import os
from typing import Any, Dict, Optional

import yaml


CHOICES = {
    "diffusion_train_site": ["UM", "NYU", "UCLA", "ADNI"],
    "main_site": ["UM", "NYU", "UCLA", "ADNI"],
    "diffusion_noise_schedule": ["cosine", "linear"],
    "diffusion_train_start": ["target_noisy", "source_noisy"],
    "diffusion_prediction_type": ["epsilon", "x0"],
    "diffusion_x0_parameterization": ["direct", "source_skip", "source_skip_linear"],
    "diffusion_condition_fusion": ["add", "concat"],
    "sampling_init": ["noise", "source_noisy"],
    "sampling_update": ["ddim", "x0_direct"],
    "phenotype_site_filter": ["auto", "UM", "NYU", "UCLA", "ADNI"],
    "phenotype_encoder": ["numeric", "tabpfn", "age_sex"],
    "cf_target_selection": ["phenotype", "probe_gradient", "random_opposite"],
    "cf_target_aggregation": ["median", "weighted_mean"],
    "final_attribution_gradient_point": ["cf", "source"],
    "final_attribution_causal_distance": ["js", "triangular", "hellinger"],
    "final_cf_semantic_weighting": ["none", "bnt_teacher_target_probability"],
    "final_bnt_input_projection": ["auto", "identity", "linear"],
    "final_classifier_arch": [
        "bnt_transformer",
        "bnt_sparse_transformer",
        "bnt",
    ],
    "sota_model": ["licol", "gcan"],
    "sota_variant": ["transformer", "query"],
    "guidance_objective": ["ce", "ce_cap", "prob_band"],
    "probe_arch": ["gin", "bnt"],
    "stage1_selection_mode": ["soundness", "target_quality", "hybrid"],
}

DEFAULTS = {
    "diffusion_train_site": "UM",
    "main_site": "NYU",
    "adni_data_path": "",
    "fixed_split_path": "",
    "diffusion_train_start": "target_noisy",
    "diffusion_prediction_type": "epsilon",
    "diffusion_x0_parameterization": "direct",
    "diffusion_condition_fusion": "add",
    "diffusion_x0_residual_scale": 0.5,
    "final_classifier_arch": "bnt_transformer",
    "final_classifier_class_balance": True,
    # "batch" preserves the historical dynamic per-minibatch weighting.
    # "dataset" computes one fixed inverse-frequency vector from the
    # corresponding full training branch before batches are sampled.
    "final_classifier_class_balance_mode": "batch",
    "final_classifier_max_grad_norm": 1.0,
    "final_classifier_min_improvement": 0.0,
    "final_classifier_loss_gradient_audit_interval": 0,
    "final_classifier_loss_gradient_audit_batches": 1,
    "classification_weight": 1.0,
    "final_classifier_epochs": 40,
    "final_classifier_lr": 0.0005,
    "final_classifier_weight_decay": 0.03,
    "final_classifier_hidden_dim": 128,
    "final_transformer_layers": 2,
    "final_transformer_heads": 4,
    "final_transformer_ff_multiplier": 4.0,
    "final_transformer_dropout": 0.30,
    "final_sparse_top_percent": 30.0,
    "final_bnt_cluster_count": 200,
    "final_bnt_assignment_hidden_dim": 32,
    "final_bnt_readout_dim": 4,
    "final_bnt_fc_hidden_dim": 128,
    "final_bnt_fc_mid_dim": 32,
    "final_bnt_freeze_centers": True,
    "final_bnt_project_assignment": True,
    "final_bnt_orthogonal_centers": True,
    "final_bnt_use_roi_embedding": True,
    "final_bnt_input_projection": "linear",
    "final_cf_sample_weight": 1.0,
    "final_cf_classification_weight": 1.0,
    "final_cf_directional_weight": 0.0,
    "final_cf_directional_margin": 0.0,
    "final_cf_directional_dropout_free": False,
    "final_cf_directional_target0_multiplier": 1.0,
    "final_cf_residual_scale": 1.0,
    "final_cf_anchor_blend": 0.0,
    "final_cf_semantic_weighting": "none",
    "final_cf_sampling_teacher_guidance": False,
    "final_cf_sampling_teacher_epochs": 55,
    "final_attention_causal_weight": 0.0,
    "final_attention_causal_eps": 1.0e-6,
    "final_attention_causal_eval_topk": 20,
    "final_attention_causal_warmup_epochs": 0,
    "final_attention_causal_ramp_epochs": 0,
    "final_attention_causal_prior_topk": 0,
    "final_attribution_causal_weight": 0.0,
    "final_attribution_gradient_point": "cf",
    "final_attribution_causal_distance": "js",
    "final_attribution_causal_warmup_epochs": 0,
    "final_attribution_causal_ramp_epochs": 0,
    "final_attribution_causal_top_percent": 100.0,
    "final_attribution_causal_eval_topk": 20,
    "final_effect_sparse_top_percent": 30.0,
    "final_classifier_val_size": 0.2,
    "final_classifier_val_seed": 42,
    # ``None`` preserves the historical end-to-end RNG stream.  Set an
    # explicit integer only when the final classifier must restart from a
    # controlled state after Stage-I / CF generation has consumed randomness.
    "final_classifier_training_seed": None,
    "final_classifier_early_stopping": False,
    "final_classifier_val_threshold": False,
    "final_classifier_val_threshold_tiebreak": "nearest_half",
    "final_classifier_patience": 10,
    "final_classifier_restore_best": True,
    "final_classifier_save_last_checkpoint": False,
    "final_classifier_monitor_test_during_training": True,
    "final_tensor_path": "",
    "sota_model": "licol",
    "sota_variant": "transformer",
    "save_cf_tensors": False,
    "no_save_checkpoints": False,
    "reconstruction_epochs": 10,
    "reconstruction_eval_interval": 1,
    "reconstruction_eval_samples": 16,
    "pretrain_eval_interval": 1,
    "pretrain_eval_samples": 16,
    "pretrain_eval_sampling_steps": 8,
    "stage1_validation_size": 0.0,
    "stage1_validation_seed": 42,
    "stage1_validation_eval_seed": 42,
    "stage1_validation_eval_samples": 0,
    "stage1_fit_size": 0,
    "stage1_fit_seed": 42,
    "stage1_keep_pretrain_if_finetune_degrades": False,
    "stage1_selection_mode": "soundness",
    "stage1_selection_soundness_weight": 1.0,
    "stage1_selection_target_quality_weight": 1.0,
    "stage1_target_proximity_gain_weight": 10.0,
    "stage1_target_energy_gain_weight": 5.0,
    "stage1_dense_edit_penalty_weight": 0.0,
    "stage1_sparse_edit_threshold": 0.01,
    "diffusion_restore_best_soundness": True,
    "sampling_init": "source_noisy",
    "sampling_update": "ddim",
    "sampling_t_start_frac": 0.30,
    "source_init_noise_scale": 0.1,
    "guidance_scale": 0.04,
    "guidance_objective": "ce",
    "guidance_target_prob_low": 0.60,
    "guidance_target_prob_high": 0.85,
    "guidance_underconf_weight": 1.0,
    "guidance_overconf_weight": 1.0,
    "minimal_change_weight": 0.0,
    "target_fidelity_weight": 0.0,
    "sparse_edit_weight": 0.0,
    "sparse_edit_temperature": 0.02,
    "cf_edit_top_percent": 100.0,
    "cf_edit_anchor_weight": 1.0,
    "stage1_checkpoint_dir": "",
    "cf_target_interpolation_alpha": 1.0,
    "cf_target_selection": "phenotype",
    "cf_target_candidate_pool": 20,
    "cf_target_gradient_weight": 1.0,
    "cf_target_phenotype_weight": 1.0,
    "cf_target_distance_weight": 0.25,
    "soundness_rev_weight": 1.0,
    "soundness_comp_weight": 1.0,
    "soundness_null_weight": 0.5,
    "soundness_target_prob_high": 0.90,
    "soundness_target_prob_penalty_weight": 0.0,
    "soundness_eval_sampling_steps": 0,
    "soundness_train_sampling_steps": 4,
    "stage1_soundness_warmup_epochs": 0,
    "stage1_soundness_ramp_epochs": 0,
    "soundness_cycle_weight": 0.0,
    "soundness_path_weight": 0.0,
    "soundness_null_train_weight": 0.0,
    "cf_reversibility_weight": 0.0,
    "cf_composition_weight": 0.0,
    "cf_null_weight": 0.0,
    "cf_reversibility_sampling_steps": 4,
    "probe_arch": "gin",
    "probe_weight_decay": 0.01,
    "gin_adj_top_percent": 100.0,
    "pseudo_target_quality_eval_samples": 64,
    "source_ablation_eval_samples": 0,
    "source_ablation_eval_steps": 0,
    "reconstruction_sampling_sweep_samples": 0,
    "reconstruction_sampling_sweep_steps": "20,40,80",
    "reconstruction_sampling_sweep_t_start_fracs": "0.3,0.5,0.7",
    "reconstruction_sampling_sweep_noise_scales": "0.1,0.25,0.35",
    "cf_denoising_eval_samples": 0,
    "cf_denoising_t_fracs": "0.1,0.3,0.5,0.7",
    "cf_sampling_sweep_samples": 0,
    "cf_sampling_sweep_steps": "20,40,80",
    "cf_sampling_sweep_t_start_fracs": "0.1,0.2,0.3,0.5",
    "cf_sampling_sweep_noise_scales": "0.05,0.1,0.25",
    "cf_residual_alignment_samples": 0,
    "cf_residual_alignment_steps": "1,20",
    "cf_residual_alignment_t_start_fracs": "0.1,0.3,0.5",
    "cf_residual_alignment_noise_scales": "0.05,0.1",
    "probe_gradient_alignment_samples": 0,
    "condition_contrast_eval_samples": 0,
    "condition_contrast_eval_steps": 0,
    "condition_contrast_seed": 42,
}

ALIASES = {
    "use_phenotype_matching": ["--use_phenotype_matching"],
    "no_save_checkpoints": ["--no_save_checkpoints"],
}

NEGATED_BOOL_KEYS = {"no_save_checkpoints"}
NEGATED_BOOL_ALIASES = {
    "use_phenotype_matching": ["--no_phenotype_matching"],
}


def default_config_path(project_root: str) -> str:
    return os.path.join(project_root, "configs", "um_guided_diffusion_cf.yaml")


def load_yaml_config(path: str) -> Dict[str, Any]:
    with open(path, "r") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping in config file: {path}")
    return data


def save_yaml_config(config: Dict[str, Any], path: str) -> None:
    with open(path, "w") as handle:
        yaml.safe_dump(config, handle, sort_keys=True)


def _coerce_value(value: str, default: Any) -> Any:
    if isinstance(default, bool):
        lowered = str(value).strip().lower()
        if lowered in {"1", "true", "yes", "y", "on"}:
            return True
        if lowered in {"0", "false", "no", "n", "off"}:
            return False
        raise argparse.ArgumentTypeError(f"Expected boolean value, got {value!r}")
    if isinstance(default, int) and not isinstance(default, bool):
        return int(value)
    if isinstance(default, float):
        return float(value)
    return value


def _add_override_argument(parser: argparse.ArgumentParser, key: str, default: Any) -> None:
    flags = [f"--{key}"]
    flags.extend(alias for alias in ALIASES.get(key, []) if alias not in flags)
    kwargs: Dict[str, Any] = {"dest": key, "default": argparse.SUPPRESS}
    if key in CHOICES:
        kwargs["choices"] = CHOICES[key]
    if isinstance(default, bool):
        if key in NEGATED_BOOL_KEYS:
            parser.add_argument(*flags, action="store_true", **kwargs)
            positive_name = key.removeprefix("no_")
            parser.add_argument(f"--{positive_name}", dest=key, action="store_false", default=argparse.SUPPRESS)
        elif default:
            parser.add_argument(*flags, action="store_true", **kwargs)
            negated_flags = NEGATED_BOOL_ALIASES.get(key, [f"--no_{key}"])
            parser.add_argument(*negated_flags, dest=key, action="store_false", default=argparse.SUPPRESS)
        else:
            parser.add_argument(*flags, action="store_true", **kwargs)
            negated_flags = NEGATED_BOOL_ALIASES.get(key, [f"--no_{key}"])
            parser.add_argument(*negated_flags, dest=key, action="store_false", default=argparse.SUPPRESS)
    else:
        parser.add_argument(*flags, type=lambda value, d=default: _coerce_value(value, d), **kwargs)


def parse_config_args(project_root: str, argv: Optional[list[str]] = None) -> argparse.Namespace:
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", default=default_config_path(project_root))
    bootstrap_args, _ = bootstrap.parse_known_args(argv)

    config = {**DEFAULTS, **load_yaml_config(bootstrap_args.config)}
    parser = argparse.ArgumentParser(
        parents=[bootstrap],
        description="UM-pretrained source-conditioned direct-CF diffusion with frozen-probe guidance.",
    )
    for key, value in config.items():
        _add_override_argument(parser, key, value)
    parsed = parser.parse_args(argv)

    merged = dict(config)
    for key, value in vars(parsed).items():
        if key != "config":
            merged[key] = value
    merged["config"] = parsed.config
    return argparse.Namespace(**merged)
