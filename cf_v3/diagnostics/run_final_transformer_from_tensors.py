import json
import os
import sys
from typing import Dict

import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from train.final_classifier_training import train_final_classifier
from utils.common import class_ratio, normalize_output_dir, set_seed
from utils.config import parse_config_args, save_yaml_config


def _required_tensor(payload: Dict[str, object], key: str) -> torch.Tensor:
    value = payload.get(key)
    if not torch.is_tensor(value):
        raise KeyError(f"Expected tensor key {key!r} in final tensor file")
    return value.cpu()


def _optional_tensor(payload: Dict[str, object], key: str) -> torch.Tensor | None:
    value = payload.get(key)
    return value.cpu() if torch.is_tensor(value) else None


def main() -> None:
    args = parse_config_args(PROJECT_ROOT)
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    set_seed(int(args.random_seed))
    args.output_dir = normalize_output_dir(args.output_dir)
    os.makedirs(args.output_dir, exist_ok=True)
    save_yaml_config(vars(args), os.path.join(args.output_dir, "resolved_config.yaml"))

    tensor_path = str(getattr(args, "final_tensor_path", "")).strip()
    if not tensor_path:
        raise ValueError("final_tensor_path is required")
    payload = torch.load(tensor_path, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a dictionary payload in {tensor_path}")

    final_fit_graphs = _required_tensor(payload, "final_fit_graphs").float()
    final_fit_labels = _required_tensor(payload, "final_fit_labels").long()
    final_val_graphs = _required_tensor(payload, "final_val_real_graphs").float()
    final_val_labels = _required_tensor(payload, "final_val_real_labels").long()
    test_graphs = _required_tensor(payload, "test_graphs").float()
    test_labels = _required_tensor(payload, "test_labels").long()
    cf_train_graphs = _required_tensor(payload, "cf_train_graphs").float()
    cf_train_labels = _required_tensor(payload, "cf_train_labels").long()
    cf_source_graphs = _optional_tensor(payload, "cf_source_graphs")
    cf_source_labels = _optional_tensor(payload, "cf_source_labels")
    cf_target_labels = _optional_tensor(payload, "cf_target_labels")
    effect_pairing_source = str(payload.get("cf_pairing_source", "explicit"))
    if cf_source_graphs is None:
        if len(final_fit_graphs) != len(cf_train_graphs):
            raise ValueError(
                "final tensor file does not contain cf_source_graphs and cannot "
                "fallback to ordered pairing because final_fit_graphs and "
                "cf_train_graphs have different lengths"
            )
        cf_source_graphs = final_fit_graphs.clone()
        cf_source_labels = final_fit_labels.clone()
        cf_target_labels = cf_train_labels.clone()
        effect_pairing_source = "fallback_ordered"
    else:
        cf_source_graphs = cf_source_graphs.float()
        cf_source_labels = cf_source_labels.long() if cf_source_labels is not None else None
        cf_target_labels = cf_target_labels.long() if cf_target_labels is not None else cf_train_labels

    labels_for_classes = torch.cat([final_fit_labels, final_val_labels, test_labels, cf_train_labels], dim=0)
    num_classes = int(labels_for_classes.max().item() + 1)
    cf_weight = max(float(getattr(args, "final_cf_sample_weight", 1.0)), 0.0)
    real_weights = torch.ones(len(final_fit_labels), dtype=torch.float32)
    cf_weights = torch.full((len(cf_train_labels),), cf_weight, dtype=torch.float32)
    val_weights = torch.ones(len(final_val_labels), dtype=torch.float32)

    metrics, history = train_final_classifier(
        final_fit_graphs,
        final_fit_labels,
        final_fit_graphs,
        final_fit_labels,
        cf_train_graphs,
        cf_train_labels,
        test_graphs,
        test_labels,
        num_classes,
        args,
        metric_prefix="final_cf_aug",
        train_sample_weights=real_weights,
        cf_train_sample_weights=cf_weights,
        val_graphs=final_val_graphs,
        val_labels=final_val_labels,
        val_sample_weights=val_weights,
        cf_source_graphs=cf_source_graphs,
        effect_pairing_source=effect_pairing_source,
    )

    source_args = payload.get("args") if isinstance(payload.get("args"), dict) else {}
    summary: Dict[str, object] = {
        "framework": "sparse graph transformer from saved direct-CF tensors",
        "args": vars(args),
        "final_tensor_path": tensor_path,
        "source_output_dir": str(source_args.get("output_dir", "")) if source_args else "",
        "num_classes": int(num_classes),
        "split": {
            "final_fit_size": int(len(final_fit_labels)),
            "final_val_size": int(len(final_val_labels)),
            "test_size": int(len(test_labels)),
            "cf_train_size": int(len(cf_train_labels)),
            "training_flow": "separate_real_cf",
            "final_fit_class_balance": class_ratio(final_fit_labels.tolist(), num_classes),
            "final_val_class_balance": class_ratio(final_val_labels.tolist(), num_classes),
            "test_class_balance": class_ratio(test_labels.tolist(), num_classes),
            "cf_train_class_balance": class_ratio(cf_train_labels.tolist(), num_classes),
            "final_cf_sample_weight": float(cf_weight),
            "effect_pairing_source": effect_pairing_source,
        },
        "cf_source_labels_available": cf_source_labels is not None,
        "cf_target_labels_available": cf_target_labels is not None,
        "final_classifier": metrics,
    }
    with open(os.path.join(args.output_dir, "final_classifier_history.json"), "w") as handle:
        json.dump(history, handle, indent=2)
    with open(os.path.join(args.output_dir, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
    print(f"[done] output_dir={args.output_dir}")


if __name__ == "__main__":
    main()
