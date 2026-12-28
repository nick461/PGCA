import random
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit, train_test_split


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def scalar(value: torch.Tensor) -> float:
    return float(value.detach().cpu().item())


def mean_rows(rows: List[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {}
    keys = sorted({key for row in rows for key in row})
    return {key: float(np.mean([row[key] for row in rows if key in row])) for key in keys}


def class_ratio(labels: Iterable[int], num_classes: int) -> Dict[str, float]:
    labels = list(int(item) for item in labels)
    total = max(1, len(labels))
    return {f"class_{idx}": labels.count(idx) / total for idx in range(num_classes)}


def stratify_labels_or_none(labels: torch.Tensor) -> Optional[np.ndarray]:
    labels_np = labels.detach().cpu().numpy()
    unique, counts = np.unique(labels_np, return_counts=True)
    if len(unique) < 2 or counts.min() < 2:
        return None
    return labels_np


def adni_group_key(sample_id: object) -> str:
    text = str(sample_id)
    parts = text.split("_")
    if len(parts) >= 3:
        return "_".join(parts[:3])
    return text


def _group_labels(labels: np.ndarray, groups: np.ndarray) -> np.ndarray:
    group_values = np.unique(groups)
    group_labels = []
    for group in group_values:
        group_mask = groups == group
        group_targets = labels[group_mask]
        if group_targets.size == 0:
            group_labels.append(0)
            continue
        values, counts = np.unique(group_targets, return_counts=True)
        group_labels.append(int(values[counts.argmax()]))
    return np.asarray(group_labels)


def group_stratified_train_test_split(
    indices: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    test_size: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    indices = np.asarray(indices)
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    if len(indices) != len(labels) or len(indices) != len(groups):
        raise ValueError("indices, labels, and groups must have the same length")
    unique_groups = np.unique(groups)
    if len(unique_groups) < 2 or not (0.0 < float(test_size) < 1.0):
        return train_test_split(
            indices,
            test_size=test_size,
            random_state=random_state,
            stratify=labels if len(np.unique(labels)) > 1 else None,
        )
    group_labels = _group_labels(labels, groups)
    if len(np.unique(group_labels)) < 2:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_group_idx, test_group_idx = next(splitter.split(unique_groups, groups=unique_groups))
    else:
        try:
            splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
            train_group_idx, test_group_idx = next(splitter.split(unique_groups, group_labels))
        except ValueError:
            splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
            train_group_idx, test_group_idx = next(splitter.split(unique_groups, groups=unique_groups))
    train_groups = set(unique_groups[train_group_idx].tolist())
    test_groups = set(unique_groups[test_group_idx].tolist())
    train_mask = np.asarray([group in train_groups for group in groups])
    test_mask = np.asarray([group in test_groups for group in groups])
    return indices[train_mask], indices[test_mask]


def normalize_output_dir(output_dir: str) -> str:
    resolved = Path(str(output_dir).strip()).expanduser().resolve()
    if not str(resolved):
        raise ValueError("output_dir must not be empty")
    if resolved == Path("/dev/shm") or Path("/dev/shm") in resolved.parents:
        raise ValueError(
            "Refusing to write experiment outputs under /dev/shm; use a persistent path "
            "such as ./outputs/raw instead."
        )
    return str(resolved)


def int_list(value: object, default: List[int]) -> List[int]:
    if value is None:
        return list(default)
    if isinstance(value, (list, tuple)):
        return [int(item) for item in value]
    parsed = [item.strip() for item in str(value).split(",") if item.strip()]
    return [int(item) for item in parsed] if parsed else list(default)


def float_list(value: object, default: List[float]) -> List[float]:
    if value is None:
        return list(default)
    if isinstance(value, (list, tuple)):
        return [float(item) for item in value]
    parsed = [item.strip() for item in str(value).split(",") if item.strip()]
    return [float(item) for item in parsed] if parsed else list(default)


def scheduled_weight(
    base_weight: float,
    epoch: int,
    warmup_epochs: int,
    ramp_epochs: int,
) -> float:
    if base_weight <= 0.0:
        return 0.0
    current_epoch = int(epoch) + 1
    if current_epoch <= int(warmup_epochs):
        return 0.0
    if int(ramp_epochs) <= 0:
        return float(base_weight)
    progress = (current_epoch - int(warmup_epochs)) / float(max(1, int(ramp_epochs)))
    return float(base_weight) * max(0.0, min(1.0, progress))
