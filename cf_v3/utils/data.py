from pathlib import Path
from typing import Tuple

import numpy as np
import scipy.io
import torch


def _load_ucla_timeseries(data_path: str) -> Tuple[np.ndarray, np.ndarray]:
    import h5py

    info_path = Path(data_path).with_name("UCLA_info.csv")
    with h5py.File(data_path, "r") as handle:
        if "timeseries" not in handle:
            raise KeyError(f"{data_path} missing timeseries dataset")
        timeseries = np.asarray(handle["timeseries"], dtype=np.float32)
    if not info_path.exists():
        raise FileNotFoundError(f"UCLA labels file not found: {info_path}")
    import csv

    with info_path.open(newline="", errors="ignore") as handle:
        rows = list(csv.DictReader(handle))
    n_keep = min(timeseries.shape[2], len(rows))
    features = np.transpose(timeseries[:, :, :n_keep], (2, 1, 0))
    labels = np.asarray([0 if str(row.get("Label", "")).strip() == "1" else 1 for row in rows[:n_keep]], dtype=np.int64)
    return features, labels


def load_mat(data_path: str) -> Tuple[np.ndarray, np.ndarray]:
    try:
        import h5py
    except ImportError:
        h5py = None

    if h5py is not None and h5py.is_hdf5(data_path):
        return _load_ucla_timeseries(data_path)
    mat_data = scipy.io.loadmat(data_path)
    if "AAL2" in mat_data:
        cell_array = mat_data["AAL2"]
    elif "AAL" in mat_data:
        cell_array = mat_data["AAL"]
    else:
        raise KeyError(f"{data_path} missing AAL2/AAL field; keys={list(mat_data.keys())}")
    if cell_array.shape[0] > 1:
        features = np.array([[cell_array[i, j] for j in range(cell_array.shape[1])] for i in range(cell_array.shape[0])])
    else:
        features = np.array([cell_array[0, i] for i in range(cell_array.shape[1])])
    labels = np.asarray(mat_data["lab"]).squeeze()
    if labels.min() < 0 or sorted(np.unique(labels).tolist()) != list(range(len(np.unique(labels)))):
        label_map = {old: idx for idx, old in enumerate(sorted(np.unique(labels).tolist()))}
        labels = np.array([label_map[item] for item in labels])
    return features.astype(np.float32), labels.astype(np.int64)


def _string_from_mat_value(value: object) -> str:
    if isinstance(value, np.ndarray):
        if value.size == 1:
            return _string_from_mat_value(value.item())
        return "".join(_string_from_mat_value(item) for item in value.flat)
    return str(value)


def load_sample_ids(data_path: str) -> np.ndarray:
    try:
        import h5py
    except ImportError:
        h5py = None

    if h5py is not None and h5py.is_hdf5(data_path):
        return np.asarray([], dtype=object)
    mat_data = scipy.io.loadmat(data_path)
    for key in ("subjectID", "sub_str"):
        if key in mat_data:
            values = np.asarray(mat_data[key]).squeeze()
            if values.size == 0:
                return np.asarray([], dtype=object)
            flat = np.atleast_1d(values)
            return np.asarray([_string_from_mat_value(item) for item in flat], dtype=object)
    return np.asarray([], dtype=object)


def prepare_features(features: np.ndarray, nodes: int) -> np.ndarray:
    if features.ndim != 3:
        raise ValueError(f"Expected features [samples,nodes,time] or [samples,time,nodes], got {features.shape}")
    if features.shape[1] != nodes and features.shape[2] == nodes:
        features = np.swapaxes(features, 1, 2)
    if features.shape[1] != nodes:
        raise ValueError(f"Cannot align nodes={nodes} for feature shape {features.shape}")
    return features


def compute_corr_graphs(features: torch.Tensor, self_loop: bool = True) -> torch.Tensor:
    x = features.float()
    x = x - x.mean(dim=-1, keepdim=True)
    x = x / x.std(dim=-1, keepdim=True).clamp_min(1e-6)
    corr = torch.matmul(x, x.transpose(-1, -2)) / max(1, x.shape[-1] - 1)
    corr = corr.clamp(-1.0, 1.0)
    eye = torch.eye(corr.shape[-1], device=corr.device, dtype=corr.dtype).unsqueeze(0)
    if self_loop:
        corr = corr * (1.0 - eye) + eye
    else:
        corr = corr * (1.0 - eye)
    return corr
