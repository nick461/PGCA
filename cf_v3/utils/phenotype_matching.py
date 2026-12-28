import argparse
import csv
import os
import re
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import normalize

from utils.graph_ops import postprocess_cf_graph, postprocess_graph_noise

try:
    from tabpfn import TabPFNClassifier

    TABPFN_AVAILABLE = True
except ImportError:
    TabPFNClassifier = None
    TABPFN_AVAILABLE = False


def phenotype_sites(site_filter: str, dataset_name: str) -> List[str]:
    if site_filter == "UM":
        return ["UM_1", "UM_2"]
    if site_filter == "NYU":
        return ["NYU"]
    if site_filter == "UCLA":
        return ["UCLA_1", "UCLA_2"]
    if site_filter == "ADNI":
        return []
    if dataset_name.lower().startswith("adni"):
        return []
    if dataset_name.lower().startswith("um"):
        return ["UM_1", "UM_2"]
    if dataset_name.lower().startswith("nyu"):
        return ["NYU"]
    if dataset_name.lower().startswith("ucla"):
        return ["UCLA_1", "UCLA_2"]
    return []


def _normalize_row(row: Dict[str, str]) -> Dict[str, str]:
    return {str(key).lstrip("\ufeff"): value for key, value in row.items()}


def _row_get(row: Dict[str, str], key: str, default: str = "") -> str:
    if key in row:
        value = row.get(key, default)
        return default if value is None else str(value)
    bom_key = f"\ufeff{key}"
    if bom_key in row:
        value = row.get(bom_key, default)
        return default if value is None else str(value)
    return default


def parse_float_or_nan(value: object) -> float:
    try:
        if value is None or str(value).strip() == "":
            return float("nan")
        parsed = float(value)
        if parsed <= -9990:
            return float("nan")
        return parsed
    except (TypeError, ValueError):
        return float("nan")


def _parse_date(value: object) -> Optional[datetime]:
    text = str(value).strip()
    if not text:
        return None
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def _visit_months_from_row(row: Dict[str, str]) -> float:
    for key in ("scan_viscode_num", "mat_viscode_nums", "PTDEMOG_VISCODE2"):
        value = _row_get(row, key, "").strip()
        if not value:
            continue
        if key == "mat_viscode_nums" and ";" in value:
            value = value.split(";")[0].strip()
        if value.lower() == "sc":
            return 0.0
        parsed = parse_float_or_nan(value)
        if np.isfinite(parsed):
            return float(parsed)
        match = re.search(r"(-?\d+)", value)
        if match:
            return float(match.group(1))
    return float("nan")


def _adni_age_at_scan(row: Dict[str, str]) -> float:
    visit = _parse_date(_row_get(row, "PTDEMOG_VISDATE", ""))
    birth = _parse_date(_row_get(row, "PTDOBYY", "")) or _parse_date(_row_get(row, "PTDOB", ""))
    if visit is None or birth is None:
        return float("nan")
    delta_days = (visit - birth).days
    if delta_days <= 0:
        return float("nan")
    return float(delta_days) / 365.25


def _one_hot_encode(values: List[str], rows: Sequence[Dict[str, str]], fallback_keys: Sequence[str]) -> np.ndarray:
    categories = []
    seen = {}
    for row in rows:
        value = ""
        for key in fallback_keys:
            value = _row_get(row, key, "").strip()
            if value:
                break
        if value and value not in seen:
            seen[value] = len(categories)
            categories.append(value)
    if not categories:
        return np.zeros((len(rows), 0), dtype=np.float32)
    encoded = np.zeros((len(rows), len(categories)), dtype=np.float32)
    for idx, row in enumerate(rows):
        value = ""
        for key in fallback_keys:
            value = _row_get(row, key, "").strip()
            if value:
                break
        if value in seen:
            encoded[idx, seen[value]] = 1.0
    return encoded


def _abide_feature_matrix(rows: Sequence[Dict[str, str]]) -> np.ndarray:
    feature_rows = []
    for row in rows:
        sex = parse_float_or_nan(_row_get(row, "SEX", ""))
        if np.isfinite(sex):
            sex = sex - 1.0
        feature_rows.append(
            [
                parse_float_or_nan(_row_get(row, "AGE_AT_SCAN", "")),
                sex,
                parse_float_or_nan(_row_get(row, "FIQ", "")),
                parse_float_or_nan(_row_get(row, "VIQ", "")),
                parse_float_or_nan(_row_get(row, "PIQ", "")),
            ]
        )
    return np.asarray(feature_rows, dtype=np.float32)


def _adni_feature_matrix(rows: Sequence[Dict[str, str]]) -> np.ndarray:
    numeric_rows = []
    for row in rows:
        numeric_rows.append(
            [
                _adni_age_at_scan(row),
                parse_float_or_nan(_row_get(row, "PTEDUCAT", "")),
                parse_float_or_nan(_row_get(row, "scan_count", "")),
                _visit_months_from_row(row),
            ]
        )
    numeric = np.asarray(numeric_rows, dtype=np.float32)
    categorical_blocks = [
        _one_hot_encode([], rows, ("PTGENDER_label", "PTGENDER")),
        _one_hot_encode([], rows, ("PTHAND_label", "PTHAND")),
        _one_hot_encode([], rows, ("PTETHCAT_label", "PTETHCAT")),
        _one_hot_encode([], rows, ("PTRACCAT_label", "PTRACCAT")),
        _one_hot_encode([], rows, ("PTMARRY_label", "PTMARRY")),
        _one_hot_encode([], rows, ("PTDEMOG_PHASE",)),
    ]
    blocks = [numeric] + [block for block in categorical_blocks if block.shape[1] > 0]
    return np.concatenate(blocks, axis=1).astype(np.float32) if blocks else np.zeros((len(rows), 0), dtype=np.float32)


def _expand_scan_rows(rows: Sequence[Dict[str, str]]) -> List[Dict[str, str]]:
    expanded: List[Dict[str, str]] = []
    for row in rows:
        scan_ids = [item.strip() for item in _row_get(row, "scan_ids", "").split(";") if item.strip()]
        viscode_nums = [item.strip() for item in _row_get(row, "mat_viscode_nums", "").split(";") if item.strip()]
        if not scan_ids:
            expanded.append(dict(row))
            continue
        for index, scan_id in enumerate(scan_ids):
            expanded_row = dict(row)
            expanded_row["scan_id"] = scan_id
            expanded_row["scan_index"] = str(index)
            if index < len(viscode_nums):
                expanded_row["scan_viscode_num"] = viscode_nums[index]
            expanded.append(expanded_row)
    return expanded


def _feature_matrix_for_rows(rows: Sequence[Dict[str, str]]) -> np.ndarray:
    if not rows:
        return np.zeros((0, 0), dtype=np.float32)
    sample_row = rows[0]
    if "AGE_AT_SCAN" in sample_row or "FIQ" in sample_row or "VIQ" in sample_row or "PIQ" in sample_row:
        return _abide_feature_matrix(rows)
    if "PTGENDER" in sample_row or "PTGENDER_label" in sample_row or "scan_ids" in sample_row:
        return _adni_feature_matrix(rows)
    numeric_keys = [
        key
        for key in ("AGE_AT_SCAN", "PTEDUCAT", "scan_count", "scan_viscode_num")
        if key in sample_row
    ]
    if numeric_keys:
        return np.asarray(
            [[parse_float_or_nan(_row_get(row, key, "")) for key in numeric_keys] for row in rows],
            dtype=np.float32,
        )
    return np.zeros((len(rows), 0), dtype=np.float32)


def standardize_array(features: np.ndarray) -> np.ndarray:
    features = features.astype(np.float32, copy=True)
    if features.size == 0:
        return features
    col_mean = np.nanmean(features, axis=0)
    col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0)
    inds = np.where(~np.isfinite(features))
    if len(inds[0]) > 0:
        features[inds] = np.take(col_mean, inds[1])
    col_std = features.std(axis=0)
    col_std = np.where(col_std > 1e-6, col_std, 1.0)
    return ((features - features.mean(axis=0)) / col_std).astype(np.float32)


def tabpfn_cache_dir() -> str:
    return os.path.join(os.path.expanduser("~"), ".cache", "tabpfn")


def find_tabpfn_ckpt(args: argparse.Namespace) -> str:
    configured = str(getattr(args, "tabpfn_model_path", "") or "")
    if configured and os.path.exists(configured):
        return configured
    cache_dir = tabpfn_cache_dir()
    if os.path.exists(cache_dir):
        for name in sorted(os.listdir(cache_dir)):
            if name.endswith(".ckpt"):
                return os.path.join(cache_dir, name)
    return ""


def phenotype_feature_matrix(
    rows: Sequence[Dict[str, str]],
    feature_columns: str | Sequence[str] = "",
) -> np.ndarray:
    """Build phenotype features, optionally from an explicit numeric column list."""
    if isinstance(feature_columns, str):
        columns = [item.strip() for item in feature_columns.split(",") if item.strip()]
    else:
        columns = [str(item).strip() for item in feature_columns if str(item).strip()]
    if columns:
        return np.asarray(
            [
                [parse_float_or_nan(_row_get(row, column, "")) for column in columns]
                for row in rows
            ],
            dtype=np.float32,
        )
    return _feature_matrix_for_rows(rows)


def age_sex_feature_matrix(rows: Sequence[Dict[str, str]]) -> np.ndarray:
    """Return unstandardized ABIDE age and binary sex for retrieval diagnostics."""
    values = []
    for row in rows:
        sex = parse_float_or_nan(_row_get(row, "SEX", ""))
        if np.isfinite(sex):
            sex = sex - 1.0
        values.append([parse_float_or_nan(_row_get(row, "AGE_AT_SCAN", "")), sex])
    return np.asarray(values, dtype=np.float32)


def phenotype_labels(rows: Sequence[Dict[str, str]], fallback: Optional[torch.Tensor] = None) -> np.ndarray:
    if fallback is not None:
        return fallback.detach().cpu().numpy().astype(np.int64)
    labels = []
    for row in rows:
        dx_group = parse_float_or_nan(_row_get(row, "DX_GROUP", ""))
        if np.isfinite(dx_group):
            labels.append(1 if int(dx_group) == 1 else 0)
        else:
            labels.append(0)
    return np.asarray(labels, dtype=np.int64)


def tabpfn_embeddings(
    features: np.ndarray,
    labels: np.ndarray,
    args: argparse.Namespace,
    stats: Dict[str, float],
) -> Optional[np.ndarray]:
    if str(getattr(args, "phenotype_encoder", "numeric")) != "tabpfn":
        return None
    if not TABPFN_AVAILABLE:
        stats["phenotype_tabpfn_available"] = 0.0
        stats["phenotype_encoder_used_is_tabpfn"] = 0.0
        return None

    ckpt_path = find_tabpfn_ckpt(args)
    if not ckpt_path:
        stats["phenotype_tabpfn_available"] = 1.0
        stats["phenotype_encoder_used_is_tabpfn"] = 0.0
        stats["phenotype_tabpfn_ckpt_found"] = 0.0
        return None

    cache_dir = os.path.dirname(ckpt_path)
    os.environ["TABPFN_MODEL_PATH"] = ckpt_path
    os.environ["HF_HOME"] = cache_dir
    os.environ["HUGGINGFACE_HUB_CACHE"] = cache_dir
    os.environ["HF_HUB_OFFLINE"] = "1"

    try:
        print(f"[phenotype] loading TabPFN ckpt: {ckpt_path}")
        model = TabPFNClassifier(device=str(getattr(args, "device", "cpu")), model_path=ckpt_path)
        model.fit(features, labels)
        probabilities = model.predict_proba(features).astype(np.float32)
    except TypeError:
        try:
            print("[phenotype] TabPFN model_path unsupported, retrying with cache env only")
            model = TabPFNClassifier(device=str(getattr(args, "device", "cpu")))
            model.fit(features, labels)
            probabilities = model.predict_proba(features).astype(np.float32)
        except Exception as exc:
            print(f"[phenotype] TabPFN cache load failed, falling back to numeric features: {exc}")
            stats["phenotype_tabpfn_available"] = 1.0
            stats["phenotype_encoder_used_is_tabpfn"] = 0.0
            stats["phenotype_tabpfn_ckpt_found"] = 1.0
            return None
    except Exception as exc:
        print(f"[phenotype] TabPFN cache load failed, falling back to numeric features: {exc}")
        stats["phenotype_tabpfn_available"] = 1.0
        stats["phenotype_encoder_used_is_tabpfn"] = 0.0
        stats["phenotype_tabpfn_ckpt_found"] = 1.0
        return None

    feature_scaled = standardize_array(features)
    embedding = np.column_stack([probabilities, feature_scaled]).astype(np.float32)
    embedding_dim = int(getattr(args, "phenotype_embedding_dim", 32))
    if embedding.shape[1] > embedding_dim:
        embedding = embedding[:, :embedding_dim]
    elif embedding.shape[1] < embedding_dim:
        repeats = int(np.ceil(embedding_dim / embedding.shape[1]))
        embedding = np.tile(embedding, (1, repeats))[:, :embedding_dim]
    embedding = normalize(embedding, axis=1).astype(np.float32)
    stats.update(
        {
            "phenotype_tabpfn_available": 1.0,
            "phenotype_tabpfn_ckpt_found": 1.0,
            "phenotype_encoder_used_is_tabpfn": 1.0,
            "phenotype_embedding_dim": float(embedding.shape[1]),
        }
    )
    return embedding


def load_phenotype_embeddings(
    args: argparse.Namespace,
    graphs: torch.Tensor,
    dataset_name: str,
    labels: Optional[torch.Tensor] = None,
    sample_indices: Optional[np.ndarray] = None,
    sample_ids: Optional[np.ndarray] = None,
    project_root: Optional[str] = None,
    return_age_sex: bool = False,
) -> Tuple[np.ndarray, Dict[str, float]] | Tuple[np.ndarray, Dict[str, float], Optional[np.ndarray]]:
    stats: Dict[str, float] = {
        "phenotype_alignment_count": 0.0,
        "phenotype_matching_mode_is_phenotype": 0.0,
    }
    requested_path = str(args.phenotypic_file_path)
    candidate_paths = [
        requested_path,
        os.path.join(os.getcwd(), requested_path),
    ]
    if project_root:
        candidate_paths.append(os.path.join(project_root, "data", "dataset", "Phenotypic_V1_0b.csv"))
    phenotype_path = next((path for path in candidate_paths if path and os.path.exists(path)), "")
    use_phenotype = bool(getattr(args, "use_phenotype_matching", True)) and bool(phenotype_path)
    num_samples = int(graphs.shape[0])

    if use_phenotype:
        sites = phenotype_sites(str(args.phenotype_site_filter), dataset_name)
        rows = []
        with open(phenotype_path, newline="", errors="ignore") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                normalized = _normalize_row(row)
                if sites and _row_get(normalized, "SITE_ID", "") not in sites:
                    continue
                rows.append(normalized)
        rows = _expand_scan_rows(rows)
        selected_rows = None
        if sample_ids is not None and len(sample_ids) == num_samples:
            scan_row_map = {}
            for row in rows:
                scan_id = _row_get(row, "scan_id", "") or _row_get(row, "PTID", "")
                if scan_id:
                    scan_row_map[scan_id] = row
            mapped_rows = [scan_row_map.get(str(sample_id), None) for sample_id in sample_ids]
            if all(row is not None for row in mapped_rows):
                selected_rows = [row for row in mapped_rows if row is not None]
        if selected_rows is None and sample_indices is not None and len(sample_indices) > 0 and len(rows) > int(np.max(sample_indices)):
            selected_rows = [rows[int(index)] for index in sample_indices]
        else:
            if selected_rows is None:
                selected_rows = rows[:num_samples]
        if len(selected_rows) == num_samples:
            feature_columns = str(getattr(args, "phenotype_feature_columns", "") or "")
            raw_features = phenotype_feature_matrix(selected_rows, feature_columns)
            raw_age_sex = age_sex_feature_matrix(selected_rows)
            encoder = str(getattr(args, "phenotype_encoder", "numeric"))
            tabpfn_features = standardize_array(raw_features)
            y = phenotype_labels(selected_rows, labels)
            if encoder == "age_sex":
                features = standardize_array(raw_age_sex)
                embeddings = None
            else:
                embeddings = tabpfn_embeddings(tabpfn_features, y, args, stats)
                features = embeddings if embeddings is not None else tabpfn_features
            stats.update(
                {
                    "phenotype_alignment_count": float(len(selected_rows)),
                    "phenotype_matching_mode_is_phenotype": 1.0,
                    "phenotype_explicit_feature_column_count": float(
                        len([item for item in feature_columns.split(",") if item.strip()])
                    ),
                    "phenotype_encoder_used_is_numeric": 1.0 if encoder == "numeric" else 0.0,
                    "phenotype_encoder_used_is_age_sex": 1.0 if encoder == "age_sex" else 0.0,
                }
            )
            if return_age_sex:
                return features, stats, raw_age_sex
            return features, stats

    edge_mask = torch.triu(torch.ones(graphs.shape[-1], graphs.shape[-1], dtype=torch.bool), diagonal=1)
    graph_features = graphs[:, edge_mask].detach().cpu().numpy().astype(np.float32)
    graph_features = standardize_array(graph_features)
    stats.update(
        {
            "phenotype_alignment_count": float(num_samples),
            "phenotype_matching_mode_is_phenotype": 0.0,
        }
    )
    if return_age_sex:
        return graph_features, stats, None
    return graph_features, stats


def cosine_similarity_matrix(features: np.ndarray) -> np.ndarray:
    features = features.astype(np.float32, copy=False)
    denom = np.linalg.norm(features, axis=1, keepdims=True)
    features = features / np.clip(denom, 1e-8, None)
    return np.matmul(features, features.T)


def build_pseudo_cf_targets(
    graphs: torch.Tensor,
    labels: torch.Tensor,
    args: argparse.Namespace,
    dataset_name: str = "um",
    sample_indices: Optional[np.ndarray] = None,
    sample_ids: Optional[np.ndarray] = None,
    project_root: Optional[str] = None,
    probe: Optional[torch.nn.Module] = None,
    num_classes: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    loaded = load_phenotype_embeddings(
        args,
        graphs,
        dataset_name,
        labels=labels,
        sample_indices=sample_indices,
        sample_ids=sample_ids,
        project_root=project_root,
        return_age_sex=True,
    )
    features, feature_stats, raw_age_sex = loaded
    encoder = str(getattr(args, "phenotype_encoder", "numeric"))
    selection = str(getattr(args, "cf_target_selection", "phenotype"))
    similarities = cosine_similarity_matrix(features)
    age_sex_distances = None
    if encoder == "age_sex":
        age_sex_distances = np.linalg.norm(features[:, None, :] - features[None, :, :], axis=-1)
    labels_np = labels.detach().cpu().numpy()
    pseudo_cf_graphs = []
    target_labels = []
    coverage = []
    k_values = []
    candidate_maes = []
    alignment_values = []
    age_differences = []
    sex_matches = []
    rng = np.random.default_rng(int(getattr(args, "random_seed", 42)))
    device = next(probe.parameters()).device if probe is not None else graphs.device
    if probe is not None:
        probe.eval()
    graph_dense = postprocess_cf_graph(graphs.to(device))
    edge_mask = ~torch.eye(graphs.shape[-1], dtype=torch.bool, device=device)
    use_probe_gradient = selection == "probe_gradient" and probe is not None
    use_random_opposite = selection == "random_opposite"

    for idx in range(int(graphs.shape[0])):
        opposite = np.where(labels_np != labels_np[idx])[0]
        if len(opposite) == 0:
            pseudo_cf_graphs.append(postprocess_cf_graph(graphs[idx].unsqueeze(0)).squeeze(0).detach().cpu())
            target_labels.append(int(labels_np[idx]))
            coverage.append(0.0)
            k_values.append(0.0)
            candidate_maes.append(0.0)
            continue
        if use_random_opposite:
            selected = rng.choice(opposite, size=min(max(1, int(args.phenotype_k)), len(opposite)), replace=False)
            ordered = selected
        elif age_sex_distances is not None:
            ordered = opposite[np.argsort(age_sex_distances[idx, opposite])]
            selected = ordered[: max(1, int(args.phenotype_k))]
        else:
            ordered = opposite[np.argsort(-similarities[idx, opposite])]
            selected = ordered[: max(1, int(args.phenotype_k))]
        candidate_pool = ordered[: max(max(1, int(args.phenotype_k)), int(getattr(args, "cf_target_candidate_pool", 20)))]
        if use_probe_gradient and len(candidate_pool) > 0:
            source_graph = graph_dense[idx : idx + 1].detach().clone().requires_grad_(True)
            target_label = torch.as_tensor([int((int(labels_np[idx]) + 1) % int(num_classes or len(np.unique(labels_np))))], dtype=torch.long, device=device)
            logits = probe(source_graph)
            target_loss = F.cross_entropy(logits, target_label)
            grad = torch.autograd.grad(target_loss, source_graph, retain_graph=False)[0]
            grad_direction = postprocess_graph_noise(-grad).squeeze(0)
            grad_flat = grad_direction[edge_mask]
            candidate_graphs_pool = graph_dense[candidate_pool]
            candidate_delta = candidate_graphs_pool - graph_dense[idx].unsqueeze(0)
            candidate_flat = candidate_delta[:, edge_mask]
            alignment = F.cosine_similarity(
                candidate_flat,
                grad_flat.unsqueeze(0).expand_as(candidate_flat),
                dim=1,
                eps=1e-8,
            )
            graph_distance = candidate_delta.abs().mean(dim=(1, 2))
            phenotype_sim = torch.as_tensor(similarities[idx, candidate_pool], dtype=graphs.dtype, device=device)
            distance_score = -graph_distance / graph_distance.detach().std(unbiased=False).clamp_min(1e-6)
            score = (
                float(getattr(args, "cf_target_gradient_weight", 1.0)) * alignment
                + float(getattr(args, "cf_target_phenotype_weight", 1.0)) * phenotype_sim
                + float(getattr(args, "cf_target_distance_weight", 0.25)) * distance_score
            )
            topk = min(max(1, int(args.phenotype_k)), len(candidate_pool))
            selected = candidate_pool[torch.argsort(score, descending=True)[:topk].detach().cpu().numpy()]
            alignment_values.append(float(alignment[torch.argsort(score, descending=True)[:topk]].mean().detach().cpu().item()))
        sims = similarities[idx, selected]
        candidate_graphs = postprocess_cf_graph(graphs[selected].to(device))
        if str(args.cf_target_aggregation) == "weighted_mean":
            weights = torch.softmax(torch.as_tensor(sims, dtype=graphs.dtype, device=device), dim=0)
            cf_target = (weights.view(-1, 1, 1) * candidate_graphs).sum(dim=0)
        else:
            cf_target = candidate_graphs.median(dim=0).values
        cf_target = postprocess_cf_graph(cf_target.unsqueeze(0)).squeeze(0)
        pseudo_cf_graphs.append(cf_target.detach().cpu())
        selected_labels = labels_np[selected]
        values, counts = np.unique(selected_labels, return_counts=True)
        target_labels.append(int(values[np.argmax(counts)]))
        coverage.append(1.0)
        k_values.append(float(len(selected)))
        source_graph = postprocess_cf_graph(graphs[idx].to(device).unsqueeze(0)).squeeze(0)
        candidate_maes.append(float((candidate_graphs - source_graph).abs().mean().detach().cpu().item()))
        if raw_age_sex is not None:
            source_age, source_sex = raw_age_sex[idx]
            selected_demographics = raw_age_sex[selected]
            if np.isfinite(source_age):
                age_differences.extend(np.abs(selected_demographics[:, 0][np.isfinite(selected_demographics[:, 0])] - source_age).tolist())
            if np.isfinite(source_sex):
                valid_sex = selected_demographics[:, 1][np.isfinite(selected_demographics[:, 1])]
                sex_matches.extend((valid_sex == source_sex).astype(np.float32).tolist())

    pseudo = torch.stack(pseudo_cf_graphs, dim=0).float()
    targets = torch.as_tensor(target_labels, dtype=torch.long)
    stats = {
        **feature_stats,
        "phenotype_matching_coverage": float(np.mean(coverage)) if coverage else 0.0,
        "phenotype_k": float(args.phenotype_k),
        "cf_target_k_mean": float(np.mean(k_values)) if k_values else 0.0,
        "cf_target_candidate_mae": float(np.mean(candidate_maes)) if candidate_maes else 0.0,
        "cf_target_selection_is_probe_gradient": 1.0 if use_probe_gradient else 0.0,
        "cf_target_selection_is_random_opposite": 1.0 if use_random_opposite else 0.0,
        "cf_target_gradient_alignment_mean": float(np.mean(alignment_values)) if alignment_values else 0.0,
        "retrieval_age_abs_diff_mean": float(np.mean(age_differences)) if age_differences else 0.0,
        "retrieval_sex_match_rate": float(np.mean(sex_matches)) if sex_matches else 0.0,
        "retrieval_demographic_pairs": float(len(age_differences)),
        "cf_target_mae_to_source": float((pseudo - postprocess_cf_graph(graphs.cpu())).abs().mean().item()) if len(pseudo) else 0.0,
        "cf_target_diag_mean": float(torch.diagonal(pseudo, dim1=-2, dim2=-1).mean().item()) if len(pseudo) else 0.0,
    }
    return pseudo, targets, stats


def build_reference_target_anchors(
    query_graphs: torch.Tensor,
    query_labels: torch.Tensor,
    reference_graphs: torch.Tensor,
    reference_labels: torch.Tensor,
    query_features: np.ndarray,
    reference_features: np.ndarray,
    args: argparse.Namespace,
    target_labels: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Retrieve phenotype-matched target anchors from a disjoint reference set.

    This is intentionally separate from ``build_pseudo_cf_targets``: callers
    can provide a held-out query set and a fit-only reference pool, preventing
    target retrieval from accidentally using the evaluated graphs themselves.
    The returned anchors are references for sparse edit ranking, not generated
    counterfactuals.
    """
    query_dense = postprocess_cf_graph(query_graphs).float()
    reference_dense = postprocess_cf_graph(reference_graphs).float()
    if len(query_dense) == 0:
        return query_dense.clone(), {"reference_anchor_coverage": 0.0}
    if len(reference_dense) == 0:
        return query_dense.clone(), {"reference_anchor_coverage": 0.0}
    query_features = np.asarray(query_features, dtype=np.float32)
    reference_features = np.asarray(reference_features, dtype=np.float32)
    if query_features.ndim != 2 or reference_features.ndim != 2:
        raise ValueError("query_features and reference_features must be rank-2 arrays")
    if query_features.shape[1] != reference_features.shape[1]:
        raise ValueError("query and reference phenotype feature dimensions must match")
    query_labels_np = query_labels.detach().cpu().numpy().astype(np.int64)
    reference_labels_np = reference_labels.detach().cpu().numpy().astype(np.int64)
    if target_labels is None:
        unique_labels = np.unique(np.concatenate([query_labels_np, reference_labels_np]))
        if len(unique_labels) == 2:
            target_labels_np = np.where(
                query_labels_np == unique_labels[0], unique_labels[1], unique_labels[0]
            )
        else:
            target_labels_np = query_labels_np.copy()
    else:
        target_labels_np = target_labels.detach().cpu().numpy().astype(np.int64)
    encoder = str(getattr(args, "phenotype_encoder", "numeric"))
    use_distance = encoder == "age_sex"
    if use_distance:
        distances = np.linalg.norm(query_features[:, None, :] - reference_features[None, :, :], axis=-1)
        similarities = None
    else:
        similarities = cosine_similarity_matrix(np.concatenate([query_features, reference_features], axis=0))
        similarities = similarities[: len(query_features), len(query_features) :]
        distances = None

    anchors = []
    selected_counts = []
    for index, target in enumerate(target_labels_np.tolist()):
        candidates = np.flatnonzero(reference_labels_np == int(target))
        if len(candidates) == 0:
            anchors.append(query_dense[index])
            selected_counts.append(0)
            continue
        if use_distance:
            ordered = candidates[np.argsort(distances[index, candidates])]
        else:
            ordered = candidates[np.argsort(-similarities[index, candidates])]
        top_k = min(max(1, int(getattr(args, "phenotype_k", 1))), len(ordered))
        selected = ordered[:top_k]
        selected_graphs = reference_dense[selected]
        if str(getattr(args, "cf_target_aggregation", "median")) == "weighted_mean":
            if use_distance:
                weights = torch.softmax(
                    -torch.as_tensor(distances[index, selected], dtype=selected_graphs.dtype), dim=0
                )
            else:
                weights = torch.softmax(
                    torch.as_tensor(similarities[index, selected], dtype=selected_graphs.dtype), dim=0
                )
            anchor = (weights.view(-1, 1, 1) * selected_graphs).sum(dim=0)
        else:
            anchor = selected_graphs.median(dim=0).values
        anchors.append(postprocess_cf_graph(anchor.unsqueeze(0)).squeeze(0))
        selected_counts.append(len(selected))
    return torch.stack(anchors), {
        "reference_anchor_coverage": float(np.mean(np.asarray(selected_counts) > 0)),
        "reference_anchor_k_mean": float(np.mean(selected_counts)) if selected_counts else 0.0,
        "reference_anchor_is_distance": 1.0 if use_distance else 0.0,
    }
