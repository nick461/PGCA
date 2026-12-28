#!/usr/bin/env python3
"""Unified two-stage PGCA training and evaluation CLI.

Examples:
    # Reproduce 5-seed ABIDE NYU results
    python scripts/run_pgca.py --site nyu --seeds 42 43 44 45 46

    # Run w/o phenotype guidance ablation on NYU
    python scripts/run_pgca.py --site nyu --seeds 42 43 44 45 46 \
        --pair_loss_weight 0.0 --out_dir outputs/abide_nyu_wo_pheno

    # Run w/o axiomatic cycle-consistency ablation on NYU
    python scripts/run_pgca.py --site nyu --seeds 42 43 44 45 46 \
        --lambda_ax 0.0 --out_dir outputs/abide_nyu_wo_ax
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Two-stage PGCA runner")
    ap.add_argument("--site", choices=["nyu", "um"], default="nyu")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--data_dir", type=Path, default=REPO_ROOT / "data")
    ap.add_argument("--out_dir", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tabpfn_model_path", default="")
    # Stage I grouped regularization weights
    ap.add_argument("--pair_loss_weight", type=float, default=1.0)
    ap.add_argument("--lambda_std", type=float, default=5.0)
    ap.add_argument("--beta_min", type=float, default=0.002)
    ap.add_argument("--lambda_ax", type=float, default=0.20)
    ap.add_argument("--beta_com", type=float, default=0.40)
    # Stage II alignment weights
    ap.add_argument("--omega_cf", type=float, default=0.05)
    ap.add_argument("--lambda_rep", type=float, default=0.005)
    ap.add_argument("--lambda_task", type=float, default=0.005)
    ap.add_argument("--no_save_checkpoints", action="store_true")
    ap.add_argument("--cleanup_tensors", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_root = args.out_dir or (REPO_ROOT / "outputs" / f"abide_{args.site}")
    out_root.mkdir(parents=True, exist_ok=True)

    s1_template = yaml.safe_load((REPO_ROOT / "configs" / f"abide_{args.site}_stage1.yaml").read_text())
    s2_template = yaml.safe_load((REPO_ROOT / "configs" / f"abide_{args.site}_stage2.yaml").read_text())

    data_overrides = {
        "nyu_data_path": str((args.data_dir / "NYU116.mat").resolve()),
        "um_data_path": str((args.data_dir / "UM116.mat").resolve()),
        "phenotypic_file_path": str((args.data_dir / "Phenotypic_V1_0b.csv").resolve()),
        "device": args.device,
    }
    if args.tabpfn_model_path:
        data_overrides["tabpfn_model_path"] = args.tabpfn_model_path

    rows = []
    for seed in args.seeds:
        seed_dir = out_root / f"seed_{seed}"
        s1_dir = seed_dir / "stage1"
        s2_dir = seed_dir / "stage2"
        s1_dir.mkdir(parents=True, exist_ok=True)
        s2_dir.mkdir(parents=True, exist_ok=True)

        # Stage I
        s1_cfg = dict(s1_template)
        s1_cfg.update(data_overrides)
        s1_cfg.update({
            "random_seed": seed,
            "output_dir": str(s1_dir),
            "pair_loss_weight": float(args.pair_loss_weight),
            "classification_weight": float(args.lambda_std),
            "minimal_change_weight": float(round(args.beta_min * args.lambda_std, 6)),
            "cf_reversibility_weight": float(args.lambda_ax),
            "cf_composition_weight": float(args.lambda_ax),
            "cf_null_weight": float(round(args.beta_com * args.lambda_ax, 6)),
            "soundness_cycle_weight": float(args.lambda_ax),
            "soundness_path_weight": float(args.lambda_ax),
            "soundness_null_train_weight": float(round(args.beta_com * args.lambda_ax, 6)),
            "no_save_checkpoints": bool(args.no_save_checkpoints),
            "save_cf_tensors": True,
        })
        s1_cfg_path = s1_dir / "run_config.yaml"
        s1_cfg_path.write_text(yaml.safe_dump(s1_cfg, sort_keys=True))

        print(f"[Stage I] site={args.site} seed={seed}", flush=True)
        subprocess.run(
            [sys.executable, "-u", "cf_v3/diagnostics/run_um_guided_diffusion_cf.py", "--config", str(s1_cfg_path)],
            cwd=str(REPO_ROOT), check=True,
        )

        tensor_path = s1_dir / "final_train_tensors.pt"

        # Stage II
        s2_cfg = dict(s2_template)
        s2_cfg.update(data_overrides)
        s2_cfg.update({
            "random_seed": seed,
            "output_dir": str(s2_dir),
            "final_tensor_path": str(tensor_path),
            "final_cf_sample_weight": float(args.omega_cf),
            "final_attention_causal_weight": float(args.lambda_rep),
            "final_attribution_causal_weight": float(args.lambda_task),
            "no_save_checkpoints": bool(args.no_save_checkpoints),
        })
        s2_cfg_path = s2_dir / "run_config.yaml"
        s2_cfg_path.write_text(yaml.safe_dump(s2_cfg, sort_keys=True))

        print(f"[Stage II] site={args.site} seed={seed}", flush=True)
        subprocess.run(
            [sys.executable, "-u", "cf_v3/diagnostics/run_final_transformer_from_tensors.py", "--config", str(s2_cfg_path)],
            cwd=str(REPO_ROOT), check=True,
        )

        if args.cleanup_tensors and tensor_path.exists():
            tensor_path.unlink()

        fc = json.loads((s2_dir / "summary.json").read_text())["final_classifier"]
        row = {
            "site": args.site,
            "seed": seed,
            "acc": fc["final_cf_aug_test_acc"],
            "bacc": fc["final_cf_aug_test_bacc"],
            "auc": fc["final_cf_aug_test_auc"],
            "f1": fc["final_cf_aug_test_f1"],
            "sen": fc["final_cf_aug_test_sen"],
            "spe": fc["final_cf_aug_test_spe"],
        }
        rows.append(row)
        print(
            f"[Done] seed={seed} ACC={row['acc']*100:.2f}% BACC={row['bacc']*100:.2f}% "
            f"AUC={row['auc']:.4f} F1={row['f1']*100:.2f}%",
            flush=True,
        )

    with (out_root / "per_seed_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\n=== Summary ({args.site.upper()}, n={len(rows)}) ===")
    for k, scale in [("acc", 100), ("bacc", 100), ("auc", 1), ("f1", 100)]:
        vals = [r[k] for r in rows]
        m = statistics.mean(vals) * scale
        sd = statistics.stdev(vals) * scale if len(vals) > 1 else 0.0
        print(f"  {k.upper():4s}: {m:.2f} +/- {sd:.2f}" if scale == 100 else f"  {k.upper():4s}: {m:.4f} +/- {sd:.4f}")


if __name__ == "__main__":
    main()
