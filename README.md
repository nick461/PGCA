# PGCA: Phenotype-Guided Counterfactual Attribution Alignment for Interpretable Brain Network Classification

Official PyTorch implementation of **Phenotype-Guided Counterfactual Attribution Alignment (PGCA)**, a two-stage framework that decouples phenotype-guided counterfactual brain network generation (Stage I) from dual-level attribution alignment in a Brain Network Transformer (Stage II).

## Repository Structure

```text
PGCA/
├── configs/
│   ├── abide_nyu_stage1.yaml      # Stage I counterfactual generator config (ABIDE NYU)
│   ├── abide_nyu_stage2.yaml      # Stage II BNT alignment config (ABIDE NYU)
│   ├── abide_um_stage1.yaml       # Stage I counterfactual generator config (ABIDE UM)
│   └── abide_um_stage2.yaml       # Stage II BNT alignment config (ABIDE UM)
├── scripts/
│   └── run_pgca.py                # Unified two-stage training & evaluation CLI
├── cf_v3/
│   ├── config.py                  # Default hyperparameters & CLI schema
│   ├── model/                     # GraphDiffusion, GIN probe, BNT classifier
│   ├── train/                     # Stage I diffusion training & Stage II alignment training
│   ├── sampling/                  # Counterfactual sampling utilities
│   ├── eval/                      # Classification & axiomatic soundness metrics
│   ├── utils/                     # Data loading, graph ops, TabPFN phenotype matching
│   └── diagnostics/               # Stage I & Stage II entrypoints
└── requirements.txt
```

## Installation

Tested with Python 3.12, PyTorch 2.7.1 (CUDA 12.6), and an NVIDIA V100S (32 GB) GPU.

```bash
conda create -n pgca python=3.12 -y
conda activate pgca
pip install -r requirements.txt
```

> **TabPFN checkpoint**: `tabpfn` automatically downloads its pretrained classifier checkpoint on first run, or you can pass a local path via `--tabpfn_model_path /path/to/tabpfn.ckpt`.

## Data Preparation (ABIDE)

Download resting-state fMRI functional connectivity matrices (116 AAL ROIs, DPARSF pipeline) and phenotypic metadata from the [ABIDE I repository](https://fcon_1000.projects.nitrc.org/indi/abide/) and place them under `data/`:

```text
data/
├── NYU116.mat
├── UM116.mat
└── Phenotypic_V1_0b.csv
```

> **Privacy notice**: The in-house regular game user (RGU) cohort is not publicly distributed due to institutional ethics committee restrictions.

## Reproducing Paper Results

### 1. Full PGCA (5 seeds: 42–46)

```bash
# ABIDE NYU (expected: ACC 77.3 ± 4.9%, BACC 76.6 ± 4.6%, AUC 0.820 ± 0.048, F1 73.0 ± 5.2%)
python scripts/run_pgca.py --site nyu --seeds 42 43 44 45 46

# ABIDE UM (expected: ACC 69.7 ± 12.5%, AUC 0.782 ± 0.055, F1 68.2 ± 14.3%)
python scripts/run_pgca.py --site um --seeds 42 43 44 45 46
```

### 2. Stage I Ablations on ABIDE NYU

```bash
# w/o phenotype guidance (L_pair = 0)
python scripts/run_pgca.py --site nyu --seeds 42 43 44 45 46 \
    --pair_loss_weight 0.0 --out_dir outputs/abide_nyu_wo_phenotype

# w/o axiomatic cycle-consistency (lambda_ax = 0)
python scripts/run_pgca.py --site nyu --seeds 42 43 44 45 46 \
    --lambda_ax 0.0 --out_dir outputs/abide_nyu_wo_axiomatic
```

### 3. Stage I / II Sensitivity Sweeps

```bash
# Example: vary Stage I standard counterfactual weight lambda_std (default 5.0)
python scripts/run_pgca.py --site nyu --seeds 42 --lambda_std 7.5 --out_dir outputs/sens_lstd_7p5

# Example: vary Stage I axiomatic weight lambda_ax (default 0.20)
python scripts/run_pgca.py --site nyu --seeds 42 --lambda_ax 0.40 --out_dir outputs/sens_lax_0p4
```

## Pretrained Model Weights (ABIDE)

Verified ABIDE NYU checkpoints (Stage II BNT classifiers `final_cf_aug_best.pt` for seeds 42–46, Stage I frozen GIN probes, and Stage I counterfactual generator weights) are archived separately on Google Drive:

- **Google Drive**: https://drive.google.com/drive/folders/1XRFBA48v2-xazGiWG6eNKg9vxcZ-_30l

Only public ABIDE checkpoints are released; in-house RGU weights are withheld for subject privacy.

## License

This project is released under the [MIT License](LICENSE).
