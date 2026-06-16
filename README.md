# Positive-Unlabeled Learning with Knowledge-Structured Data

Code for the ECML 2026 paper **"Positive-Unlabeled Learning with Knowledge-Structured Data"**. 

---

## Requirements

- **Python 3.9** (managed via the provided Conda environment)
- **Java 11+** (required to run the PSL CLI)
- **PSL CLI jar**: `psl-cli-2.4.0.jar` — download separately (see [Setup](#2-download-psl-jar) below)

---

## Setup

### 1. Create the Conda environment

```bash
conda env create -f npsl39.yml
pip install -r requirements.txt

```

### 2. Download PSL jar

The `psl-cli-2.4.0.jar` file is required for NeuPSL training. Download it from:

> https://drive.usercontent.google.com/download?id=1vpGYVnWUg1l40mCO7HBIH1R_OfLFW_i3

Place the downloaded file in the root of this repository (same directory as this README).

If your Java installation is not on `PATH`, edit the `java_home` and `jar_path` variables in `neupsl_train.py` accordingly.

### 3. Datasets

Graph datasets are loaded automatically via `torch_geometric` on first run and cached under `./graph-data/`. Supported datasets:

| Setting | Datasets |
|---------|----------|
| Knowledge 1 (transductive & inductive) | Cora, Citeseer, Pubmed, Chameleon |
| Knowledge 2 (transductive) | Cornell, Texas, Wisconsin |

To use a custom data directory, pass `--data_root <path>` when running a training script.

---

## Repository Structure

```
.
├── train_pu_knowledge1_transductive.py   # Training script — knowledge 1, transductive
├── train_pu_knowledge1_inductive.py      # Training script — knowledge 1, inductive
├── train_pu_knowledge2_transductive.py   # Training script — knowledge 2, transductive
│
├── pu_iterative_knowledge1_transductive.py   # Iterative PU training loop (K1, transductive)
├── pu_iterative_knowledge1_inductive.py      # Iterative PU training loop (K1, inductive)
├── pu_iterative_knowledge2_transductive.py   # Iterative PU training loop (K2, transductive)
│
├── util_neupsl_knowledge1_transductive.py    # PSL config/data utilities (K1, transductive)
├── util_neupsl_knowledge1_inductive.py       # PSL config/data utilities (K1, inductive)
├── util_neupsl_knowledge2_transductive.py    # PSL config/data utilities (K2, transductive)
├── util_neupsl_deeppredicate_transductive.py # Deep predicate data utilities (transductive)
├── util_neupsl_deeppredicate_inductive.py    # Deep predicate data utilities (inductive)
├── util_test_validation_inductive.py         # Test/validation helpers (inductive)
│
├── create_pu_data.py      # Builds PU-labeled graph datasets from standard benchmarks
├── neupsl_train.py        # Wrapper to invoke the PSL Java CLI
├── outputLoader.py        # Parses PSL inferred-predicate output files
├── evaluate_neural_adjust.py  # Evaluation and distribution plot utilities
│
├── clean_experiments.sh   # Removes all generated experiment files
├── npsl39.yml             # Conda environment specification
└── psl-cli-2.4.0.jar      # PSL CLI (must be downloaded separately)
```

---

## Models

| `--model` value | Description | Paper label |
|-----------------|-------------|-------------|
| `CPE_NeuPSL_PU` | Standard PU learning with CPE and NeuPSL | NeuPSL + TED |
| `CPE_NeuPSL_DeepPredicate` | CPE + deep neural predicate (NeuralAdjust) | Ours + NA |
| `CPE_NeuPSL_WeightInstance` | CPE + instance-level weight learning | Ours + wirl |
| `NeuPSL_noCPE` | NeuPSL without class prior estimation (baseline) | — |

---

## Training

Each training script follows the same CLI interface. Choose the script matching the experimental setting:

| Script | Setting |
|--------|---------|
| `train_pu_knowledge1_transductive.py` | Knowledge 1, transductive |
| `train_pu_knowledge1_inductive.py` | Knowledge 1, inductive |
| `train_pu_knowledge2_transductive.py` | Knowledge 2, transductive |

### Arguments

| Flag | Description | Default |
|------|-------------|---------|
| `--model` | Model variant (see table above) | `CPE_NeuPSL_DeepPredicate` |
| `--epochs` | Number of training epochs | `50` |
| `--alpha_estimate` | Initial class prior estimate | `0.5` |
| `--dataset` | Dataset name | `cora` |
| `--data_seed` | Random seed for data splitting | `1` |
| `--path_root` | Root directory for experiment outputs | `./experiments` |
| `--data_root` | Root directory for raw graph data | `./graph-data` |
| `--ratio_obs_positive` | Fraction of positive nodes observed as labeled | `0.5` |
| `--ratio_inductive_test_set` | Fraction of nodes held out for inductive test *(inductive only)* | `0.2` |

### Examples

**Knowledge 1 — transductive (DeepPredicate):**
```bash
python train_pu_knowledge1_transductive.py \
  --model CPE_NeuPSL_DeepPredicate \
  --epochs 50 --alpha_estimate 0.5 \
  --dataset cora --data_seed 1 \
  --path_root ./experiments --data_root ./graph-data
```

**Knowledge 1 — transductive (standard PU):**
```bash
python train_pu_knowledge1_transductive.py \
  --model CPE_NeuPSL_PU \
  --epochs 50 --dataset cora --data_seed 1
```

**Knowledge 1 — transductive (no-CPE baseline):**
```bash
python train_pu_knowledge1_transductive.py \
  --model NeuPSL_noCPE \
  --dataset cora --data_seed 1
```

**Knowledge 1 — inductive:**
```bash
python train_pu_knowledge1_inductive.py \
  --model CPE_NeuPSL_DeepPredicate \
  --epochs 50 --alpha_estimate 0.5 \
  --dataset cora --data_seed 1 \
  --ratio_inductive_test_set 0.2
```

**Knowledge 2 — transductive:**
```bash
python train_pu_knowledge2_transductive.py \
  --model CPE_NeuPSL_DeepPredicate \
  --epochs 20 --alpha_estimate 0.5 \
  --dataset texas --data_seed 1
```

---

## How It Works

Each training script runs the following loop per epoch:

1. **Data preparation** — `create_pu_data.py` converts a standard node-classification graph into a PU dataset by hiding a fraction of positive labels.
2. **PSL config generation** — utility scripts write PSL rule files and predicate data under `experiments/`.
3. **NeuPSL inference** — `neupsl_train.py` invokes the Java PSL CLI to run inference and weight learning.
4. **Class prior update** — the BBE estimator refines `alpha_estimate` from the current model outputs.
5. **Validation** — best checkpoint is tracked by validation F1.

After training, a test-only inference pass produces final Accuracy and F1 scores.

---

## Output Structure

```
experiments/<MODEL>/<knowledge-setting>/mlp/data/<DATASET>/
├── inferred-predicates/          # PSL inference output per epoch
└── results/
    ├── best-inferred-predicates.txt
    ├── results.csv               # aggregated metrics across seeds
    └── seed<k>/
        ├── results-mlp.txt       # per-epoch logs
        ├── best_train_info.json  # best-epoch summary
        └── confusion_matrix.png
```

The figures in the papers can be found in plots/
