# SCHGCN

Official PyTorch implementation of *Social Context-aware Hypergraph Convolutional Network for False Data Injection Attack Detection in Smart Grids*.

SCHGCN combines electrical measurements with county-level socioeconomic context on a joint hypergraph of electrical connections and county memberships, assigning a binary label (normal or attacked) to each 15-minute observation of the 57-bus transmission system.

## Data availability

The processed dataset is available upon reasonable academic request from [liuqun@stu.csust.edu.cn](mailto:liuqun@stu.csust.edu.cn).

### Data sources

- [Cornell NYGrid](https://github.com/AndersonEnergyLab-Cornell/NYgrid): network topology and system parameters.
- [NYISO](https://www.nyiso.com/load-data): 2020 load series (interpolated to 15-minute intervals for DC power-flow simulation).
- [U.S. Bureau of Economic Analysis](https://www.bea.gov/) and [CDC/ATSDR Social Vulnerability Index](https://www.atsdr.cdc.gov/place-health/php/svi/): ten county-level socioeconomic indicators.

The 35,133 observations are split chronologically into 24,593 training, 5,270 validation, and 5,270 test samples (~10% attacked in each split). See Sections II-B and IV-A of the manuscript for simulation and labeling details.

## Installation

Tested with Python 3.9 (runs on CUDA when available, otherwise CPU). Install dependencies from the repository root:

```bash
python -m pip install torch==2.5.1 torch-geometric==2.5.3 numpy==1.26.4 scikit-learn==1.5.1
```

## Evaluation

Place the test file at `data/test.npz` and the pretrained checkpoint at `checkpoints/SCHGCN.pt`, then run:

```bash
python code/main.py
```

The script reports accuracy, precision, recall, F1-score, and ROC AUC using the decision threshold stored in the checkpoint .

## Training

Place `train.npz`, `val.npz`, and `social_context.npy` alongside `test.npz` in `data/`. Train SCHGCN from scratch and evaluate the final checkpoint with:

```bash
python code/main.py --train
```

Training uses cross-entropy loss, AdamW (`lr=0.003`, `weight_decay=0.0001`), batch size 64, and `ReduceLROnPlateau` on validation loss, then selects the decision threshold in `0.1–0.9` that maximizes validation F1. 

## Processed data format

Each split contains `x` and `y` (`N` samples). The test file also includes the shared static hypergraph arrays (overridden if `data/graph.npz` is present):

| Array | Shape | Description |
|---|---|---|
| `x` | `(N, 57, 4)` | Standardized active power injection, voltage phase angle, total incoming active power, and total outgoing active power |
| `y` | `(N,)` | System-level label (`0` = normal, `1` = attacked) |
| `hyperedge_index` | `(2, 237)` | Zero-based bus and hyperedge incidence indices |
| `hyperedge_attr` | `(124, 10)` | Mean socioeconomic features of the buses in each hyperedge |

For training, `social_context.npy` stores the ten socioeconomic features for all 57 buses in the same bus order as `x`.

## Citation

If you use this implementation in your research, please cite the accompanying manuscript:

> Z. Xia, Q. Liu, J. Tan, Y. Cai, and Z. Zou, “Social Context-aware Hypergraph Convolutional Network for False Data Injection Attack Detection in Smart Grids,” manuscript submitted to *IEEE Transactions on Smart Grid*.