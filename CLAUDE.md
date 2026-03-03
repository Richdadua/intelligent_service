# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Context

Doctoral dissertation project on predictive maintenance for agricultural mobile machinery. The goal is to classify the technical state of nodes and mechanisms using ML and deep neural networks applied to public sensor datasets (vibration, acoustic signals). Primary method for detecting pre-failure states is anomaly detection.

**Current phase (Phase 1):** Download, prepare, and model CWRU and SEU datasets — the basis for the 3rd article (already written, see `papers/`).

## Published Articles (`papers/my/`)

| File | Topic |
|---|---|
| `01_Стаття. Класифікація типів сигналів.pdf` | Classification of diagnostic signal types and ML methods for intelligent condition assessment |
| `02_Стаття. Стан та напрями розвитку архітектури даних.pdf` | Data architecture for sensor-based intelligent condition assessment (OSA-CBM/ISO 13374) |
| `03_Стаття. Методика вибору моделей.pdf` | Methodology for selecting robust vibration diagnostics models under domain shift and label noise — validated on CWRU and SEU |

**Article 3 in detail** — proposes a decision matrix that links domain-shift type/severity, labeled data volume, label noise level, and deployment constraints to a class of models and training strategies. Validated on two scenarios:

- **Scenario A — CWRU, moderate shift by defect severity** (source: 0.007″ → target: 0.021″ defect diameter). Label noise injected at 15 / 20 / 25 %. Best result: Robustified Ensemble + confidence-based pseudo-label filtering → Macro-F1 = **0.9368** at 20 % noise.
- **Scenario B — SEU, severe cross-condition shift** (20 Hz–0 V → 30 Hz–2 V). Simple CORAL feature alignment + LightGBM is the most stable strategy; complex ensembles degrade. Best Macro-F1 ≈ 0.54.

Key engineering conclusion: for moderate shift — robustified ensembles with pseudo-label filtering; for severe shift — classical model with domain adaptation (CORAL), ensemble strategies applied cautiously.

## Environments

Two conda/mamba environments are used for different stages:

### `osa_env` — data wrangling and EDA
```bash
conda env create -f sensors_env.yml
conda activate osa_env
```
Python 3.9.16. Key libraries: `catboost`, `optuna`, `mlflow`, `pandas`, `pyarrow`, `plotnine`, `pytimetk`, `window_ops`.

### `kosmos` — ML / deep neural networks (Phase 1 and beyond)
```bash
mamba env create -f kosmos.yaml
mamba activate kosmos
# PyTorch is installed separately after env creation:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```
Python 3.10. Key libraries: `numpy=1.26.4`, `pandas=2.3.2`, `scipy`, `scikit-learn`, `matplotlib`, `plotnine>=0.14`, `xgboost`, `catboost`, `lightgbm==4.6.0`, `tensorflow==2.20.0`, `torch`.

After first successful install, freeze the environment: `pip freeze > freeze.txt`.

## Running Scripts

Scripts are standalone Python files run directly:

```bash
python scripts/ims_01_set1_build_raw_index.py
```

No test runner, linter, or build system is configured.

## Directory Layout

| Directory | Purpose |
|---|---|
| `00_data_raw/` | Raw sensor data from public datasets (IMS, CWRU, MFPT, Paderborn, SEU, PHM2009, JNU, DCASE'21, UCI HIL) |
| `00_data_wrangled/` | Cleaned/processed data |
| `01_data_handbooks/` | Parquet metadata files (indexes, catalogs) |
| `02_data_predicted/` | Model output and predictions |
| `scripts/` | Standalone Python scripts (one script per pipeline stage) |
| `notebooks/` | Jupyter notebooks for exploration |
| `my_pandas_extensions/` | Placeholder module for custom pandas utilities |
| `papers/` | Published articles (Ukrainian/English); contain dataset sources and references |

## Phase 1 Datasets: CWRU and SEU

These datasets are not yet downloaded and are the immediate priority.

**CWRU** (Case Western Reserve University Bearing Data Center)
- Download: https://engineering.case.edu/bearingdatacenter
- Signal: vibration (rolling bearings), artificial defects under different loads
- Task: fault classification; in Article 3 — domain shift by defect severity (source: 0.007″, target: 0.021″)
- Recommended protocol: k-fold or fixed train/test; cross-load/speed
- Metric: Macro-F1 (multi-class)
- Target directory: `00_data_raw/CWRU/`

**SEU/DDS** (Southeast University — Drivetrain Dynamic Simulator)
- Download: https://github.com/cathysiyu/Mechanical-datasets
- Signal: vibration (bearings and gearbox on DDS stand)
- Task: classification (4-class bearing / 5-class gearbox); in Article 3 — severe cross-condition shift (20 Hz–0 V → 30 Hz–2 V), domain adaptation via CORAL
- Recommended protocol: cross-condition
- Metric: Macro-F1
- Target directory: `00_data_raw/SEU/`

## Architecture & Data Flow

The pipeline is sequential and file-based (no orchestration framework):

```
00_data_raw/  →  scripts (build index / wrangle)  →  01_data_handbooks/ (Parquet metadata)
                                                   →  00_data_wrangled/ (processed signals)
                                                   →  ML/DNN training (kosmos env)
                                                   →  02_data_predicted/
```

Scripts use `%% section` markers (Spyder cell syntax) and are designed for interactive cell-by-cell execution in Spyder IDE, as well as direct `python` invocation.

## Script Conventions

- Each script resolves `PROJECT_ROOT` via `Path(__file__).resolve().parents[1]`, making scripts runnable from any working directory.
- All paths are built relative to `PROJECT_ROOT` using `pathlib.Path`.
- Intermediate results are persisted as Parquet files (via `pyarrow`).
- Code comments and variable names are primarily in Ukrainian.
- `pd.set_option` display settings at the top of scripts are for IDE readability only.

## IMS Dataset (already downloaded)

Located at `00_data_raw/IMS/`, split into 3 subsets. Set 1 is indexed: `01_data_handbooks/ims_set1_file_index.parquet` (columns: `file_path`, `file_name`, `timestamp`, `n_rows`, `n_cols`). Raw files are tab-delimited `.txt` named `YYYY.MM.DD.HH.MM.SS`, typically 20,480 rows × 8 columns.

DCASE'21 Task 2 is downloaded but not yet extracted (`00_data_raw/DCASE'21 Task 2/`).
