# 🫀 HeartWaveML - Automatic ECG Heartbeat Classification

<div align="center">

[![CI](https://github.com/JoseGarciaMayen/HeartWaveML/actions/workflows/main.yml/badge.svg)](https://github.com/JoseGarciaMayen/HeartWaveML/actions/workflows/main.yml)
[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Kaggle](https://img.shields.io/badge/📊-Kaggle_Notebook-blue.svg)](https://www.kaggle.com/code/josegarciamayen/heartwaveml-notebook)

![HeartWaveML](https://github.com/JoseGarciaMayen/HeartWaveML/blob/main/assets/heartwaveml_title.png)

</div>

## Project Overview

Automated ECG heartbeat classification into 3 AAMI clinical classes (`N`, `S`, `V`) under strict inter-patient evaluation, reaching **0.919** DS2 Macro F1 with a 5-fold PyTorch `WaveSeq-MF-Transformer` teacher. For production, a distilled INT8 ONNX student (`trf_med_mf`, **0.905** Macro F1) runs inside a PyTorch-free **190 MB** FastAPI Docker container.

```mermaid
flowchart LR
    A[download] --> B[preprocess]
    B --> C[generate_sequences]
    C --> D[train / tune]
    D --> E[evaluate]
    E --> F[serve · FastAPI]
```

Curious about architectures tried, bugs found and fixed, and experiment trade-offs? See [`docs/JOURNEY.md`](docs/JOURNEY.md).

## Live Demo

👉 [Try the demo here](https://heartwaveml.josegarciamayen.com)

![API GIF](https://github.com/JoseGarciaMayen/HeartWaveML/blob/main/assets/heartwaveml.gif)

## Model results

All scores use the strict **inter-patient DS1/DS2 split** (see [Evaluation methodology](#evaluation-methodology)) and come from `src/saved_models/metrics/metrics.json`. Rows marked `*` are not tracked in DVC; early leaky tree models (dropped at `~0.51-0.58`) are documented in [`docs/JOURNEY.md`](docs/JOURNEY.md).

<div align="center">

| Model | F1-N | F1-S | F1-V | F1-macro |
|-------|------|------|------|----------|
| CNN-MLP | 0.924 | 0.250 | 0.576 | 0.583 |
| TCN (W=45) | 0.957 | 0.273 | 0.735 | 0.655 |
| XGBoost (tabular baseline)* | 0.955 | 0.324 | 0.760 | 0.680 |
| Seq2Seq BiLSTM (W=45) | 0.971 | 0.236 | 0.889 | 0.699 |
| Transformer (W=45) | 0.960 | 0.555 | 0.793 | 0.769 |
| WaveSeq-TCN (W=31, 5-fold)* | 0.978 | 0.433 | 0.901 | 0.771 |
| WaveSeq-BiLSTM (W=31, 5-fold)* | 0.980 | 0.449 | 0.906 | 0.778 |
| WaveSeq-Transformer (W=45, 5-fold)* | 0.980 | 0.674 | 0.878 | 0.844 |
| **WaveSeq-MF-Transformer (W=45, 5-fold)** | **0.988** | **0.879** | **0.890** | **0.919** |

</div>

**WaveSeq-MF-Transformer** (`1,057,340` params, DS2 Acc `0.976`, AP-S `0.915`, AP-V `0.942`) pairs a trainable 11-template matched-filter branch with raw 2-channel beat waveforms (`WaveEncoder1D`) and 61 patient-relative features in a 2-block pre-norm Transformer. Model selection ran strictly on DS1 using multi-seed 5-fold CV and stress tests (`50/30/20` weighted `DS1_combo`: 6-run mean `0.729 +/- 0.016`, DS2 6-run mean `0.903 +/- 0.022`; promoted `seed=42` `0.804` OOF / `0.919` DS2). See [`docs/JOURNEY.md` Section 14](docs/JOURNEY.md#14-in-model-matched-filters-and-multi-seed-ds1-discipline) for the full DS1 stress table, 11-template derivation, rejected ablations, and why `F1-S` prevalence (`1.85%` DS1 vs `3.70%` DS2) plus 5-fold ensembling drives the DS1-to-DS2 jump.

### Model Compression & Serving

The 5-fold teacher was distilled on DS1 into single-model students, exported to ONNX (`opset 18`) with an embedded `StandardScaler`, quantized to dynamic INT8 (`int8_dyn`, linear `MatMul`/`Gemm` ops), and served with strided tiling (`stride=15`) plus vectorized NumPy preprocessing. See [`docs/JOURNEY.md`](docs/JOURNEY.md#re-distilled-onnx-int8-students-waveseq-mf-teacher) for DS1 student ablations and rejected candidates (`tcn_small`, RR-only).

| Variant | Role | Params | Size | DS1 OOF | DS2 F1-macro (N/S/V) | AP-S / AP-V | 1-thread CPU (prep + neural) | Speedup |
|---------|------|-------:|-----:|--------:|----------------------|-------------|-----------------------------:|--------:|
| `WaveSeq-MF-Transformer` 5-fold PyTorch (`s=1`) | Teacher | 1,057,340 | 5,206.5 KB | 0.804 | 0.919 (0.988/0.879/0.890) | 0.915 / 0.942 | 3,178.9 ms (46.9 + 3,175.6) | 1.0x |
| **`trf_med_mf` ONNX `int8_dyn` (`s=15`)** | **API default** | **99,156** | **243.3 KB** | **0.794** | **0.905 (0.986/0.815/0.915)** | **0.884 / 0.959** | **121.6 ms (46.4 + 74.1)** | **26.1x** |
| `trf_tiny_mf` ONNX `int8_dyn` (`s=15`) | Edge / ESP32-S3 | 15,224 | 79.8 KB | 0.777 | 0.845 (0.967/0.841/0.728) | 0.917 / 0.927 | 86.8 ms (47.7 + 36.0) | 36.6x |

- **Docker image size** (compressed registry content): `769.8 MB` (TensorFlow) -> `368.1 MB` (PyTorch CPU) -> **`190 MB`** (`onnxruntime` INT8, `836 MB` on disk; `-48%` vs PyTorch, `-75%` vs original).
- **End-to-end Docker `/predict` latency**: `1,906.9 ms -> 237.9 ms` (`8.0x` faster, `~0.13 ms/beat`) on a `1,780`-beat CSV upload.

Override the served model via `HEARTWAVEML_MODEL_PATH` or `serving.model_path` in `config.yaml` (the 5-fold teacher remains in DVC).

### External Cross-Database Validation (INCART)

Zero-shot evaluation (no retraining or threshold tuning) on the [St Petersburg INCART 12-lead Arrhythmia Database](https://physionet.org/content/incartdb/1.0.0/) (`75` records, Lead `II` resampled `257 Hz -> 360 Hz`, `175,604` `N/S/V` beats with `F`/`Q` dropped to match Farag's 3-class protocol):

| Model | Params | MIT-BIH DS2 F1-macro | INCART Acc | INCART F1 (N/S/V) | V-Prec | `N->V` FP | INCART Macro F1 |
|-------|-------:|---------------------:|-----------:|-------------------|-------:|----------:|----------------:|
| Farag (2023) MF-6* | 1,267 | 0.922 | 0.972 | - / 0.552 / - | - | - | 0.812 |
| **WaveSeq-MF-Transformer 5-fold (Teacher)** | **1,057,340** | 0.931 (0.919 F->V) | **0.974** | **0.988 / 0.450 / 0.937** | **0.962** | **688** | **0.791** |
| `trf_med_mf` ONNX `int8_dyn` (`s=15`) | 99,156 | 0.917 (0.905 F->V) | 0.967 | 0.984 / 0.417 / 0.916 | 0.903 | 1,922 | 0.772 |
| `trf_tiny_mf` ONNX `int8_dyn` (`s=15`) | 15,224 | 0.850 (0.845 F->V) | 0.943 | 0.970 / 0.391 / 0.832 | 0.755 | 5,900 | 0.731 |

\* Farag (2023) Table 6 trains on DS1, validates on DS2, and evaluates zero-shot on INCART (per-class `N`/`V` F1 not tabulated separately). HeartWaveML trains on DS1 only.

- **Zero-shot precision and distillation cost**: the teacher holds `0.974` accuracy and `V-Prec 0.962`, while single distilled students shift `N->V` false alarms upward (`688 -> 1,922 -> 5,900`) under domain shift.
- **More databases and protocol note**: 4-database zero-shot results (`INCART`, `SVDB`, `QTDB`, `EDB`) and why Farag's intra-patient Table 6 datasets are excluded live in [`docs/JOURNEY.md`](docs/JOURNEY.md#zero-shot-validation-across-4-external-databases-f_dropped).

Reproduce with: `python -m src.training.eval_incart`

## Evaluation methodology

The dataset is split **patient-wise** (the inter-patient paradigm): all heartbeats from a given record (patient) are assigned to a single set, following the de Chazal DS1/DS2 partition enforced in `split_data` (`src/data/splitter.py`). Model training, scaling, and architecture screening run exclusively on DS1 using balanced 5-fold patient-wise GroupKFold CV (`src/data/cv.py`) and DS1 out-of-fold stress validation (`src/training/stress_ds1.py`), keeping DS2 strictly out of training and fitting as a held-out inter-patient benchmark (`src/training/eval_ds2.py` and `src/evaluate.py`). True zero-shot cross-database generalization is additionally verified on completely untouched external databases (INCART, SVDB, QTDB, EDB).

This prevents **inter-patient data leakage**, where random per-beat splits let models memorize patient morphology and report overly optimistic metrics.

## Features
- **Preprocessing & feature extraction** from raw ECG signals.
- **Sequence & baseline models** (**WaveSeq-MF-Transformer**, Seq2Seq BiLSTM, Transformer, TCN, CNN-MLP) in **PyTorch**, plus an XGBoost baseline.
- **ONNX INT8 distillation** with a PyTorch-free `onnxruntime` + **FastAPI + Docker** server.
- **Experiment tracking** with **ClearML** and **data/model versioning** with **DVC + DagsHub S3**.
- **Interactive notebook** on [Kaggle](https://www.kaggle.com/code/josegarciamayen/heartwaveml-notebook) and **CI** via GitHub Actions.

## Quick Start

### 1. Run only the API (via Docker)
Pull the [Docker image](https://hub.docker.com/r/josegm61/heartwaveml/tags) (`190 MB` compressed `onnxruntime` image, no PyTorch):

```bash
docker pull josegm61/heartwaveml:latest
docker run -p 8000:8000 josegm61/heartwaveml:latest
```

Serves `trf_med_mf` ONNX INT8 by default at `http://localhost:8000` (override with `HEARTWAVEML_MODEL_PATH`). Open `web/index.html` or visit the [Swagger UI](http://localhost:8000/docs).

### 2. Use pretrained models and datasets (via DVC)
```bash
pip install -r requirements.txt
dvc pull
```
Requires a [DagsHub account](https://dagshub.com/) to fetch tracked datasets and models.

### 3. Train models from scratch
```bash
pip install -r requirements-dev.txt
make data        # download MIT-BIH and build base/feat/seq datasets
make train       # train the production 5-fold WaveSeq-MF-Transformer
make eval        # evaluate trained models and refresh metrics.json
make serve       # start the FastAPI server at http://localhost:8000
```
Target a specific model (`wave_seq_transformer`, `cnn_mlp`, `seq2seq`, `transformer`, `tcn`, `xgb`) with `MODEL=<name>`, or run without `make`:
```bash
python -m src.pipeline data
python -m src.pipeline train wave_seq_transformer
python -m src.pipeline evaluate all
python -m src.pipeline serve
```
Run `make help` for all shortcuts (including `make ci` and `make format`).

Training remotely on Kaggle with Remote Bridge? See [`docs/REMOTE_BRIDGE.md`](docs/REMOTE_BRIDGE.md).

## Project Structure
```
HeartWaveML/
├── .dvc/                         # DVC control files
├── .github/workflows/main.yml    # CI pipeline with GitHub Actions
├── assets/                       # Photos and videos
├── data/                         # Datasets (tracked in DVC)
├── docs/
│   ├── JOURNEY.md                # Decisions, DS1 tables, bugs, lessons learned
│   ├── DISTRIBUTED_TUNING.md     # ClearML multi-machine tuning setup
│   └── REMOTE_BRIDGE.md          # Kaggle Remote Bridge training guide
├── src/
│   ├── data/
│   │   ├── cv.py                 # Balanced 5-fold patient-wise CV splitter and loaders
│   │   ├── download_dataset.py   # Download MIT-BIH from PhysioNet
│   │   ├── generate_data.py      # Build base/feat datasets
│   │   ├── generate_sequences.py # Build (N, W, 46) windows for legacy models
│   │   ├── features.py           # 36 morphological + 10 RR/HRV features
│   │   ├── patient_features.py   # Patient-relative, template, and waveform transforms
│   │   └── splitter.py           # Inter-patient DS1/DS2 split (de Chazal)
│   ├── models/                   # PyTorch architectures (incl. wave_seq.py), losses, factory
│   ├── training/                 # CV, distillation, ONNX export, stress/DS2/INCART eval scripts
│   ├── tuning/                   # Optuna tuning (tuner.py + tune_xgb.py)
│   ├── pipelines/                # ClearML PipelineController
│   ├── saved_models/             # Trained and ONNX models (tracked in DVC)
│   ├── api.py                    # FastAPI server
│   ├── config.py                 # Loads config.yaml
│   ├── evaluate.py               # Model evaluation
│   ├── onnx_runner.py            # PyTorch-free ONNX Runtime runner and tile planner
│   ├── pipeline.py               # Local CLI for data/tune/train/run/evaluate/serve
│   ├── predict.py                # Prediction entrypoint (ONNX default + PyTorch compat)
│   ├── preprocessing.py          # Signal preprocessing functions
│   └── utils.py                  # Helper functions (filters, class weights, Telegram)
├── tests/                        # pytest suite (invariants, API, predict)
├── web/index.html                # Web interface
├── deploy/                       # systemd unit template for ClearML agents
├── config.yaml                   # Hyperparameters, search spaces, hardware
├── CONTRIBUTING.md               # Setup, make ci gate, PR flow
├── Dockerfile                    # Docker image definition
├── dvc.yaml / dvc.lock           # DVC pipeline definition and lockfile
├── Makefile                      # Shortcuts: make help, data, train, eval, serve, ci
├── requirements*.txt             # Core, dev, and minimal API dependencies
└── ruff.toml / pytest.ini        # Lint, format, and test configuration
```

## Dataset

This project uses the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) (48 half-hour two-lead recordings at 360 Hz). Each beat segment is resampled or cropped to 187 samples, filtered, and scaled:

![Signal](https://github.com/JoseGarciaMayen/HeartWaveML/blob/main/assets/plot.png)
![Type Distribution](https://github.com/JoseGarciaMayen/HeartWaveML/blob/main/assets/type_distribution.png)

Raw annotations are first grouped into 5 classes (`N/L/R/e/j/· -> 0`, `A/a/J/S -> 1`, `V/E -> 2`, `F -> 3`, `//f/x/Q/|/~ -> 4`):

| Class | Count |
|-------|------:|
| **0** (Normal) | 90,608 |
| **1** (Supraventricular) | 2,781 |
| **2** (Ventricular) | 7,235 |
| **3** (Fusion) | 802 |
| **4** (Paced/unknown) | 8,981 |

Per the AAMI convention, class `3` (Fusion) is remapped into class `2` (Ventricular) and class `4` (paced/unknown) is dropped, leaving the 3 final classes (`N`, `S`, `V`) in [Model results](#model-results). Class imbalance is handled without oversampling via damped inverse-frequency weighting (`weight_power=0.5`, computed per training fold) in `SequenceCrossEntropyLoss` (`src/models/losses.py`).

| Dataset | Description | Used by |
|---------|-------------|---------|
| **base** | Scaled and filtered 187-sample signal | (kept for reference) |
| **feat** | Signal + 46 engineered features | CNN-MLP, XGBoost |
| **seq** | (N, W, 46) sequence windows around each beat | Legacy Seq2Seq, Transformer, TCN |
| **wave_seq** | (W, 2, 187) patient-normalized waveforms + (W, 61) patient-relative features | WaveSeq-MF-Transformer (production) |

## Distributed Runs with ClearML

`PipelineController` (`src/pipelines/model_pipeline.py`) runs the **train -> evaluate** flow by default on a [ClearML](https://clear.ml/) queue (working with all models, including `wave_seq_transformer`). Pass `--tune` to prepend an Optuna tuning step on tunable models (currently `xgb`).

See [`docs/DISTRIBUTED_TUNING.md`](docs/DISTRIBUTED_TUNING.md) for the full single-machine and multi-machine setup.

## Next Steps

With compression and PyTorch-free ONNX serving complete (`trf_med_mf` INT8 in the API; `trf_tiny_mf` INT8 in DVC), the next milestone is a **physical hardware prototype (ESP32-S3 + AD8232)**: capture live 360 Hz single-lead ECG, validate streaming inference against the compressed API, and export `trf_tiny_mf` (`15,224` params, `79.8 KB` ONNX / `~16 KB` INT8 weights) to TFLite Micro / ESP-DL on-device (technical prototype, not a medical diagnostic tool).

## Citation

- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. *IEEE Eng in Med and Biol* 20(3):45-50 (May-June 2001). (PMID: 11446209)
- Goldberger, A., Amaral, L., Glass, L., Hausdorff, J., Ivanov, P. C., Mark, R., ... & Stanley, H. E. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. *Circulation* [Online]. 101 (23), pp. e215-e220. RRID:SCR_007345.
- Tihonenko, V., Khaustov, A., Ivanov, S., Rivin, A., & Yakushenko, E. St Petersburg INCART 12-lead Arrhythmia Database (version 1.0.0). PhysioNet. https://physionet.org/content/incartdb/1.0.0/
- Farag, M. M. (2023). A Tiny Matched Filter-Based CNN for Inter-Patient ECG Classification and Arrhythmia Detection at the Edge. *Sensors*, 23(3), 1365.
- Zahid, M. U., Kiranyaz, S., et al. (2022). Global ECG Classification by Self-Operational Neural Networks with Feature Injection. *IEEE Transactions on Biomedical Engineering*.
- Mousavi, S., & Afghah, F. (2019). Inter- and Intra-Patient ECG Heartbeat Classification For Arrhythmia Detection: A Sequence to Sequence Deep Learning Approach. *ICASSP 2019*.
- He, J. (2020). Automated Heart Arrhythmia Detection from Electrocardiographic Data (Doctoral thesis).
- A Systematic Review of ECG Arrhythmia Classification: Adherence to Standards, Fair Evaluation, and Embedded Feasibility (2025). Review of 122 studies (2017-2024) under the E3C paradigm.
- Salimi, A., et al. (2023). Exploring Best Practices for ECG Pre-Processing in Machine Learning. arXiv:2311.04229.

## Contributing
Contributions are welcome! See [`CONTRIBUTING.md`](CONTRIBUTING.md) for setup, the `make ci` gate, and the PR flow. For questions or feedback, reach out at josegarciamayen@gmail.com.
