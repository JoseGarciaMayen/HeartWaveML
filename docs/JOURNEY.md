# Project Journey - decisions, mistakes, and lessons learned

This is a running log of how HeartWaveML got to its current state: what I
tried, what broke, what I fixed, and why. `README.md` shows the project as
it is today; this file explains how it got there.

## 1. The starting point: an honest benchmark

The first real decision was about evaluation, not modeling. ECG datasets are
easy to over-report on if you split beats randomly, because beats from the
same patient end up in both train and test, and the model can partly
memorize a patient's own heartbeat shape. I used the standard **inter-patient
split** (de Chazal DS1/DS2) instead: every patient's beats stay entirely in
one set. This gives lower numbers than a random split, but they are honest - they tell you how the model does on a patient it has never seen. This
choice shaped everything that came after: a model that looks great on a
random split can still fail badly here.

## 2. Tree models: a fast baseline, then mostly dropped

XGBoost, LightGBM, ExtraTrees, CatBoost and an ensemble were tried first,
since tree models are cheap to train and a good sanity check. Once the
inter-patient split was fully enforced (no leakage anywhere in the data
pipeline), their honest scores plateaued around f1_macro 0.51-0.58. The earlier
tree ensemble (LGBM, ExtraTrees, CatBoost, CONVXGB) was dropped from the repo,
while XGBoost was later rebuilt cleanly on fixed features as a standalone
tabular baseline. Those early tree runs also surfaced an important
methodological lesson: even before the inter-patient split was locked, a
single random seed or hyperparameter draw could jump wildly by luck without
repeating consistently across runs. That motivated the multi-seed averaging
and DS1 stress-testing discipline adopted later in Section 14.

## 3. Sequence models beat tabular baselines, consistently

Every sequence architecture tried since (from recurrent to attention-based
models) outperformed the tabular baselines on the honest inter-patient split,
and each architectural change moved the score more than any single
hyperparameter tweak. The clearest pattern: giving a model more temporal
context to reason over (rather than classifying one isolated beat) is what
consistently helped the hardest class, S, since it's diagnosed by rhythm
across beats rather than the shape of any single one.

## 4. Bugs found along the way (and what they taught me)

### Butterworth filter leaking into feature columns

`split_data` applied the same low-pass Butterworth filter meant for the
187 raw signal samples to the entire row of the `feat` dataset - which
also includes the 46 engineered features and RR intervals. Those columns
are not signal samples, so filtering them was meaningless and corrupted
them. This silently hurt every model trained on `feat` (mainly CNN-MLP)
until it was caught and fixed to only filter the `sample_*` columns.
Lesson: when you reuse a transform written for one data shape ("187
signal samples") on a wider table that grew extra columns over time,
double check the transform is still scoped correctly.

### Model promotion was leaking the test set

The original `evaluate_all()` promoted a newly trained candidate to
production whenever it beat the previous production model's test-set
score. That is a classic and easy-to-miss mistake: the test set is
supposed to be evaluated once and never used to make decisions, but here
it was silently being used as a selection criterion on every retrain.
This was fixed so that promotion decisions are made on the **CV split**
only; the test set is now evaluated once per run purely to report numbers,
and never influences which model ships.

## 5. Experiment tracking: MLflow → ClearML

The project originally tracked experiments with MLflow, then migrated to
ClearML. ClearML brought a `PipelineController`
that can orchestrate multi-step jobs (tune → train → evaluate) on a queue
that any number of machines can service. It also can be activated and remotely viewed through their app.
This made possible multi-machine remote tuning easier (see below).

## 6. Scaling tuning across machines

Once the pipeline was reliable on one machine, the natural next step was
running hyperparameter tuning for different models on different machines
in parallel, instead of one model at a time. That surfaced a few things
worth remembering for next time:

- **A ClearML queue must exist before an agent can listen on it.**
  Custom queue names (anything other than `default`) need
  `clearml-agent daemon --queue <name> --create-queue` the first time.
- **Every machine needs two agent workers on its queue, not one.**
  `PipelineController.start()` enqueues a controller task in addition to
  the tune/train/evaluate steps, and the controller occupies one worker for
  the whole run. With only one worker per queue, the controller and its own
  first step would deadlock - the controller waits for the step to start,
  but no worker is free to run it.
- **Background agent processes don't reliably survive an SSH disconnect**
  on modern Ubuntu, because systemd can kill a user's whole session
  (including "backgrounded" processes) on logout. Running the agent inside
  `tmux` (detach instead of closing the terminal) is the reliable fix; if
  that's still not enough, `loginctl enable-linger <user>` tells systemd not
  to clean up that user's processes on logout.
- **ARM machines need extra setup.** `psutil` (and potentially other
  packages) need to compile from source on aarch64, which needs
  `python3-dev`/`build-essential` installed first - plain `pip install`
  fails there with a missing `Python.h` error until those system packages
  are present.

See [`README.md`](../README.md#distributed-runs-with-clearml) for the
concrete, reproducible steps to set this up.

## 7. PyTorch migration (parity first)

The neural stack (`TCN`, `ECGTransformer`, `Seq2SeqBiLSTM`, `CNNMLP`,
datasets, losses, engine, factory, evaluation, and inference) was first
migrated from TensorFlow/Keras to idiomatic PyTorch (`.pt` checkpoints with
`weights_only=True`). The split, features, and training setup were kept
unchanged during the migration specifically to verify parity with the
original Keras baselines before touching the modeling or evaluation loop.

## 8. Moving to 5-fold patient-wise CV

Once PyTorch parity was confirmed, model selection moved from a single fixed
validation subset inside DS1 to balanced 5-fold patient-wise GroupKFold CV
(`make_patient_folds` in `src/data/cv.py`), assigning full records to folds
while minimizing class imbalance across `S`, `V`, and total beat counts.

## 9. WaveSeqNet and patient-relative features

Rather than feeding only 46 engineered tabular features into a small
post-norm Transformer, `WaveSeqNet` (`src/models/wave_seq.py`) combines two
per-beat inputs inside a `W=45` window:

- A 2-channel patient-normalized waveform `(W, 2, 187)` (beat signal plus
  difference against the recording's median template), encoded by
  `WaveEncoder1D` with 3-zone (P/QRS/T) avg+max pooling into 48 dims.
- 61 tabular features combining patient-relative morphological features,
  matched-filter template similarity features, and RR timing descriptors
  projected into 48 dims.

The fused 96-dim representation flows into a 2-block pre-norm Transformer
(`num_heads=4`, `ff_dim=192`, GELU). Decoupling `encode_beats` and
`forward_temporal` keeps sliding-window evaluation and API inference fast.

## 10. DS1 stress validation and robustness hardening

Because DS1 contains relatively few `S` beats (`944` across `51,002` beats),
standard patient-wise CV alone can reward models that rely too heavily on
uncontaminated recording-level reference statistics (`patient_rel` scored
`0.835` on normal DS1 OOF, yet dropped to `0.629` on `stress_s_ref` with
`0.084` `S` recall and `0.276` `f1_NS` on `stress_majority_s`).

Adding out-of-fold DS1 stress evaluations (`src/training/stress_ds1.py`)
guided two robustness improvements:

- `patient_rel_q80_clean`: anchors beat RR durations against Q80 and ratios
  against `1.0` with MAD scaling, while self-centering background RR stats.
- Train-only augmentations in `WaveSeqBatchLoader`: unsupervised reference
  dropout (`ref_drop_prob=0.10`), reference shift (`ref_shift_prob=0.05`),
  and same-patient high-`S` burst augmentation (`s_burst_prob=0.15`).

The resulting `WaveSeq-Transformer (W=45, q80_clean + s_burst)` led DS1
normal + stress comparisons (`0.790` normal OOF, `0.749` `stress_s_ref` with
`0.489` `S` recall, `0.604` `stress_majority_s` `f1_NS`, `0.968` `AP_S`).

## 11. Where things stand

At this milestone, the promoted production model was **WaveSeq-Transformer (W=45, 5-fold)** (later superseded by WaveSeq-MF-Transformer in Section 14),
which reaches **`f1_macro = 0.844`** on the held-out DS2 inter-patient test
set (`F1-N = 0.980`, `F1-S = 0.674`, `F1-V = 0.878`, Accuracy `0.962`,
`AP-S = 0.765`, `AP-V = 0.941`), surpassing the project's `0.80` target.
In post-selection DS2 reference runs, the sibling 5-fold WaveSeq architectures
trained with the same `q80_clean + s_burst` recipe reached `f1_macro = 0.771`
(`WaveSeq-TCN W=31`, `F1-S = 0.433`, `F1-V = 0.901`) and `0.778`
(`WaveSeq-BiLSTM W=31`, `F1-S = 0.449`, `F1-V = 0.906`): both outperformed
every legacy baseline, while `WaveSeq-Transformer`'s stronger DS1 stress
scores reflected directly in its much higher DS2 `F1-S` and `F1-macro`.
All five legacy baselines remain registered in `src/evaluate.py` and
`src/saved_models/metrics/metrics.json` for direct comparison.

## 12. Model compression and ONNX Runtime serving

With the inter-patient `f1_macro >= 0.80` goal reached (`0.844` on DS2), the
focus shifted to making preprocessing and inference small and fast enough for
lightweight API serving and future microcontroller deployment:

- **Vectorized preprocessing**: `src/data/features.py` replaced per-beat
  `find_peaks` and SciPy skewness/kurtosis calls with vectorized NumPy paths
  (verified against all `51,002` DS1 beats with `0` peak mismatches), and
  `src/preprocessing.py` added `preprocess_wave_arrays` to avoid dict/DataFrame
  overhead (`100.5 ms -> ~49 ms` on a `1,862`-beat record).
- **Fold-aligned knowledge distillation**: `src/training/distill_wave_seq.py`
  trained compact single-model students on DS1 using class-weighted CE + KL
  distillation from the matching fold teacher (strictly aligned scalers and
  splits), then trained 100%-DS1 students against the 5-fold teacher ensemble.
  A DS1 ablation on `trf_small` showed KD (`alpha=0.5`) improved OOF F1-macro by
  `+0.0165` (`0.7543` vs `0.7378`).
- **ONNX export, INT8 quantization, and strided tiling**:
  `src/training/export_onnx.py` exported self-contained ONNX graphs with the
  `StandardScaler` embedded (`max_abs_diff < 3e-6` vs PyTorch), evaluated
  dynamic INT8 (`MatMul`/`Gemm`) and static QDQ INT8 (`Conv`/`MatMul`/`Gemm`),
  and replaced stride-1 sliding windows with non-overlapping strided tiling
  (`stride=15`). A pure NumPy + `onnxruntime` runner (`src/onnx_runner.py`)
  removed PyTorch from the serving import path.
- **Rejected candidates**: `tcn_small` (depthwise-separable TCN, `37.7k`
  params) dropped to DS1 OOF `0.684` and `stress_s_ref` `0.594`. An RR-only
  student (`trf_tiny_rr`, dropping the 51 morph/template features) passed DS1
  but degraded severely on DS2 class `S` (`F1-S = 0.515`, `AP-S = 0.560`),
  confirming those 51 features are essential for inter-patient `S` recall.
- **Selected artifacts (DS1-driven)**:
  - **`trf_med` ONNX `int8_dyn` (`s=15`, API default)**: `98,419` params,
    `238.9 KB` (`21.7x` smaller), DS1 OOF `0.780`, `stress_s_ref` `0.775` (vs
    teacher `0.749`), `maj_S` `V_FP` `66` (vs `133`). Held-out DS2 `f1_macro`
    `0.848` (`N=0.977`, `S=0.727`, `V=0.840`), `132.9 ms` 1-thread CPU
    (`25.7x` faster).
  - **`trf_tiny` ONNX `int8_dyn` (`s=15`, Edge / ESP32-S3)**: `14,663` params,
    `75.7 KB` (`~15 KB` raw INT8 weights), DS1 OOF `0.753`, `stress_s_ref`
    `0.715`, `maj_S` `V_FP` `196`. Held-out DS2 `f1_macro` `0.858` (`N=0.977`,
    `S=0.764`, `V=0.831`), `81.7 ms` 1-thread CPU (`41.7x` faster).

Both ONNX INT8 models are tracked in DVC alongside the original 5-fold PyTorch
teacher. The API and Docker image now serve `trf_med` using `onnxruntime`
without PyTorch (`requirements_api.txt`), while `HEARTWAVEML_MODEL_PATH` or
`config.yaml` (`serving.model_path`) still supports switching back to the
5-fold PyTorch ensemble.

## 13. Cross-database validation on INCART (and the cost of distillation)

To test generalization beyond MIT-BIH without retraining or tuning thresholds,
I added a reproducible zero-shot evaluation script
(`src/training/eval_incart.py`) for the St Petersburg INCART 12-lead Arrhythmia
Database (`75` records, Lead II resampled `257 Hz -> 360 Hz`, `175,604` `N/S/V`
beats with `219` `F` and `6` `Q` dropped to match Farag's 3-class protocol;
remapping `F -> V` gives `175,823` beats with Macro F1 within `0.03` pp):

- **Comparable zero-shot performance vs Farag (2023) Table 6**: although
  Farag MF-6 reports higher MIT-BIH DS2 scores (`0.922` vs `0.855` F-dropped
  for the 5-fold teacher), on unseen INCART recordings the teacher reaches
  `0.804` Macro F1 (`0.972` accuracy, `F1-N = 0.987`, `F1-S = 0.493`,
  `F1-V = 0.933`), within `<0.8` pp of Farag (`0.812` Macro F1, `0.972`
  accuracy, `SVEB F1 = 0.552`), even though Farag used DS2 for validation and
  HeartWaveML trains on DS1 only.
- **Why Farag's other Table 6 datasets are excluded**: the remaining rows in
  Farag's Table 6 (INCART random division, QT Database, and PTB Diagnostic)
  retrain from scratch using a 64/16/20 stratified random beat split
  (**intra-patient**, mixing beats from the same patients across train and
  test, with PTB framed as binary normal/abnormal). Because HeartWaveML
  strictly enforces inter-patient evaluation, only INCART cross-dataset is
  comparable.
- **Distillation is not free under domain shift**: on MIT-BIH DS2 the compact
  distilled students slightly beat the 5-fold teacher (`0.857` for `trf_med`
  and `0.867` for `trf_tiny` vs `0.855` F-dropped), but on unseen INCART
  recordings the ranking inverts (`0.804 -> 0.794 -> 0.778`). Single
  compressed models hallucinate more `V` false positives under covariate shift:
  `N->V` false alarms rise from `1,223` (teacher) to `1,459` (`trf_med`) and
  `5,006` (`trf_tiny`, `4.1x` higher), pulling `V` precision down from `0.937`
  to `0.924` and `0.783`. `trf_med` retains most cross-database robustness
  (`-0.011` F1-macro vs the teacher), making it a solid API default, while
  `trf_tiny` trades out-of-distribution precision for its `75.7 KB` footprint.

## 14. In-model matched filters and multi-seed DS1 discipline

Inspired by Farag (2023), I tested whether lightweight matched-filter (MF)
priors could strengthen `WaveSeq-Transformer` without adopting Farag's full
architecture or losing inter-patient robustness.

### Multi-seed DS1 selection and weighted `DS1_combo`

Tying back to the early seed-luck lesson in Section 2, evaluating a single
seed on a small minority class (`944` `S` beats in DS1) rewards variance as
much as real gains. I extended `src/training/stress_ds1.py` with `--group`
(`mean +/- std` across seeds) and weighted the composite DS1 score as:

```text
DS1_combo = 0.50 * normal_oof_f1_macro
          + 0.30 * stress_s_ref_f1_macro
          + 0.20 * stress_majority_s_f1_NS
```

Full 3-class recordings (`51,002` DS1 OOF beats and `17,254` `s_ref` beats,
both containing ventricular `V` beats) carry `80%` of the weight, while the
synthetic `1,319`-beat `majority_s` set (`70%` `S` / `30%` `N`, zero `V`
beats) serves as a `20%` anti-collapse guardrail paired with ventricular
false-alarm guardrails (`norm_V_FP`, `maj_VFP`). Re-scoring the earlier
hardening ladder stays completely consistent:

| DS1 5-fold OOF Variant | Normal F1-macro | Stress `s_ref` F1 | Stress `maj_S` F1-NS | `DS1_combo` (50/30/20) | `nVFP` / `maj_VFP` |
|------------------------|----------------:|------------------:|---------------------:|-----------------------:|-------------------:|
| WaveSeq-Trf W=45 (`patient_rel`) | 0.835 | 0.629 | 0.276 | 0.661 | - |
| WaveSeq-Trf W=45 (`q80` + `ref_drop`) | 0.809 | 0.750 | 0.424 | 0.714 | - |
| WaveSeq-TCN W=31 (`q80_clean` + `s_burst`) | 0.738 | 0.739 | 0.562 | 0.703 | - |
| WaveSeq-BiLSTM W=31 (`q80_clean` + `s_burst`) | 0.751 | 0.673 | 0.598 | 0.697 | - |
| Farag (2023) MF-6 (5-fold aligned) | 0.683 | 0.692 | 0.429 | 0.635 | 872 / 215 |
| WaveSeq-Transformer (3 seeds) | 0.766 +/- 0.018 | 0.738 +/- 0.017 | 0.581 +/- 0.017 | 0.720 +/- 0.014 | 443 / 75 |
| **WaveSeq-MF-Transformer (6 runs)** | **0.792 +/- 0.009** | **0.760 +/- 0.034** | **0.525 +/- 0.032** | **0.729 +/- 0.016** | 474 / **69** |
| WaveSeq-MF-Transformer (promoted `seed=42`) | 0.804 | 0.771 | 0.553 | 0.744 | 248 / 73 |

### What Farag (2023) brings: the 11 AAMI subclass templates

Instead of replacing the Transformer or adding noisy external channels, I
added a minimal optional matched-filter branch (`use_matched_filter=True` in
`src/models/wave_seq.py`) inside `WaveSeqNet.encode_beats`:

- First derivative of the centered `500 ms` beat window (`3:183` at `360 Hz`,
  channel 0) resampled to `64` samples, passed through a trainable
  `Conv1d(1 -> 11, kernel_size=32)` + `BatchNorm1d(11)` + `tanh` + global
  max pooling, concatenated with the 61 tabular features before `tab_proj`.
- Exact parameter overhead: **`+913` params/fold** (`211,468`/fold, `1,057,340`
  for the 5-fold ensemble, `+0.43%`).
- **Where the 11 templates come from**: the 11 kernels are initialized from the
  11 MIT-BIH `.atr` beat sub-types inside AAMI `N/S/V` (`N`: `N, L, R, e, j`;
  `S`: `A, a, J, S`; `V`: `V, E`; excluding `F` and paced/unknown), averaged
  strictly over each fold's DS1 training records (`load_ds1_beat_subclasses` in
  `src/data/cv.py`, zero validation leakage) and then fine-tuned end-to-end.

### Why Farag's full model and other hybrids were rejected on DS1

All architecture screening stayed strictly on DS1 (5-fold OOF + stress). Farag's
full models suffered heavily on `stress_majority_s` and ventricular false
alarms, so I kept only the trainable MF prior:

| DS1 Candidate | norm F1 | `s_ref` F1 | `maj_S` F1-NS | `DS1_combo` (50/30/20) | `nVFP` | `maj_VFP` | DS2 `F->V` / `F_drop` (ref) |
|---------------|--------:|-----------:|--------------:|-----------------------:|-------:|----------:|-----------------------------:|
| Farag MF-6 (5f aligned) | 0.683 | 0.692 | 0.429 | 0.635 | 872 | 215 | 0.846 / 0.865 |
| Farag Q80 | 0.635 | 0.637 | 0.485 | 0.605 | 1,322 | 310 | 0.803 / 0.822 |
| `raw_diff` 3rd ch | 0.745 | 0.740 | 0.571 | 0.709 | 1,191 | 66 | 0.808 / 0.816 |
| External 128 Hz MF (2-ch) | 0.792 | 0.761 | 0.468 | 0.718 | 665 | 89 | 0.912 / 0.922 |
| Cosine-MF outside `tab_proj` (wave / dual) | 0.735 / 0.772 | 0.694 / 0.742 | 0.578 / 0.590 | 0.691 / 0.727 | 499 / 597 | 34 / 43 | 0.838 / 0.805 (`F->V`) |
| `MF + LayerNorm` | 0.794 | 0.772 | 0.608 | 0.750 | 671 | 149 | 0.822 / 0.834 |

`MF + LayerNorm` achieved the highest single-seed `DS1_combo` (`0.750`), but
was rejected on the ventricular false-alarm guardrail (`nVFP = 671`, `2.7x`
worse than `seed=42` `WaveSeq-MF` at `248`).

### Honest 6-run multi-seed comparison

I ran two independent 3-seed batches (`seeds 42, 43, 44`) of
`WaveSeq-MF-Transformer` on DS1 only (initial validation scripts and the
integrated `src/training/cv_wave_seq.py` pipeline) and report all 6 runs
together so no favorable run is cherry-picked:

| Model (5-fold) | DS1 norm F1 | DS1 `s_ref` | DS1 `maj_S` | `DS1_combo` | `nVFP` | `maj_VFP` | DS2 `F->V` | DS2 `F_drop` |
|----------------|------------:|------------:|------------:|------------:|-------:|----------:|-----------:|-------------:|
| `WaveSeq-Transformer` (3 runs) | 0.766 +/- 0.018 | 0.738 +/- 0.017 | 0.581 +/- 0.017 | 0.720 +/- 0.014 | 443 | 75 | 0.788 +/- 0.042 | 0.800 +/- 0.043 |
| `WaveSeq-MF` Batch 1 (3 runs) | 0.800 +/- 0.004 | 0.784 +/- 0.009 | 0.544 +/- 0.016 | 0.744 +/- 0.002 | 353 | 58 | 0.916 +/- 0.002 | 0.928 +/- 0.003 |
| `WaveSeq-MF` Batch 2 (3 runs, `cv_wave_seq.py`) | 0.784 +/- 0.001 | 0.736 +/- 0.032 | 0.506 +/- 0.032 | 0.714 +/- 0.004 | 595 | 80 | 0.891 +/- 0.025 | 0.902 +/- 0.025 |
| **`WaveSeq-MF` All 6 runs** | **0.792 +/- 0.009** | **0.760 +/- 0.034** | **0.525 +/- 0.032** | **0.729 +/- 0.016** | **474** | **69** | **0.903 +/- 0.022** | **0.915 +/- 0.022** |
| Promoted teacher (`seed=42`) | 0.804 | 0.771 | 0.553 | 0.744 | 248 | 73 | 0.919 | 0.931 |

Deterministic parity checks confirmed `0.0` weight difference after 3 epochs;
the gap between Batch 1 and Batch 2 comes strictly from non-deterministic GPU
kernels (`cudnn.benchmark=True`) on Fold 3 (`106, 112, 114, 124, 207`), which
is bimodal on class `S` and early-stopping epoch, while the other 4 folds match
closely. Across all 6 runs, `WaveSeq-MF-Transformer` improves DS1 OOF by
`+2.6` pp with `2.1x` lower variance, improves `s_ref` by `+2.2` pp, trades
`-5.7` pp on synthetic `maj_S` (still far above Farag's `0.429`), improves
`DS1_combo` (`0.729` vs `0.720`), lowers `maj_VFP` (`69` vs `75`), and lifts
held-out DS2 `F->V` by **`+11.5` pp** (`6/6` runs beat the best baseline `0.844`).
The promoted `seed=42` teacher achieves DS2 `F->V 0.9186` (`N=0.988`, `S=0.879`,
`V=0.890`, Acc `0.976`, S P/R `0.863/0.894`, V P/R `0.877/0.902`, AP-S `0.915`,
AP-V `0.942`, `N->V 393`) and `F_drop 0.9314`.

### Why DS1 OOF (`~0.80`) jumps to DS2 (`~0.92`)

On the promoted teacher, `F1-N` (`0.988 -> 0.988`) and `F1-V` (`0.912 -> 0.890`)
stay essentially flat between DS1 OOF and DS2. The entire jump comes from
**`F1-S` (`0.512 -> 0.879`)**, driven by two structural factors:

1. **de Chazal split prevalence and composition**: DS1 has only `944` `S` beats
   out of `51,002` (`1.85%`) from heterogeneous patients, whereas DS2 has
   `1,837` `S` beats out of `49,691` (`3.70%`, `2.0x` prevalence) with more
   consistent morphology.
2. **Ensembling and training data size**: DS2 is evaluated with the 5-fold
   ensemble trained across all `22` DS1 patients, while DS1 OOF evaluates each
   patient with a single fold trained on `80%` (`17-18` patients).

Farag MF-6 shows the exact same structural jump (`0.683 -> 0.865`), and the
effect reverses on INCART, where `S` prevalence drops to `1.12%` (`1,959` /
`175,604`).

### Zero-shot validation across 4 external databases (`F_dropped`)

Comparing 3-seed means of `WaveSeq-Transformer` and `WaveSeq-MF-Transformer`
(plus a 5-fold aligned Farag MF-6 ensemble, `mf6_5fold_damped`):

| Database | Stride | Farag 5f aligned | `WaveSeq-Transformer` (3s) | `WaveSeq-MF-Transformer` (3s) | Key shift (`N->V` FP) |
|----------|-------:|-----------------:|---------------------------:|------------------------------:|-----------------------|
| INCART (`75` recs) | 1 | 0.783 (paper `0.812`) | 0.811 +/- 0.006 (`V-P 0.938`) | 0.802 +/- 0.007 (`V-P 0.957`) | `1,201 -> 816` (`-32%`) |
| SVDB (`78` recs) | 1 | 0.645 | 0.656 +/- 0.008 | 0.649 +/- 0.016 | comparable |
| QTDB | 1 | 0.504 | 0.670 +/- 0.033 | **0.702 +/- 0.034** (`+3.1` pp) | `1,355 -> 884` (`-35%`) |
| EDB | 15 | 0.626 | 0.445 +/- 0.024 | **0.453 +/- 0.030** (`+0.7` pp) | comparable |

Adding the MF branch reduces ventricular false alarms substantially on INCART
(`-32%`, promoted `s42`: `0.791`, `V-P 0.962`, `N->V 688`) and QTDB (`-35%`,
`+3.1` pp macro F1), while matching within `<0.9` pp on INCART and SVDB.

### Re-distilled ONNX INT8 students (`WaveSeq-MF` teacher)

On DS1 5-fold fold-aligned KD CV (`seed=42`, `alpha=0.5`, `T=2.0`), adding
the in-model MF branch to `trf_med` beat the plain student cleanly: `med_mf`
reached `norm 0.7943`, `s_ref 0.7598`, `maj_S 0.5373`, `DS1_combo 0.7325`
(`nVFP 546`) vs `med_plain` `norm 0.7739`, `s_ref 0.7370`, `maj_S 0.5593`,
`DS1_combo 0.7199` (`nVFP 527`). `tiny_mf` reached `norm 0.7769`,
`s_ref 0.6816`, `maj_S 0.5228`, `DS1_combo 0.6975` (`nVFP 1,542`).

After 100%-DS1 distillation, ONNX opset-18 FP32 export (`max_abs_diff <= 2.15e-6`),
and dynamic INT8 quantization (`stride=15`):

- **`trf_med_mf` (API default)**: `99,156` params, `243.3 KB` (`21.4x` smaller
  than teacher `5,206.5 KB`), DS2 `F->V 0.905` (`0.986/0.815/0.915`,
  `F_drop 0.917`, `AP-S 0.884`, `AP-V 0.959`, `N->V 249`), 1-thread CPU
  `121.6 ms` (`46.4` prep + `74.1` neural, `26.1x` faster than teacher
  `3,178.9 ms`), INCART `0.772` (`Acc 0.967`, `V-P 0.903`, `N->V 1,922`).
- **`trf_tiny_mf` (Edge / ESP32-S3)**: `15,224` params, `79.8 KB`, DS2
  `F->V 0.845` (`0.967/0.841/0.728`, `F_drop 0.850`, `AP-S 0.917`,
  `AP-V 0.927`, `N->V 2,080`), 1-thread CPU `86.8 ms` (`47.7` prep + `36.0`
  neural, `36.6x` faster), INCART `0.731` (`Acc 0.943`, `V-P 0.755`,
  `N->V 5,900`).

The distillation shift cost remains visible and honest: `trf_med_mf` loses
`-1.9` pp vs the MF teacher on INCART (`N->V 688 -> 1,922`) and `trf_tiny_mf`
loses `-6.0` pp (`N->V 688 -> 5,900`), confirming that compact single-model
students trade some out-of-distribution precision for size and speed.

## 15. Next step: physical hardware prototype (ESP32-S3 + AD8232)

With model compression and PyTorch-free ONNX serving complete, the next phase
targets real-time ECG acquisition on hardware: connecting an AD8232 front-end
to a battery-powered ESP32-S3 sampling at 360 Hz, validating live classification
first via wireless streaming to the compressed pipeline and then porting
`trf_tiny_mf` to TFLite Micro / ESP-DL (`int8` static) plus C++ feature
extraction on-device as a non-clinical technical prototype.
