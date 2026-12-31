# Project Journey - decisions, mistakes, and lessons learned

This is a running log of how HeartWaveML got to its current state: what we
tried, what broke, what we fixed, and why. `README.md` shows the project as
it is today; this file explains how it got there.

## 1. The starting point: an honest benchmark

The first real decision was about evaluation, not modeling. ECG datasets are
easy to over-report on if you split beats randomly, because beats from the
same patient end up in both train and test, and the model can partly
memorize a patient's own heartbeat shape. We used the standard **inter-patient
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
tabular baseline.

## 3. Sequence models beat tabular baselines, consistently

Every sequence architecture tried since (from recurrent to attention-based
models) outperformed the tabular baselines on the honest inter-patient split,
and each architectural change moved the score more than any single
hyperparameter tweak. The clearest pattern: giving a model more temporal
context to reason over (rather than classifying one isolated beat) is what
consistently helped the hardest class, S, since it's diagnosed by rhythm
across beats rather than the shape of any single one.

## 4. Bugs found along the way (and what they taught us)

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

See [`README.md`](../README.md#distributed-tuning-with-clearml) for the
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

The promoted production model is **WaveSeq-Transformer (W=45, 5-fold)**,
which reaches **`f1_macro = 0.844`** on the locked DS2 inter-patient test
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

## 12. Next steps: compression and edge deployment

With the inter-patient `f1_macro >= 0.80` goal reached (`0.844` on DS2), the
next phase focuses on making the pipeline small and fast enough for real-time
edge use:

- **Compress without losing performance**: benchmark end-to-end latency
  (preprocessing vs 5-fold inference), distill the 5-fold ensemble into a
  single compact student model, and export to quantized ONNX (INT8) while
  tracking a Pareto frontier of DS2 `f1_macro` vs latency and size.
- **Physical device prototype (ESP32 + AD8232)**: connect an AD8232 ECG
  sensor to a battery-powered ESP32 sampling at 360 Hz, validate live beat
  classification first by streaming to the compressed pipeline and then by
  deploying a compact INT8 student directly on-device (e.g. ESP32-S3 with
  TFLite Micro / ESP-DL) as a non-clinical technical prototype.
