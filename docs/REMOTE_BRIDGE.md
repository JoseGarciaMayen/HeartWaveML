# Train on Kaggle with Remote Bridge

Copy [`remote-bridge.toml.example`](../remote-bridge.toml.example) to `remote-bridge.toml` and fill in your Kaggle notebook URL and dataset slug.

Remote Bridge can sync the project from your IDE to the Kaggle runtime and stream tuning/training output locally. The same tuner and trainer modules used locally are executed remotely; there is no second Kaggle entrypoint.

```bash
remote-bridge doctor project
```

Publish `data/processed/` once through the official Kaggle API:

```bash
remote-bridge dataset upload \
    josegarciamayen/heartwaveml-features \
    data/processed \
    --version-notes "processed dataset"
```

From the project root, open the remote shell. It automatically prepares the configured project:

```bash
remote-bridge shell \
    --headed \
    --browser-channel chrome \
    --connect-timeout 300
```

Inside the shell, use the same modules as in local execution. `tune_xgb` and `train_xgb` call `configure_runtime()` to mount the Kaggle dataset, enable the GPU, and load ClearML secrets; PyTorch trainers (`cv_wave_seq`, `train_seq`, `train_cnn_mlp`) automatically log to ClearML whenever credentials are configured (and silently skip tracking otherwise):

```bash
python -m src.tuning.tune_xgb
python -m src.training.train_xgb
python -m src.training.train_seq --model transformer
```

Remote Bridge detects the available accelerator before starting the project and reports `gpu`, `tpu`, or `none`. It exports the result as `REMOTE_BRIDGE_ACCELERATOR` and maps it to `PROJECT_DEVICE` (`cuda`, `tpu`, or `cpu`).

ClearML is required for `configure_runtime()` in `tune_xgb`/`train_xgb` direct runs (configure credentials with Kaggle Secrets or `CLEARML_API_HOST`, `CLEARML_API_ACCESS_KEY`, `CLEARML_API_SECRET_KEY`, and `CLEARML_WEB_HOST`; credentials are never synced or printed). Standalone `TrainerXGB` falls back to default hyperparameters when ClearML is not configured.

## Device configuration

PyTorch automatically selects CUDA when available and falls back to CPU. Remote Bridge exports `REMOTE_BRIDGE_ACCELERATOR` and maps it to `PROJECT_DEVICE` (`cuda`, `tpu`, or `cpu`).
