import argparse
import json
import os
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
)

from src.config import DATA, WAVE_SEQ
from src.models.engine import resolve_device
from src.models.factory import load_model, predict_array


def _predict_seq(loaded, X):
    model, payload = loaded
    logits = predict_array(model, X, model_type=payload["model_type"], batch_size=512)
    return np.argmax(logits[:, X.shape[1] // 2, :], axis=1)


def _predict_cnn_mlp(loaded, X):
    model, payload = loaded
    logits = predict_array(
        model,
        [X.iloc[:, :187].values, X.iloc[:, 187:].values],
        model_type=payload["model_type"],
    )
    return np.argmax(logits, axis=1)


EVAL_CONFIG = {
    "cnn_mlp": {
        "model_path": "src/saved_models/modelCNNMLP.pt",
        "data_path": lambda split: DATA[f"feat_{split}"],
        "predict": _predict_cnn_mlp,
    },
    "transformer": {
        "model_path": "src/saved_models/modelTransformer.pt",
        "load_data": lambda split: (
            np.load(f"data/processed/seq/{split}_X.npy"),
            np.load(f"data/processed/seq/{split}_y.npy"),
        ),
        "predict": _predict_seq,
    },
    "seq2seq": {
        "model_path": "src/saved_models/modelSeq2Seq.pt",
        "load_data": lambda split: (
            np.load(f"data/processed/seq/{split}_X.npy"),
            np.load(f"data/processed/seq/{split}_y.npy"),
        ),
        "predict": _predict_seq,
    },
    "tcn": {
        "model_path": "src/saved_models/modelTCN.pt",
        "load_data": lambda split: (
            np.load(f"data/processed/seq/{split}_X.npy"),
            np.load(f"data/processed/seq/{split}_y.npy"),
        ),
        "predict": _predict_seq,
    },
    "wave_seq_transformer": {
        "model_path": WAVE_SEQ.get("model_dir", "src/saved_models/wave_seq_transformer"),
        "is_fold_ensemble": True,
    },
    "xgb": {
        "model_path": "src/saved_models/modelXGB.joblib",
        "data_path": lambda split: DATA[f"feat_{split}"],
        "predict": lambda model, X: model.predict(X),
    },
}


def load_csv_split(path: str):
    df = pd.read_csv(path)
    return df.drop("class", axis=1), df["class"]


def _load_model(model_path: str):
    if model_path.endswith(".pt"):
        return load_model(model_path, device=resolve_device())
    return joblib.load(model_path)


CLASS_NAMES = {0: "N", 1: "S", 2: "V"}

_NON_SCALAR_KEYS = ("cm", "labels")


def _compute_metrics(y_test, y_pred) -> dict:
    labels = sorted(set(int(c) for c in np.ravel(y_test)) | set(int(c) for c in np.ravel(y_pred)))
    f1_per = f1_score(y_test, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1_N": float(f1_per[0]),
        "f1_S": float(f1_per[1]),
        "f1_V": float(f1_per[2]),
        "f1_macro": f1_score(y_test, y_pred, average="macro", labels=[0, 1, 2], zero_division=0),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "f2_macro": fbeta_score(
            y_test, y_pred, beta=2, average="macro", labels=[0, 1, 2], zero_division=0
        ),
        "f2_weighted": fbeta_score(y_test, y_pred, beta=2, average="weighted", zero_division=0),
        "labels": labels,
        "cm": confusion_matrix(y_test, y_pred, labels=labels, normalize="true"),
    }


def _print_metrics(name: str, metrics: dict):
    print(f"\nModelo {name}:")
    for key, val in metrics.items():
        if key not in _NON_SCALAR_KEYS:
            print(f"  {key}: {val:.4f}")


def _save_artifacts(name: str, metrics: dict):
    os.makedirs("src/saved_models/metrics", exist_ok=True)
    class_labels = [CLASS_NAMES.get(c, str(c)) for c in metrics["labels"]]
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        plt = None

    if plt is not None:
        disp = ConfusionMatrixDisplay(
            confusion_matrix=metrics["cm"],
            display_labels=class_labels,
        )
        disp.plot(cmap=plt.cm.Blues)
        plt.title(f"Confusion Matrix {name}")
        plt.savefig(f"src/saved_models/metrics/confusion_matrix_{name.lower()}.png")
        plt.close()

    _report_clearml_plots(name, metrics, class_labels)


def _report_clearml_plots(name: str, metrics: dict, class_labels: list[str]):
    try:
        from clearml import Task
    except ImportError:
        return

    task = Task.current_task()
    if task is None:
        return
    logger = task.get_logger()
    logger.report_confusion_matrix(
        title="Confusion Matrix",
        series=name,
        matrix=metrics["cm"],
        xlabels=class_labels,
        ylabels=class_labels,
        iteration=0,
    )
    logger.report_histogram(
        title="F1 per class",
        series=name,
        values=[metrics["f1_N"], metrics["f1_S"], metrics["f1_V"]],
        labels=["N", "S", "V"],
        xaxis="class",
        yaxis="f1",
        iteration=0,
    )
    summary_df = pd.DataFrame(
        {k: [v] for k, v in metrics.items() if k not in _NON_SCALAR_KEYS}, index=[name]
    )
    logger.report_table(title="Test metrics", series=name, table_plot=summary_df, iteration=0)


def _load_split_data(cfg: dict, split: str, data_cache: dict | None = None):
    if "load_data" in cfg:
        cache_key = ("seq", split)
        if data_cache is not None and cache_key in data_cache:
            return data_cache[cache_key]
        X, y_arr = cfg["load_data"](split)
        data = (X, pd.Series(y_arr))
    else:
        path = cfg["data_path"](split)
        cache_key = ("csv", path)
        if data_cache is not None and cache_key in data_cache:
            return data_cache[cache_key]
        data = load_csv_split(path)
    if data_cache is not None:
        data_cache[cache_key] = data
    return data


def evaluate_model(
    key: str,
    model_path: str | None = None,
    split: str = "test",
    *,
    interim_path: str | None = None,
    data_cache: dict | None = None,
    model_cache: dict | None = None,
) -> dict:
    cfg = EVAL_CONFIG[key]
    model_path = model_path or cfg["model_path"]
    if cfg.get("is_fold_ensemble"):
        if split == "cv":
            summary_path = Path(model_path) / "cv_summary.json"
            if not summary_path.exists():
                raise FileNotFoundError(f"CV summary not found: {summary_path}")
            folds_dir = Path(model_path) / "folds"
            if not any(folds_dir.glob("fold_*.pt")):
                raise FileNotFoundError(f"No fold checkpoints found under {folds_dir}")
            oof = json.loads(summary_path.read_text())["oof_metrics"]
            metrics = {
                "f1_macro": float(oof["f1_macro"]),
                "f1_N": float(oof["f1_N"]),
                "f1_S": float(oof["f1_S"]),
                "f1_V": float(oof["f1_V"]),
                "accuracy": float(oof["accuracy"]),
            }
            _print_metrics(f"{key} ({split})", metrics)
            return metrics
        if split == "test":
            from src.training.eval_ds2 import predict_fold_ensemble_ds2

            mean_logits, y_true, _, _ = predict_fold_ensemble_ds2(
                model_path, interim_path=interim_path
            )
            y_pred = np.argmax(mean_logits, axis=1)
            metrics = _compute_metrics(y_true, y_pred)
            _print_metrics(f"{key} ({split})", metrics)
            _save_artifacts(key, metrics)
            return metrics
        raise ValueError(f"Unsupported split '{split}' for fold ensemble '{key}'.")

    X, y = _load_split_data(cfg, split, data_cache)
    if model_cache is not None and model_path in model_cache:
        model = model_cache[model_path]
    else:
        model = _load_model(model_path)
        if model_cache is not None:
            model_cache[model_path] = model
    y_pred = cfg["predict"](model, X)
    metrics = _compute_metrics(y, y_pred)
    _print_metrics(f"{key} ({split})", metrics)
    if split == "test":
        _save_artifacts(key, metrics)
    return metrics


CANDIDATES_DIR = "src/saved_models/candidates"
DEFAULT_METRICS_PATH = "src/saved_models/metrics/metrics.json"


def update_metrics_file(
    key: str,
    test_metrics: dict,
    cv_f1: float,
    metrics_path: str = DEFAULT_METRICS_PATH,
) -> dict:
    summary = {}
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            summary = json.load(f)
    summary[key] = {
        m: round(float(v), 4) for m, v in test_metrics.items() if m not in _NON_SCALAR_KEYS
    }
    summary[key]["cv_f1_macro"] = round(float(cv_f1), 4)
    os.makedirs(os.path.dirname(metrics_path) or ".", exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(summary, f, indent=4)
    return summary


def promote_candidate(
    key: str,
    *,
    data_cache: dict | None = None,
    model_cache: dict | None = None,
) -> float | None:
    prod_path = EVAL_CONFIG[key]["model_path"]
    candidate_path = f"{CANDIDATES_DIR}/{os.path.basename(prod_path)}"
    if not os.path.exists(candidate_path):
        return None

    prod_exists = os.path.exists(prod_path)
    cv_f1 = None
    promoted = False
    try:
        cand_cv = evaluate_model(
            key,
            candidate_path,
            split="cv",
            data_cache=data_cache,
            model_cache=model_cache,
        )["f1_macro"]
    except Exception as e:
        print(f"\nSkipping candidate {key}: cv evaluation failed ({type(e).__name__}: {e})")
        cand_cv = None

    if cand_cv is not None:
        prev_cv = float("-inf")
        if prod_exists:
            try:
                prev_cv = evaluate_model(
                    key,
                    prod_path,
                    split="cv",
                    data_cache=data_cache,
                    model_cache=model_cache,
                )["f1_macro"]
            except Exception as e:
                print(
                    f"\nWarning: existing production {key} cv evaluation failed "
                    f"({type(e).__name__}: {e}); allowing replacement."
                )
                prev_cv = float("-inf")

        if cand_cv > prev_cv:
            if os.path.isdir(candidate_path):
                staging_path = f"{prod_path}.promoting"
                backup_path = f"{prod_path}.backup"
                if os.path.exists(staging_path):
                    shutil.rmtree(staging_path)
                if os.path.exists(backup_path):
                    shutil.rmtree(backup_path)
                os.makedirs(os.path.dirname(prod_path) or ".", exist_ok=True)
                shutil.copytree(candidate_path, staging_path)
                moved_old = False
                try:
                    if os.path.exists(prod_path):
                        os.replace(prod_path, backup_path)
                        moved_old = True
                    os.replace(staging_path, prod_path)
                except Exception:
                    if moved_old and os.path.exists(backup_path) and not os.path.exists(prod_path):
                        os.replace(backup_path, prod_path)
                    if os.path.exists(staging_path):
                        shutil.rmtree(staging_path)
                    raise
                if moved_old and os.path.exists(backup_path):
                    shutil.rmtree(backup_path)
            else:
                os.makedirs(os.path.dirname(prod_path) or ".", exist_ok=True)
                shutil.copy2(candidate_path, prod_path)
            cv_f1 = cand_cv
            promoted = True
            print(f"[promoted] {key}: cv_f1_macro {cand_cv:.4f} > {prev_cv:.4f}")
        else:
            cv_f1 = prev_cv
            print(f"[discarded] {key}: candidate cv_f1_macro {cand_cv:.4f} <= {prev_cv:.4f}")

    if os.path.isdir(candidate_path):
        shutil.rmtree(candidate_path)
    else:
        os.remove(candidate_path)

    if model_cache is not None:
        model_cache.pop(candidate_path, None)
        if promoted:
            model_cache.pop(prod_path, None)

    return cv_f1


def evaluate_all() -> dict:
    """Selection uses the CV split only. Test is evaluated once per run, purely
    for reporting, and never decides promotion (avoids test-set leakage)."""
    results = {}
    data_cache: dict = {}
    model_cache: dict = {}
    for key in EVAL_CONFIG:
        prod_path = EVAL_CONFIG[key]["model_path"]
        candidate_path = f"{CANDIDATES_DIR}/{os.path.basename(prod_path)}"
        has_candidate = os.path.exists(candidate_path)
        prod_exists = os.path.exists(prod_path)

        if not has_candidate and not prod_exists:
            print(f"\nSkipping {key}: model artifact not found")
            continue

        cv_f1 = promote_candidate(key, data_cache=data_cache, model_cache=model_cache)
        prod_exists = os.path.exists(prod_path)

        if not prod_exists:
            print(
                f"\nSkipping {key}: candidate failed cv evaluation and no production model exists"
            )
            continue

        try:
            test_metrics = evaluate_model(
                key, prod_path, split="test", data_cache=data_cache, model_cache=model_cache
            )
        except Exception as e:
            print(f"\nSkipping {key}: test evaluation failed ({type(e).__name__}: {e})")
            continue

        if cv_f1 is None:
            try:
                cv_f1 = evaluate_model(
                    key, prod_path, split="cv", data_cache=data_cache, model_cache=model_cache
                )["f1_macro"]
            except Exception as e:
                print(f"\nSkipping {key}: cv evaluation failed ({type(e).__name__}: {e})")
                continue

        results[key] = test_metrics
        update_metrics_file(key, test_metrics, cv_f1)

    if not results:
        raise SystemExit("No model artifacts found to evaluate. Train at least one model first")

    return results


def evaluate_single(key: str) -> dict:
    data_cache: dict = {}
    model_cache: dict = {}
    prod_path = EVAL_CONFIG[key]["model_path"]
    cv_f1 = promote_candidate(key, data_cache=data_cache, model_cache=model_cache)
    if not os.path.exists(prod_path):
        raise FileNotFoundError(
            f"No production artifact for '{key}' at '{prod_path}' after candidate check."
        )
    test_res = evaluate_model(
        key, prod_path, split="test", data_cache=data_cache, model_cache=model_cache
    )
    if cv_f1 is None:
        cv_f1 = evaluate_model(
            key, prod_path, split="cv", data_cache=data_cache, model_cache=model_cache
        )["f1_macro"]
    update_metrics_file(key, test_res, cv_f1)
    return test_res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate HeartWaveML models.")
    parser.add_argument("--model", default=None, choices=list(EVAL_CONFIG))
    args = parser.parse_args()
    if args.model is None:
        evaluate_all()
    else:
        evaluate_single(args.model)
