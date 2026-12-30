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
        "precision": precision_score(y_test, y_pred, average="weighted"),
        "recall": recall_score(y_test, y_pred, average="weighted"),
        "f1_N": float(f1_per[0]),
        "f1_S": float(f1_per[1]),
        "f1_V": float(f1_per[2]),
        "f1_macro": f1_score(y_test, y_pred, average="macro"),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
        "f2_macro": fbeta_score(y_test, y_pred, beta=2, average="macro"),
        "f2_weighted": fbeta_score(y_test, y_pred, beta=2, average="weighted"),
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


def evaluate_model(
    key: str,
    model_path: str | None = None,
    split: str = "test",
    *,
    interim_path: str | None = None,
) -> dict:
    cfg = EVAL_CONFIG[key]
    model_path = model_path or cfg["model_path"]
    if cfg.get("is_fold_ensemble"):
        if split == "cv":
            summary_path = Path(model_path) / "cv_summary.json"
            if not summary_path.exists():
                raise FileNotFoundError(f"CV summary not found: {summary_path}")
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

    if "load_data" in cfg:
        X, y_arr = cfg["load_data"](split)
        y = pd.Series(y_arr)
    else:
        X, y = load_csv_split(cfg["data_path"](split))
    model = _load_model(model_path)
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


def evaluate_all() -> dict:
    """Selection uses the CV split only. Test is evaluated once per run, purely
    for reporting, and never decides promotion (avoids test-set leakage)."""
    results = {}
    for key in EVAL_CONFIG:
        prod_path = EVAL_CONFIG[key]["model_path"]
        candidate_path = f"{CANDIDATES_DIR}/{os.path.basename(prod_path)}"
        has_candidate = os.path.exists(candidate_path)
        prod_exists = os.path.exists(prod_path)

        if not has_candidate and not prod_exists:
            print(f"\nSkipping {key}: model artifact not found")
            continue

        cv_f1 = None
        if has_candidate:
            try:
                cand_cv = evaluate_model(key, candidate_path, split="cv")["f1_macro"]
            except Exception as e:
                print(f"\nSkipping candidate {key}: cv evaluation failed ({type(e).__name__}: {e})")
                cand_cv = None

            if cand_cv is not None:
                prev_cv = float("-inf")
                if prod_exists:
                    prev_cv = evaluate_model(key, prod_path, split="cv")["f1_macro"]

                if cand_cv > prev_cv:
                    if os.path.isdir(candidate_path):
                        if os.path.exists(prod_path):
                            shutil.rmtree(prod_path)
                        shutil.copytree(candidate_path, prod_path)
                    else:
                        shutil.copy2(candidate_path, prod_path)
                    prod_exists = True
                    cv_f1 = cand_cv
                    print(f"[promoted] {key}: cv_f1_macro {cand_cv:.4f} > {prev_cv:.4f}")
                else:
                    cv_f1 = prev_cv
                    print(
                        f"[discarded] {key}: candidate cv_f1_macro {cand_cv:.4f} <= {prev_cv:.4f}"
                    )

            if os.path.isdir(candidate_path):
                shutil.rmtree(candidate_path)
            else:
                os.remove(candidate_path)

        if not prod_exists:
            print(
                f"\nSkipping {key}: candidate failed cv evaluation and no production model exists"
            )
            continue

        try:
            test_metrics = evaluate_model(key, prod_path, split="test")
        except Exception as e:
            print(f"\nSkipping {key}: test evaluation failed ({type(e).__name__}: {e})")
            continue

        if cv_f1 is None:
            cv_f1 = evaluate_model(key, prod_path, split="cv")["f1_macro"]

        results[key] = test_metrics
        update_metrics_file(key, test_metrics, cv_f1)

    if not results:
        raise SystemExit("No model artifacts found to evaluate. Train at least one model first")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate HeartWaveML models.")
    parser.add_argument("--model", default=None, choices=list(EVAL_CONFIG))
    args = parser.parse_args()
    if args.model is None:
        evaluate_all()
    else:
        test_res = evaluate_model(args.model, split="test")
        cv_res = evaluate_model(args.model, split="cv")["f1_macro"]
        update_metrics_file(args.model, test_res, cv_res)
