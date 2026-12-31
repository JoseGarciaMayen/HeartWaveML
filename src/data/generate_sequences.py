import os

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import SEQUENCES
from src.data.splitter import CV_RECORDS, DS2_RECORDS, TRAIN_RECORDS

WINDOW = SEQUENCES.get("window", 5)
INTERIM_PATH = "data/interim/mitbih_features_only.csv"
OUT_DIR = "data/processed/seq"


def generate_sequences(window: int = WINDOW, out_dir: str = OUT_DIR) -> None:
    if window < 1 or window % 2 == 0:
        raise ValueError(f"window must be a positive odd integer, got {window}.")
    K = window // 2
    scaler_path = f"src/saved_models/scaler_{os.path.basename(out_dir.rstrip('/'))}.joblib"

    df = pd.read_csv(INTERIM_PATH)
    df = df[df["class"] != 4].reset_index(drop=True)
    df["class"] = df["class"].replace({3: 2})

    feature_cols = [c for c in df.columns if c not in ("class", "record")]
    record = df["record"].astype(str)

    train_mask = record.isin(TRAIN_RECORDS).values
    cv_mask = record.isin(CV_RECORDS).values
    test_mask = record.isin(DS2_RECORDS).values

    if not train_mask.any():
        raise ValueError("Training split is empty; cannot fit sequence StandardScaler.")

    X_all = df[feature_cols].values.astype(np.float32)
    scaler = StandardScaler()
    X_all[train_mask] = scaler.fit_transform(X_all[train_mask])
    if cv_mask.any():
        X_all[cv_mask] = scaler.transform(X_all[cv_mask])
    if test_mask.any():
        X_all[test_mask] = scaler.transform(X_all[test_mask])

    os.makedirs("src/saved_models", exist_ok=True)
    joblib.dump(scaler, scaler_path)

    os.makedirs(out_dir, exist_ok=True)

    split_defs = [
        ("train", train_mask),
        ("cv", cv_mask),
        ("test", test_mask),
    ]

    for split_name, mask in split_defs:
        split_X = X_all[mask]
        split_y = df["class"].values[mask]
        split_record = record.values[mask]

        offsets = np.arange(-K, K + 1)[None, :]
        x_chunks, y_chunks, y_seq_chunks = [], [], []
        for rec in pd.unique(split_record):
            rec_pos = np.flatnonzero(split_record == rec)
            rec_X = split_X[rec_pos]
            rec_y = split_y[rec_pos]
            n = len(rec_X)
            idxs = np.clip(np.arange(n)[:, None] + offsets, 0, n - 1)
            x_chunks.append(rec_X[idxs])
            y_chunks.append(rec_y)
            y_seq_chunks.append(rec_y[idxs])

        if x_chunks:
            X_arr = np.concatenate(x_chunks, axis=0).astype(np.float32, copy=False)
            y_arr = np.concatenate(y_chunks, axis=0).astype(np.int32, copy=False)
            y_seq_arr = np.concatenate(y_seq_chunks, axis=0).astype(np.int32, copy=False)
        else:
            X_arr = np.empty((0, window, split_X.shape[1]), dtype=np.float32)
            y_arr = np.empty((0,), dtype=np.int32)
            y_seq_arr = np.empty((0, window), dtype=np.int32)
        np.save(f"{out_dir}/{split_name}_X.npy", X_arr)
        np.save(f"{out_dir}/{split_name}_y.npy", y_arr)
        np.save(f"{out_dir}/{split_name}_y_seq.npy", y_seq_arr)

        counts = np.bincount(y_arr, minlength=3)
        print(
            f"{split_name}: {X_arr.shape}  y_seq:{y_seq_arr.shape}  N={counts[0]}  S={counts[1]}  V={counts[2]}"
        )

    print(f"\nScaler saved to {scaler_path}")
    print(f"Sequences saved to {out_dir}/")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--window",
        type=int,
        default=WINDOW,
        help=f"Sequence window size (default: sequences.window from config.yaml = {WINDOW})",
    )
    parser.add_argument(
        "--out-dir",
        default=OUT_DIR,
        help=f"Output directory for the generated .npy files (default: {OUT_DIR})",
    )
    args = parser.parse_args()

    generate_sequences(window=args.window, out_dir=args.out_dir)
