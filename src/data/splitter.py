import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.utils import apply_filter, get_filter_coeffs

DS1_RECORDS = {
    "101",
    "106",
    "108",
    "109",
    "112",
    "114",
    "115",
    "116",
    "118",
    "119",
    "122",
    "124",
    "201",
    "203",
    "205",
    "207",
    "208",
    "209",
    "215",
    "220",
    "223",
    "230",
}
DS2_RECORDS = {
    "100",
    "103",
    "105",
    "111",
    "113",
    "117",
    "121",
    "123",
    "200",
    "202",
    "210",
    "212",
    "213",
    "214",
    "219",
    "221",
    "222",
    "228",
    "231",
    "232",
    "233",
    "234",
}
# Validation records carved out of DS1. Ricos en S (201,118,223) para estimar F1-S.
CV_RECORDS = {"223", "201", "118"}
TRAIN_RECORDS = DS1_RECORDS - CV_RECORDS


def split_data(path="data/interim/mitbih_combined_records.csv"):
    """
    Splits the dataset into training, validation and testing sets.
    Then, applies filtering and scaling.

    The split is patient-wise following the de Chazal DS1/DS2 partition:
    training and validation come from DS1 and the test set is DS2,
    so no patient appears in more than one set. This is the
    standard inter-patient paradigm and avoids inter-patient data leakage.
    """
    df = pd.read_csv(path)
    df = df[df["class"] != 4].reset_index(drop=True)
    df["class"] = df["class"].replace({3: 2})  # Fusion -> Ventricular (AAMI convention)
    record = df["record"].astype(str)
    drop_cols = [c for c in ["class", "record", "beat_center"] if c in df.columns]
    X = df.drop(drop_cols, axis=1)
    y = df["class"]

    train_mask = record.isin(TRAIN_RECORDS)
    cv_mask = record.isin(CV_RECORDS)
    test_mask = record.isin(DS2_RECORDS)

    X_train, y_train = X[train_mask], y[train_mask]
    X_cv, y_cv = X[cv_mask], y[cv_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    sample_cols = [c for c in X.columns if c.startswith("sample_")]
    b, a = get_filter_coeffs()

    def _filter_samples(X_split):
        X_split = X_split.copy()
        if sample_cols and len(X_split) > 0:
            X_split[sample_cols] = apply_filter(X_split[sample_cols].to_numpy(), b, a, axis=1)
        return X_split

    X_train_filtered = _filter_samples(X_train)
    X_cv_filtered = _filter_samples(X_cv)
    X_test_filtered = _filter_samples(X_test)

    if len(X_train_filtered) == 0:
        raise ValueError("Training split is empty; cannot fit StandardScaler.")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_filtered)
    empty_shape = (0, X.shape[1])
    X_cv_scaled = (
        scaler.transform(X_cv_filtered)
        if len(X_cv_filtered) > 0
        else np.empty(empty_shape, dtype=X_train_scaled.dtype)
    )
    X_test_scaled = (
        scaler.transform(X_test_filtered)
        if len(X_test_filtered) > 0
        else np.empty(empty_shape, dtype=X_train_scaled.dtype)
    )

    train_df_processed = pd.DataFrame(X_train_scaled, columns=X.columns)
    cv_df_processed = pd.DataFrame(X_cv_scaled, columns=X.columns)
    test_df_processed = pd.DataFrame(X_test_scaled, columns=X.columns)

    train_df_processed["class"] = y_train.reset_index(drop=True)
    cv_df_processed["class"] = y_cv.reset_index(drop=True)
    test_df_processed["class"] = y_test.reset_index(drop=True)

    fname = Path(path).name
    if fname == "mitbih_combined_records.csv":
        os.makedirs("data/processed/base", exist_ok=True)
        train_df_processed.to_csv("data/processed/base/mitbih_train.csv", index=False)
        cv_df_processed.to_csv("data/processed/base/mitbih_cv.csv", index=False)
        test_df_processed.to_csv("data/processed/base/mitbih_test.csv", index=False)

        print("Filtered and scaled data saved in:")
        print(" - data/processed/base/mitbih_train.csv")
        print(" - data/processed/base/mitbih_cv.csv")
        print(" - data/processed/base/mitbih_test.csv")

    elif fname == "mitbih_features.csv":
        os.makedirs("data/processed/feat", exist_ok=True)
        train_df_processed.to_csv("data/processed/feat/mitbih_train_features.csv", index=False)
        cv_df_processed.to_csv("data/processed/feat/mitbih_cv_features.csv", index=False)
        test_df_processed.to_csv("data/processed/feat/mitbih_test_features.csv", index=False)

        print("Filtered and scaled data saved in:")
        print(" - data/processed/feat/mitbih_train_features.csv")
        print(" - data/processed/feat/mitbih_cv_features.csv")
        print(" - data/processed/feat/mitbih_test_features.csv")
    else:
        raise ValueError(
            f"Unsupported dataset filename '{fname}' for split_data. "
            "Expected 'mitbih_combined_records.csv' or 'mitbih_features.csv'."
        )
