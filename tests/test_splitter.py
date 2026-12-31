import numpy as np
import pandas as pd
import pytest

from src.data import generate_sequences
from src.data.splitter import CV_RECORDS, DS1_RECORDS, DS2_RECORDS, TRAIN_RECORDS


def test_ds1_ds2_records_disjoint():
    assert DS1_RECORDS & DS2_RECORDS == set()


def test_train_records_excludes_ds2():
    assert TRAIN_RECORDS & DS2_RECORDS == set()


def test_cv_records_disjoint_from_train_and_test():
    assert CV_RECORDS & TRAIN_RECORDS == set()
    assert CV_RECORDS & DS2_RECORDS == set()


def test_train_and_cv_partition_ds1():
    assert TRAIN_RECORDS | CV_RECORDS == DS1_RECORDS
    assert TRAIN_RECORDS & CV_RECORDS == set()


@pytest.fixture
def two_record_csv(tmp_path, monkeypatch):
    rec_a, rec_b = sorted(TRAIN_RECORDS)[:2]
    rec_cv = next(iter(CV_RECORDS))
    rec_test = next(iter(DS2_RECORDS))
    rows = [
        {"marker": float(rec_cv), "class": 0, "record": rec_cv},
        {"marker": float(rec_test), "class": 0, "record": rec_test},
    ]
    for _ in range(10):
        rows.append({"marker": float(rec_a), "class": 0, "record": rec_a})
        rows.append({"marker": float(rec_b), "class": 0, "record": rec_b})
    df = pd.DataFrame(rows)

    csv_path = tmp_path / "features_only.csv"
    df.to_csv(csv_path, index=False)

    monkeypatch.setattr(generate_sequences, "INTERIM_PATH", str(csv_path))
    monkeypatch.setattr(generate_sequences.joblib, "dump", lambda *a, **k: None)

    return rec_a, rec_b


def test_generate_sequences_windows_never_cross_records(tmp_path, two_record_csv):
    rec_a, rec_b = two_record_csv
    out_dir = tmp_path / "out"

    generate_sequences.generate_sequences(window=5, out_dir=str(out_dir))

    X = np.load(out_dir / "train_X.npy")  # (N, 5, 1)
    marker = X[:, :, 0]

    assert np.allclose(marker, marker[:, :1])


def test_generate_sequences_rejects_even_window_and_handles_empty_cv_test(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="odd"):
        generate_sequences.generate_sequences(window=4, out_dir=str(tmp_path / "out"))

    rec_a = sorted(TRAIN_RECORDS)[0]
    df = pd.DataFrame([{"marker": 1.0, "class": 0, "record": rec_a} for _ in range(5)])
    csv_path = tmp_path / "train_only.csv"
    df.to_csv(csv_path, index=False)
    monkeypatch.setattr(generate_sequences, "INTERIM_PATH", str(csv_path))
    monkeypatch.setattr(generate_sequences.joblib, "dump", lambda *a, **k: None)

    out_dir = tmp_path / "seq_empty"
    generate_sequences.generate_sequences(window=3, out_dir=str(out_dir))
    assert np.load(out_dir / "cv_X.npy").shape == (0, 3, 1)
    assert np.load(out_dir / "test_X.npy").shape == (0, 3, 1)


def test_split_data_rejects_unknown_filename(tmp_path):
    from src.data.splitter import split_data

    rec_a = sorted(TRAIN_RECORDS)[0]
    csv_path = tmp_path / "unknown.csv"
    pd.DataFrame([{"f0": 1.0, "class": 0, "record": rec_a}]).to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="Unsupported dataset filename"):
        split_data(str(csv_path))
