from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("wfdb")

import src.data.generate_data as generate_data


def test_generate_data_creates_interim_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    fake_record = SimpleNamespace(p_signal=np.linspace(0.0, 1.0, 40)[:, None])
    fake_ann = SimpleNamespace(sample=np.array([10, 20, 30]), symbol=["N", "V", "N"])
    split_calls = []

    monkeypatch.setattr(generate_data.wfdb, "rdrecord", lambda path: fake_record)
    monkeypatch.setattr(generate_data.wfdb, "rdann", lambda path, ext: fake_ann)
    monkeypatch.setattr(generate_data, "split_data", lambda path: split_calls.append(path))

    generate_data.generateData(data="no_feat", record_numbers=["100"], window_size=11)

    out_csv = tmp_path / "data" / "interim" / "mitbih_combined_records.csv"
    assert out_csv.exists()
    df = pd.read_csv(out_csv)
    assert len(df) == 3
    assert df["class"].tolist() == [0, 2, 0]
    assert split_calls == ["data/interim/mitbih_combined_records.csv"]
