import os
import tempfile
import zipfile
from pathlib import Path

import requests

MITBIH_URL = (
    "https://physionet.org/static/published-projects/mitdb/mit-bih-arrhythmia-database-1.0.0.zip"
)

DEST_FOLDER = os.path.join("data", "raw")


def download_and_extract():
    os.makedirs(DEST_FOLDER, exist_ok=True)
    db_dir = Path(DEST_FOLDER) / "mit-bih-arrhythmia-database-1.0.0"

    if db_dir.is_dir() and any(db_dir.glob("*.atr")):
        print("Dataset already exists. Skipping download.")
        return

    print(f"Downloading dataset from: {MITBIH_URL} ...")
    with tempfile.NamedTemporaryFile(suffix=".zip") as tmp_zip:
        with requests.get(MITBIH_URL, stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    tmp_zip.write(chunk)
        tmp_zip.flush()

        print("Downloaded dataset. Extracting archives...")
        with zipfile.ZipFile(tmp_zip.name) as zip_ref:
            zip_ref.extractall(DEST_FOLDER)

    print("Extraction ended. Dataset downloaded and extracted at data/raw.")


if __name__ == "__main__":
    download_and_extract()
