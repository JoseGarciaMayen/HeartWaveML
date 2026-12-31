import os
import re

import pandas as pd
import requests
from dotenv import load_dotenv
from scipy.signal import butter, filtfilt

load_dotenv()
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
CHAT_ID = os.getenv("CHAT_ID")


def get_record_numbers():
    """
    Returns a list of record numbers from the MIT-BIH Arrhythmia Database.
    """
    database_path = "data/raw/mit-bih-arrhythmia-database-1.0.0"

    record_numbers = []
    for filename in os.listdir(database_path):
        if filename.endswith(".atr"):
            match = re.match(r"^(\d+)\.atr$", filename)
            if match:
                record_numbers.append(match.group(1))

    return sorted(record_numbers)


def get_class_mapping():
    """
    Returns a mapping of class labels to their corresponding integer values.
    """
    class_mapping = {
        "N": 0,
        "·": 0,
        "L": 0,
        "R": 0,
        "e": 0,
        "j": 0,
        "A": 1,
        "a": 1,
        "J": 1,
        "S": 1,
        "V": 2,
        "E": 2,
        "F": 3,
        "/": 4,
        "f": 4,
        "x": 4,
        "Q": 4,
        "|": 4,
        "~": 4,
    }
    return class_mapping


def get_filter_coeffs(cutoff_freq=40, fs=360, order=5):
    """
    Designs a Butterworth low-pass filter and returns its coefficients.
    """
    nyquist = 0.5 * fs
    normal_cutoff = cutoff_freq / nyquist
    b, a = butter(order, normal_cutoff, btype="low", analog=False)
    return b, a


def apply_filter(data, b, a, axis=-1):
    """
    Applies a Butterworth filter to the given data.
    """
    return filtfilt(b, a, data, axis=axis)


def get_class_weights(y_train):
    """
    Computes balanced class weights from the given training labels to handle
    class imbalance
    """
    y = pd.Series(y_train).reset_index(drop=True)
    unique_classes = sorted(y.unique())
    n, k = len(y), len(unique_classes)

    return {cls: n / (k * (y == cls).sum()) for cls in unique_classes}


def notify_telegram(msg):
    """
    Sends a notification message to a specified Telegram chat.
    """
    if not TELEGRAM_TOKEN or not CHAT_ID:
        print("Telegram notification skipped: TELEGRAM_TOKEN or CHAT_ID not set.")
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    try:
        response = requests.post(url, data={"chat_id": CHAT_ID, "text": msg}, timeout=10)
        response.raise_for_status()
    except requests.RequestException as e:
        print(f"Telegram notification failed: {e}")


def load_splits(train_path: str, cv_path: str):
    """Load train/cv CSVs. Return X_train, y_train, X_cv, y_cv."""
    train_df = pd.read_csv(train_path)
    cv_df = pd.read_csv(cv_path)
    return (
        train_df.drop("class", axis=1),
        train_df["class"],
        cv_df.drop("class", axis=1),
        cv_df["class"],
    )
