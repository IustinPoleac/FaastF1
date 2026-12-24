"""BiLSTM pit-stop model: reads the last SEQUENCE_LEN laps as a sequence.

Optional second opinion next to the XGBoost model. Needs torch
(``pip install -r requirements-lstm.txt``); the rest of the app does not.

Train:  python -m src.models.pitstop_lstm
"""

from __future__ import annotations

import logging
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.data.processor import FEATURE_FILL, modelling_rows
from src.models.pitstop import MODEL_DIR

log = logging.getLogger(__name__)

MODEL_PATH = os.path.join(MODEL_DIR, "bilstm_pit.pt")
SEQUENCE_LEN = 10


def build_sequences(df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    """(N, SEQUENCE_LEN, F+1) windows, one per row of df and in the same order.

    Each window ends on its own lap and never reaches into the previous stint.
    Early laps of a stint are padded with zeros and the extra last channel says
    which steps are real, so every lap gets a prediction. The old version
    skipped the first ten laps of every stint and then lined the remaining
    predictions up with the wrong laps.
    """
    keys = [c for c in ("Year", "EventName") if c in df.columns] + ["Driver", "Stint"]
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(FEATURE_FILL).to_numpy(np.float32)
    out = np.zeros((len(df), SEQUENCE_LEN, len(feature_cols) + 1), dtype=np.float32)
    order = np.arange(len(df))
    for idx in df.assign(_row=order).sort_values("LapNumber").groupby(keys, sort=False)["_row"]:
        rows = idx[1].to_numpy()
        for i, row in enumerate(rows):
            window = rows[max(0, i - SEQUENCE_LEN + 1): i + 1]
            out[row, -len(window):, :-1] = X[window]
            out[row, -len(window):, -1] = 1.0
    return out


class BiLSTMPitPredictor(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 48, dropout: float = 0.3):
        super().__init__()
        # Scaling lives in the model file, so it can never drift from training.
        self.register_buffer("mean", torch.zeros(input_size))
        self.register_buffer("std", torch.ones(input_size))
        self.lstm = nn.LSTM(input_size + 1, hidden_size, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size * 2, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = x[..., -1:]
        z = (x[..., :-1] - self.mean) / self.std * mask
        out, _ = self.lstm(torch.cat([z, mask], dim=-1))
        return self.head(out.mean(dim=1)).squeeze(1)


def train(df: pd.DataFrame, feature_cols: list[str], epochs: int = 4, lr: float = 2e-3) -> BiLSTMPitPredictor:
    torch.manual_seed(42)
    df = modelling_rows(df).reset_index(drop=True)
    X = torch.from_numpy(build_sequences(df, feature_cols))
    y = torch.from_numpy(df["WillPitInN"].to_numpy(np.float32))
    model = BiLSTMPitPredictor(len(feature_cols))
    flat = X[:, -1, :-1]
    model.mean.copy_(flat.mean(0))
    model.std.copy_(flat.std(0).clamp_min(1e-3))
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for batch in torch.randperm(len(X)).split(512):
            optimiser.zero_grad()
            loss = loss_fn(model(X[batch]), y[batch])
            loss.backward()
            optimiser.step()
            total += loss.item() * len(batch)
        log.info("Epoch %d/%d loss %.4f", epoch + 1, epochs, total / len(X))
    return model.eval()


def predict(model: BiLSTMPitPredictor, df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    """Pit probability for every row of df, in df's order."""
    with torch.no_grad():
        X = torch.from_numpy(build_sequences(df, feature_cols))
        return torch.cat([torch.sigmoid(model(b)) for b in X.split(2048)]).numpy()


def save(model: BiLSTMPitPredictor) -> None:
    os.makedirs(MODEL_DIR, exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)


def load(input_size: int) -> BiLSTMPitPredictor:
    model = BiLSTMPitPredictor(input_size)
    # weights_only keeps a tampered file from executing code on load.
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    return model.eval()


if __name__ == "__main__":
    sys.path.insert(0, ".")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from src.config import PIT_DECISION_THRESHOLD, TEST_YEARS, TRAIN_YEARS
    from src.data.history import load_history
    from src.data.processor import get_feature_columns
    from src.models.pitstop import evaluate_binary

    cols = get_feature_columns()
    fitted = train(load_history(TRAIN_YEARS), cols)
    test = modelling_rows(load_history(TEST_YEARS))
    print(evaluate_binary(test["WillPitInN"].to_numpy(), predict(fitted, test, cols), PIT_DECISION_THRESHOLD))
    save(fitted)
