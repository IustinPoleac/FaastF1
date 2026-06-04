"""Stage 2: BiLSTM pit stop prediction model using PyTorch."""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import f1_score, classification_report

MODEL_PATH      = os.path.join(os.path.dirname(__file__), "bilstm_pitstop.pt")
CONFORMAL_PATH  = os.path.join(os.path.dirname(__file__), "bilstm_conformal_scores.npy")
SEQUENCE_LEN    = 10  # laps of history per sample


class LapSequenceDataset(Dataset):
    """Sliding window dataset: sequences of SEQUENCE_LEN laps → pit label."""

    def __init__(self, df: pd.DataFrame, feature_cols: list[str], target_col: str = "WillPitInN"):
        self.sequences = []
        self.labels = []

        # Group by stint so 10-lap windows never cross a pit stop boundary.
        # Crossing stints leaks post-pit tyre-age data into pre-pit sequences.
        stint_keys: list[str] = []
        if "Year" in df.columns:
            stint_keys.append("Year")
        if "EventName" in df.columns:
            stint_keys.append("EventName")
        stint_keys.extend(["Driver", "Stint"] if "Stint" in df.columns else ["Driver"])

        for _, group in df.groupby(stint_keys):
            group = group.sort_values("LapNumber").reset_index(drop=True)
            if len(group) < SEQUENCE_LEN:
                continue  # stints shorter than the window produce no usable sequences
            X = group[feature_cols].fillna(0).values.astype(np.float32)
            y = group[target_col].values.astype(np.float32)
            for i in range(SEQUENCE_LEN, len(X)):
                self.sequences.append(X[i - SEQUENCE_LEN : i])
                self.labels.append(y[i])

        self.sequences = np.array(self.sequences)
        self.labels = np.array(self.labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return torch.tensor(self.sequences[idx]), torch.tensor(self.labels[idx])


class BiLSTMPitPredictor(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]  # take last timestep
        return self.classifier(out).squeeze(1)  # returns logits


def train(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 1e-3,
    device: str = "cpu",
) -> BiLSTMPitPredictor:
    dataset = LapSequenceDataset(train_df, feature_cols)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = BiLSTMPitPredictor(input_size=len(feature_cols)).to(device)

    pos = dataset.labels.sum()
    neg = len(dataset.labels) - pos
    if pos > 0:
        pos_weight = torch.tensor([neg / pos], dtype=torch.float32).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            preds = model(X_batch)
            loss = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()
        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1}/{epochs}  loss={total_loss/len(loader):.4f}")

    return model


def evaluate(
    model: BiLSTMPitPredictor,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    threshold: float = 0.5,
    device: str = "cpu",
) -> dict:
    dataset = LapSequenceDataset(test_df, feature_cols)
    loader = DataLoader(dataset, batch_size=512, shuffle=False)

    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            logits = model(X_batch.to(device))
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(y_batch.numpy())

    y_prob = np.array(all_probs)
    y_true = np.array(all_labels).astype(int)
    y_pred = (y_prob >= threshold).astype(int)

    f1 = f1_score(y_true, y_pred)
    print(classification_report(y_true, y_pred))
    return {"f1": f1, "y_prob": y_prob, "y_pred": y_pred}


def save(model: BiLSTMPitPredictor) -> None:
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"BiLSTM model saved to {MODEL_PATH}")


def load(input_size: int) -> BiLSTMPitPredictor:
    model = BiLSTMPitPredictor(input_size=input_size)
    # weights_only=True restricts the unpickler to plain tensors/primitives so a
    # tampered .pt file cannot execute arbitrary code on load. Safe here because
    # save() persists only state_dict() (no custom objects). Requires torch>=2.6
    # for the hardened default; we pass it explicitly regardless.
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()
    return model


def calibrate_conformal(
    model: BiLSTMPitPredictor,
    cal_df: pd.DataFrame,
    feature_cols: list[str],
    device: str = "cpu",
) -> np.ndarray:
    """Compute split-conformal nonconformity scores on a calibration set.

    Score = 1 - P(true class).  Lower score = more conforming.
    Saves scores to disk for use at inference time.
    """
    dataset = LapSequenceDataset(cal_df, feature_cols)
    loader  = DataLoader(dataset, batch_size=512, shuffle=False)

    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for Xb, yb in loader:
            probs = torch.sigmoid(model(Xb.to(device))).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(yb.numpy())

    probs_arr  = np.array(all_probs)
    labels_arr = np.array(all_labels).astype(int)
    # For binary: score = 1 - P(true class)
    scores = np.where(labels_arr == 1, 1.0 - probs_arr, probs_arr)
    np.save(CONFORMAL_PATH, scores)
    return scores


def predict_with_uncertainty(
    model: BiLSTMPitPredictor,
    df: pd.DataFrame,
    feature_cols: list[str],
    alpha: float = 0.10,
    device: str = "cpu",
) -> dict:
    """Return probabilities + conformal prediction set at (1-alpha) coverage."""
    dataset = LapSequenceDataset(df, feature_cols)
    loader  = DataLoader(dataset, batch_size=512, shuffle=False)

    model.eval()
    all_probs = []
    with torch.no_grad():
        for Xb, _ in loader:
            probs = torch.sigmoid(model(Xb.to(device))).cpu().numpy()
            all_probs.extend(probs)

    probs_arr = np.array(all_probs)
    pred_class = (probs_arr >= 0.5).astype(int)
    confidence = np.abs(probs_arr - 0.5) * 2

    threshold = 0.5
    if os.path.exists(CONFORMAL_PATH):
        cal_scores = np.load(CONFORMAL_PATH)
        threshold  = float(np.quantile(cal_scores, 1.0 - alpha))

    pred_sets = [
        [1] if p >= 1.0 - threshold else ([0, 1] if p >= 0.5 else [0])
        for p in probs_arr
    ]

    return {
        "probs":      np.stack([1 - probs_arr, probs_arr], axis=1),
        "pred_class": pred_class,
        "pred_set":   pred_sets,
        "confidence": confidence,
        "threshold":  threshold,
    }


def predict_proba_sequence(
    model: BiLSTMPitPredictor,
    lap_sequence: np.ndarray,
    device: str = "cpu",
) -> float:
    """Predict pit probability for a single sequence of shape (SEQUENCE_LEN, n_features)."""
    x = torch.tensor(lap_sequence, dtype=torch.float32).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(x)).item()


if __name__ == "__main__":
    import sys
    from sklearn.model_selection import train_test_split
    sys.path.insert(0, ".")
    from src.data.fetcher import load_multiple_races
    from src.data.processor import build_feature_matrix, get_feature_columns
    from src.config import CONFORMAL_CAL_FRAC

    feature_cols = get_feature_columns()

    print("Loading training data (2021–2023)…")
    train_laps = load_multiple_races(years=[2021, 2022, 2023])
    train_df   = build_feature_matrix(train_laps)

    print("Loading test data (2024)…")
    test_laps = load_multiple_races(years=[2024])
    test_df   = build_feature_matrix(test_laps)

    # Hold out a calibration split for conformal prediction.
    events = train_df["EventName"].unique()
    cal_events = events[: max(1, int(len(events) * CONFORMAL_CAL_FRAC))]
    cal_mask   = train_df["EventName"].isin(cal_events)
    cal_df     = train_df[cal_mask].copy()
    fit_df     = train_df[~cal_mask].copy()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on {device}…")

    model = train(fit_df, feature_cols, epochs=30, device=device)
    print("Calibrating conformal scores…")
    calibrate_conformal(model, cal_df, feature_cols, device=device)
    results = evaluate(model, test_df, feature_cols, device=device)
    print(f"\nBiLSTM Test F1: {results['f1']:.4f}")
    save(model)
