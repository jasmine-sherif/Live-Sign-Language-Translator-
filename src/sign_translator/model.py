"""The sign classifier. Shared by the training notebook and the live app (which loads the saved weights)."""

from pathlib import Path

import torch
from torch import nn

from .config import FRAMES, N_FEATURES


class SignLSTM(nn.Module):
    """(batch, FRAMES, N_FEATURES) -> (batch, n_classes) scores, one per sign."""

    def __init__(self, n_classes: int, hidden: int = 128, layers: int = 2, dropout: float = 0.3,
                 n_features: int = N_FEATURES):
        super().__init__()
        self.settings = dict(n_classes=n_classes, hidden=hidden, layers=layers, dropout=dropout,
                             n_features=n_features)
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)              # (batch, frames, hidden)
        return self.head(self.drop(out[:, -1]))   # use the last frame's output


def save_model(model: SignLSTM, path: Path) -> None:
    """Save weights + the settings needed to rebuild the model."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"settings": model.settings, "frames": FRAMES, "state_dict": model.state_dict()}, path)


def load_model(path: Path) -> SignLSTM:
    """Rebuild a saved model, ready for predictions (eval mode)."""
    saved = torch.load(path, map_location="cpu")
    if saved["frames"] != FRAMES or saved["settings"]["n_features"] != N_FEATURES:
        raise ValueError("model was trained with different FRAMES / N_FEATURES than config.py")
    model = SignLSTM(**saved["settings"])
    model.load_state_dict(saved["state_dict"])
    return model.eval()
