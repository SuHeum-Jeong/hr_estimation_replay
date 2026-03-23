from __future__ import annotations

import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.datasets.windowed_dataset import concat_sample_sets, PPGWindowDataset
from src.utils.splits import list_available_subject_files, make_loso_split
from src.models.simple_baseline import SimplePPGAccMLP
from src.utils.metrics import mae, rmse


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate(model, loader, device):
    model.eval()

    preds = []
    targets = []

    with torch.no_grad():
        for batch in loader:
            ppg = batch["ppg"].to(device)
            acc = batch["acc"].to(device)
            hr = batch["hr"].to(device)

            pred = model(ppg, acc)

            preds.append(pred)
            targets.append(hr)

    preds = torch.cat(preds, dim=0)
    targets = torch.cat(targets, dim=0)

    return {
        "mae": float(mae(preds, targets).item()),
        "rmse": float(rmse(preds, targets).item()),
    }


def main():
    set_seed(42)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("Using device:", device)

    canonical_dir = "data/canonical/ppg_dalia"
    subject_ids = list_available_subject_files(canonical_dir)

    test_subject = "S1"
    train_subjects, test_subjects = make_loso_split(subject_ids, test_subject)

    train_paths = [f"{canonical_dir}/{sid}.npz" for sid in train_subjects]
    test_paths = [f"{canonical_dir}/{sid}.npz" for sid in test_subjects]

    train_dict = concat_sample_sets(train_paths)
    test_dict = concat_sample_sets(test_paths)

    train_dataset = PPGWindowDataset(train_dict, use_acc=True)
    test_dataset = PPGWindowDataset(test_dict, use_acc=True)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=0)

    model = SimplePPGAccMLP(seq_len=512, in_channels=4).to(device)

    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    num_epochs = 5

    for epoch in range(1, num_epochs + 1):
        model.train()

        running_loss = 0.0
        num_samples = 0

        for batch in train_loader:
            ppg = batch["ppg"].to(device)
            acc = batch["acc"].to(device)
            hr = batch["hr"].to(device)

            optimizer.zero_grad()
            pred = model(ppg, acc)
            loss = criterion(pred, hr)
            loss.backward()
            optimizer.step()

            batch_size = ppg.size(0)
            running_loss += loss.item() * batch_size
            num_samples += batch_size

        train_loss = running_loss / num_samples
        test_metrics = evaluate(model, test_loader, device)

        print(
            f"Epoch {epoch:02d} | "
            f"Train L1: {train_loss:.4f} | "
            f"Test MAE: {test_metrics['mae']:.4f} | "
            f"Test RMSE: {test_metrics['rmse']:.4f}"
        )


if __name__ == "__main__":
    main()