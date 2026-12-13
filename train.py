import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from load_data import get_mnist_datasets
from model import DigitMLP


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for imgs, targets in loader:
            imgs, targets = imgs.to(device), targets.to(device)
            logits = model(imgs)
            loss = criterion(logits, targets)

            total_loss += loss.item() * targets.size(0)
            correct += (logits.argmax(dim=1) == targets).sum().item()
            total += targets.size(0)

    return total_loss / total, 100.0 * correct / total


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    all_train_data, _ = get_mnist_datasets()
    train_data, val_data = random_split(
        all_train_data, [55_000, 5_000],
        generator=torch.Generator().manual_seed(42)
    )

    train_batches = DataLoader(
        train_data, batch_size=128, shuffle=True, num_workers=0
    )
    val_batches = DataLoader(
        val_data, batch_size=256, shuffle=False, num_workers=0
    )

    model = DigitMLP().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1
    )

    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(exist_ok=True)
    best_model_path = checkpoint_dir / "best_model.pth"

    epochs = 15
    patience = 4
    no_improve_count = 0
    lowest_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_total = 0.0
        train_count = 0
        train_correct = 0

        for imgs, targets in train_batches:
            imgs, targets = imgs.to(device), targets.to(device)

            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            batch_size = targets.size(0)
            train_loss_total += loss.item() * batch_size
            train_correct += (logits.argmax(dim=1) == targets).sum().item()
            train_count += batch_size

        train_loss = train_loss_total / train_count
        train_acc = 100.0 * train_correct / train_count
        val_loss, val_acc = evaluate(model, val_batches, criterion, device)
        scheduler.step(val_loss)

        print(
            f"Epoch [{epoch:02d}/{epochs}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.2f}%"
        )

        if val_loss < lowest_val_loss:
            lowest_val_loss = val_loss
            no_improve_count = 0
            torch.save(model.state_dict(), best_model_path)
            print(f"  Saved best model -> {best_model_path}")
        else:
            no_improve_count += 1

        if no_improve_count >= patience:
            print("Early stopping: validation loss did not improve.")
            break

    print("\nTraining finished.")
    print(f"Best checkpoint: {best_model_path}")
    print("Next: run `python evaluate.py` and then `python app.py`.")


if __name__ == "__main__":
    main()
