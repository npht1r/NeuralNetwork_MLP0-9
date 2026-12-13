from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from load_data import get_mnist_datasets
from model import DigitMLP


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = Path("checkpoints/best_model.pth")
    if not model_path.exists():
        raise FileNotFoundError("Checkpoint not found. Run `python train.py` first.")

    _, test_data = get_mnist_datasets()
    test_batches = DataLoader(test_data, batch_size=256, shuffle=False)

    model = DigitMLP().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    conf_matrix = torch.zeros((10, 10), dtype=torch.int64)
    correct, total = 0, 0
    mistakes = []

    with torch.no_grad():
        for imgs, targets in test_batches:
            imgs, targets = imgs.to(device), targets.to(device)
            logits = model(imgs)
            preds = logits.argmax(dim=1)

            correct += (preds == targets).sum().item()
            total += targets.size(0)

            for actual, predicted in zip(targets.cpu(), preds.cpu()):
                conf_matrix[actual.item(), predicted.item()] += 1

            wrong_indices = (preds != targets).nonzero(as_tuple=True)[0]
            for idx in wrong_indices:
                if len(mistakes) < 16:
                    mistakes.append((
                        imgs[idx].cpu().squeeze(0),
                        targets[idx].item(),
                        preds[idx].item()
                    ))

    acc = 100.0 * correct / total
    print(f"Test accuracy: {acc:.2f}% ({correct}/{total})")
    print("\nPer-class accuracy:")
    for digit in range(10):
        class_total = conf_matrix[digit].sum().item()
        class_correct = conf_matrix[digit, digit].item()
        print(f"Digit {digit}: {100.0 * class_correct / class_total:.2f}%")

    Path("outputs").mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(conf_matrix.numpy(), cmap="Blues")
    ax.set_title(f"MNIST MLP Confusion Matrix (Accuracy: {acc:.2f}%)")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig("outputs/confusion_matrix.png", dpi=160)
    plt.close(fig)

    if mistakes:
        fig, axes = plt.subplots(4, 4, figsize=(9, 9))
        for ax, (img, actual, predicted) in zip(axes.flat, mistakes):
            ax.imshow(img, cmap="gray")
            ax.set_title(f"True: {actual} | Pred: {predicted}")
            ax.axis("off")
        for ax in list(axes.flat)[len(mistakes):]:
            ax.axis("off")
        fig.suptitle("Examples of Misclassified Digits")
        fig.tight_layout()
        fig.savefig("outputs/misclassified_examples.png", dpi=160)
        plt.close(fig)

    print("\nSaved reports in the outputs/ folder.")


if __name__ == "__main__":
    main()
