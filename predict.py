import argparse
from pathlib import Path

import torch
from PIL import Image

from data_utils import pil_to_tensor, preprocess_pil_image
from model import DigitMLP


def load_model(model_path="checkpoints/best_model.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError("Model not found. Run `python train.py` first.")
    model = DigitMLP().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model, device


def predict_image(image_path, model, device):
    image = preprocess_pil_image(Image.open(image_path))
    tensor = pil_to_tensor(image).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        conf, pred = probs.max(dim=0)

    return pred.item(), conf.item(), image


def main():
    parser = argparse.ArgumentParser(description="Predict a handwritten digit image.")
    parser.add_argument("image", help="Path to an image containing one handwritten digit.")
    args = parser.parse_args()

    model, device = load_model()
    pred, conf, ready_image = predict_image(args.image, model, device)
    ready_image.save("outputs/last_preprocessed_input.png")

    print(f"Predicted digit: {pred}")
    print(f"Confidence: {conf * 100:.2f}%")
    print("Preprocessed image saved to outputs/last_preprocessed_input.png")


if __name__ == "__main__":
    main()
