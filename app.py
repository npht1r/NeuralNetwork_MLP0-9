import tkinter as tk
from tkinter import messagebox
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from data_utils import pil_to_tensor, preprocess_pil_image
from model import DigitMLP


class DigitApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Handwritten Digit Recognition - MLP")
        self.root.resizable(False, False)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_path = Path("checkpoints/best_model.pth")
        if not model_path.exists():
            messagebox.showerror(
                "Model not found",
                "Please train the model first by running: python train.py"
            )
            self.root.destroy()
            return

        self.model = DigitMLP().to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()

        self.canvas_size = 280
        self.image = Image.new("L", (self.canvas_size, self.canvas_size), 0)
        self.draw = ImageDraw.Draw(self.image)
        self.last_x = None
        self.last_y = None

        title = tk.Label(
            root, text="Draw one digit (0-9)",
            font=("Arial", 16, "bold")
        )
        title.pack(pady=(12, 6))

        self.canvas = tk.Canvas(
            root, width=self.canvas_size, height=self.canvas_size,
            bg="black", cursor="cross"
        )
        self.canvas.pack(padx=16, pady=6)
        self.canvas.bind("<Button-1>", self.start_draw)
        self.canvas.bind("<B1-Motion>", self.draw_digit)
        self.canvas.bind("<ButtonRelease-1>", self.stop_draw)

        buttons = tk.Frame(root)
        buttons.pack(pady=8)

        tk.Button(buttons, text="Predict", width=12, command=self.predict).pack(
            side=tk.LEFT, padx=5
        )
        tk.Button(buttons, text="Clear", width=12, command=self.clear).pack(
            side=tk.LEFT, padx=5
        )

        self.result = tk.Label(
            root, text="Prediction: -", font=("Arial", 16, "bold")
        )
        self.result.pack(pady=(6, 2))

        self.conf = tk.Label(
            root, text="Confidence: -", font=("Arial", 11)
        )
        self.conf.pack(pady=(0, 12))

    def start_draw(self, event):
        self.last_x, self.last_y = event.x, event.y
        self.draw.ellipse(
            (event.x - 9, event.y - 9, event.x + 9, event.y + 9),
            fill=255
        )
        self.canvas.create_oval(
            event.x - 9, event.y - 9, event.x + 9, event.y + 9,
            fill="white", outline="white"
        )

    def draw_digit(self, event):
        if self.last_x is not None and self.last_y is not None:
            self.draw.line(
                (self.last_x, self.last_y, event.x, event.y),
                fill=255, width=18
            )
            self.draw.ellipse(
                (event.x - 9, event.y - 9, event.x + 9, event.y + 9),
                fill=255
            )
            self.canvas.create_line(
                self.last_x, self.last_y, event.x, event.y,
                fill="white", width=18, capstyle=tk.ROUND, smooth=True
            )
        self.last_x, self.last_y = event.x, event.y

    def stop_draw(self, _event):
        self.last_x, self.last_y = None, None

    def predict(self):
        ready_image = preprocess_pil_image(self.image)
        tensor = pil_to_tensor(ready_image).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)[0]
            conf, pred = probs.max(dim=0)

        self.result.config(text=f"Prediction: {pred.item()}")
        self.conf.config(text=f"Confidence: {conf.item() * 100:.2f}%")

    def clear(self):
        self.image = Image.new("L", (self.canvas_size, self.canvas_size), 0)
        self.draw = ImageDraw.Draw(self.image)
        self.canvas.delete("all")
        self.result.config(text="Prediction: -")
        self.conf.config(text="Confidence: -")


if __name__ == "__main__":
    root = tk.Tk()
    app = DigitApp(root)
    root.mainloop()
