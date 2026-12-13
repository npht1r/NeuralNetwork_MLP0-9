from PIL import Image, ImageChops, ImageEnhance, ImageOps
import numpy as np


def preprocess_pil_image(image: Image.Image) -> Image.Image:
    """
    Convert a handwritten digit image to an MNIST-like 28x28 image:
    black background, bright digit, digit fitted into a 20x20 box.
    Returns a grayscale PIL image.
    """
    image = image.convert("L")
    image = ImageOps.autocontrast(image)

                                                                                 
    border = (
        list(image.crop((0, 0, image.width, 1)).getdata())
        + list(image.crop((0, image.height - 1, image.width, image.height)).getdata())
        + list(image.crop((0, 0, 1, image.height)).getdata())
        + list(image.crop((image.width - 1, 0, image.width, image.height)).getdata())
    )
    if border and sum(border) / len(border) > 127:
        image = ImageOps.invert(image)

                                                                         
    arr = np.asarray(image)
    mask = arr > 25
    if not mask.any():
        return Image.new("L", (28, 28), 0)

    ys, xs = np.where(mask)
    left, right = int(xs.min()), int(xs.max()) + 1
    top, bottom = int(ys.min()), int(ys.max()) + 1
    digit = image.crop((left, top, right, bottom))

                                                             
    w, h = digit.size
    scale = 20.0 / max(w, h)
    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
    digit = digit.resize(new_size, Image.Resampling.LANCZOS)

    canvas = Image.new("L", (28, 28), 0)
    x = (28 - new_size[0]) // 2
    y = (28 - new_size[1]) // 2
    canvas.paste(digit, (x, y))
    return canvas


def pil_to_tensor(image: Image.Image):
    """Convert a 28x28 grayscale PIL image to a [1, 1, 28, 28] float tensor."""
    import torch
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
