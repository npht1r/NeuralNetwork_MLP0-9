import torch.nn as nn


class DigitMLP(nn.Module):
    """MLP for classifying 28x28 grayscale images into digits 0-9."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(128, 10),
        )

    def forward(self, x):
                                   
                                                                 
        return self.network(x)
