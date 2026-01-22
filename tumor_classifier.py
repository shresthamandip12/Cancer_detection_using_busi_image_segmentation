import torch
import torch.nn as nn

class TumorClassifier(nn.Module):
    def __init__(self):
        super(TumorClassifier, self).__init__()

        self.net = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1),   # 2 channels: image + mask
            nn.ReLU(),
            nn.MaxPool2d(2),  # 128x128

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 64x64

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 32x32

            nn.Flatten(),
            nn.Linear(64 * 32 * 32, 128),
            nn.ReLU(),
            nn.Linear(128, 3)   # 3 classes: benign, malignant, normal
        )

    def forward(self, x):
        return self.net(x)
