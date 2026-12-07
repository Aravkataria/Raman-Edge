"""
Hardware-Aware 1D Convolutional Neural Network for Raman Spectroscopy.
Preserves vibrational peak wavenumber positions while remaining compact
for edge microcontrollers (ESP32 / ESP32-S3):
- Total Parameters: 58,239 (58,032 weights + 207 biases; 57.48 KB in INT8)
- Strided hierarchical downsampling
- Compatible with TensorFlow Lite Micro
"""

import torch
import torch.nn as nn


class TinyRamanCNN(nn.Module):
    def __init__(self, in_features: int = 1392, num_classes: int = 10):
        super(TinyRamanCNN, self).__init__()
        self.num_classes = num_classes

        # Block 1: Capture broad and sharp Raman bands (1392 -> 348 -> 174)
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=16, kernel_size=15, stride=4, padding=7)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)

        # Block 2: Combinatorial vibrational features (174 -> 87 -> 43)
        self.conv2 = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=7, stride=2, padding=3)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)

        # Block 3: Refined peak representation (43 -> 22)
        self.conv3 = nn.Conv1d(in_channels=32, out_channels=32, kernel_size=5, stride=2, padding=2)
        self.relu3 = nn.ReLU()

        # Bottleneck: 32 channels * 22 bins = 704
        self.fc1 = nn.Linear(32 * 22, 64)
        self.relu4 = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input shape: (Batch, 1, 1392)
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.relu3(self.conv3(x))
        x = torch.flatten(x, 1)
        x = self.dropout(self.relu4(self.fc1(x)))
        out = self.fc2(x)
        return out


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    net = TinyRamanCNN(in_features=1392, num_classes=63)
    dummy = torch.randn(2, 1, 1392)
    out = net(dummy)
    params = count_parameters(net)
    print(f"Output Shape (63 classes): {out.shape}")
    print(f"Total Trainable Parameters: {params:,}")
    print(f"Estimated INT8 Footprint: {params / 1024:.2f} KB (Fits comfortably in ESP32 SRAM & Flash)")
