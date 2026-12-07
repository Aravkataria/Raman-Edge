"""
[EXPERIMENTAL / EXPLORATORY]
Metric Learning / Contrastive Embedding Architecture for Raman Spectroscopy.
Note: Exploratory research module for few-shot metric retrieval; not part of the primary deployed 63-class INT8 CNN classifier.
Maps 1392-point Raman spectra into a compact, L2-normalized 32-dimensional
chemical fingerprint vector (embedding).

On ESP32:
- Fixed model size: ~45 KB INT8 (independent of number of chemicals)
- Chemical database stored in Flash as 32-byte vectors
- Supports dynamic addition of new chemicals without retraining
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyRamanEncoder(nn.Module):
    """
    1D-CNN Feature Extractor with a 32-Dimensional Embedding Head.
    Outputs L2-normalized latent vectors on the unit hypersphere.
    """
    def __init__(self, in_features: int = 1392, embedding_dim: int = 32):
        super(TinyRamanEncoder, self).__init__()
        self.embedding_dim = embedding_dim

        # Block 1: Broad spectral features (1392 -> 348 -> 174)
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=16, kernel_size=15, stride=4, padding=7)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)

        # Block 2: Combinatorial vibrational patterns (174 -> 87 -> 43)
        self.conv2 = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=7, stride=2, padding=3)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)

        # Block 3: Sharp peak representation (43 -> 22)
        self.conv3 = nn.Conv1d(in_channels=32, out_channels=32, kernel_size=5, stride=2, padding=2)
        self.relu3 = nn.ReLU()

        # Latent projection: 32 * 22 = 704 -> 64 -> embedding_dim (32)
        self.fc1 = nn.Linear(32 * 22, 64)
        self.relu4 = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.fc_embed = nn.Linear(64, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.relu3(self.conv3(x))
        x = torch.flatten(x, 1)
        x = self.dropout(self.relu4(self.fc1(x)))
        embed = self.fc_embed(x)
        # L2-normalize embeddings to unit hypersphere
        return F.normalize(embed, p=2, dim=1)


class ArcMarginProduct(nn.Module):
    """
    Additive Angular Margin (ArcFace) loss head for metric learning.
    Maximizes inter-chemical angular distance and minimizes intra-chemical variance.
    """
    def __init__(self, in_features: int = 32, out_features: int = 63, s: float = 16.0, m: float = 0.25):
        super(ArcMarginProduct, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, input: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        cosine = F.linear(F.normalize(input), F.normalize(self.weight))
        sine = torch.sqrt(torch.clamp(1.0 - torch.pow(cosine, 2), 1e-7, 1.0))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = torch.zeros(cosine.size(), device=input.device)
        one_hot.scatter_(1, label.view(-1, 1).long(), 1)
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        output *= self.s
        return output
