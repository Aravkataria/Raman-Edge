"""
Dataset and Spectral Augmentation Module for Raman Spectroscopy.
Designed for high reproducibility, zero data leakage, and physics-grounded augmentation:
1. Sub-bin continuous spectral shift (+-1 to +-5 cm^-1) via linear interpolation (no zero-padding artifacts)
2. Poisson shot noise + Gaussian detector read noise injection
3. Baseline tilt / linear fluorescence slope variation
4. Multiplicative intensity scaling
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PROC = os.path.join(BASE_DIR, "data", "processed")


def load_preprocessed_dataset(split: str = "train"):
    """
    Loads preprocessed Raman dataset from compressed .npz archive.
    split: 'train' (849 spectra) or 'test' (150 spectra).
    """
    filename = f"{split}_preprocessed.npz"
    filepath = os.path.join(DATA_PROC, filename)
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset archive not found: {filepath}. Run scripts/prepare_clean_dataset.py first.")

    data = np.load(filepath)
    return {
        "spectra": data["spectra"],      # shape (N, 1392), float32 in [0, 1]
        "labels": data["labels"],        # shape (N,), int64 in [0, 62]
        "classes": data["classes"],      # list of 63 class strings
        "wavenumbers": data["wavenumbers"], # 1392 wavenumbers in cm^-1
        "delta_nu": float(data["delta_nu"]) # ~1.0065 cm^-1 / bin
    }


class PhysicsSpectralAugmentor:
    """
    Physics-grounded Raman augmentation module.
    Applied on-the-fly during training.
    """
    def __init__(
        self,
        shift_range_cm: float = 3.0,     # Max wavenumber shift in cm^-1 (+- 3.0 cm^-1)
        delta_nu: float = 1.0065,        # cm^-1 per detector bin
        noise_std: float = 0.015,        # Gaussian read noise sigma
        poisson_peak: float = 5000.0,    # Photon count peak scale for Poisson shot noise
        slope_max: float = 0.03,         # Maximum baseline slope
        scale_range: tuple = (0.95, 1.05),
        p_augment: float = 0.7
    ):
        self.shift_bins_max = shift_range_cm / delta_nu
        self.noise_std = noise_std
        self.poisson_peak = poisson_peak
        self.slope_max = slope_max
        self.scale_range = scale_range
        self.p_augment = p_augment

    def __call__(self, spectrum: np.ndarray) -> np.ndarray:
        if np.random.rand() > self.p_augment:
            return spectrum.astype(np.float32)

        y = spectrum.copy()
        N = len(y)
        x_orig = np.arange(N, dtype=np.float32)

        # 1. Continuous Sub-Bin Peak Shift (thermal / grating drift) via Linear Interpolation
        if self.shift_bins_max > 0 and np.random.rand() > 0.5:
            shift = np.random.uniform(-self.shift_bins_max, self.shift_bins_max)
            x_shifted = x_orig - shift
            # Boundary extrapolation clamps to edges (preserves baseline continuity)
            y = np.interp(x_shifted, x_orig, y, left=y[0], right=y[-1])

        # 2. Linear Baseline Slope (ambient stray light / temperature gradient)
        if np.random.rand() > 0.5:
            slope = np.random.uniform(-self.slope_max, self.slope_max)
            trend = np.linspace(-slope, slope, N, dtype=np.float32)
            y = y + trend

        # 3. Poisson Shot Noise + Gaussian Read Noise
        if np.random.rand() > 0.5:
            # Poisson shot noise: variance proportional to signal intensity
            y_pos = np.maximum(y, 0.0)
            counts = y_pos * self.poisson_peak
            noisy_counts = np.random.poisson(counts).astype(np.float32)
            y_poisson = noisy_counts / self.poisson_peak

            # Add zero-mean detector read noise
            read_noise = np.random.normal(0, self.noise_std, size=N).astype(np.float32)
            y = y_poisson + read_noise

        # 4. Multiplicative Intensity Scale Variation (laser power fluctuation)
        if np.random.rand() > 0.5:
            scale = np.random.uniform(self.scale_range[0], self.scale_range[1])
            y = y * scale

        # Re-normalize to [0, 1]
        y = np.clip(y, 0.0, None)
        y_max = np.max(y)
        if y_max > 1e-8:
            y = y / y_max

        return y.astype(np.float32)


class RamanDataset(Dataset):
    """PyTorch Dataset for Raman spectra with optional physics augmentation."""
    def __init__(self, X: np.ndarray, y: np.ndarray, augmentor: PhysicsSpectralAugmentor = None):
        self.X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)  # (N, 1, 1392)
        self.y = torch.tensor(y, dtype=torch.long)
        self.augmentor = augmentor

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        spectrum = self.X[idx].squeeze(0).numpy()
        if self.augmentor is not None:
            spectrum = self.augmentor(spectrum)

        tensor_x = torch.tensor(spectrum, dtype=torch.float32).unsqueeze(0)
        tensor_y = self.y[idx]
        return tensor_x, tensor_y


def get_dataloaders(batch_size: int = 32, augment: bool = True):
    """Returns training and held-out test DataLoaders."""
    train_data = load_preprocessed_dataset("train")
    test_data = load_preprocessed_dataset("test")

    augmentor = PhysicsSpectralAugmentor() if augment else None
    train_ds = RamanDataset(train_data["spectra"], train_data["labels"], augmentor=augmentor)
    test_ds = RamanDataset(test_data["spectra"], test_data["labels"], augmentor=None)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader
