"""
Production Training & Export Script for Tiny 1D-CNN.
Trains on all 849 preprocessed spectra from data/processed/train_preprocessed.npz
with physics-grounded spectral data augmentation.
Evaluates on the held-out test set (150 spectra).
Exports the trained model to:
1. PyTorch checkpoint: models/tiny_raman_cnn.pt
2. ONNX graph: models/tiny_raman_cnn.onnx
"""

import os
import sys
import copy
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.model import TinyRamanCNN, count_parameters
from src.dataset import RamanDataset, PhysicsSpectralAugmentor

DATA_PROC = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def train_production_cnn(
    epochs: int = 50,
    batch_size: int = 32,
    lr: float = 0.001,
    seed: int = 42
):
    # Deterministic seeding
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load datasets
    train_npz = os.path.join(DATA_PROC, "train_preprocessed.npz")
    test_npz = os.path.join(DATA_PROC, "test_preprocessed.npz")

    train_data = np.load(train_npz)
    test_data = np.load(test_npz)

    X_train, y_train = train_data["spectra"], train_data["labels"]
    X_test, y_test = test_data["spectra"], test_data["labels"]
    classes = train_data["classes"]

    num_classes = len(classes)
    in_features = X_train.shape[1]

    print("=" * 80)
    print("TRAINING PRODUCTION TINY 1D-CNN FOR EMBEDDED DEPLOYMENT")
    print(f"Device: {device} | Architecture: TinyRamanCNN ({in_features} -> {num_classes})")
    print(f"Training Samples: {len(X_train)} | Held-Out Test Samples: {len(X_test)}")
    print(f"Augmentation: Sub-bin continuous drift (+-3 cm^-1), Poisson shot noise, Baseline tilt")
    print("=" * 80)

    train_ds = RamanDataset(X_train, y_train, augmentor=PhysicsSpectralAugmentor())
    test_ds = RamanDataset(X_test, y_test, augmentor=None)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = TinyRamanCNN(in_features=in_features, num_classes=num_classes).to(device)
    params = count_parameters(model)
    print(f"Trainable Parameters: {params:,} (INT8 size: {params / 1024:.2f} KB)")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    best_loss = float("inf")
    best_state = None

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(by)

        avg_loss = total_loss / len(train_ds)

        # Checkpoint selection strictly based on training loss convergence (zero leakage from test set)
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_state = copy.deepcopy(model.state_dict())

        if epoch % 10 == 0 or epoch == epochs:
            print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {avg_loss:.4f}")

    total_time = time.time() - t0
    print("-" * 80)
    print(f"Training completed in {total_time:.1f}s. Final Convergence Loss: {best_loss:.4f}")

    # Restore best checkpoint
    if best_state is not None:
        model.load_state_dict(best_state)

    # Final post-training evaluation on held-out test set
    model.eval()
    preds, targets, top3_hits = [], [], 0
    with torch.no_grad():
        for bx, by in test_loader:
            bx = bx.to(device)
            logits = model(bx)
            top_pred = torch.argmax(logits, dim=1).cpu().numpy()
            preds.extend(top_pred)
            targets.extend(by.numpy())
            top3_preds = torch.topk(logits, k=3, dim=1).indices.cpu().numpy()
            for t, p3 in zip(by.numpy(), top3_preds):
                if t in p3:
                    top3_hits += 1
    test_acc = accuracy_score(targets, preds) * 100.0
    top3_acc = (top3_hits / len(targets)) * 100.0
    test_f1 = f1_score(targets, preds, average="macro", zero_division=0) * 100.0
    print(f"Final Held-Out Evaluation | Top-1: {test_acc:5.2f}% | Top-3: {top3_acc:5.2f}% | Macro F1: {test_f1:5.2f}%")

    # Save synchronized PyTorch checkpoints (.pt and .pth)
    pt_path = os.path.join(MODELS_DIR, "tiny_raman_cnn.pt")
    torch.save(model.state_dict(), pt_path)
    pth_path = os.path.join(MODELS_DIR, "tiny_raman_cnn.pth")
    torch.save({
        "state_dict": model.state_dict(),
        "num_classes": num_classes,
        "classes": list(classes),
        "class_to_idx": {str(c): i for i, c in enumerate(classes)},
    }, pth_path)
    print(f"[SAVED] PyTorch Checkpoints -> {pt_path} & {pth_path}")

    # Export to ONNX
    onnx_path = os.path.join(MODELS_DIR, "tiny_raman_cnn.onnx")
    model.eval().to("cpu")
    dummy_input = torch.randn(1, 1, in_features, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=14,
        dynamo=False,
        do_constant_folding=True,
        input_names=["raman_spectrum"],
        output_names=["class_logits"],
        dynamic_axes={"raman_spectrum": {0: "batch_size"}, "class_logits": {0: "batch_size"}}
    )
    print(f"[SAVED] ONNX Graph -> {onnx_path} ({os.path.getsize(onnx_path):,} bytes)")
    print("=" * 80)


if __name__ == "__main__":
    train_production_cnn()
