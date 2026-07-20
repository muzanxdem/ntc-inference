"""
PyTorch GPU-accelerated CNN for 1D tabular features.

Usage:
    from zeeknlp.cnn_torch import CNNTorch

    model = CNNTorch(input_dim=24, num_classes=15)
    model.train(X_train, y_train, X_val, y_val, epochs=100)
    preds = model.predict(X_test)
    model.save("model.pt")
    model = CNNTorch.load("model.pt")
"""

from __future__ import annotations

import json
import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from zeeknlp.utils import log


# ======================================================================
# PyTorch module
# ======================================================================

class _CNNModule(nn.Module):
    """Internal nn.Module: 1D CNN for tabular/sequence data."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        dropout_prob: float = 0.0,
    ) -> None:
        super().__init__()
        
        self.conv_net = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(64),
            nn.MaxPool1d(kernel_size=2),
            
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(128),
            nn.AdaptiveMaxPool1d(1),  # Output will be (batch, 128, 1)
            nn.Flatten()
        )
        
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_prob) if dropout_prob > 0 else nn.Identity(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x is (batch, features)
        x = x.unsqueeze(1)  # (batch, 1, features)
        x = self.conv_net(x)
        return self.classifier(x)


# ======================================================================
# Training helper
# ======================================================================

def _count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


# ======================================================================
# Main class
# ======================================================================

class CNNTorch:
    """
    GPU-accelerated 1D CNN classifier.

    Parameters
    ----------
    input_dim : int
    num_classes : int
    dropout_prob : float
    l2_reg : float
        Weight decay coefficient (passed to optimizer).
    device : str or None
        "cuda", "cuda:0", "cpu", or None for auto-detect.
    seed : int or None
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        dropout_prob: float = 0.0,
        l2_reg: float = 0.0,
        device: str | None = None,
        seed: Optional[int] = None,
    ) -> None:
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)

        self.input_dim = input_dim
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob
        self.l2_reg = l2_reg

        # Auto-detect device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Build module and move to device
        self.module = _CNNModule(input_dim, num_classes, dropout_prob)
        self.module.to(self.device)

        # Optional class weights
        self.class_weights: torch.Tensor | None = None

        # Training history
        self.train_losses: list[float] = []
        self.val_losses: list[float] = []
        self.train_accs: list[float] = []
        self.val_accs: list[float] = []

        log.info(
            "CNN (torch) architecture: 1D Conv → %d params  [%s]",
            _count_params(self.module),
            self.device,
        )

    # ------------------------------------------------------------------
    # Class weights 
    # ------------------------------------------------------------------

    @staticmethod
    def compute_class_weights(y: np.ndarray, cap: float = 20.0) -> np.ndarray:
        counts = np.bincount(y)
        num_classes = len(counts)
        total = len(y)
        weights = total / (num_classes * counts)
        weights = np.minimum(weights, cap)
        return weights.astype(np.float32)

    def _set_class_weights(self, weights: np.ndarray | None) -> None:
        if weights is not None:
            self.class_weights = torch.from_numpy(weights).float().to(self.device)
        else:
            self.class_weights = None

    # ------------------------------------------------------------------
    # Forward / Predict
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict(self, X: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        self.module.eval()
        preds = []
        for i in range(0, len(X), batch_size):
            x = torch.from_numpy(X[i:i+batch_size]).float().to(self.device)
            logits = self.module(x)
            preds.append(logits.argmax(dim=1).cpu().numpy())
        return np.concatenate(preds)

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        self.module.eval()
        probs = []
        for i in range(0, len(X), batch_size):
            x = torch.from_numpy(X[i:i+batch_size]).float().to(self.device)
            logits = self.module(x)
            probs.append(F.softmax(logits, dim=1).cpu().numpy())
        return np.concatenate(probs)

    @torch.no_grad()
    def accuracy(self, X: np.ndarray, y: np.ndarray, batch_size: int = 1024) -> float:
        preds = self.predict(X, batch_size=batch_size)
        return (preds == y).mean()

    @torch.no_grad()
    def compute_loss(self, X: np.ndarray, y: np.ndarray, batch_size: int = 1024) -> float:
        self.module.eval()
        total_loss = 0.0
        total_weight = 0.0
        for i in range(0, len(X), batch_size):
            x = torch.from_numpy(X[i:i+batch_size]).float().to(self.device)
            y_t = torch.from_numpy(y[i:i+batch_size]).long().to(self.device)
            logits = self.module(x)
            loss_per_sample = F.cross_entropy(logits, y_t, weight=self.class_weights, reduction="none")
            if self.class_weights is not None:
                sample_w = self.class_weights[y_t]
                total_loss += loss_per_sample.sum().item()
                total_weight += sample_w.sum().item()
            else:
                total_loss += loss_per_sample.sum().item()
                total_weight += len(x)
        return total_loss / total_weight if total_weight > 0 else 0.0

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def train(  # noqa: PLR0913
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        epochs: int = 100,
        batch_size: int = 256,
        learning_rate: float = 0.001,
        momentum: float = 0.9,
        lr_decay: float = 0.0,
        early_stopping_patience: int = 0,
        class_weights: np.ndarray | None = None,
        verbose: bool = True,
    ) -> None:
        self._set_class_weights(class_weights)

        train_ds = TensorDataset(
            torch.from_numpy(X_train).float(),
            torch.from_numpy(y_train).long(),
        )
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            pin_memory=(self.device.type == "cuda"), num_workers=0,
        )

        optimizer = torch.optim.SGD(
            self.module.parameters(),
            lr=learning_rate,
            momentum=momentum,
            weight_decay=self.l2_reg * 2,
        )
        scheduler = (
            torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=1.0 - lr_decay)
            if lr_decay > 0
            else None
        )

        best_val_loss = float("inf")
        patience_counter = 0
        best_state: dict | None = None

        for epoch in range(epochs):
            self.module.train()
            epoch_loss = 0.0
            epoch_acc = 0.0
            num_batches = 0

            for xb, yb in train_loader:
                xb = xb.to(self.device, non_blocking=True)
                yb = yb.to(self.device, non_blocking=True)

                optimizer.zero_grad()
                logits = self.module(xb)
                
                loss_per_sample = F.cross_entropy(logits, yb, weight=self.class_weights, reduction="none")
                if self.class_weights is not None:
                    sample_w = self.class_weights[yb]
                    loss = loss_per_sample.sum() / sample_w.sum()
                else:
                    loss = loss_per_sample.mean()
                loss.backward()

                torch.nn.utils.clip_grad_norm_(self.module.parameters(), 5.0)
                optimizer.step()

                epoch_loss += float(loss.item())
                epoch_acc += (logits.argmax(dim=1) == yb).float().mean().item()
                num_batches += 1

            epoch_loss /= num_batches
            epoch_acc /= num_batches
            self.train_losses.append(epoch_loss)
            self.train_accs.append(epoch_acc)

            val_loss = None
            val_acc = None
            if X_val is not None and y_val is not None:
                val_loss = self.compute_loss(X_val, y_val)
                val_acc = self.accuracy(X_val, y_val)
                self.val_losses.append(val_loss)
                self.val_accs.append(val_acc)

            if scheduler is not None:
                scheduler.step()

            current_lr = optimizer.param_groups[0]["lr"]
            if verbose:
                val_str = ""
                if val_loss is not None:
                    val_str = f"  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}"
                log.info(
                    "epoch %3d/%d  lr=%.6f  loss=%.4f  acc=%.4f%s",
                    epoch + 1, epochs, current_lr, epoch_loss, epoch_acc, val_str,
                )

            import wandb
            if wandb.run is not None:
                wandb.log({
                    "epoch": epoch + 1,
                    "train_loss": epoch_loss,
                    "train_acc": epoch_acc,
                    "val_loss": val_loss if val_loss is not None else 0.0,
                    "val_acc": val_acc if val_acc is not None else 0.0,
                    "lr": current_lr,
                })

            if early_stopping_patience > 0 and val_loss is not None:
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_state = {k: v.cpu().clone() for k, v in self.module.state_dict().items()}
                else:
                    patience_counter += 1
                    if patience_counter >= early_stopping_patience:
                        log.info(
                            "Early stopping after %d epochs (best val_loss=%.4f)",
                            epoch + 1, best_val_loss,
                        )
                        break

        if best_state is not None:
            self.module.load_state_dict(best_state)
            log.info("Restored best weights (val_loss=%.4f)", best_val_loss)

    # ------------------------------------------------------------------
    # Save / Load
    # ------------------------------------------------------------------

    def save(self, filepath: str) -> None:
        metadata = {
            "input_dim": self.input_dim,
            "num_classes": self.num_classes,
            "dropout_prob": self.dropout_prob,
            "l2_reg": self.l2_reg,
        }
        torch.save(
            {
                "state_dict": self.module.state_dict(),
                "metadata": metadata,
                "train_losses": self.train_losses,
                "val_losses": self.val_losses,
                "train_accs": self.train_accs,
                "val_accs": self.val_accs,
            },
            filepath,
        )
        log.info("Model saved to %s", filepath)

    @classmethod
    def load(cls, filepath: str, device: str | None = None) -> "CNNTorch":
        checkpoint = torch.load(filepath, map_location="cpu", weights_only=False)
        meta = checkpoint["metadata"]

        model = cls(
            input_dim=meta["input_dim"],
            num_classes=meta["num_classes"],
            dropout_prob=meta.get("dropout_prob", 0.0),
            l2_reg=meta.get("l2_reg", 0.0),
            device=device,
        )
        model.module.load_state_dict(checkpoint["state_dict"])
        model.module.to(model.device)
        model.train_losses = checkpoint.get("train_losses", [])
        model.val_losses = checkpoint.get("val_losses", [])
        model.train_accs = checkpoint.get("train_accs", [])
        model.val_accs = checkpoint.get("val_accs", [])
        log.info("Model loaded from %s → %s", filepath, model.device)
        return model
