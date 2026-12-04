"""Validation-loss checkpointing used by the research notebooks."""

import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


class EarlyStopping:
    """Track validation loss and save improved weights to <name>_checkpoint.pt."""

    def __init__(self, name, patience=7, verbose=False, delta=0):
        if patience < 1 or delta < 0:
            raise ValueError("patience must be positive and delta must be nonnegative")
        self.name = name
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = math.inf
        self.delta = delta

    def __call__(self, val_loss, model):
        val_loss = float(val_loss)
        if not math.isfinite(val_loss):
            raise ValueError("Validation loss must be finite")
        score = -val_loss
        if self.best_score is None or score >= self.best_score + self.delta:
            self.save_checkpoint(val_loss, model)
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True

    def save_checkpoint(self, val_loss, model):
        path = Path(f"{self.name}_checkpoint.pt")
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temp = Path(handle.name)
        try:
            torch.save(model.state_dict(), temp)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
        if self.verbose:
            print(f"Validation loss decreased from {self.val_loss_min:.6f} to {val_loss:.6f}")
        self.val_loss_min = val_loss
