"""
Utility helpers for the NTC-Zeek pipeline: logging, file I/O, configuration.
"""

import json
import logging
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logger(name: str = "zeeknlp", level: int = logging.INFO) -> logging.Logger:
    """Create a logger with a consistent format."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        logger.addHandler(handler)
        logger.setLevel(level)
    return logger


log = setup_logger()


# ---------------------------------------------------------------------------
# File I/O helpers
# ---------------------------------------------------------------------------

def ensure_dir(path: Path | str) -> Path:
    """Ensure a directory exists, creating it if necessary."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_pickle(obj: Any, path: Path | str) -> None:
    """Save an object to disk via pickle."""
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: Path | str) -> Any:
    """Load a pickled object from disk."""
    with open(path, "rb") as f:
        return pickle.load(f)


def save_json(obj: Any, path: Path | str) -> None:
    """Save an object as JSON."""
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path: Path | str) -> Any:
    """Load a JSON file."""
    with open(path) as f:
        return json.load(f)


def save_npy(array: np.ndarray, path: Path | str) -> None:
    """Save a numpy array in .npy format."""
    np.save(path, array)


def load_npy(path: Path | str) -> np.ndarray:
    """Load a numpy array from .npy format."""
    return np.load(path)
