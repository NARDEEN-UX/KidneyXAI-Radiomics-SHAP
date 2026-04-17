"""
data_loader.py
--------------
Loads CT kidney images from a directory organised as:

    root/
        Normal/  *.jpg | *.png | *.jpeg
        Cyst/    ...
        Stone/   ...
        Tumor/   ...

Provides stratified train/validation/test splits and a lightweight
in-memory cache so that images are not re-read during experiments.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Canonical class ordering used throughout the project
CLASS_NAMES: List[str] = ["Normal", "Cyst", "Stone", "Tumor"]
CLASS_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS: Dict[int, str] = {idx: name for name, idx in CLASS_TO_IDX.items()}

_SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class KidneyDataLoader:
    """Load and split a kidney CT image dataset.

    Parameters
    ----------
    data_dir : str or Path
        Root directory that contains one sub-folder per class
        (Normal, Cyst, Stone, Tumor).
    img_size : tuple of int, optional
        (height, width) to resize every image to. Defaults to (224, 224).
    grayscale : bool, optional
        If *True* (default) images are loaded in grayscale; otherwise RGB.
    val_size : float, optional
        Fraction of the training set held out for validation (default 0.15).
    test_size : float, optional
        Fraction of the full dataset held out for testing (default 0.20).
    random_state : int, optional
        Random seed for reproducibility (default 42).
    max_per_class : int or None, optional
        Cap the number of images per class.  Useful for quick experiments.
    """

    def __init__(
        self,
        data_dir: str | Path,
        img_size: Tuple[int, int] = (224, 224),
        grayscale: bool = True,
        val_size: float = 0.15,
        test_size: float = 0.20,
        random_state: int = 42,
        max_per_class: Optional[int] = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.img_size = img_size
        self.grayscale = grayscale
        self.val_size = val_size
        self.test_size = test_size
        self.random_state = random_state
        self.max_per_class = max_per_class

        self._image_cache: Dict[str, np.ndarray] = {}
        self._file_records: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def scan(self) -> pd.DataFrame:
        """Scan *data_dir* and return a DataFrame of (filepath, label, split).

        Returns
        -------
        pd.DataFrame
            Columns: ``filepath``, ``label`` (int), ``class_name`` (str),
            ``split`` (train | val | test).
        """
        if self._file_records is not None:
            return self._file_records

        records: List[Dict] = []
        for class_name in CLASS_NAMES:
            class_dir = self.data_dir / class_name
            if not class_dir.is_dir():
                continue
            paths = sorted(
                p
                for p in class_dir.iterdir()
                if p.suffix.lower() in _SUPPORTED_EXTENSIONS
            )
            if self.max_per_class is not None:
                rng = random.Random(self.random_state)
                paths = rng.sample(paths, min(self.max_per_class, len(paths)))
            for p in paths:
                records.append(
                    {
                        "filepath": str(p),
                        "label": CLASS_TO_IDX[class_name],
                        "class_name": class_name,
                    }
                )

        df = pd.DataFrame(records)
        if df.empty:
            raise FileNotFoundError(
                f"No images found under '{self.data_dir}'. "
                "Expected sub-directories: Normal, Cyst, Stone, Tumor."
            )

        df = self._assign_splits(df)
        self._file_records = df
        return df

    def load_image(self, filepath: str) -> np.ndarray:
        """Load a single image, applying resize and colour conversion.

        Results are cached in memory to avoid redundant disk reads.

        Parameters
        ----------
        filepath : str
            Absolute path to the image file.

        Returns
        -------
        np.ndarray
            Array of shape ``(H, W)`` for grayscale or ``(H, W, 3)`` for RGB.
        """
        if filepath in self._image_cache:
            return self._image_cache[filepath]

        flag = cv2.IMREAD_GRAYSCALE if self.grayscale else cv2.IMREAD_COLOR
        img = cv2.imread(filepath, flag)
        if img is None:
            raise IOError(f"Could not read image: {filepath}")
        img = cv2.resize(img, (self.img_size[1], self.img_size[0]))
        if not self.grayscale:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self._image_cache[filepath] = img
        return img

    def load_split(
        self, split: str
    ) -> Tuple[List[np.ndarray], np.ndarray, List[str]]:
        """Load all images for a given split.

        Parameters
        ----------
        split : str
            One of ``'train'``, ``'val'``, or ``'test'``.

        Returns
        -------
        images : list of np.ndarray
        labels : np.ndarray of int, shape (n,)
        filepaths : list of str
        """
        df = self.scan()
        subset = df[df["split"] == split]
        images = [self.load_image(fp) for fp in subset["filepath"]]
        labels = subset["label"].to_numpy()
        filepaths = subset["filepath"].tolist()
        return images, labels, filepaths

    def get_class_distribution(self) -> pd.DataFrame:
        """Return per-split class counts as a DataFrame."""
        df = self.scan()
        return (
            df.groupby(["split", "class_name"])
            .size()
            .rename("count")
            .reset_index()
        )

    def clear_cache(self) -> None:
        """Release cached images from memory."""
        self._image_cache.clear()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _assign_splits(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["split"] = "train"

        train_val_idx, test_idx = train_test_split(
            df.index,
            test_size=self.test_size,
            stratify=df["label"],
            random_state=self.random_state,
        )
        df.loc[test_idx, "split"] = "test"

        val_fraction = self.val_size / (1.0 - self.test_size)
        train_idx, val_idx = train_test_split(
            train_val_idx,
            test_size=val_fraction,
            stratify=df.loc[train_val_idx, "label"],
            random_state=self.random_state,
        )
        df.loc[val_idx, "split"] = "val"
        df.loc[train_idx, "split"] = "train"
        return df
