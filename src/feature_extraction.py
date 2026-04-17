"""
feature_extraction.py
---------------------
Radiomic feature extraction from grayscale CT kidney images.

Feature groups implemented:
- First-order intensity statistics  (14 features)
- GLCM texture features             (20 features – 4 distances × 5 props)
- Shape / morphological features    (8 features)
- Histogram features                (16 features – 16 bins)

Total: 58 hand-crafted radiomic features per image.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import label as sk_label
from skimage.measure import regionprops


# ---------------------------------------------------------------------------
# Helper: build a binary foreground mask
# ---------------------------------------------------------------------------

def _foreground_mask(image: np.ndarray, threshold: Optional[int] = None) -> np.ndarray:
    """Return a binary mask separating foreground (tissue) from background.

    Uses Otsu-like thresholding when *threshold* is ``None``.
    """
    if threshold is None:
        flat = image.flatten()
        # Simple percentile-based threshold: exclude dark background pixels
        threshold = int(np.percentile(flat[flat > 0], 5)) if np.any(flat > 0) else 10
    return (image > threshold).astype(np.uint8)


# ---------------------------------------------------------------------------
# Feature groups
# ---------------------------------------------------------------------------

def _first_order_features(image: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    """Compute 14 first-order intensity statistics."""
    pixels = image[mask > 0].astype(float)
    if pixels.size == 0:
        pixels = image.flatten().astype(float)

    mean = float(np.mean(pixels))
    std = float(np.std(pixels))
    features: Dict[str, float] = {
        "fo_mean": mean,
        "fo_median": float(np.median(pixels)),
        "fo_min": float(np.min(pixels)),
        "fo_max": float(np.max(pixels)),
        "fo_range": float(np.max(pixels) - np.min(pixels)),
        "fo_std": std,
        "fo_variance": float(np.var(pixels)),
        "fo_skewness": float(scipy_stats.skew(pixels)),
        "fo_kurtosis": float(scipy_stats.kurtosis(pixels)),
        "fo_energy": float(np.sum(pixels**2)),
        "fo_entropy": float(scipy_stats.entropy(np.histogram(pixels, bins=256)[0] + 1e-12)),
        "fo_rms": float(np.sqrt(np.mean(pixels**2))),
        "fo_iqr": float(np.percentile(pixels, 75) - np.percentile(pixels, 25)),
        "fo_mean_abs_dev": float(np.mean(np.abs(pixels - mean))),
    }
    return features


def _glcm_features(image: np.ndarray) -> Dict[str, float]:
    """Compute 20 GLCM texture features at distances 1, 2, 3, 4."""
    # Quantise to 32 grey levels for GLCM efficiency
    img_q = (image / 8).astype(np.uint8).clip(0, 31)
    distances = [1, 2, 3, 4]
    angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    glcm = graycomatrix(
        img_q,
        distances=distances,
        angles=angles,
        levels=32,
        symmetric=True,
        normed=True,
    )
    props = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]
    features: Dict[str, float] = {}
    for prop in props:
        values = graycoprops(glcm, prop)  # shape (len(distances), len(angles))
        for d_idx, dist in enumerate(distances):
            features[f"glcm_{prop}_d{dist}"] = float(np.mean(values[d_idx]))
    return features


def _shape_features(image: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    """Compute 8 shape / morphological features from the foreground mask."""
    labeled = sk_label(mask)
    regions = regionprops(labeled, intensity_image=image)

    if not regions:
        # Return zeros when no region is detected
        return {
            "shape_area": 0.0,
            "shape_perimeter": 0.0,
            "shape_circularity": 0.0,
            "shape_extent": 0.0,
            "shape_solidity": 0.0,
            "shape_eccentricity": 0.0,
            "shape_aspect_ratio": 1.0,
            "shape_convex_area": 0.0,
        }

    # Select the largest connected region
    region = max(regions, key=lambda r: r.area)
    area = float(region.area)
    perimeter = float(region.perimeter) if region.perimeter > 0 else 1e-6
    circularity = (4.0 * np.pi * area) / (perimeter**2)
    minor_ax = region.axis_minor_length if region.axis_minor_length > 0 else 1e-6
    aspect_ratio = region.axis_major_length / minor_ax

    return {
        "shape_area": area,
        "shape_perimeter": perimeter,
        "shape_circularity": float(circularity),
        "shape_extent": float(region.extent),
        "shape_solidity": float(region.solidity),
        "shape_eccentricity": float(region.eccentricity),
        "shape_aspect_ratio": float(aspect_ratio),
        "shape_convex_area": float(region.area_convex),
    }


def _histogram_features(image: np.ndarray, n_bins: int = 16) -> Dict[str, float]:
    """Compute normalised histogram bin counts (16 features)."""
    counts, _ = np.histogram(image.flatten(), bins=n_bins, range=(0, 255))
    counts_norm = counts / (counts.sum() + 1e-12)
    return {f"hist_bin{i:02d}": float(v) for i, v in enumerate(counts_norm)}


# ---------------------------------------------------------------------------
# Main extractor class
# ---------------------------------------------------------------------------

class RadiomicFeatureExtractor:
    """Extract radiomic features from CT kidney images.

    Parameters
    ----------
    glcm_distances : list of int, optional
        Distances used when computing GLCM features.  Defaults to [1, 2, 3, 4].
    histogram_bins : int, optional
        Number of histogram bins.  Defaults to 16.
    foreground_threshold : int or None, optional
        Grey-level threshold to separate tissue from background.
        Pass *None* to use automatic percentile-based thresholding.
    """

    def __init__(
        self,
        histogram_bins: int = 16,
        foreground_threshold: Optional[int] = None,
    ) -> None:
        self.histogram_bins = histogram_bins
        self.foreground_threshold = foreground_threshold

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self, image: np.ndarray) -> Dict[str, float]:
        """Extract all radiomic features from a single 2-D grayscale image.

        Parameters
        ----------
        image : np.ndarray
            Grayscale image array of shape (H, W) with pixel values in [0, 255].

        Returns
        -------
        dict
            Feature name → feature value.
        """
        if image.ndim != 2:
            raise ValueError(
                f"Expected a 2-D grayscale image, got shape {image.shape}."
            )

        mask = _foreground_mask(image, self.foreground_threshold)
        features: Dict[str, float] = {}
        features.update(_first_order_features(image, mask))
        features.update(_glcm_features(image))
        features.update(_shape_features(image, mask))
        features.update(_histogram_features(image, self.histogram_bins))
        return features

    def extract_batch(
        self,
        images: List[np.ndarray],
        labels: Optional[np.ndarray] = None,
        filepaths: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Extract features for a batch of images.

        Parameters
        ----------
        images : list of np.ndarray
        labels : array-like of int, optional
            Class indices aligned with *images*.
        filepaths : list of str, optional
            Source file paths for provenance tracking.

        Returns
        -------
        pd.DataFrame
            One row per image; feature columns plus optional ``label`` and
            ``filepath`` columns.
        """
        rows = [self.extract(img) for img in images]
        df = pd.DataFrame(rows)
        if labels is not None:
            df.insert(0, "label", np.asarray(labels))
        if filepaths is not None:
            df.insert(0, "filepath", filepaths)
        return df

    @property
    def feature_names(self) -> List[str]:
        """Return the ordered list of feature names for a dummy 224×224 image."""
        dummy = np.zeros((224, 224), dtype=np.uint8)
        dummy[50:174, 50:174] = 128
        return list(self.extract(dummy).keys())
