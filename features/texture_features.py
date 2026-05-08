"""
texture_features.py
-------------------
Texture feature extraction module — kidney CT classification pipeline.

Responsibilities : Features 15, 16, 17
Input contract   : 2D numpy array of preprocessed uint8 values (0 – levels-1)
Output contract  : float per feature

Public functions
----------------
    glcm_entropy(patch, levels)   -> float   # Feature 15
    glcm_contrast(patch, levels)  -> float   # Feature 16
    glrlm_sre(patch, levels)      -> float   # Feature 17

All functions expect the patch to already be rescaled (HU clipping + quantization
handled upstream by the preprocessing module).
"""

import numpy as np
from skimage.feature import graycomatrix, graycoprops

# Angles used for all GLCM / GLRLM computations (rotation invariant)
_ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]


# ── Feature 15 ────────────────────────────────────────────────────────────────

def glcm_entropy(patch: np.ndarray, levels: int = 64) -> float:
    """
    Compute GLCM Entropy — measures texture randomness / disorder.

    High value → heterogeneous texture (tumor)
    Low  value → uniform, predictable texture (normal / cyst)

    Parameters
    ----------
    patch  : 2D uint8 numpy array, values in [0, levels-1]
    levels : number of gray levels used during preprocessing (default 64)

    Returns
    -------
    entropy : float
    """
    glcm = graycomatrix(
        patch,
        distances=[1],
        angles=_ANGLES,
        levels=levels,
        symmetric=True,
        normed=True
    )

    eps = 1e-10
    entropy_per_angle = [
        -np.sum(glcm[:, :, 0, a] * np.log2(glcm[:, :, 0, a] + eps))
        for a in range(len(_ANGLES))
    ]
    return float(np.mean(entropy_per_angle))


# ── Feature 16 ────────────────────────────────────────────────────────────────

def glcm_contrast(patch: np.ndarray, levels: int = 64) -> float:
    """
    Compute GLCM Contrast — measures local intensity variation between neighbors.

    High value → sharp edges / abrupt intensity jumps (tumor, stone)
    Low  value → smooth gradients (normal, cyst)

    Parameters
    ----------
    patch  : 2D uint8 numpy array, values in [0, levels-1]
    levels : number of gray levels used during preprocessing (default 64)

    Returns
    -------
    contrast : float
    """
    glcm = graycomatrix(
        patch,
        distances=[1],
        angles=_ANGLES,
        levels=levels,
        symmetric=True,
        normed=True
    )
    return float(graycoprops(glcm, 'contrast').mean())


# ── Feature 17 ────────────────────────────────────────────────────────────────

def glrlm_sre(patch: np.ndarray, levels: int = 64) -> float:
    """
    Compute GLRLM Short Run Emphasis (SRE) — emphasizes short, irregular runs.

    High value → fine, coarse texture (tumor)
    Low  value → long uniform runs, smooth tissue (normal)

    Parameters
    ----------
    patch  : 2D uint8 numpy array, values in [0, levels-1]
    levels : number of gray levels used during preprocessing (default 64)

    Returns
    -------
    sre : float
    """
    sre_per_angle = [
        _sre_single_angle(patch, levels, angle)
        for angle in _ANGLES
    ]
    return float(np.mean(sre_per_angle))


# ── Internal helpers ──────────────────────────────────────────────────────────

def _sre_single_angle(patch: np.ndarray, levels: int, angle: float) -> float:
    """Build GLRLM for one direction and return its SRE value."""
    rows, cols = patch.shape
    max_run = max(rows, cols)
    rlm = np.zeros((levels, max_run), dtype=np.int32)

    for line in _iter_lines(patch, angle):
        i = 0
        while i < len(line):
            val = int(line[i])
            run_len = 1
            while i + run_len < len(line) and line[i + run_len] == val:
                run_len += 1
            rlm[val, run_len - 1] += 1
            i += run_len

    j_weights = 1.0 / (np.arange(1, max_run + 1) ** 2)
    numerator   = np.sum(rlm * j_weights[np.newaxis, :])
    denominator = np.sum(rlm)

    return numerator / denominator if denominator > 0 else 0.0


def _iter_lines(patch: np.ndarray, angle: float):
    """Yield 1-D pixel lines from patch in the given direction."""
    rows, cols = patch.shape
    if np.isclose(angle, 0.0):
        return (patch[r, :] for r in range(rows))
    elif np.isclose(angle, np.pi / 2):
        return (patch[:, c] for c in range(cols))
    elif np.isclose(angle, np.pi / 4):
        return (np.diag(patch, k) for k in range(-(rows - 1), cols))
    else:
        flipped = np.fliplr(patch)
        return (np.diag(flipped, k) for k in range(-(rows - 1), cols))
