import cv2
import numpy as np

from thresholding import apply_otsu_binarization
from morphology_operations import apply_morphological_closing, apply_morphological_opening


# Mapping of view type to the number of Opening iterations prescribed by the pipeline.
# Axial cross-sections require 2 iterations because the kidney-liver and kidney-spleen
# tissue bridges appear thicker when the body is sliced horizontally. Coronal (frontal)
# slices show the kidney more spatially isolated from these organs, so 1 iteration suffices.
_OPENING_ITERATIONS = {
    "axial":   2,
    "coronal": 1,
}


def generate_body_mask(image_array, view_type, closing_kernel_size=5, opening_kernel_size=5):
    """
    Coordinates the full Anatomical Segmentation pipeline to produce a clean
    binary body mask from a preprocessed CT grayscale image.

    Pipeline Sequence:
    ------------------
    1. Otsu's Binarization  → Separates body tissue from CT background.
    2. Morphological Closing → Fills cystic holes inside the kidney mask.
    3. Morphological Opening → Breaks tissue bridges (view-aware iterations).

    View-Aware Logic:
    -----------------
    The number of Opening iterations adapts to the anatomical geometry of
    each scan orientation:

    - "axial"   → 2 iterations of Opening.
      In a horizontal cross-section, the kidney is adjacent to the liver (right)
      or spleen (left) and is often connected by relatively thick bridges of
      peritoneal fat. Two passes of erosion are required to reliably sever these.

    - "coronal" → 1 iteration of Opening.
      In a frontal view, the kidney appears as an elongated vertical oval and is
      more spatially separated from neighbouring organs. A single Opening pass
      is sufficient to clean up minor connections without eroding the kidney
      body itself.

    Parameters:
    -----------
    image_array : np.ndarray
        A preprocessed 8-bit grayscale image (uint8, shape: HxW).
        Expected to have already passed through Median Filter and CLAHE
        (Member 1's pipeline output).
    view_type : str
        The anatomical orientation of the CT scan. Must be one of:
        - "axial"   : Horizontal cross-sectional view.
        - "coronal" : Frontal (head-to-toe) view.
    closing_kernel_size : int
        Side length of the elliptical structuring element for Closing.
        Default is 5 (5x5 disk). Must be a positive odd integer.
    opening_kernel_size : int
        Side length of the elliptical structuring element for Opening.
        Default is 5 (5x5 disk). Must be a positive odd integer.

    Returns:
    --------
    binary_mask : np.ndarray
        The final clean binary body mask (uint8, shape: HxW) where:
        - 255 = retained body tissue (kidney, spine, liver, etc.)
        -   0 = CT background (air / scanner table)
        Ready to be passed to Step 3 (ROI Localization — Member 3).
    otsu_threshold : float
        The intensity threshold automatically chosen by Otsu's algorithm.
        Returned for logging and quality-control purposes.

    """
    view_type = view_type.lower().strip()
    if view_type not in _OPENING_ITERATIONS:
        raise ValueError(
            f"Invalid view_type '{view_type}'. Expected one of: "
            f"{list(_OPENING_ITERATIONS.keys())}"
        )

    if len(image_array.shape) != 2:
        raise ValueError(
            "image_array must be a 2D grayscale array (HxW). "
            f"Got shape: {image_array.shape}"
        )

    # --- Step 1: Otsu's Binarization ---
    # Automatically thresholds the image into body tissue vs. CT background.
    binary_mask, otsu_threshold = apply_otsu_binarization(image_array)

    # --- Step 2: Morphological Closing ---
    # Fills dark holes (e.g., renal cysts) inside the foreground tissue mask.
    # Uses a 5x5 disk kernel for rotationally symmetric, artifact-free filling.
    binary_mask = apply_morphological_closing(
        binary_mask,
        kernel_size=closing_kernel_size
    )

    # --- Step 3: View-Aware Morphological Opening ---
    # Breaks thin pixel bridges connecting the kidney to adjacent organs.
    # The iteration count is determined by the scan orientation.
    iterations = _OPENING_ITERATIONS[view_type]
    binary_mask = apply_morphological_opening(
        binary_mask,
        kernel_size=opening_kernel_size,
        iterations=iterations
    )

    return binary_mask, otsu_threshold