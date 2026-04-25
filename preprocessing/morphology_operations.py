import cv2
import numpy as np


def apply_morphological_closing(binary_mask, kernel_size=5):
    """
    Applies Morphological Closing to fill internal holes in the binary body mask.

    Closing is a dilation followed by an erosion using the same structuring element.
    It seals small dark gaps (holes) inside bright foreground regions without
    significantly changing the outer boundary of the tissue.

    Kernel Choice — 5x5 Elliptical (Disk) Kernel:
    -----------------------------------------------
    A disk (ellipse) kernel is rotationally symmetric, which is critical for
    anatomical structures that are roughly circular or oval in cross-section.
    A square kernel introduces artificial corners and produces blocky results
    on curved tissue boundaries.


    Parameters:
    -----------
    binary_mask : np.ndarray
        The binary body mask (uint8, shape: HxW) output from Otsu's binarization.
        Expected values: 0 (background) or 255 (foreground).
    kernel_size : int
        The side length of the square bounding box for the elliptical kernel.
        Default is 5 (5x5 disk). Must be a positive odd integer.

    Returns:
    --------
    np.ndarray
        The morphologically closed binary mask (uint8, shape: HxW) with
        internal holes filled.


    """
    if len(binary_mask.shape) != 2:
        raise ValueError(
            "Input binary_mask must be a 2D array (HxW). "
            f"Got shape: {binary_mask.shape}"
        )
    if kernel_size % 2 == 0:
        raise ValueError(
            f"kernel_size must be a positive odd integer. Got: {kernel_size}"
        )

    disk_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size)
    )

    closed_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, disk_kernel)

    return closed_mask


def apply_morphological_opening(binary_mask, kernel_size=5, iterations=1):
    """
    Applies iterative Morphological Opening to break thin tissue bridges in the mask.

    Opening is an erosion followed by a dilation. Repeated (iterative) application
    progressively erodes thin pixel-wide connections, severing bridges between
    anatomically distinct structures, while leaving larger compact regions
    (like the kidney body) largely intact.


    The function breaks these bridges pixel-by-pixel over multiple passes:
      - Axial view (2 iterations):   Bridges appear thicker in cross-section and
                                      require more aggressive removal.
      - Coronal view (1 iteration):  The kidney is more spatially separated from
                                      the liver/spleen in the frontal plane, so
                                      a single pass is sufficient.

    Parameters:
    -----------
    binary_mask : np.ndarray
        The binary body mask (uint8, shape: HxW), ideally after Closing.
        Expected values: 0 (background) or 255 (foreground).
    kernel_size : int
        The side length of the square bounding box for the elliptical structuring
        element. Default is 5 (5x5 disk). Must be a positive odd integer.
    iterations : int
        Number of times the Opening operation is applied sequentially.
        - Use 2 for Axial views (thicker tissue bridges in cross-section).
        - Use 1 for Coronal views (thinner bridges in the frontal plane).

    Returns:
    --------
    np.ndarray
        The morphologically opened binary mask (uint8, shape: HxW) with
        tissue bridges removed.


    """
    if len(binary_mask.shape) != 2:
        raise ValueError(
            "Input binary_mask must be a 2D array (HxW). "
            f"Got shape: {binary_mask.shape}"
        )
    if kernel_size % 2 == 0:
        raise ValueError(
            f"kernel_size must be a positive odd integer. Got: {kernel_size}"
        )
    if iterations < 1:
        raise ValueError(
            f"iterations must be at least 1. Got: {iterations}"
        )

    disk_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size)
    )

    opened_mask = cv2.morphologyEx(
        binary_mask,
        cv2.MORPH_OPEN,
        disk_kernel,
        iterations=iterations
    )

    return opened_mask