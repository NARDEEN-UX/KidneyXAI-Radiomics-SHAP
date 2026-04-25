import cv2
import numpy as np


def apply_otsu_binarization(image_array):
    """
    Applies Otsu's Binarization to separate body tissue from the CT background.

    Otsu's method automatically determines the optimal global intensity threshold
    by minimizing the intra-class variance between two pixel classes: background
    (air/scanner table) and foreground (body tissue). This is preferred over a
    manually set threshold because CT scanner gain and JPG compression can shift
    the absolute pixel values between acquisitions.



    Parameters:
    -----------
    image_array : np.ndarray
        The input grayscale image array (8-bit, uint8, shape: HxW).
        Must already be denoised (e.g., after Median Filter + CLAHE).

    Returns:
    --------
    binary_mask : np.ndarray
        A binary body mask (uint8, shape: HxW) where:
        - 255 = body tissue (foreground)
        -   0 = CT background (air / scanner table)
    otsu_threshold : float
        The threshold value automatically chosen by Otsu's algorithm.
        Useful for logging and quality-control validation.

    """
    if len(image_array.shape) != 2:
        raise ValueError(
            "Input image must be a 2D grayscale array (HxW). "
            f"Got shape: {image_array.shape}"
        )

    otsu_threshold, binary_mask = cv2.threshold(
        image_array,
        0,           # Initial threshold value (ignored when using THRESH_OTSU)
        255,         # Maximum pixel value assigned to foreground
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return binary_mask, otsu_threshold