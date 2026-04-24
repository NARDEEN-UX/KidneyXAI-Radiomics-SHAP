import cv2
import numpy as np

def apply_median_filter(image_array, kernel_size=3):
    """
    Applies a Median Filter to remove noise while preserving edges.
    
    Parameters:
    -----------
    image_array : np.ndarray
        The input grayscale image array (uint8).
    kernel_size : int
        The size of the square window (must be an odd integer, e.g., 3, 5, 7).
        
    Returns:
    --------
    np.ndarray
        The denoised grayscale image.
    """

    if kernel_size % 2 == 0:
        raise ValueError("Kernel size must be an odd integer (e.g., 3, 5, 7).")
    denoised_img = cv2.medianBlur(image_array, kernel_size)

    return denoised_img