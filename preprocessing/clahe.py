import cv2
import numpy as np

def apply_clahe(image_array, clip_limit=2.0, tile_grid_size=(8, 8)):
    """
    Applies Contrast Limited Adaptive Histogram Equalization (CLAHE) to a grayscale image.
    
    Parameters:
    -----------
    image_array : np.ndarray
        The input grayscale image array (8-bit, uint8).
    clip_limit : float
        Threshold for contrast limiting. Higher values increase contrast but may amplify noise.
    tile_grid_size : tuple
        Size of the grid for histogram equalization (e.g., (8, 8)).
        
    Returns:
    --------
    np.ndarray
        The contrast-enhanced grayscale image.
    """
    if len(image_array.shape) != 2:
        raise ValueError("Input image must be a 2D grayscale array.")

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    enhanced_img = clahe.apply(image_array)

    return enhanced_img