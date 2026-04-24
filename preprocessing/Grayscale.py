import cv2
import numpy as np

def convert_to_grayscale(image_array, conversion_code=cv2.COLOR_BGR2GRAY, output_dtype=np.uint8):
    """
    Standardizes a NumPy image array by converting it to single-channel grayscale.
    
    Parameters:
    -----------
    image_array : np.ndarray
        The input image array (expected shape: HxWxC or HxW).
    conversion_code : int
        The OpenCV color conversion code (e.g., cv2.COLOR_BGR2GRAY).
    output_dtype : np.dtype
        The desired numerical format (e.g., np.uint8 for 8-bit).
        
    Returns:
    --------
    np.ndarray
        The grayscale image array (shape: HxW).
    """

    if len(image_array.shape) == 2:
        return image_array.astype(output_dtype)
        
    gray_img = cv2.cvtColor(image_array, conversion_code)
    return gray_img.astype(output_dtype)