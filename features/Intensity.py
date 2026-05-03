"""
Intensity Features Extraction Module

Extracts the first 4 radiomics features from preprocessed kidney CT images:
  1. Mean Intensity
  2. Max Intensity
  3. Kurtosis
  4. Skewness

These features work with output from KidneyPreprocessor.py
(normalized float32 arrays, shape (128,128) or (128,256)).

Pipeline:
  - Input: grayscale image array (float32, normalized via z-score)
  - Output: dict with 4 intensity feature values
"""

import numpy as np
from scipy.stats import kurtosis, skew
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class IntensityFeatureExtractor:
    """
    Extracts intensity features from preprocessed kidney CT images.
    
    Attributes:
        None (stateless extractor)
    """
    
    def __init__(self):
        """Initialize the intensity feature extractor."""
        pass
    
    # =========================================================================
    # PRIVATE METHODS
    # =========================================================================
    
    def _validate_input(self, image_array, image_id=""):
        """
        Validate that the input image array is valid.
        
        Args:
            image_array (np.ndarray): Input image.
            image_id (str): For logging. Default "".
            
        Returns:
            bool: True if valid, False otherwise.
        """
        if image_array is None:
            logger.warning("[%s] Image array is None.", image_id)
            return False
        
        if not isinstance(image_array, np.ndarray):
            logger.warning("[%s] Image is not a numpy array.", image_id)
            return False
        
        if image_array.size == 0:
            logger.warning("[%s] Image array is empty.", image_id)
            return False
        
        if len(image_array.shape) not in [2, 3]:
            logger.warning("[%s] Image has unexpected shape: %s", image_id, image_array.shape)
            return False
        
        return True
    
    def _flatten_and_normalize_pixels(self, image_array):
        """
        Flatten image to 1D pixel array and convert to float64 for stability.
        
        Args:
            image_array (np.ndarray): Input image (any shape).
            
        Returns:
            np.ndarray: Flattened float64 pixel values.
        """
        pixels = image_array.flatten().astype(np.float64)
        return pixels
    
    # =========================================================================
    # PUBLIC METHODS
    # =========================================================================
    
    def extract_mean_intensity(self, image_array):
        """
        Extract Mean Intensity feature.
        
        **Clinical meaning:**
        Average brightness of all pixels in the ROI.
        Tells you the overall density of the tissue.
        
        Expected values per class:
          - Cyst   → Low mean   (dark fluid)
          - Normal → Medium mean (soft tissue)
          - Tumor  → Medium-high (solid, vascular)
          - Stone  → Very high   (calcium = bone density)
        
        Args:
            image_array (np.ndarray): Grayscale image (float or uint8).
            
        Returns:
            float: Mean intensity value, or None if invalid.
        """
        if not self._validate_input(image_array):
            return None
        
        pixels = self._flatten_and_normalize_pixels(image_array)
        mean_intensity = float(np.mean(pixels))
        
        return mean_intensity
    
    def extract_max_intensity(self, image_array):
        """
        Extract Max Intensity feature.
        
        **Clinical meaning:**
        The single brightest pixel in the ROI.
        Stones are identified by having one or a few extremely bright pixels.
        
        Why Max and not Mean for Stone?
        Because a stone might be 5 pixels in a 256×256 image. The mean of 65,536 
        pixels won't be affected much by 5 bright pixels. But Max will catch it.
        
        Args:
            image_array (np.ndarray): Grayscale image (float or uint8).
            
        Returns:
            float: Maximum intensity value, or None if invalid.
        """
        if not self._validate_input(image_array):
            return None
        
        pixels = self._flatten_and_normalize_pixels(image_array)
        max_intensity = float(np.max(pixels))
        
        return max_intensity
    
    def extract_kurtosis(self, image_array):
        """
        Extract Kurtosis feature.
        
        **Clinical meaning:**
        Measures how "peaked" or "sharp" the histogram of pixel values is.
        
        Kurtosis formula:
          kurtosis = mean((x - mean)^4) / std^4 - 3
        
        The "-3" makes normal distribution = 0
          Positive kurtosis = more peaked than normal (sharp peak)
          Negative kurtosis = flatter than normal (spread out)
        
        Expected values per class:
          - Cyst   → High positive  (all pixels same dark value, very peaked)
          - Stone  → High positive  (mostly dark with extreme bright outliers)
          - Normal → Near zero      (spread across medium values)
          - Tumor  → Variable       (complex tissue = complex histogram)
        
        Args:
            image_array (np.ndarray): Grayscale image (float or uint8).
            
        Returns:
            float: Excess kurtosis value, or None if invalid.
        """
        if not self._validate_input(image_array):
            return None
        
        pixels = self._flatten_and_normalize_pixels(image_array)
        
        # Use fisher=True to get "excess kurtosis" (subtracts 3)
        kurtosis_val = float(kurtosis(pixels, fisher=True))
        
        return kurtosis_val
    
    def extract_skewness(self, image_array):
        """
        Extract Skewness feature.
        
        **Clinical meaning:**
        Measures whether the histogram leans left or right.
        
        Symmetric (skewness ≈ 0):    histogram is balanced
        Right-skewed (skewness > 0): tail goes RIGHT (bright outliers)
        Left-skewed (skewness < 0):  tail goes LEFT (dark outliers)
        
        Stone example:
        Most pixels in a stone ROI are medium gray (surrounding tissue).
        But a few pixels are extremely bright (the actual stone).
        This pulls the histogram tail to the right → positive skewness.
        
        Expected values per class:
          - Stone   → High positive skewness (bright outlier pixels)
          - Cyst    → Near zero or slight negative (uniformly dark)
          - Normal  → Near zero (balanced distribution)
          - Tumor   → Slight positive (some bright necrotic areas)
        
        Args:
            image_array (np.ndarray): Grayscale image (float or uint8).
            
        Returns:
            float: Skewness value, or None if invalid.
        """
        if not self._validate_input(image_array):
            return None
        
        pixels = self._flatten_and_normalize_pixels(image_array)
        skewness_val = float(skew(pixels))
        
        return skewness_val
    
    def extract_all_intensity_features(self, image_array, image_id=""):
        """
        Extract all 4 intensity features at once.
        
        Args:
            image_array (np.ndarray): Grayscale image (float or uint8).
            image_id (str): Identifier for logging. Default "".
            
        Returns:
            dict: Dictionary with keys:
                - image_id (str): Input image_id
                - mean_intensity (float or None)
                - max_intensity (float or None)
                - kurtosis (float or None)
                - skewness (float or None)
                - success (bool): Whether all features were extracted
        """
        result = {
            "image_id": image_id,
            "mean_intensity": None,
            "max_intensity": None,
            "kurtosis": None,
            "skewness": None,
            "success": False,
        }
        
        if not self._validate_input(image_array, image_id):
            logger.error("[%s] Input validation failed.", image_id)
            return result
        
        try:
            result["mean_intensity"] = self.extract_mean_intensity(image_array)
            result["max_intensity"] = self.extract_max_intensity(image_array)
            result["kurtosis"] = self.extract_kurtosis(image_array)
            result["skewness"] = self.extract_skewness(image_array)
            
            # Check if all features were successfully extracted
            all_valid = all([
                result["mean_intensity"] is not None,
                result["max_intensity"] is not None,
                result["kurtosis"] is not None,
                result["skewness"] is not None,
            ])
            
            if all_valid:
                result["success"] = True
                logger.info(
                    "[%s] Intensity features extracted successfully. "
                    "Mean=%.2f, Max=%.2f, Kurtosis=%.4f, Skewness=%.4f",
                    image_id,
                    result["mean_intensity"],
                    result["max_intensity"],
                    result["kurtosis"],
                    result["skewness"],
                )
            else:
                logger.warning("[%s] One or more features failed to extract.", image_id)
        
        except Exception as e:
            logger.error("[%s] Exception during feature extraction: %s", image_id, str(e))
        
        return result
    
    def extract_batch(self, image_list, image_ids=None):
        """
        Extract intensity features from a batch of images.
        
        Args:
            image_list (list[np.ndarray]): List of image arrays.
            image_ids (list[str]): Optional list of image identifiers. 
                If None, uses indices.
            
        Returns:
            list[dict]: List of result dicts from extract_all_intensity_features().
        """
        results = []
        
        if image_ids is None:
            image_ids = [f"image_{i}" for i in range(len(image_list))]
        
        if len(image_ids) != len(image_list):
            logger.warning(
                "Mismatch: %d images but %d IDs. Using index-based IDs.",
                len(image_list), len(image_ids)
            )
            image_ids = [f"image_{i}" for i in range(len(image_list))]
        
        for idx, (image_array, image_id) in enumerate(zip(image_list, image_ids)):
            result = self.extract_all_intensity_features(image_array, image_id)
            results.append(result)
        
        logger.info("Batch extraction complete. Processed %d images.", len(image_list))
        
        return results


# ============================================================================
# SMOKE TEST
# ============================================================================

if __name__ == "__main__":
    import sys
    
    print("\n" + "="*70)
    print("Intensity Feature Extractor - Smoke Test")
    print("="*70)
    
    # Initialize extractor
    extractor = IntensityFeatureExtractor()
    
    # Create synthetic test image (similar to KidneyPreprocessor output)
    # Normalized float32 array, shape (128, 128)
    print("\nTest 1: Synthetic Normalized Image (Cyst-like)")
    print("-" * 70)
    
    # Cyst: low mean, peaked histogram
    np.random.seed(42)
    cyst_image = np.random.normal(loc=-0.5, scale=0.1, size=(128, 128)).astype(np.float32)
    
    result = extractor.extract_all_intensity_features(cyst_image, image_id="test_cyst")
    print(f"Mean Intensity:   {result['mean_intensity']:.6f}")
    print(f"Max Intensity:    {result['max_intensity']:.6f}")
    print(f"Kurtosis:         {result['kurtosis']:.6f}")
    print(f"Skewness:         {result['skewness']:.6f}")
    print(f"Success:          {result['success']}")
    
    # Test 2: Stone-like image
    print("\nTest 2: Synthetic Image with Outliers (Stone-like)")
    print("-" * 70)
    
    # Stone: most dark with extreme bright pixels
    stone_image = np.random.normal(loc=0.2, scale=0.15, size=(128, 128)).astype(np.float32)
    # Add bright outliers (simulating stone pixels)
    stone_image[10:15, 10:15] = 3.5  # extreme brightness
    
    result = extractor.extract_all_intensity_features(stone_image, image_id="test_stone")
    print(f"Mean Intensity:   {result['mean_intensity']:.6f}")
    print(f"Max Intensity:    {result['max_intensity']:.6f}")
    print(f"Kurtosis:         {result['kurtosis']:.6f}")
    print(f"Skewness:         {result['skewness']:.6f}")
    print(f"Success:          {result['success']}")
    
    # Test 3: Combined image (128x256, as from KidneyPreprocessor)
    print("\nTest 3: Combined Image (128x256, as from KidneyPreprocessor)")
    print("-" * 70)
    
    combined_image = np.random.normal(loc=0.0, scale=0.5, size=(128, 256)).astype(np.float32)
    result = extractor.extract_all_intensity_features(combined_image, image_id="test_combined")
    print(f"Mean Intensity:   {result['mean_intensity']:.6f}")
    print(f"Max Intensity:    {result['max_intensity']:.6f}")
    print(f"Kurtosis:         {result['kurtosis']:.6f}")
    print(f"Skewness:         {result['skewness']:.6f}")
    print(f"Success:          {result['success']}")
    
    # Test 4: Batch extraction
    print("\nTest 4: Batch Extraction (3 images)")
    print("-" * 70)
    
    batch_images = [
        np.random.normal(loc=-0.5, scale=0.1, size=(128, 128)).astype(np.float32),
        np.random.normal(loc=0.0, scale=0.5, size=(128, 128)).astype(np.float32),
        np.random.normal(loc=0.5, scale=0.2, size=(128, 128)).astype(np.float32),
    ]
    batch_ids = ["cyst_001", "normal_001", "tumor_001"]
    
    results = extractor.extract_batch(batch_images, batch_ids)
    for result in results:
        print(f"  {result['image_id']}: "
              f"Mean={result['mean_intensity']:.4f}, "
              f"Max={result['max_intensity']:.4f}, "
              f"Kurt={result['kurtosis']:.4f}, "
              f"Skew={result['skewness']:.4f}")
    
    print("\n" + "="*70)
    print("Smoke test complete!")
    print("="*70 + "\n")
