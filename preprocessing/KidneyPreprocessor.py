"""
KidneyPreprocessor: Self-contained kidney image preprocessing pipeline.

This class consolidates the entire preprocessing pipeline into a single,
self-contained class. All logic is inlined (no external module imports from
the preprocessing folder) to ensure portability and avoid import path issues.

Pipeline:
  1. Load image from file path as BGR using cv2.imread
  2. Convert to grayscale
  3. Apply median filter (kernel size 3)
  4. Apply CLAHE (clip_limit=2.0, tile_grid_size=(8,8))
  5. Extract body silhouette (threshold at 15, with 2% padding on each side)
  6. Apply axial fixed crop (proportions: top=35%, bottom=75%, left=10%-40%, right=60%-90%)
  7. Produce left and right kidney crops as separate 128x128 numpy arrays
  8. Z-score normalize each independently (mean subtraction, std division)
  9. Hstack into combined 128x256 output
"""

import cv2
import numpy as np
import os
import glob
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class KidneyPreprocessor:
    """
    Self-contained kidney preprocessing pipeline.
    
    Processes raw CT images from file paths, applies a sequence of image
    enhancement and segmentation techniques, and produces normalized left/right
    kidney crops ready for feature extraction or model input.
    """
    
    def __init__(self, target_size=(128, 128)):
        """
        Initialize the preprocessor.
        
        Args:
            target_size (tuple): Target dimensions for output crops. Default (128, 128).
        """
        self.target_size = target_size
    
    # =========================================================================
    # PRIVATE METHODS: Image Processing Steps
    # =========================================================================
    
    def _convert_to_grayscale(self, image_array):
        """
        Convert BGR image to grayscale.
        
        Args:
            image_array (np.ndarray): Input image (BGR or already grayscale).
            
        Returns:
            np.ndarray: Grayscale image as uint8.
        """
        if len(image_array.shape) == 2:
            # Already grayscale
            return image_array.astype(np.uint8)
        
        gray_img = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)
        return gray_img.astype(np.uint8)
    
    def _apply_median_filter(self, image_array, kernel_size=3):
        """
        Apply median filter to denoise the image.
        
        Args:
            image_array (np.ndarray): Grayscale image.
            kernel_size (int): Kernel size (must be odd). Default 3.
            
        Returns:
            np.ndarray: Denoised image.
        """
        if kernel_size % 2 == 0:
            raise ValueError("Kernel size must be odd (e.g., 3, 5, 7).")
        
        denoised = cv2.medianBlur(image_array, kernel_size)
        return denoised
    
    def _apply_clahe(self, image_array, clip_limit=2.0, tile_grid_size=(8, 8)):
        """
        Apply Contrast Limited Adaptive Histogram Equalization (CLAHE).
        
        Args:
            image_array (np.ndarray): Grayscale uint8 image.
            clip_limit (float): Clipping limit for contrast. Default 2.0.
            tile_grid_size (tuple): Grid size for histogram. Default (8, 8).
            
        Returns:
            np.ndarray: CLAHE-enhanced image.
        """
        if len(image_array.shape) != 2:
            raise ValueError("Input must be 2D grayscale.")
        
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        enhanced = clahe.apply(image_array)
        return enhanced
    
    def _extract_body_silhouette(self, grayscale_image, threshold_value=15, image_id=""):
        """
        Isolate patient body from background using threshold and bounding box.
        
        Uses threshold_value=15 (not 30) and applies 2% padding on each side
        of the bounding box before cropping.
        
        Args:
            grayscale_image (np.ndarray): Grayscale uint8 image.
            threshold_value (int): Threshold for body detection. Default 15.
            image_id (str): For logging.
            
        Returns:
            dict or None: Body silhouette info with keys:
                - thresholded: binary image
                - body_x, body_y, body_w, body_h: bounding box (with padding)
                - body_roi: cropped region
            Returns None if silhouette extraction fails.
        """
        image_height, image_width = grayscale_image.shape
        
        # Threshold at 15
        thresholded = np.where(grayscale_image >= threshold_value, 255, 0).astype(np.uint8)
        
        # Find largest contour
        contours, _ = cv2.findContours(
            thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        if not contours:
            logger.warning("[%s] No contours found.", image_id)
            return None
        
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        if w < 1 or h < 10:
            logger.warning("[%s] Bounding box too small: %dx%d.", image_id, w, h)
            return None
        
        # Apply 2% padding on each side
        pad_x = int(round(image_width * 0.02))
        pad_y = int(round(image_height * 0.02))
        
        x_padded = max(0, x - pad_x)
        y_padded = max(0, y - pad_y)
        w_padded = min(image_width - x_padded, w + 2 * pad_x)
        h_padded = min(image_height - y_padded, h + 2 * pad_y)
        
        body_roi = grayscale_image[y_padded : y_padded + h_padded, 
                                   x_padded : x_padded + w_padded]
        
        if body_roi.size == 0:
            logger.warning("[%s] Body ROI empty after padding.", image_id)
            return None
        
        return {
            "thresholded": thresholded,
            "body_x": int(x_padded),
            "body_y": int(y_padded),
            "body_w": int(w_padded),
            "body_h": int(h_padded),
            "body_roi": body_roi,
        }
    
    def _build_axial_crop(self, grayscale_image, image_id=""):
        """
        Extract left and right kidney crops from axial (horizontal) view.
        
        Proportions applied to body ROI:
          - Vertical: top=35%, bottom=75% of body_h
          - Left kidney: left=10%, right=40% of body_w
          - Right kidney: left=60%, right=90% of body_w
        
        Args:
            grayscale_image (np.ndarray): Grayscale uint8 image.
            image_id (str): For logging.
            
        Returns:
            dict: Result with keys:
                - left_crop, right_crop: numpy arrays or None
                - fallback_used: bool
                - success: bool
        """
        image_height, image_width = grayscale_image.shape
        
        # Extract body silhouette with threshold=15 and 2% padding
        geometry = self._extract_body_silhouette(
            grayscale_image, threshold_value=15, image_id=image_id
        )
        
        if geometry is None or geometry["body_h"] < 10 or geometry["body_w"] < 20:
            logger.warning("[%s] Body silhouette invalid or too small. Using fallback.", image_id)
            full_roi = grayscale_image.copy()
            return {
                "left_crop": full_roi,
                "right_crop": full_roi,
                "fallback_used": True,
                "success": True,
            }
        
        body_roi = geometry["body_roi"]
        body_w, body_h = geometry["body_w"], geometry["body_h"]
        
        # Fixed proportions for axial view
        top = int(round(body_h * 0.35))
        bottom = int(round(body_h * 0.75))
        left_start = int(round(body_w * 0.10))
        left_end = int(round(body_w * 0.40))
        right_start = int(round(body_w * 0.60))
        right_end = int(round(body_w * 0.90))
        
        # Clamp to body ROI boundaries
        top = max(0, min(top, body_h - 1))
        bottom = max(top + 1, min(bottom, body_h))
        left_start = max(0, min(left_start, body_w - 1))
        left_end = max(left_start + 1, min(left_end, body_w))
        right_start = max(0, min(right_start, body_w - 1))
        right_end = max(right_start + 1, min(right_end, body_w))
        
        left_crop = body_roi[top:bottom, left_start:left_end]
        right_crop = body_roi[top:bottom, right_start:right_end]
        
        if left_crop.size == 0 or right_crop.size == 0:
            logger.warning("[%s] Axial crop empty. Using fallback.", image_id)
            full_roi = grayscale_image.copy()
            return {
                "left_crop": full_roi,
                "right_crop": full_roi,
                "fallback_used": True,
                "success": True,
            }
        
        return {
            "left_crop": left_crop,
            "right_crop": right_crop,
            "fallback_used": False,
            "success": True,
        }
    
    def _resolve_path(self, row, dataset_root):
        """
        Find the actual image file path on disk based on CSV row data.
        
        This is an inlined version of the _resolve_image_path logic from
        ROI_localization.py, adapted for portability.
        
        Args:
            row (dict): CSV row with keys: image_id, Class/class_name/diag, path
            dataset_root (str): Root directory of dataset.
            
        Returns:
            str or None: Full path to image file, or None if not found.
        """
        image_id = str(row.get("image_id", "")).strip()
        class_name = str(row.get("Class", row.get("class_name", row.get("diag", "")))).strip()
        csv_path_value = str(row.get("path", "")).strip().strip('"')
        
        # Candidate dataset roots (handle nested Kaggle layout)
        dataset_root = os.path.abspath(dataset_root)
        candidate_roots = [dataset_root]
        nested_root = os.path.join(dataset_root, os.path.basename(dataset_root))
        if os.path.isdir(nested_root):
            candidate_roots.append(nested_root)
        
        # Try CSV path value first
        for root in candidate_roots:
            if csv_path_value:
                basename = os.path.basename(csv_path_value)
                candidates = [
                    os.path.join(root, basename),
                    os.path.join(root, class_name, basename),
                    os.path.join(root, class_name.capitalize(), basename),
                    os.path.join(root, class_name.lower(), basename),
                ]
                for candidate in candidates:
                    if os.path.exists(candidate):
                        return candidate
            
            # Try image_id with various extensions and class subdirs
            if image_id:
                for ext in (".jpg", ".jpeg", ".png", ".bmp"):
                    for class_variant in (class_name, class_name.capitalize(), class_name.lower()):
                        if not class_variant:
                            continue
                        candidate = os.path.join(root, class_variant, f"{image_id}{ext}")
                        if os.path.exists(candidate):
                            return candidate
                
                # Recursive search
                pattern = os.path.join(root, "**", f"{image_id}.*")
                matches = [
                    m for m in glob.glob(pattern, recursive=True)
                    if m.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
                ]
                if matches:
                    return matches[0]
        
        return None
    
    def _resize_and_normalize(self, crop_array, target_size):
        """
        Resize crop to target size and apply z-score normalization.
        
        Args:
            crop_array (np.ndarray): Input crop (uint8 grayscale).
            target_size (tuple): Target (height, width).
            
        Returns:
            np.ndarray: Resized and normalized float32 array.
        """
        if crop_array is None or crop_array.size == 0:
            return None
        
        # Resize using bicubic interpolation
        resized = cv2.resize(
            crop_array, (target_size[1], target_size[0]),
            interpolation=cv2.INTER_CUBIC
        )
        
        # Convert to float32
        resized = resized.astype(np.float32)
        
        # Z-score normalization: (x - mean) / std
        mean = np.mean(resized)
        std = np.std(resized)
        
        if std == 0:
            std = 1.0  # Avoid division by zero
        
        normalized = (resized - mean) / std
        
        # Ensure output is float32
        normalized = normalized.astype(np.float32)
        
        return normalized
    
    # =========================================================================
    # PUBLIC METHODS
    # =========================================================================
    
    def process(self, image_path, image_id=""):
        """
        Process a single image from file path to normalized kidney crops.
        
        Full pipeline:
          1. Load image (BGR)
          2. Convert to grayscale
          3. Apply median filter (kernel=3)
          4. Apply CLAHE (clip_limit=2.0, tile_grid_size=(8,8))
          5. Extract body silhouette (threshold=15, 2% padding)
          6. Extract left/right kidney crops (axial proportions)
          7. Resize each to 128x128 (bicubic)
          8. Z-score normalize each independently
          9. Hstack into combined 128x256
        
        Args:
            image_path (str): Full path to image file.
            image_id (str): Identifier for logging. Default "".
            
        Returns:
            dict: Result dict with keys:
                - image_id (str): Input image_id
                - left_crop (np.ndarray or None): Left kidney, shape (128,128), float32
                - right_crop (np.ndarray or None): Right kidney, shape (128,128), float32
                - combined (np.ndarray or None): Hstacked, shape (128,256), float32
                - fallback_used (bool): Whether fallback path was taken
                - success (bool): Whether processing succeeded (image loaded)
        """
        result = {
            "image_id": image_id,
            "left_crop": None,
            "right_crop": None,
            "combined": None,
            "fallback_used": False,
            "success": False,
        }
        
        # Step 1: Load image
        image = cv2.imread(image_path)
        if image is None:
            logger.warning("[%s] Failed to load image from %s", image_id, image_path)
            return result
        
        result["success"] = True
        
        # Step 2: Convert to grayscale
        gray = self._convert_to_grayscale(image)
        
        # Step 3: Apply median filter
        denoised = self._apply_median_filter(gray, kernel_size=3)
        
        # Step 4: Apply CLAHE
        enhanced = self._apply_clahe(denoised, clip_limit=2.0, tile_grid_size=(8, 8))
        
        # Step 5-6: Extract body silhouette and kidney crops
        crop_result = self._build_axial_crop(enhanced, image_id=image_id)
        
        if not crop_result["success"]:
            logger.error("[%s] Crop extraction failed.", image_id)
            return result
        
        result["fallback_used"] = crop_result["fallback_used"]
        
        left_crop_raw = crop_result["left_crop"]
        right_crop_raw = crop_result["right_crop"]
        
        if left_crop_raw is None or right_crop_raw is None:
            logger.warning("[%s] Crops are None.", image_id)
            return result
        
        # Step 7-9: Resize and normalize each crop independently
        left_normalized = self._resize_and_normalize(left_crop_raw, self.target_size)
        right_normalized = self._resize_and_normalize(right_crop_raw, self.target_size)
        
        if left_normalized is None or right_normalized is None:
            logger.warning("[%s] Normalization failed.", image_id)
            return result
        
        # Combine: hstack left and right
        combined = np.hstack([left_normalized, right_normalized]).astype(np.float32)
        
        result["left_crop"] = left_normalized
        result["right_crop"] = right_normalized
        result["combined"] = combined
        
        return result
    
    def process_batch(self, rows, dataset_root):
        """
        Process a batch of images from CSV rows.
        
        Filters to axial-only images: In the original CSV, due to plane label
        inversion, axial images are labeled 'coronal' and coronal images are
        labeled 'axial'. This method filters to rows where plane == 'coronal'
        (real axial images) and skips rows where plane == 'axial' (real coronal).
        
        Args:
            rows (list[dict]): CSV rows. Each must have keys:
                - image_id (str)
                - Class or class_name or diag (str): Class label
                - path (str): Image path from CSV
                - plane (str): Plane label ('axial' or 'coronal' in CSV)
            dataset_root (str): Root directory of image dataset.
            
        Returns:
            list[dict]: List of result dicts from process(), each augmented with:
                - class_name (str): From input row
                - plane (str): From input row (as-is from CSV, not corrected)
        """
        results = []
        
        for row in rows:
            plane = str(row.get("plane", "")).strip().lower()
            
            # Skip rows labeled 'axial' in CSV (these are real coronal images)
            # Process only rows labeled 'coronal' in CSV (these are real axial images)
            if plane == "axial":
                logger.debug("Skipping coronal image (labeled 'axial' in CSV): %s", 
                            row.get("image_id", ""))
                continue
            
            image_id = str(row.get("image_id", "")).strip()
            class_name = str(row.get("Class", row.get("class_name", row.get("diag", "")))).strip()
            
            # Resolve image path
            image_path = self._resolve_path(row, dataset_root)
            if image_path is None:
                logger.warning("Could not resolve path for image_id=%s, class=%s", 
                              image_id, class_name)
                continue
            
            # Process image
            result = self.process(image_path, image_id=image_id)
            
            # Augment with class and plane info
            result["class_name"] = class_name
            result["plane"] = plane
            
            results.append(result)
        
        return results


# ============================================================================
# SMOKE TEST
# ============================================================================

if __name__ == "__main__":
    # Initialize preprocessor
    preprocessor = KidneyPreprocessor(target_size=(128, 128))
    
    # EDIT THIS: Set a valid image path from your dataset
    test_image_path = r"D:\College stuff\Machine learning\Final proj\the repo\KidneyXAI-Radiomics-SHAP\Data\Normal\Normal- (78).jpg"
    
    print("\n" + "="*70)
    print("KidneyPreprocessor Smoke Test")
    print("="*70)
    print(f"Test image path: {test_image_path}")
    print(f"Image exists: {os.path.exists(test_image_path)}")
    
    if os.path.exists(test_image_path):
        # Process single image
        result = preprocessor.process(test_image_path, image_id="test_001")
        
        print(f"\nProcessing result:")
        print(f"  - Success: {result['success']}")
        print(f"  - Fallback used: {result['fallback_used']}")
        print(f"  - Left crop shape: {result['left_crop'].shape if result['left_crop'] is not None else None}")
        print(f"  - Right crop shape: {result['right_crop'].shape if result['right_crop'] is not None else None}")
        print(f"  - Combined shape: {result['combined'].shape if result['combined'] is not None else None}")
        
        if result['left_crop'] is not None:
            print(f"  - Left crop dtype: {result['left_crop'].dtype}")
            print(f"  - Left crop range: [{result['left_crop'].min():.4f}, {result['left_crop'].max():.4f}]")
        
        if result['combined'] is not None:
            print(f"  - Combined dtype: {result['combined'].dtype}")
            print(f"  - Combined range: [{result['combined'].min():.4f}, {result['combined'].max():.4f}]")
    else:
        print("\nWarning: Test image not found. Please edit the test_image_path.")
    
    print("\n" + "="*70)
