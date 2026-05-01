import cv2
import numpy as np
import os
import glob
import logging

# Note: pandas and matplotlib are removed here because the core engine 
# doesn't need them. Your test script handles dataframes and plotting.

try:
    from preprocessing.Grayscale import convert_to_grayscale
    from preprocessing.noise_reduction import apply_median_filter
    from preprocessing.clahe import apply_clahe
except ImportError:
    from Grayscale import convert_to_grayscale
    from noise_reduction import apply_median_filter
    from clahe import apply_clahe


DEFAULT_CSV_PATH = "kidneyData_with_plane.csv"
DEFAULT_DATASET_ROOT = os.path.join(
    "archive",
    "CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone",
)

def _candidate_dataset_roots(dataset_root):
    """Yield dataset roots, including the duplicated Kaggle folder layout."""
    dataset_root = os.path.abspath(dataset_root)
    yield dataset_root

    nested_root = os.path.join(dataset_root, os.path.basename(dataset_root))
    if os.path.isdir(nested_root):
        yield nested_root

def _resolve_image_path(row, dataset_root):
    """Finds the actual image file on disk based on CSV row data."""
    image_id = str(row.get("image_id", "")).strip()
    class_name = str(row.get("Class", row.get("class_name", row.get("diag", "")))).strip()
    csv_path_value = str(row.get("path", "")).strip().strip('"')

    for root in _candidate_dataset_roots(dataset_root):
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

        if image_id:
            for ext in (".jpg", ".jpeg", ".png", ".bmp"):
                for class_variant in (class_name, class_name.capitalize(), class_name.lower()):
                    if not class_variant:
                        continue
                    candidate = os.path.join(root, class_variant, f"{image_id}{ext}")
                    if os.path.exists(candidate):
                        return candidate

            pattern = os.path.join(root, "**", f"{image_id}.*")
            matches = [m for m in glob.glob(pattern, recursive=True) if m.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
            if matches:
                return matches[0]

    return None

def _normalize_plane(view_type):
    if view_type is None:
        raise ValueError("view_type cannot be None. Expected 'axial' or 'coronal'.")
    normalized = str(view_type).strip().lower()
    if normalized not in ("axial", "coronal"):
        raise ValueError(f"Invalid view_type '{view_type}'. Expected 'axial' or 'coronal'.")
    return normalized

def _correct_plane_label(view_type, swap_plane_labels=True):
    """Corrects known plane-label inversion in this dataset."""
    normalized = _normalize_plane(view_type)
    if not swap_plane_labels:
        return normalized
    return "coronal" if normalized == "axial" else "axial"

def _extract_body_silhouette(grayscale_image, threshold_value=30):
    """Stage 1: Isolates the patient's body from the background."""
    thresholded = np.where(grayscale_image >= threshold_value, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    largest_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)

    if w < 1 or h < 10:
        return None

    body_roi = grayscale_image[y : y + h, x : x + w]
    if body_roi.size == 0:
        return None

    return {
        "thresholded": thresholded,
        "body_x": int(x),
        "body_y": int(y),
        "body_w": int(w),
        "body_h": int(h),
        "body_roi": body_roi,
    }

def _build_axial_fixed_crop(grayscale_image, image_id):
    """Stage 2 for Axial: Extracts kidneys based on horizontal cross-section."""
    geometry = _extract_body_silhouette(grayscale_image, threshold_value=30)
    image_height, image_width = grayscale_image.shape

    if geometry is None or geometry["body_h"] < 10 or geometry["body_w"] < 20:
        logging.warning("[%s] Body silhouette invalid. Fallback to full image.", image_id)
        full_roi = grayscale_image.copy()
        return {
            "body_x": 0, "body_y": 0, "body_w": int(image_width), "body_h": int(image_height),
            "body_roi": full_roi, "left_crop": full_roi, "right_crop": full_roi,
            "combined_roi": full_roi,
            "left_box": (0, 0, int(image_width), int(image_height)),
            "right_box": (0, 0, int(image_width), int(image_height)),
            "roi_x": 0, "roi_y": 0, "roi_w": int(image_width), "roi_h": int(image_height),
            "fallback_used": True,
        }

    body_x, body_y = geometry["body_x"], geometry["body_y"]
    body_w, body_h = geometry["body_w"], geometry["body_h"]
    body_roi = geometry["body_roi"]

    top = int(round(body_h * 0.35))
    bottom = int(round(body_h * 0.75))
    left_start = int(round(body_w * 0.10))
    left_end = int(round(body_w * 0.40))
    right_start = int(round(body_w * 0.60))
    right_end = int(round(body_w * 0.90))

    top = max(0, min(top, body_h - 1))
    bottom = max(top + 1, min(bottom, body_h))
    left_start = max(0, min(left_start, body_w - 1))
    left_end = max(left_start + 1, min(left_end, body_w))
    right_start = max(0, min(right_start, body_w - 1))
    right_end = max(right_start + 1, min(right_end, body_w))

    left_crop = body_roi[top:bottom, left_start:left_end]
    right_crop = body_roi[top:bottom, right_start:right_end]

    if left_crop.size == 0 or right_crop.size == 0:
        logging.warning("[%s] Fixed axial crop empty. Fallback.", image_id)
        return {
            "roi_x": 0, "roi_y": 0, "roi_w": int(image_width), "roi_h": int(image_height),
            "fallback_used": True,
        }

    return {
        "roi_x": int(body_x + left_start),
        "roi_y": int(body_y + top),
        "roi_w": int(right_end - left_start),
        "roi_h": int(bottom - top),
        "fallback_used": False,
    }

def _build_coronal_fixed_crop(grayscale_image, image_id):
    """Stage 2 for Coronal: Extracts kidneys based on vertical cross-section."""
    geometry = _extract_body_silhouette(grayscale_image, threshold_value=30)
    image_height, image_width = grayscale_image.shape

    if geometry is None:
        logging.warning("[%s] No body silhouette found (Coronal). Fallback.", image_id)
        return {
            "roi_x": 0, "roi_y": 0, "roi_w": int(image_width), "roi_h": int(image_height),
            "fallback_used": True, "content_top": 0, "content_bottom": int(image_height)
        }

    body_x, body_y = geometry["body_x"], geometry["body_y"]
    body_w, body_h = geometry["body_w"], geometry["body_h"]
    body_roi = geometry["body_roi"]


    # After Stage 1, get body_roi_height
    if body_h < 560:
    # Small FOV - kidney tends to fill more of the frame
        top_ratio, bottom_ratio = 0.50, 0.80
    elif body_h < 800:
    # Medium FOV - typical scan
        top_ratio, bottom_ratio = 0.10, 0.55  
    else:
    # Large FOV - full torso, kidney in upper portion only
        top_ratio, bottom_ratio = 0.20, 0.50

    top    = int(round(body_h * top_ratio))
    bottom = int(round(body_h * bottom_ratio))
    l_start = int(round(body_w * 0.10))
    l_end   = int(round(body_w * 0.42))
    r_start = int(round(body_w * 0.58))
    r_end   = int(round(body_w * 0.90))

    top     = max(0, min(top,     body_h - 1))
    bottom  = max(top + 1, min(bottom, body_h))
    l_start = max(0, min(l_start, body_w - 1))
    l_end   = max(l_start + 1, min(l_end, body_w))
    r_start = max(0, min(r_start, body_w - 1))
    r_end   = max(r_start + 1, min(r_end, body_w))

    left_crop  = body_roi[top:bottom, l_start:l_end]
    right_crop = body_roi[top:bottom, r_start:r_end]

    if left_crop.size == 0 or right_crop.size == 0:
        logging.warning("[%s] Degenerate crop dimensions (Coronal). Fallback.", image_id)
        return {
            "roi_x": 0, "roi_y": 0, "roi_w": int(image_width), "roi_h": int(image_height),
            "fallback_used": True, "content_top": int(top), "content_bottom": int(bottom)
        }

    return {
        "roi_x": int(body_x + l_start),
        "roi_y": int(body_y + top),
        "roi_w": int(r_end - l_start),
        "roi_h": int(bottom - top),
        "fallback_used": False,
        "content_top": int(top),
        "content_bottom": int(bottom)
    }

def localize_kidney_roi(grayscale_image, view_type, image_id):
    """Main entry point. Routes to axial or coronal logic based on the plane."""
    plane = _correct_plane_label(view_type, swap_plane_labels=True)

    if grayscale_image is None or len(grayscale_image.shape) != 2:
        raise ValueError("grayscale_image must be a valid 2D NumPy array (HxW).")
    if grayscale_image.dtype != np.uint8:
        raise ValueError(f"grayscale_image must be uint8. Got {grayscale_image.dtype}.")

    if plane == "coronal":
        geometry = _build_coronal_fixed_crop(grayscale_image, image_id)
    else:
        geometry = _build_axial_fixed_crop(grayscale_image, image_id)
        geometry.setdefault("content_top", 0)
        geometry.setdefault("content_bottom", geometry.get("body_h", grayscale_image.shape[0]))
        
    return {
        "image_id": image_id,
        "x": int(geometry["roi_x"]),
        "y": int(geometry["roi_y"]),
        "w": int(geometry["roi_w"]),
        "h": int(geometry["roi_h"]),
        "plane": plane,
        "fallback_used": bool(geometry["fallback_used"]),
        "content_top": int(geometry["content_top"]),
        "content_bottom": int(geometry["content_bottom"]),
    }
