import cv2
import numpy as np
import os
import glob
import logging
import pandas as pd
import matplotlib.pyplot as plt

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
DEFAULT_OUTPUT_DIR = "ROI_localization"


def _normalize_plane(view_type):
    if view_type is None:
        raise ValueError("view_type cannot be None. Expected 'axial' or 'coronal'.")
    normalized = str(view_type).strip().lower()
    if normalized not in ("axial", "coronal"):
        raise ValueError(f"Invalid view_type '{view_type}'. Expected 'axial' or 'coronal'.")
    return normalized


def _correct_plane_label(view_type, swap_plane_labels=True):
    """
    Corrects known plane-label inversion in this dataset.
    If swap_plane_labels=True: axial->coronal, coronal->axial.
    """
    normalized = _normalize_plane(view_type)
    if not swap_plane_labels:
        return normalized
    return "coronal" if normalized == "axial" else "axial"


def _extract_body_silhouette(grayscale_image, threshold_value=30):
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
    geometry = _extract_body_silhouette(grayscale_image, threshold_value=30)
    image_height, image_width = grayscale_image.shape

    if geometry is None:
        logging.warning(
            "[%s] No body silhouette found at threshold 30. Falling back to full image ROI.",
            image_id,
        )
        full_roi = grayscale_image.copy()
        return {
            "body_x": 0,
            "body_y": 0,
            "body_w": int(image_width),
            "body_h": int(image_height),
            "body_roi": full_roi,
            "left_crop": full_roi,
            "right_crop": full_roi,
            "combined_roi": full_roi,
            "left_box": (0, 0, int(image_width), int(image_height)),
            "right_box": (0, 0, int(image_width), int(image_height)),
            "roi_x": 0,
            "roi_y": 0,
            "roi_w": int(image_width),
            "roi_h": int(image_height),
            "fallback_used": True,
        }

    body_x = geometry["body_x"]
    body_y = geometry["body_y"]
    body_w = geometry["body_w"]
    body_h = geometry["body_h"]
    body_roi = geometry["body_roi"]

    if body_h < 10 or body_w < 20:
        logging.warning(
            "[%s] Body silhouette too small for fixed crop. Falling back to full image ROI.",
            image_id,
        )
        full_roi = grayscale_image.copy()
        return {
            "body_x": 0,
            "body_y": 0,
            "body_w": int(image_width),
            "body_h": int(image_height),
            "body_roi": full_roi,
            "left_crop": full_roi,
            "right_crop": full_roi,
            "combined_roi": full_roi,
            "left_box": (0, 0, int(image_width), int(image_height)),
            "right_box": (0, 0, int(image_width), int(image_height)),
            "roi_x": 0,
            "roi_y": 0,
            "roi_w": int(image_width),
            "roi_h": int(image_height),
            "fallback_used": True,
        }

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
        logging.warning(
            "[%s] Fixed axial crop produced an empty region. Falling back to full image ROI.",
            image_id,
        )
        full_roi = grayscale_image.copy()
        return {
            "body_x": 0,
            "body_y": 0,
            "body_w": int(image_width),
            "body_h": int(image_height),
            "body_roi": full_roi,
            "left_crop": full_roi,
            "right_crop": full_roi,
            "combined_roi": full_roi,
            "roi_x": 0,
            "roi_y": 0,
            "roi_w": int(image_width),
            "roi_h": int(image_height),
            "fallback_used": True,
        }

    combined_roi = np.hstack([left_crop, right_crop])

    return {
        "body_x": int(body_x),
        "body_y": int(body_y),
        "body_w": int(body_w),
        "body_h": int(body_h),
        "body_roi": body_roi,
        "left_crop": left_crop,
        "right_crop": right_crop,
        "combined_roi": combined_roi,
        "left_box": (int(left_start), int(top), int(left_end), int(bottom)),
        "right_box": (int(right_start), int(top), int(right_end), int(bottom)),
        "roi_x": int(body_x + left_start),
        "roi_y": int(body_y + top),
        "roi_w": int(right_end - left_start),
        "roi_h": int(bottom - top),
        "fallback_used": False,
    }




def localize_kidney_roi(grayscale_image, view_type, image_id):
    plane = _normalize_plane(view_type)

    if grayscale_image is None or len(grayscale_image.shape) != 2:
        raise ValueError("grayscale_image must be a valid 2D NumPy array (HxW).")
    if grayscale_image.dtype != np.uint8:
        raise ValueError(f"grayscale_image must be uint8. Got {grayscale_image.dtype}.")

    if plane == "coronal":
        raise NotImplementedError("Coronal ROI not yet implemented")

    geometry = _build_axial_fixed_crop(grayscale_image, image_id)
    return {
        "image_id": image_id,
        "x": int(geometry["roi_x"]),
        "y": int(geometry["roi_y"]),
        "w": int(geometry["roi_w"]),
        "h": int(geometry["roi_h"]),
        "plane": plane,
        "fallback_used": bool(geometry["fallback_used"]),
    }


def _resolve_image_path(row, dataset_root):
    dataset_root = os.path.abspath(dataset_root)
    image_id = str(row.get("image_id", "")).strip()
    class_name = str(row.get("Class", row.get("class_name", row.get("diag", "")))).strip()
    csv_path_value = str(row.get("path", "")).strip().strip('"')

    if csv_path_value:
        basename = os.path.basename(csv_path_value)
        candidates = [
            os.path.join(dataset_root, basename),
            os.path.join(dataset_root, class_name, basename),
            os.path.join(dataset_root, class_name.capitalize(), basename),
            os.path.join(dataset_root, class_name.lower(), basename),
        ]
        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate

    if image_id:
        for ext in (".jpg", ".jpeg", ".png", ".bmp"):
            for class_variant in (class_name, class_name.capitalize(), class_name.lower()):
                if not class_variant:
                    continue
                candidate = os.path.join(dataset_root, class_variant, f"{image_id}{ext}")
                if os.path.exists(candidate):
                    return candidate

        pattern = os.path.join(dataset_root, "**", f"{image_id}.*")
        matches = [m for m in glob.glob(pattern, recursive=True) if m.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
        if matches:
            return matches[0]

    return None


def _save_roi_visualizations(results_df, output_dir=DEFAULT_OUTPUT_DIR, num_per_view=10):
    if results_df.empty:
        return {}

    sample_dir = os.path.join(output_dir, "samples")
    os.makedirs(sample_dir, exist_ok=True)
    saved_paths = {}

    for plane in ("axial", "coronal"):
        subset = results_df[results_df["plane"].str.lower() == plane].head(num_per_view)
        if subset.empty:
            continue

        n = len(subset)
        cols = 5
        rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows))
        axes = np.array(axes).reshape(-1)

        for idx, (_, row) in enumerate(subset.iterrows()):
            ax = axes[idx]
            img = cv2.imread(row["file_path"], cv2.IMREAD_GRAYSCALE)
            if img is None:
                ax.set_title(f"{row['image_id']} (load fail)")
                ax.axis("off")
                continue

            vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            x, y, w, h = int(row["x"]), int(row["y"]), int(row["w"]), int(row["h"])
            color = (0, 255, 255) if bool(row["fallback_used"]) else (0, 255, 0)
            cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)

            ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
            ax.set_title(
                f"{row['image_id']} | {row.get('class_name', 'NA')}\nFB={bool(row['fallback_used'])}",
                fontsize=9,
            )
            ax.axis("off")

        for j in range(n, len(axes)):
            axes[j].axis("off")

        fig.tight_layout()
        out_path = os.path.join(sample_dir, f"{plane}_roi_samples.png")
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        saved_paths[plane] = out_path

    return saved_paths


def _select_rows_for_run(df, max_images_total=None, random_state=42):
    """Selects a bounded, roughly plane-balanced subset for faster validation runs."""
    if max_images_total is None or max_images_total >= len(df):
        return df.copy()

    max_images_total = max(1, int(max_images_total))
    if "plane" not in df.columns:
        return df.sample(n=max_images_total, random_state=random_state).reset_index(drop=True)

    plane_groups = []
    planes = [plane for plane in ("axial", "coronal") if plane in set(df["plane"].astype(str).str.lower())]

    if not planes:
        return df.sample(n=max_images_total, random_state=random_state).reset_index(drop=True)

    base_quota = max_images_total // len(planes)
    remainder = max_images_total % len(planes)

    for index, plane in enumerate(planes):
        plane_df = df[df["plane"].astype(str).str.lower() == plane]
        quota = min(len(plane_df), base_quota + (1 if index < remainder else 0))
        if quota > 0:
            plane_groups.append(plane_df.sample(n=quota, random_state=random_state))

    selected = pd.concat(plane_groups) if plane_groups else df.sample(n=max_images_total, random_state=random_state)

    if len(selected) < max_images_total:
        remaining = df.drop(selected.index, errors="ignore")
        extra_needed = min(max_images_total - len(selected), len(remaining))
        if extra_needed > 0:
            extra = remaining.sample(n=extra_needed, random_state=random_state)
            selected = pd.concat([selected, extra])

    return selected.sample(frac=1, random_state=random_state).reset_index(drop=True)


def process_all_images(
    csv_path=DEFAULT_CSV_PATH,
    dataset_root=DEFAULT_DATASET_ROOT,
    output_csv=None,
    output_dir=DEFAULT_OUTPUT_DIR,
    num_visuals_per_view=10,
    max_images_total=None,
    swap_plane_labels=True,
):
    if output_csv is None:
        output_csv = os.path.join(output_dir, "kidney_roi_boxes.csv")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    if not os.path.exists(dataset_root):
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(csv_path)
    df = _select_rows_for_run(df, max_images_total=max_images_total)
    results = []
    skipped_not_implemented = 0

    for _, row in df.iterrows():
        image_id = str(row.get("image_id", "")).strip()
        class_name = str(row.get("Class", row.get("class_name", row.get("diag", "Unknown")))).strip()
        plane_value = row.get("plane", "")

        try:
            plane = _correct_plane_label(plane_value, swap_plane_labels=swap_plane_labels)
        except ValueError:
            logging.warning("[%s] Invalid/missing plane '%s'. Skipping image.", image_id, plane_value)
            continue

        image_path = _resolve_image_path(row, dataset_root)
        if not image_path:
            logging.warning("[%s] Could not resolve image path. Skipping image.", image_id)
            continue

        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image is None:
            logging.warning("[%s] Failed to load image from '%s'. Skipping image.", image_id, image_path)
            continue

        gray = convert_to_grayscale(image)
        denoised = apply_median_filter(gray, kernel_size=3)
        enhanced = apply_clahe(denoised, clip_limit=2.0, tile_grid_size=(8, 8))

        try:
            roi = localize_kidney_roi(enhanced, plane, image_id)
        except NotImplementedError as exc:
            skipped_not_implemented += 1
            logging.warning("[%s] %s Skipping image.", image_id, exc)
            continue

        roi["class_name"] = class_name
        roi["file_path"] = image_path
        results.append(roi)

    if not results:
        raise RuntimeError("No images were successfully processed.")

    results_df = pd.DataFrame(results)
    results_df.to_csv(output_csv, index=False)

    total_processed = len(results_df)
    total_fallbacks = int(results_df["fallback_used"].sum())

    print(f"Total processed: {total_processed}")
    print(f"Total fallbacks used: {total_fallbacks}")
    print(f"Skipped not implemented: {skipped_not_implemented}")
    print("Fallback rate per class:")

    for cls, group in results_df.groupby("class_name"):
        fallback_rate = 100.0 * float(group["fallback_used"].mean())
        print(f"  {cls}: {fallback_rate:.2f}% ({int(group['fallback_used'].sum())}/{len(group)})")

    visual_paths = _save_roi_visualizations(results_df, output_dir=output_dir, num_per_view=num_visuals_per_view)

    if visual_paths:
        print("Saved ROI visualization grids:")
        for plane, path in visual_paths.items():
            print(f"  {plane}: {path}")

    return results_df


def process_fast_test_images(
    csv_path=DEFAULT_CSV_PATH,
    dataset_root=DEFAULT_DATASET_ROOT,
    output_dir=DEFAULT_OUTPUT_DIR,
    max_images_total=200,
    swap_plane_labels=True,
):
    """Convenience wrapper for the 200-image validation run."""
    return process_all_images(
        csv_path=csv_path,
        dataset_root=dataset_root,
        output_dir=output_dir,
        output_csv=os.path.join(output_dir, "kidney_roi_boxes_200.csv"),
        num_visuals_per_view=10,
        max_images_total=max_images_total,
        swap_plane_labels=swap_plane_labels,
    )


def process_200_sample_images(
    csv_path=DEFAULT_CSV_PATH,
    dataset_root=DEFAULT_DATASET_ROOT,
    output_dir="ROI_localization_200_fixed",
    swap_plane_labels=True,
):
    """Convenience wrapper for a 200-image run with larger sample visualization grids."""
    return process_all_images(
        csv_path=csv_path,
        dataset_root=dataset_root,
        output_dir=output_dir,
        output_csv=os.path.join(output_dir, "kidney_roi_boxes_200_fixed.csv"),
        num_visuals_per_view=100,
        max_images_total=200,
        swap_plane_labels=swap_plane_labels,
    )


if __name__ == "__main__":
    process_fast_test_images()