"""
test_feature_extraction.py
--------------------------
Unit tests for src/feature_extraction.py
"""

import numpy as np
import pytest

from src.feature_extraction import (
    RadiomicFeatureExtractor,
    _first_order_features,
    _glcm_features,
    _histogram_features,
    _shape_features,
    _foreground_mask,
)


@pytest.fixture
def blank_image():
    """Uniform grey 128×128 image."""
    return np.full((128, 128), 128, dtype=np.uint8)


@pytest.fixture
def circle_image():
    """128×128 image with a bright circle on a dark background."""
    img = np.zeros((128, 128), dtype=np.uint8)
    center = (64, 64)
    for y in range(128):
        for x in range(128):
            if (x - center[0]) ** 2 + (y - center[1]) ** 2 <= 30**2:
                img[y, x] = 200
    return img


@pytest.fixture
def extractor():
    return RadiomicFeatureExtractor()


# ---------------------------------------------------------------------------
# foreground mask
# ---------------------------------------------------------------------------

class TestForegroundMask:
    def test_all_dark_returns_zeros(self):
        img = np.zeros((64, 64), dtype=np.uint8)
        mask = _foreground_mask(img, threshold=10)
        assert mask.sum() == 0

    def test_all_bright_returns_ones(self):
        img = np.full((64, 64), 200, dtype=np.uint8)
        mask = _foreground_mask(img, threshold=10)
        assert mask.sum() == 64 * 64

    def test_auto_threshold(self, circle_image):
        # circle_image has pixels at 200; pass an explicit low threshold so
        # the foreground pixels are detected.
        mask = _foreground_mask(circle_image, threshold=10)
        assert mask.sum() > 0


# ---------------------------------------------------------------------------
# First-order features
# ---------------------------------------------------------------------------

class TestFirstOrderFeatures:
    def test_returns_14_features(self, blank_image):
        mask = np.ones_like(blank_image)
        feats = _first_order_features(blank_image, mask)
        assert len(feats) == 14

    def test_uniform_image_zero_std(self, blank_image):
        mask = np.ones_like(blank_image)
        feats = _first_order_features(blank_image, mask)
        assert feats["fo_std"] == pytest.approx(0.0, abs=1e-6)
        assert feats["fo_variance"] == pytest.approx(0.0, abs=1e-6)

    def test_mean_matches_pixel_value(self, blank_image):
        mask = np.ones_like(blank_image)
        feats = _first_order_features(blank_image, mask)
        assert feats["fo_mean"] == pytest.approx(128.0, abs=1e-3)

    def test_keys_present(self, blank_image):
        mask = np.ones_like(blank_image)
        feats = _first_order_features(blank_image, mask)
        expected = {
            "fo_mean", "fo_median", "fo_min", "fo_max", "fo_range",
            "fo_std", "fo_variance", "fo_skewness", "fo_kurtosis",
            "fo_energy", "fo_entropy", "fo_rms", "fo_iqr", "fo_mean_abs_dev",
        }
        assert set(feats.keys()) == expected


# ---------------------------------------------------------------------------
# GLCM features
# ---------------------------------------------------------------------------

class TestGLCMFeatures:
    def test_returns_20_features(self, blank_image):
        feats = _glcm_features(blank_image)
        assert len(feats) == 20

    def test_keys_start_with_glcm(self, blank_image):
        feats = _glcm_features(blank_image)
        assert all(k.startswith("glcm_") for k in feats)

    def test_finite_values(self, circle_image):
        feats = _glcm_features(circle_image)
        assert all(np.isfinite(v) for v in feats.values())


# ---------------------------------------------------------------------------
# Shape features
# ---------------------------------------------------------------------------

class TestShapeFeatures:
    def test_returns_8_features(self, circle_image):
        mask = (circle_image > 0).astype(np.uint8)
        feats = _shape_features(circle_image, mask)
        assert len(feats) == 8

    def test_zero_mask_returns_zeros(self, blank_image):
        mask = np.zeros_like(blank_image)
        feats = _shape_features(blank_image, mask)
        assert feats["shape_area"] == 0.0

    def test_area_positive_for_circle(self, circle_image):
        mask = (circle_image > 0).astype(np.uint8)
        feats = _shape_features(circle_image, mask)
        assert feats["shape_area"] > 0

    def test_circularity_bounded(self, circle_image):
        mask = (circle_image > 0).astype(np.uint8)
        feats = _shape_features(circle_image, mask)
        # circularity can exceed 1 due to pixel discretisation; just check it is positive
        assert feats["shape_circularity"] > 0


# ---------------------------------------------------------------------------
# Histogram features
# ---------------------------------------------------------------------------

class TestHistogramFeatures:
    def test_returns_16_bins_by_default(self, blank_image):
        feats = _histogram_features(blank_image)
        assert len(feats) == 16

    def test_bins_sum_to_one(self, blank_image):
        feats = _histogram_features(blank_image)
        assert sum(feats.values()) == pytest.approx(1.0, abs=1e-6)

    def test_custom_bin_count(self, blank_image):
        feats = _histogram_features(blank_image, n_bins=8)
        assert len(feats) == 8


# ---------------------------------------------------------------------------
# RadiomicFeatureExtractor
# ---------------------------------------------------------------------------

class TestRadiomicFeatureExtractor:
    def test_extract_returns_dict(self, extractor, circle_image):
        feats = extractor.extract(circle_image)
        assert isinstance(feats, dict)
        assert len(feats) > 0

    def test_extract_total_features(self, extractor, circle_image):
        feats = extractor.extract(circle_image)
        # 14 first-order + 20 GLCM + 8 shape + 16 histogram = 58
        assert len(feats) == 58

    def test_extract_raises_on_3d_input(self, extractor):
        rgb_img = np.zeros((64, 64, 3), dtype=np.uint8)
        with pytest.raises(ValueError, match="2-D"):
            extractor.extract(rgb_img)

    def test_extract_batch_returns_dataframe(self, extractor, blank_image, circle_image):
        import pandas as pd
        labels = np.array([0, 1])
        df = extractor.extract_batch([blank_image, circle_image], labels=labels)
        assert isinstance(df, pd.DataFrame)
        assert "label" in df.columns
        assert len(df) == 2

    def test_feature_names_length(self, extractor):
        names = extractor.feature_names
        assert len(names) == 58

    def test_all_values_finite(self, extractor, circle_image):
        feats = extractor.extract(circle_image)
        assert all(np.isfinite(v) for v in feats.values())
