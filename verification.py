
"""
GeoVision AI - Intelligent Change Verification Engine

Purpose:
1. Calculate NDVI, NDWI and NDBI.
2. Classify land cover.
3. Screen invalid and cloud-affected pixels.
4. Detect spectral changes.
5. Calculate evidence-based confidence scores.
6. Generate a land-cover transition matrix.

Input:
Two aligned Sentinel-2 L2A images containing:
B03, B04, B08, B11

Optional:
SCL classification band for each date.
"""

import numpy as np

NAMES = ["Water", "Vegetation", "Built-up", "Bare soil"]

# Sentinel-2 SCL classes excluded from analysis.
INVALID_SCL = [0, 1, 3, 8, 9, 10, 11]

# Initial thresholds. These will need validation
# against real imagery and reference labels.
NDVI_THRESHOLD = 0.15
NDWI_THRESHOLD = 0.15
NDBI_THRESHOLD = 0.15

EPSILON = 1e-6


def validate_bands(bands):
    required = ["B03", "B04", "B08", "B11"]

    for name in required:
        if name not in bands:
            raise ValueError(f"Missing satellite band: {name}")

    arrays = {}

    for name in required:
        arr = np.asarray(bands[name], dtype=np.float32)

        if arr.ndim != 2:
            raise ValueError(f"{name} must be a 2D array")

        arrays[name] = arr

    shapes = [arr.shape for arr in arrays.values()]

    if len(set(shapes)) != 1:
        raise ValueError("All satellite bands must have the same shape")

    return arrays


def calculate_indices(bands):

    green = bands["B03"]
    red = bands["B04"]
    nir = bands["B08"]
    swir = bands["B11"]

    ndvi = (nir - red) / (nir + red + EPSILON)

    ndwi = (green - nir) / (green + nir + EPSILON)

    ndbi = (swir - nir) / (swir + nir + EPSILON)

    return ndvi, ndwi, ndbi


def classify_land(ndvi, ndwi, ndbi):

    # 0 = Water
    # 1 = Vegetation
    # 2 = Built-up
    # 3 = Bare soil

    classes = np.full(ndvi.shape, 3, dtype=np.uint8)

    classes[ndbi > 0.05] = 2
    classes[ndvi > 0.40] = 1
    classes[ndwi > 0.20] = 0

    return classes


def get_valid_mask(bands, scl=None):

    valid = np.ones(
        bands["B03"].shape,
        dtype=bool
    )

    for arr in bands.values():
        valid &= np.isfinite(arr)
        valid &= arr >= 0

    if scl is not None:

        scl = np.asarray(scl)

        if scl.shape != valid.shape:
            raise ValueError("SCL shape does not match image shape")

        valid &= ~np.isin(scl, INVALID_SCL)

    return valid


def verify_change(old_bands, new_bands,
                  old_scl=None, new_scl=None):

    old_bands = validate_bands(old_bands)
    new_bands = validate_bands(new_bands)

    if old_bands["B03"].shape != new_bands["B03"].shape:
        raise ValueError(
            "Old and present images must have identical dimensions"
        )

    # Step 1: Image quality screening
    old_valid = get_valid_mask(old_bands, old_scl)
    new_valid = get_valid_mask(new_bands, new_scl)

    valid = old_valid & new_valid

    # Step 2: Calculate spectral indices
    old_ndvi, old_ndwi, old_ndbi = calculate_indices(old_bands)
    new_ndvi, new_ndwi, new_ndbi = calculate_indices(new_bands)

    # Step 3: Classify both dates
    old_class = classify_land(old_ndvi, old_ndwi, old_ndbi)
    new_class = classify_land(new_ndvi, new_ndwi, new_ndbi)

    # Step 4: Calculate spectral differences
    d_ndvi = np.abs(new_ndvi - old_ndvi)
    d_ndwi = np.abs(new_ndwi - old_ndwi)
    d_ndbi = np.abs(new_ndbi - old_ndbi)

    ndvi_evidence = d_ndvi >= NDVI_THRESHOLD
    ndwi_evidence = d_ndwi >= NDWI_THRESHOLD
    ndbi_evidence = d_ndbi >= NDBI_THRESHOLD

    # Number of independent spectral indicators supporting change
    evidence_count = (
        ndvi_evidence.astype(np.uint8)
        + ndwi_evidence.astype(np.uint8)
        + ndbi_evidence.astype(np.uint8)
    )

    # Step 5: Check land-classification change
    class_changed = old_class != new_class

    # Step 6: Evidence-based confidence score
    confidence = (
        class_changed.astype(np.uint8) * 40
        + evidence_count * 20
    )

    confidence = np.clip(confidence, 0, 100)

    # Step 7: Identify candidate changes
    candidate = (
        class_changed
        | (evidence_count >= 2)
    )

    # Require spectral support for corroborated changes
    corroborated = (
        (class_changed & (evidence_count >= 1))
        | (evidence_count >= 2)
    )

    candidate &= valid
    corroborated &= valid

    # Step 8: Calculate transition matrix
    transition = np.zeros((4, 4), dtype=np.int64)

    encoded = (
        old_class[valid].astype(np.int64) * 4
        + new_class[valid].astype(np.int64)
    )

    transition = np.bincount(
        encoded,
        minlength=16
    ).reshape(4, 4)

    total_valid = int(valid.sum())

    candidate_count = int(candidate.sum())
    verified_count = int(corroborated.sum())

    change_percentage = (
        100 * candidate_count / total_valid
        if total_valid else 0
    )

    verified_percentage = (
        100 * verified_count / total_valid
        if total_valid else 0
    )

    # Invalid pixels are excluded from the final maps.
    confidence_map = np.where(
        valid, confidence, 0
    ).astype(np.uint8)

    change_map = candidate.astype(np.uint8)

    verified_map = corroborated.astype(np.uint8)

    summary = {
        "total_pixels": int(valid.size),
        "valid_pixels": total_valid,
        "invalid_pixels": int(valid.size - total_valid),
        "candidate_changes": candidate_count,
        "corroborated_changes": verified_count,
        "unverified_candidates": candidate_count - verified_count,
        "change_percentage": round(change_percentage, 2),
        "corroborated_percentage": round(verified_percentage, 2),
    }

    return {
        "summary": summary,
        "transition_matrix": transition,
        "old_classification": old_class,
        "new_classification": new_class,
        "change_map": change_map,
        "verified_map": verified_map,
        "confidence_map": confidence_map,
        "valid_mask": valid,
        "ndvi_difference": d_ndvi,
        "ndwi_difference": d_ndwi,
        "ndbi_difference": d_ndbi,
        "evidence_count": evidence_count,
    }
