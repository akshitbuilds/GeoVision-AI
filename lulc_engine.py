"""
GeoVision AI - LULC change engine (5-year "then vs now" comparison)

Takes two co-registered multispectral images of the same place
(e.g. 2021 and 2026), classifies every pixel of both dates into

    0 = Water   1 = Vegetation   2 = Built-up   3 = Bare soil

and reports what was there before, what is there now, what each class
GAINED and LOST, and the from -> to transition matrix.

Pipeline (same idea as lulc_change_multiprocessing.py / lulc_change_cuda.cu):
    bands -> NDVI / NDWI / MNDWI / NDBI / BSI -> rule-based classifier
          -> change mask -> 3x3 majority filter (removes speckle)
          -> transition matrix + areas -> evidence check (verification.py)
          -> PNG maps for the dashboard

Band dictionary keys (Sentinel-2 names, surface reflectance x 10000):
    B02 blue (optional, improves built-up vs bare-soil split)
    B03 green, B04 red, B08 NIR, B11 SWIR-1
"""

from __future__ import annotations

import base64
import io
import time

import numpy as np
from PIL import Image
from scipy import ndimage

from verification import verify_change

NAMES = ["Water", "Vegetation", "Built-up", "Bare soil"]
KEYS = ["water", "vegetation", "built_up", "bare_soil"]
COLORS = np.array([
    [37, 99, 235],     # water      - blue
    [22, 163, 74],     # vegetation - green
    [220, 38, 38],     # built-up   - red
    [217, 164, 65],    # bare soil  - tan
], dtype=np.uint8)
NCLASS = 4
EPS = 1e-6

# Thresholds (tunable). Water / vegetation / built-up values match the
# original GeoVision classifier; the blue-band rule is an addition.
THRESHOLDS = {
    "ndwi_water": 0.20,      # McFeeters NDWI (green vs NIR)
    "mndwi_water": 0.30,     # Modified NDWI (green vs SWIR) - catches turbid water
    "ndvi_veg": 0.40,
    "ndbi_built": 0.05,      # used when no blue band is available
    "redness_soil": 0.15,    # (R-B)/(R+B): soil is reddish-brown, concrete is grey
    "bsi_soil": 0.15,
}

REQUIRED = ["B03", "B04", "B08", "B11"]


# ------------------------------------------------------------------ indices
def _f(x):
    return np.asarray(x, dtype=np.float32)


def compute_indices(b: dict) -> dict:
    g, r, n, s = _f(b["B03"]), _f(b["B04"]), _f(b["B08"]), _f(b["B11"])
    idx = {
        "ndvi": (n - r) / (n + r + EPS),
        "ndwi": (g - n) / (g + n + EPS),
        "mndwi": (g - s) / (g + s + EPS),
        "ndbi": (s - n) / (s + n + EPS),
    }
    if "B02" in b:
        bl = _f(b["B02"])
        idx["bsi"] = ((s + r) - (n + bl)) / ((s + r) + (n + bl) + EPS)
        idx["redness"] = (r - bl) / (r + bl + EPS)
    return idx


def classify(b: dict, t: dict = THRESHOLDS):
    """Return (class_map uint8, indices dict)."""
    idx = compute_indices(b)
    ndvi, ndwi, mndwi, ndbi = idx["ndvi"], idx["ndwi"], idx["mndwi"], idx["ndbi"]

    cls = np.full(ndvi.shape, 3, np.uint8)                       # bare soil by default
    if "B02" in b:
        # Built-up = grey, non-vegetated surfaces; bare soil = reddish / brown
        built = (idx["redness"] < t["redness_soil"]) & (idx["bsi"] < t["bsi_soil"]) & (ndbi > -0.10)
    else:
        built = ndbi > t["ndbi_built"]
    cls[built] = 2
    cls[ndvi > t["ndvi_veg"]] = 1
    water = (ndwi > t["ndwi_water"]) | ((mndwi > t["mndwi_water"]) & (ndvi < 0.10))
    cls[water] = 0
    return cls, idx


def majority3x3(mask: np.ndarray) -> np.ndarray:
    s = ndimage.uniform_filter(mask.astype(np.float32), size=3, mode="nearest") * 9
    return (s >= 4.5).astype(bool)


def modal3x3(cls: np.ndarray) -> np.ndarray:
    """Smooth a class map: each pixel takes the most common class in its 3x3."""
    votes = np.stack([
        ndimage.uniform_filter((cls == c).astype(np.float32), size=3, mode="nearest")
        for c in range(NCLASS)
    ])
    out = votes.argmax(0).astype(np.uint8)
    keep = votes.max(0) < 0.5            # no clear winner -> keep original label
    out[keep] = cls[keep]
    return out


# ------------------------------------------------------------------ images
def _png(rgb: np.ndarray, max_side: int = 900, fmt="PNG") -> str:
    img = Image.fromarray(rgb)
    if max(img.size) > max_side:
        scale = max_side / max(img.size)
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.NEAREST)
    buf = io.BytesIO()
    if fmt == "JPEG":
        img.save(buf, "JPEG", quality=88)
        mime = "jpeg"
    else:
        img.save(buf, "PNG", optimize=True)
        mime = "png"
    return f"data:image/{mime};base64," + base64.b64encode(buf.getvalue()).decode()


def true_color(b: dict, valid: np.ndarray) -> np.ndarray:
    """Natural-colour RGB with a 2-98 % stretch (falls back to green if no blue)."""
    blue = b.get("B02", b["B03"])
    rgb = np.dstack([_f(b["B04"]), _f(b["B03"]), _f(blue)])
    v = rgb[valid] if valid.any() else rgb.reshape(-1, 3)
    lo, hi = np.percentile(v, 2), np.percentile(v, 98)
    out = np.clip((rgb - lo) / (hi - lo + EPS), 0, 1) ** 0.9
    out = (out * 255).astype(np.uint8)
    out[~valid] = 0
    return out


def class_rgb(cls: np.ndarray, valid: np.ndarray) -> np.ndarray:
    rgb = COLORS[cls]
    rgb[~valid] = 40
    return rgb


def _grey_base(tc: np.ndarray) -> np.ndarray:
    g = tc.mean(axis=2, keepdims=True)
    return (40 + g * 0.45).astype(np.uint8).repeat(3, axis=2)


def overlay(tc: np.ndarray, mask: np.ndarray, colors: np.ndarray) -> np.ndarray:
    """Grey version of the photo with `mask` pixels painted in `colors`."""
    out = _grey_base(tc)
    out[mask] = colors[mask] if colors.ndim == 3 else colors
    return out


# ------------------------------------------------------------------ input checks
def prepare(bands: dict, name: str) -> dict:
    missing = [k for k in REQUIRED if k not in bands]
    if missing:
        raise ValueError(f"{name} image is missing bands: {', '.join(missing)}")
    out = {k: _f(v) for k, v in bands.items() if k in REQUIRED + ["B02"]}
    shapes = {v.shape for v in out.values()}
    if len(shapes) != 1 or len(next(iter(shapes))) != 2:
        raise ValueError(f"{name} bands must be 2-D and the same size")
    # Accept 0-1 reflectance as well as 0-10000 digital numbers
    sample = np.nanmax(out["B08"])
    if np.isfinite(sample) and sample <= 2.0:
        out = {k: v * 10000.0 for k, v in out.items()}
    return out


def valid_mask(bands: dict, extra=None) -> np.ndarray:
    v = np.ones(bands["B03"].shape, bool)
    for a in bands.values():
        v &= np.isfinite(a) & (a > 0)
    if extra is not None:
        v &= extra
    return v


# ------------------------------------------------------------------ main entry
def analyze(old_bands: dict, new_bands: dict, *, year_before="Before", year_after="After",
            pixel_size_m: float = 10.0, old_valid=None, new_valid=None,
            location: str | None = None, source: str = "", smooth: bool = True) -> dict:
    t0 = time.perf_counter()
    old = prepare(old_bands, "Before")
    new = prepare(new_bands, "After")
    if old["B03"].shape != new["B03"].shape:
        raise ValueError(f"Before {old['B03'].shape} and after {new['B03'].shape} images differ in size")
    if ("B02" in old) != ("B02" in new):            # use blue only if both dates have it
        old.pop("B02", None); new.pop("B02", None)

    valid = valid_mask(old, old_valid) & valid_mask(new, new_valid)
    if valid.sum() == 0:
        raise ValueError("No valid (cloud-free, non-empty) pixels in common between the two images")
    H, W = valid.shape
    km2 = (pixel_size_m / 1000.0) ** 2

    c_old, i_old = classify(old)
    c_new, i_new = classify(new)
    if smooth:
        c_old, c_new = modal3x3(c_old), modal3x3(c_new)

    # change = class differs, cleaned with the 3x3 majority filter (as in the CUDA code)
    raw_change = (c_old != c_new) & valid
    change = majority3x3(raw_change) & valid & (c_old != c_new)
    # "after" map used for statistics: a pixel only switches class if the change is spatially coherent
    c_after = np.where(change, c_new, c_old)

    enc = c_old[valid].astype(np.int64) * NCLASS + c_after[valid]
    T = np.bincount(enc, minlength=NCLASS * NCLASS).reshape(NCLASS, NCLASS)

    classes = []
    for c in range(NCLASS):
        before = int(T[c].sum()); after = int(T[:, c].sum())
        gained = after - int(T[c, c]); lost = before - int(T[c, c])
        classes.append({
            "key": KEYS[c], "name": NAMES[c], "color": "#%02x%02x%02x" % tuple(COLORS[c]),
            "before_px": before, "after_px": after,
            "before_km2": round(before * km2, 3), "after_km2": round(after * km2, 3),
            "gained_km2": round(gained * km2, 3), "lost_km2": round(lost * km2, 3),
            "net_km2": round((after - before) * km2, 3),
            "before_pct": round(float(100 * before / valid.sum()), 2),
            "after_pct": round(float(100 * after / valid.sum()), 2),
            "change_pct": round(float(100 * (after - before) / before), 2) if before else None,
            "gained_from": {NAMES[o]: round(int(T[o, c]) * km2, 3) for o in range(NCLASS) if o != c and T[o, c]},
            "lost_to": {NAMES[o]: round(int(T[c, o]) * km2, 3) for o in range(NCLASS) if o != c and T[c, o]},
        })

    transitions = sorted(
        ({"from": NAMES[a], "to": NAMES[b], "km2": round(int(T[a, b]) * km2, 3),
          "pct": round(float(100 * T[a, b] / valid.sum()), 2)}
         for a in range(NCLASS) for b in range(NCLASS) if a != b and T[a, b] > 0),
        key=lambda x: -x["km2"])

    # independent spectral evidence check (team's verification engine)
    ver = verify_change({k: old[k] for k in REQUIRED}, {k: new[k] for k in REQUIRED},
                        None, None)
    conf = ver["confidence_map"].astype(np.float32)
    changed_conf = conf[change]
    corroborated = ver["verified_map"].astype(bool) & change

    # ---------------- images
    tc_old, tc_new = true_color(old, valid), true_color(new, valid)
    gained_rgb = overlay(tc_new, change, COLORS[c_after])
    lost_rgb = overlay(tc_old, change, COLORS[c_old])
    per_class = {}
    for c in range(NCLASS):
        g = change & (c_after == c); l = change & (c_old == c)
        img = _grey_base(tc_new)
        img[(c_old == c) & ~change & valid] = (COLORS[c] * 0.35 + 30).astype(np.uint8)  # stable
        img[g] = [34, 197, 94]
        img[l] = [239, 68, 68]
        per_class[KEYS[c]] = _png(img)
    heat = np.zeros((H, W, 3), np.uint8)
    heat[..., :] = _grey_base(tc_new)
    cm = np.clip(conf / 100.0, 0, 1)
    sel = change
    heat[sel] = np.stack([255 * cm[sel], 200 * (1 - cm[sel]) + 40, 40 + 0 * cm[sel]], -1).astype(np.uint8)

    images = {
        "before_rgb": _png(tc_old, fmt="JPEG"),
        "after_rgb": _png(tc_new, fmt="JPEG"),
        "before_class": _png(class_rgb(c_old, valid)),
        "after_class": _png(class_rgb(c_after, valid)),
        "gained": _png(gained_rgb),
        "lost": _png(lost_rgb),
        "confidence": _png(heat),
        "per_class": per_class,
    }

    total_valid = int(valid.sum())
    insights = build_insights(classes, transitions, year_before, year_after,
                              float(100 * change.sum() / total_valid))

    return {
        "status": "success",
        "source": source,
        "location": location,
        "year_before": str(year_before),
        "year_after": str(year_after),
        "grid": {"width": W, "height": H, "pixel_size_m": pixel_size_m,
                 "total_area_km2": round(H * W * km2, 3),
                 "valid_area_km2": round(total_valid * km2, 3),
                 "valid_pct": round(100 * total_valid / valid.size, 2)},
        "metrics": {
            "changed_km2": round(int(change.sum()) * km2, 3),
            "changed_pct": round(float(100 * change.sum() / total_valid), 2),
            "raw_changed_pct": round(float(100 * raw_change.sum() / total_valid), 2),
            "corroborated_pct_of_changes": round(float(100 * corroborated.sum() / max(change.sum(), 1)), 1),
            "mean_confidence": round(float(changed_conf.mean()), 1) if changed_conf.size else 0.0,
            "mean_ndvi_before": round(float(i_old["ndvi"][valid].mean()), 4),
            "mean_ndvi_after": round(float(i_new["ndvi"][valid].mean()), 4),
            "processing_seconds": round(time.perf_counter() - t0, 2),
        },
        "classes": classes,
        "transition_matrix": {"labels": NAMES, "km2": (T * km2).round(3).tolist(), "pixels": T.tolist()},
        "top_transitions": transitions[:8],
        "insights": insights,
        "images": images,
    }


def build_insights(classes, transitions, yb, ya, changed_pct):
    out = []
    total = sum(c["before_km2"] for c in classes) or 1
    for c in sorted(classes, key=lambda c: -abs(c["net_km2"])):
        if abs(c["net_km2"]) < 0.005 * total:
            continue
        verb = "grew" if c["net_km2"] > 0 else "shrank"
        pct = f" ({c['change_pct']:+.1f}%)" if c["change_pct"] is not None else ""
        src_map = c["gained_from"] if c["net_km2"] > 0 else c["lost_to"]
        src = max(src_map.items(), key=lambda kv: kv[1]) if src_map else None
        tail = ""
        if src:
            tail = (f", mostly taking over former {src[0].lower()} land ({src[1]:.2f} km²)"
                    if c["net_km2"] > 0 else f", mostly turning into {src[0].lower()} ({src[1]:.2f} km²)")
        out.append(f"{c['name']} {verb} from {c['before_km2']:.2f} km² in {yb} to "
                   f"{c['after_km2']:.2f} km² in {ya}{pct}{tail}.")
    if transitions:
        t = transitions[0]
        out.append(f"The biggest single change is {t['from']} → {t['to']}: {t['km2']:.2f} km² ({t['pct']:.1f}% of the area).")
    out.append(f"In total {changed_pct:.1f}% of the area changed land-cover class between {yb} and {ya}.")
    return out
