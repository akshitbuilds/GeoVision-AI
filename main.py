"""
GeoVision AI - FastAPI backend

Run:   uvicorn main:app --reload --port 8000        (from the backend/ folder)
Docs:  http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import io
import math
import subprocess
import sys
import threading
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from benchmark import extract_results
from lulc_engine import analyze
from scene_generator import generate_pair
from verification import verify_change

app = FastAPI(title="GeoVision AI API",
              description="5-year land-cover change detection: water, vegetation, built-up, bare soil",
              version="3.0")

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

BACKEND_DIR = Path(__file__).resolve().parent
LULC_SCRIPT = BACKEND_DIR / "lulc_change_multiprocessing.py"

PRESETS = [
    {"name": "Navi Mumbai Airport (new airport built)", "lat": 18.990, "lon": 73.070, "size_km": 6},
    {"name": "Noida International Airport, Jewar", "lat": 28.170, "lon": 77.610, "size_km": 6},
    {"name": "Kempegowda Airport, Bengaluru", "lat": 13.199, "lon": 77.706, "size_km": 6},
    {"name": "Sarjapur Road, Bengaluru (urban sprawl)", "lat": 12.900, "lon": 77.700, "size_km": 6},
    {"name": "Bellandur Lake, Bengaluru", "lat": 12.935, "lon": 77.665, "size_km": 5},
    {"name": "Ramaiah Institute of Technology, Bengaluru", "lat": 13.031, "lon": 77.565, "size_km": 4},
]

_cache: dict = {}
_cache_lock = threading.Lock()


# ------------------------------------------------------------------ basic
@app.get("/")
def home():
    return {"message": "GeoVision AI Backend is running!", "status": "success", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "healthy", "service": "GeoVision AI"}


@app.get("/presets")
def presets():
    return PRESETS


# ------------------------------------------------------------------ 1. demo scene
class DemoRequest(BaseModel):
    size: int = Field(600, ge=128, le=2000, description="pixels per side (10 m pixels)")
    seed: int = 7
    year_before: int = 2021
    year_after: int = 2026


@app.post("/analyze/demo")
def analyze_demo(req: DemoRequest = DemoRequest()):
    key = ("demo", req.size, req.seed, req.year_before, req.year_after)
    if key in _cache:
        return _cache[key]
    before, after, truth0, truth1 = generate_pair(req.size, req.seed)
    res = analyze(before, after, year_before=req.year_before, year_after=req.year_after,
                  pixel_size_m=10, source="Synthetic demo scene (Sentinel-2-like bands)",
                  location="Demo landscape: town, lake, forest and farmland")
    from lulc_engine import classify, modal3x3
    acc0 = float((modal3x3(classify(before)[0]) == truth0).mean() * 100)
    acc1 = float((modal3x3(classify(after)[0]) == truth1).mean() * 100)
    res["accuracy"] = {"before_pct": round(acc0, 2), "after_pct": round(acc1, 2),
                       "note": "Pixel accuracy against the known ground truth of the demo scene"}
    with _cache_lock:
        _cache[key] = res
    return res


# ------------------------------------------------------------------ 2. real Sentinel-2
class SentinelRequest(BaseModel):
    lat: float = Field(..., ge=-80, le=84)
    lon: float = Field(..., ge=-180, le=180)
    size_km: float = Field(6, ge=1, le=20)
    year_before: int = Field(2021, ge=2017)
    year_after: int = Field(2026, ge=2017)
    month_start: int = Field(1, ge=1, le=12)
    month_end: int = Field(3, ge=1, le=12)
    max_cloud: float = Field(20, ge=1, le=100)
    n_scenes: int = Field(3, ge=1, le=6)
    place_name: Optional[str] = None


@app.post("/analyze/sentinel")
def analyze_sentinel(req: SentinelRequest):
    if req.month_end < req.month_start:
        raise HTTPException(400, "month_end must be >= month_start")
    key = ("s2",) + tuple(req.model_dump().values())
    if key in _cache:
        return _cache[key]
    try:
        from sentinel_fetch import fetch_pair
    except ImportError as e:
        raise HTTPException(500, f"Install satellite libraries first: pip install -r requirements.txt ({e})")
    log = []
    try:
        b0, b1, v0, v1, meta = fetch_pair(req.lat, req.lon, req.size_km, req.year_before, req.year_after,
                                          (req.month_start, req.month_end), req.max_cloud, req.n_scenes,
                                          log=log.append)
    except RuntimeError as e:
        raise HTTPException(404, str(e))
    except Exception as e:
        raise HTTPException(502, f"Could not download Sentinel-2 data (internet needed): {e}")
    try:
        res = analyze(b0, b1, year_before=req.year_before, year_after=req.year_after,
                      pixel_size_m=meta["pixel_size_m"], old_valid=v0, new_valid=v1,
                      source="Sentinel-2 L2A, Microsoft Planetary Computer (cloud-masked median composite)",
                      location=req.place_name or f"{req.lat:.4f}, {req.lon:.4f}")
    except ValueError as e:
        raise HTTPException(422, str(e))
    res["scenes"] = meta
    res["log"] = log
    res["center"] = {"lat": req.lat, "lon": req.lon, "size_km": req.size_km}
    with _cache_lock:
        _cache[key] = res
    return res


# ------------------------------------------------------------------ 3. upload GeoTIFFs
S2_NAMES = ["B02", "B03", "B04", "B08", "B11"]


def _band_names(src, band_order: str):
    if band_order and band_order.lower() != "auto":
        names = [b.strip().upper() for b in band_order.split(",")]
        if len(names) != src.count:
            raise ValueError(f"band_order lists {len(names)} bands but the file has {src.count}")
        return names
    desc = [(d or "").upper() for d in src.descriptions]
    if all(d in S2_NAMES + ["SCL"] for d in desc if d) and sum(d in S2_NAMES for d in desc) >= 4:
        return desc
    if src.count == 5:
        return S2_NAMES
    if src.count == 4:
        return ["B03", "B04", "B08", "B11"]
    if src.count >= 6:   # e.g. Landsat-style stacks are not supported automatically
        raise ValueError("Cannot guess band order for >5 bands - pass band_order, e.g. B02,B03,B04,B08,B11,...")
    raise ValueError("GeoTIFF needs 4 bands (B03,B04,B08,B11) or 5 bands (B02,B03,B04,B08,B11)")


def _read_tif(data: bytes, band_order: str, ref=None):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.io import MemoryFile
    from rasterio.vrt import WarpedVRT

    with MemoryFile(data) as mem, mem.open() as src:
        names = _band_names(src, band_order)
        if ref is not None and (src.crs != ref["crs"] or src.transform != ref["transform"]
                                or src.width != ref["width"] or src.height != ref["height"]):
            with WarpedVRT(src, crs=ref["crs"], transform=ref["transform"], width=ref["width"],
                           height=ref["height"], resampling=Resampling.bilinear) as vrt:
                arr = vrt.read().astype(np.float32)
        else:
            arr = src.read().astype(np.float32)
        if src.nodata is not None:
            arr[:, (arr == src.nodata).any(0)] = np.nan
        info = {"crs": src.crs, "transform": src.transform, "width": src.width, "height": src.height}
        res = abs(src.transform.a)
        if src.crs is not None and src.crs.is_geographic:
            lat = src.transform.f + src.transform.e * src.height / 2
            res = res * 111_320 * math.cos(math.radians(lat))
        elif src.crs is None:
            res = 10.0
    bands = {n: arr[i] for i, n in enumerate(names) if n in S2_NAMES}
    valid = np.all([np.isfinite(b) for b in bands.values()], axis=0)
    if "SCL" in names:
        from sentinel_fetch import BAD_SCL
        valid &= ~np.isin(arr[names.index("SCL")], BAD_SCL)
    bands = {k: np.nan_to_num(v, nan=0.0) for k, v in bands.items()}
    return bands, valid, info, res


@app.post("/analyze/upload")
async def analyze_upload(before: UploadFile = File(...), after: UploadFile = File(...),
                         year_before: str = Form("Before"), year_after: str = Form("After"),
                         band_order: str = Form("auto"), place_name: str = Form("Uploaded images")):
    try:
        b0, v0, ref, res_m = _read_tif(await before.read(), band_order)
        b1, v1, _, _ = _read_tif(await after.read(), band_order, ref)
        if b0["B03"].size > 4_000_000:
            raise ValueError("Image too large for interactive analysis (max ~2000 x 2000 pixels) - crop it first")
        out = analyze(b0, b1, year_before=year_before, year_after=year_after, pixel_size_m=res_m,
                      old_valid=v0, new_valid=v1, location=place_name,
                      source=f"Uploaded GeoTIFFs: {before.filename} vs {after.filename}")
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(400, f"Could not read the GeoTIFFs: {e}")
    return out


# ------------------------------------------------------------------ 4. performance benchmark (original)
@app.post("/run-demo")
def run_demo(width: int = 1024, height: int = 1024):
    if not LULC_SCRIPT.exists():
        raise HTTPException(404, "LULC multiprocessing script not found")
    try:
        r = subprocess.run([sys.executable, str(LULC_SCRIPT), str(width), str(height)],
                           cwd=str(BACKEND_DIR), capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        raise HTTPException(504, "LULC processing took too long")
    if r.returncode != 0:
        raise HTTPException(500, r.stderr[-3000:])
    try:
        data = extract_results(r.stdout)
    except ValueError as e:
        raise HTTPException(500, f"{e}\n{r.stdout[-2000:]}")
    return {"status": "success", "message": "Benchmark completed", **data, "output": r.stdout}


# ------------------------------------------------------------------ 5. verification (original)
class VerificationRequest(BaseModel):
    old_bands: dict
    new_bands: dict
    old_scl: Optional[list] = None
    new_scl: Optional[list] = None


@app.post("/verify-change")
def verify_land_change(data: VerificationRequest):
    try:
        old = {k: np.asarray(v, np.float32) for k, v in data.old_bands.items()}
        new = {k: np.asarray(v, np.float32) for k, v in data.new_bands.items()}
        res = verify_change(old, new,
                            np.asarray(data.old_scl) if data.old_scl is not None else None,
                            np.asarray(data.new_scl) if data.new_scl is not None else None)
    except (ValueError, TypeError) as e:
        raise HTTPException(400, str(e))
    s = res["summary"]
    return {"status": "success", "summary": s, "transition_matrix": res["transition_matrix"].tolist()}


@app.get("/api-info")
def api_info():
    return {"project": "GeoVision AI", "version": "3.0",
            "endpoints": {"demo": "POST /analyze/demo", "sentinel": "POST /analyze/sentinel",
                          "upload": "POST /analyze/upload", "benchmark": "POST /run-demo",
                          "verification": "POST /verify-change", "presets": "GET /presets",
                          "docs": "/docs"}}
