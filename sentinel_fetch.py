"""
Real satellite data: download Sentinel-2 L2A imagery for any place on Earth
for two years (e.g. 2021 and 2026) from Microsoft Planetary Computer (free,
no account or API key needed).

For each year we
  1. search scenes over the area in the chosen months with < max_cloud % cloud,
  2. take the clearest few scenes,
  3. read only the needed window of each band (Cloud-Optimised GeoTIFF over HTTP),
     reprojected to one common 10 m UTM grid (B11 is 20 m -> resampled),
  4. remove clouds / shadows / no-data with the SCL scene-classification band,
  5. take the per-pixel median -> one clean cloud-free composite.

Needs internet access.  pip install pystac-client planetary-computer rasterio
"""

from __future__ import annotations

import calendar
import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "sentinel-2-l2a"
BANDS = ["B02", "B03", "B04", "B08", "B11"]
# SCL classes to drop: no data, saturated, cloud shadow, cloud (med/high), cirrus, snow
BAD_SCL = [0, 1, 3, 8, 9, 10, 11]

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif,.TIF,.tiff")
os.environ.setdefault("GDAL_HTTP_MULTIRANGE", "YES")
os.environ.setdefault("GDAL_HTTP_MERGE_CONSECUTIVE_RANGES", "YES")


def utm_epsg(lat: float, lon: float) -> int:
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def target_grid(lat: float, lon: float, size_km: float, res: float = 10.0):
    """Square UTM grid centred on (lat, lon)."""
    from rasterio.transform import from_origin
    from rasterio.warp import transform as warp_transform

    epsg = utm_epsg(lat, lon)
    xs, ys = warp_transform("EPSG:4326", f"EPSG:{epsg}", [lon], [lat])
    x, y = xs[0], ys[0]
    n = int(round(size_km * 1000 / res))
    half = n * res / 2
    transform = from_origin(x - half, y + half, res, res)
    # lon/lat bbox for the STAC search (slightly padded)
    d_lat = size_km / 111.0 / 2 * 1.1
    d_lon = d_lat / max(math.cos(math.radians(lat)), 0.1)
    bbox = [lon - d_lon, lat - d_lat, lon + d_lon, lat + d_lat]
    return {"crs": f"EPSG:{epsg}", "transform": transform, "width": n, "height": n,
            "bbox": bbox, "res": res}


def search_scenes(bbox, year: int, months=(1, 3), max_cloud: float = 20, limit: int = 30):
    import planetary_computer
    import pystac_client

    m1, m2 = months
    last = calendar.monthrange(year, m2)[1]
    catalog = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)
    search = catalog.search(collections=[COLLECTION], bbox=bbox,
                            datetime=f"{year}-{m1:02d}-01/{year}-{m2:02d}-{last}",
                            query={"eo:cloud_cover": {"lt": max_cloud}}, limit=limit)
    items = list(search.items())
    items.sort(key=lambda it: it.properties.get("eo:cloud_cover", 100))
    return items


def _offset(item) -> float:
    """Processing baseline 04.00+ (from Jan 2022) adds +1000 to reflectances."""
    pb = str(item.properties.get("s2:processing_baseline", "00.00"))
    try:
        return 1000.0 if float(pb) >= 4.0 else 0.0
    except ValueError:
        return 0.0


def read_window(href: str, grid: dict, nearest: bool = False) -> np.ndarray:
    """Read any raster (local path or URL) warped onto `grid`. 0 = no data."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT

    with rasterio.open(href) as src:
        with WarpedVRT(src, crs=grid["crs"], transform=grid["transform"],
                       width=grid["width"], height=grid["height"],
                       resampling=Resampling.nearest if nearest else Resampling.bilinear,
                       src_nodata=0, nodata=0) as vrt:
            return vrt.read(1).astype(np.float32)


def read_scene(hrefs: dict, grid: dict, offset: float = 0.0) -> dict:
    """hrefs: {'B02': url, ..., 'SCL': url}. Returns bands with clouds set to NaN."""
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {k: ex.submit(read_window, h, grid, k == "SCL") for k, h in hrefs.items()}
        data = {k: f.result() for k, f in futs.items()}
    bad = np.zeros((grid["height"], grid["width"]), bool)
    if "SCL" in data:
        bad |= np.isin(data.pop("SCL").astype(np.uint8), BAD_SCL)
    for k in BANDS:
        b = data[k]
        bad |= b <= 0
        data[k] = np.maximum(b - offset, 1.0)
    for k in BANDS:
        data[k][bad] = np.nan
    return data


def composite(scenes: list[dict]) -> tuple[dict, np.ndarray]:
    """Per-pixel median of several cloud-masked scenes."""
    out = {}
    for k in BANDS:
        stack = np.stack([s[k] for s in scenes])
        with np.errstate(all="ignore"):
            out[k] = np.nanmedian(stack, axis=0).astype(np.float32)
    valid = np.all([np.isfinite(out[k]) & (out[k] > 0) for k in BANDS], axis=0)
    for k in BANDS:
        out[k] = np.where(valid, out[k], 0).astype(np.float32)
    return out, valid


def fetch_year(lat, lon, size_km, year, months=(1, 3), max_cloud=20, n_scenes=3, log=print):
    grid = target_grid(lat, lon, size_km)
    items = search_scenes(grid["bbox"], year, months, max_cloud)
    if not items:
        raise RuntimeError(f"No Sentinel-2 scenes under {max_cloud}% cloud for {year} "
                           f"(months {months[0]}-{months[1]}). Try other months or a higher cloud limit.")
    scenes, used = [], []
    for it in items:
        if len(scenes) >= n_scenes:
            break
        hrefs = {k: it.assets[k].href for k in BANDS + ["SCL"]}
        s = read_scene(hrefs, grid, _offset(it))
        cover = np.isfinite(s["B04"]).mean()
        log(f"  {it.id}  cloud={it.properties.get('eo:cloud_cover', 0):.1f}%  usable={100 * cover:.0f}%")
        if cover < 0.05:
            continue
        scenes.append(s)
        used.append({"id": it.id, "date": str(it.datetime.date()) if it.datetime else None,
                     "cloud_cover": round(float(it.properties.get("eo:cloud_cover", 0)), 1)})
    if not scenes:
        raise RuntimeError(f"Scenes found for {year} but none cover the area cloud-free")
    bands, valid = composite(scenes)
    return bands, valid, used, grid


def fetch_pair(lat, lon, size_km=6, year_before=2021, year_after=2026, months=(1, 3),
               max_cloud=20, n_scenes=3, log=print):
    log(f"Searching Sentinel-2 for {year_before} ...")
    b0, v0, used0, grid = fetch_year(lat, lon, size_km, year_before, months, max_cloud, n_scenes, log)
    log(f"Searching Sentinel-2 for {year_after} ...")
    b1, v1, used1, _ = fetch_year(lat, lon, size_km, year_after, months, max_cloud, n_scenes, log)
    return b0, b1, v0, v1, {"before_scenes": used0, "after_scenes": used1,
                            "crs": grid["crs"], "pixel_size_m": grid["res"]}


if __name__ == "__main__":       # quick CLI test:  python sentinel_fetch.py 12.97 77.75
    import sys
    lat, lon = float(sys.argv[1]), float(sys.argv[2])
    b0, b1, v0, v1, meta = fetch_pair(lat, lon, 3)
    print(meta, b0["B04"].shape, v0.mean(), v1.mean())
