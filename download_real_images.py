"""
Download REAL Sentinel-2 satellite images (before + after) as GeoTIFF files,
ready to upload on the dashboard's "Upload GeoTIFFs" tab.

Free data from Microsoft Planetary Computer - no account needed, needs internet.

Examples (run inside backend/ with the venv active):
    python download_real_images.py navi_mumbai
    python download_real_images.py jewar
    python download_real_images.py bengaluru_airport
    python download_real_images.py sarjapur
    python download_real_images.py rit
    python download_real_images.py --lat 12.90 --lon 77.70 --name my_place
    python download_real_images.py navi_mumbai --before 2020 --after 2025 --size 8

Output (in backend/real_images/):
    <name>_2021.tif   <- upload as "Older image"
    <name>_2026.tif   <- upload as "Recent image"
    <name>_2021.png / <name>_2026.png  <- normal-colour previews (do not upload)
"""

import argparse
from pathlib import Path

import numpy as np

PLACES = {
    "navi_mumbai": ("Navi Mumbai Airport", 18.990, 73.070, 6),
    "jewar": ("Noida International Airport, Jewar", 28.170, 77.610, 6),
    "bengaluru_airport": ("Kempegowda Airport, Bengaluru", 13.199, 77.706, 6),
    "sarjapur": ("Sarjapur Road, Bengaluru", 12.900, 77.700, 6),
    "bellandur": ("Bellandur Lake, Bengaluru", 12.935, 77.665, 5),
    "rit": ("Ramaiah Institute of Technology, Bengaluru", 13.031, 77.565, 4),
}
BANDS = ["B02", "B03", "B04", "B08", "B11"]


def save_tif(path, bands, valid, grid):
    import rasterio
    with rasterio.open(path, "w", driver="GTiff", width=grid["width"], height=grid["height"],
                       count=len(BANDS), dtype="uint16", crs=grid["crs"],
                       transform=grid["transform"], nodata=0, compress="deflate") as dst:
        for i, b in enumerate(BANDS, 1):
            arr = np.where(valid, np.clip(bands[b], 1, 10000), 0).astype(np.uint16)
            dst.write(arr, i)
            dst.set_band_description(i, b)


def save_preview(path, bands, valid):
    from PIL import Image
    from lulc_engine import true_color
    Image.fromarray(true_color(bands, valid)).save(path)


def main():
    ap = argparse.ArgumentParser(description="Download real before/after Sentinel-2 GeoTIFFs")
    ap.add_argument("place", nargs="?", choices=list(PLACES), help="preset place")
    ap.add_argument("--lat", type=float)
    ap.add_argument("--lon", type=float)
    ap.add_argument("--name", default="my_place")
    ap.add_argument("--size", type=float, help="area size in km (default 6)")
    ap.add_argument("--before", type=int, default=2021)
    ap.add_argument("--after", type=int, default=2026)
    ap.add_argument("--months", default="1-3", help="month range used in BOTH years, e.g. 1-3")
    ap.add_argument("--cloud", type=float, default=20, help="max cloud %% per scene")
    a = ap.parse_args()

    if a.place:
        label, lat, lon, size = PLACES[a.place]
        name = a.place
    elif a.lat is not None and a.lon is not None:
        label, lat, lon, size, name = a.name, a.lat, a.lon, 6, a.name
    else:
        ap.error("give a preset place (e.g. navi_mumbai) or --lat and --lon")
    size = a.size or size
    m1, m2 = (int(x) for x in a.months.split("-"))

    from sentinel_fetch import fetch_year, target_grid

    out = Path(__file__).resolve().parent / "real_images"
    out.mkdir(exist_ok=True)
    grid = target_grid(lat, lon, size)
    print(f"{label}  ({lat}, {lon})  {size} x {size} km")

    for year in (a.before, a.after):
        print(f"\nDownloading Sentinel-2 for {year} (months {m1}-{m2}) ...")
        bands, valid, used, _ = fetch_year(lat, lon, size, year, (m1, m2), a.cloud)
        tif = out / f"{name}_{year}.tif"
        save_tif(tif, bands, valid, grid)
        save_preview(out / f"{name}_{year}.png", bands, valid)
        print(f"  scenes used: {', '.join(s['date'] for s in used)}")
        print(f"  cloud-free coverage: {100 * valid.mean():.0f}%")
        print(f"  saved {tif}")

    print(f"\nDone. Upload {name}_{a.before}.tif (older) and {name}_{a.after}.tif (recent)"
          f" from {out} on the dashboard's 'Upload GeoTIFFs' tab.")


if __name__ == "__main__":
    main()
