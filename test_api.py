"""
End-to-end tests:  python -m pytest -q test_api.py      (or: python test_api.py)
Covers demo analysis, GeoTIFF upload, Sentinel-2 compositing (with local
files standing in for the cloud scenes) and the original benchmark.
"""
import io

import numpy as np
import rasterio
from fastapi.testclient import TestClient
from rasterio.transform import from_origin

from main import app
from scene_generator import generate_pair

client = TestClient(app)


def _tif_bytes(bands: dict, names, transform=None, crs="EPSG:32643"):
    H, W = bands[names[0]].shape
    buf = io.BytesIO()
    with rasterio.MemoryFile() as mem:
        with mem.open(driver="GTiff", width=W, height=H, count=len(names), dtype="float32",
                      crs=crs, transform=transform or from_origin(790000, 1440000, 10, 10)) as dst:
            for i, n in enumerate(names, 1):
                dst.write(bands[n].astype(np.float32), i)
                dst.set_band_description(i, n)
        buf.write(mem.read())
    return buf.getvalue()


def test_health():
    assert client.get("/health").json()["status"] == "healthy"


def test_demo():
    r = client.post("/analyze/demo", json={"size": 300})
    assert r.status_code == 200, r.text
    d = r.json()
    names = {c["name"]: c for c in d["classes"]}
    assert names["Built-up"]["net_km2"] > 0          # town grew
    assert names["Water"]["net_km2"] < 0             # lake shrank
    assert d["accuracy"]["before_pct"] > 95
    assert d["images"]["before_class"].startswith("data:image/png")
    m = np.array(d["transition_matrix"]["pixels"])
    assert m.sum() > 0.95 * 300 * 300


def test_upload_geotiff():
    b, a, _, _ = generate_pair(256, seed=3)
    names = ["B02", "B03", "B04", "B08", "B11"]
    files = {"before": ("y2021.tif", _tif_bytes(b, names), "image/tiff"),
             "after": ("y2026.tif", _tif_bytes(a, names), "image/tiff")}
    r = client.post("/analyze/upload", files=files, data={"year_before": "2021", "year_after": "2026"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["grid"]["pixel_size_m"] == 10
    assert abs(d["grid"]["total_area_km2"] - 256 * 256 * 1e-4) < 1e-3
    # 0-1 reflectance, 4 bands, no descriptions -> still works
    b4 = {k: v / 10000 for k, v in b.items()}
    a4 = {k: v / 10000 for k, v in a.items()}
    n4 = ["B03", "B04", "B08", "B11"]
    files = {"before": ("a.tif", _tif_bytes(b4, n4), "image/tiff"),
             "after": ("b.tif", _tif_bytes(a4, n4), "image/tiff")}
    r = client.post("/analyze/upload", files=files)
    assert r.status_code == 200, r.text


def test_upload_bad_file():
    r = client.post("/analyze/upload", files={"before": ("x.tif", b"nope", "image/tiff"),
                                               "after": ("y.tif", b"nope", "image/tiff")})
    assert r.status_code == 400


def test_sentinel_composite_with_local_files(tmp_path):
    """Simulates Planetary Computer: three scenes, one cloudy, read through the real warp code."""
    from sentinel_fetch import composite, read_scene

    b, _, _, _ = generate_pair(200, seed=5)
    tr = from_origin(790000, 1440000, 10, 10)
    grid = {"crs": "EPSG:32643", "transform": from_origin(790200, 1439800, 10, 10),
            "width": 150, "height": 150, "res": 10}
    scenes = []
    for s in range(3):
        hrefs = {}
        for k in ["B02", "B03", "B04", "B08", "B11"]:
            p = tmp_path / f"s{s}_{k}.tif"
            arr = (b[k] + 1000).astype(np.uint16)          # baseline-04.00 style offset
            if k == "B11":                                  # 20 m band
                arr = arr[::2, ::2]
                t = from_origin(790000, 1440000, 20, 20)
            else:
                t = tr
            with rasterio.open(p, "w", driver="GTiff", width=arr.shape[1], height=arr.shape[0],
                               count=1, dtype="uint16", crs="EPSG:32643", transform=t, nodata=0) as dst:
                dst.write(arr, 1)
            hrefs[k] = str(p)
        scl = np.full((200, 200), 4, np.uint8)
        if s == 0:
            scl[:100, :100] = 9                             # cloud in scene 0
        p = tmp_path / f"s{s}_SCL.tif"
        with rasterio.open(p, "w", driver="GTiff", width=200, height=200, count=1, dtype="uint8",
                           crs="EPSG:32643", transform=tr) as dst:
            dst.write(scl, 1)
        hrefs["SCL"] = str(p)
        scenes.append(read_scene(hrefs, grid, offset=1000.0))
    assert np.isnan(scenes[0]["B04"][:70, :70]).all()        # cloud removed
    comp, valid = composite(scenes)
    assert valid.mean() > 0.99
    # offset removed: composite matches the original reflectance closely
    orig = b["B04"][20:170, 20:170]
    assert np.median(np.abs(comp["B04"] - orig)) < 5


def test_benchmark():
    r = client.post("/run-demo?width=256&height=256")
    assert r.status_code == 200, r.text
    assert r.json()["performance"]["speedup"] is not None


if __name__ == "__main__":
    import pathlib
    import tempfile
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            if "tmp_path" in fn.__code__.co_varnames:
                fn(pathlib.Path(tempfile.mkdtemp()))
            else:
                fn()
            print("PASS", name)
