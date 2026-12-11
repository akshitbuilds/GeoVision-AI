# GeoVision AI: 5-year land-cover change detection

GeoVision AI compares two satellite images of the same place taken 5 years apart (for example 2021 and 2026). It classifies every 10 m pixel as **water, vegetation, built-up or bare soil** and shows:

- **What was there 5 years ago and is gone now**: a "lost" map, plus the km² each class lost
- **What is new now**: a "gained" map, plus the km² each class gained
- Before and after land-cover maps and true-colour satellite images, with a swipe slider
- A transition matrix (for example, how many km² of vegetation became built-up)
- A confidence score for every change, from the team's spectral evidence engine
- A CPU benchmark comparing sequential and parallel processing (a CUDA version is included)

There are three data sources:

| Mode | What it uses | Internet |
|---|---|---|
| **Demo landscape** | A synthetic 6 × 6 km town, lake, forest and farmland whose true answer is known, so accuracy can be measured (≈99.5 %) | No |
| **Real satellite** | Free Sentinel-2 L2A imagery from Microsoft Planetary Computer for any lat/lon. Uses a cloud-masked median of the clearest scenes in the same months of both years | Yes |
| **Upload** | Your own two GeoTIFFs (exported from Google Earth Engine, QGIS and similar tools) | No |

---

## 1. Run it

You need **Python 3.10+** and **Node.js 18+**.

### Backend (terminal 1)
```bash
cd backend
python -m venv venv
# Windows: venv\Scripts\activate      Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```
Open http://127.0.0.1:8000/docs to see and try every API endpoint.

### Frontend (terminal 2)
```bash
cd frontend
npm install
npm run dev
```
Open http://localhost:5173.

### Test
```bash
cd backend
python -m pytest -q test_api.py
```

---

## 2. Demo script

1. **Analyze → Demo landscape → Run demo analysis.** Point out the key findings: built-up grew about 270 % and the lake lost half its area. Also note the model accuracy of 99.5 % against the known answer.
2. **Before vs After.** Drag the slider across the 2021 and 2026 maps, then switch to *Satellite photo*.
3. **Gains & Losses.** Show "What was there in 2021 and is gone now" next to "What is new in 2026". Click *Water* and *Built-up* in the table.
4. **Transitions.** Show the from → to matrix and the evidence check.
5. **Analyze → Real satellite.** Choose *Navi Mumbai Airport* (built between 2021 and 2025) or *Noida International Airport, Jewar*, then click **Download & analyze**. It takes 30–120 s the first time and is cached after that.
6. **Performance.** Run the multiprocessing benchmark.

---

## 3. How it works

```
Sentinel-2 bands (B02 blue, B03 green, B04 red, B08 NIR, B11 SWIR)
   │  cloud / shadow removal with the SCL band, median of up to 3 clear scenes
   ▼
Indices: NDVI, NDWI, MNDWI, NDBI, BSI, redness
   ▼
Rule classifier (per pixel, both years)
   water      : NDWI > 0.20  or (MNDWI > 0.30 and NDVI < 0.10)
   vegetation : NDVI > 0.40
   built-up   : grey surfaces (redness < 0.15, BSI < 0.15)
   bare soil  : everything else (reddish/brown, bright soil)
   ▼  3×3 modal smoothing
Change = class differs, cleaned with a 3×3 majority filter
   ▼
Transition matrix → areas before/after, gained, lost, net (km²)
   ▼
verification.py: ΔNDVI/ΔNDWI/ΔNDBI evidence → confidence 0–100
```

### Files

```
backend/
  main.py                        FastAPI app (all endpoints)
  lulc_engine.py                 Classifier, change detection, statistics, map images
  sentinel_fetch.py              Real Sentinel-2 download + cloud-free composite
  scene_generator.py             Realistic synthetic 5-year demo scene
  verification.py                Evidence-based change verification (original)
  lulc_change_multiprocessing.py CPU-parallel benchmark (original)
  lulc_change_cuda.cu            GPU version (original, needs an NVIDIA GPU + nvcc)
  benchmark.py                   Parser for the benchmark output (from the original main.py)
  test_api.py                    End-to-end tests
frontend/
  src/App.jsx, src/App.css       Dashboard
```

### API

| Method | Path | Purpose |
|---|---|---|
| POST | `/analyze/demo` | Demo landscape |
| POST | `/analyze/sentinel` | `{lat, lon, size_km, year_before, year_after, month_start, month_end, max_cloud}` |
| POST | `/analyze/upload` | multipart: `before`, `after` GeoTIFFs, `year_before`, `year_after`, `band_order` |
| GET | `/presets` | Example locations |
| POST | `/run-demo` | Parallel benchmark |
| POST | `/verify-change` | Original verification endpoint |

---

## 4. Get your own GeoTIFFs from Google Earth Engine

Paste this into https://code.earthengine.google.com, change the point and years, and run it. It exports two files to Google Drive that you can upload on the *Upload GeoTIFFs* tab.

```javascript
var point = ee.Geometry.Point([77.70, 12.90]);          // lon, lat
var region = point.buffer(3000).bounds();                // 6 x 6 km
function composite(year) {
  return ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(region)
    .filterDate(year + '-01-01', year + '-03-31')
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20))
    .map(function (img) {
      var scl = img.select('SCL');
      var ok = scl.neq(3).and(scl.neq(8)).and(scl.neq(9)).and(scl.neq(10));
      return img.updateMask(ok);
    })
    .median()
    .select(['B2', 'B3', 'B4', 'B8', 'B11'], ['B02', 'B03', 'B04', 'B08', 'B11'])
    .toFloat();
}
[2021, 2026].forEach(function (y) {
  Export.image.toDrive({image: composite(y), description: 'geovision_' + y,
    region: region, scale: 10, crs: 'EPSG:32643', maxPixels: 1e9});
});
```

---

## 5. Limitations (be upfront about these in the demo)

- The classifier is **rule-based** (thresholds on spectral indices), not trained on labels. The thresholds suit dry-season Indian imagery and may need tuning elsewhere.
- Built-up and bare soil are the hardest pair to separate. Dry fields, construction sites and sandy riverbeds can be confused.
- Compare the **same months** in both years. Otherwise seasonal crop or monsoon differences show up as "change".
- The demo-scene accuracy (99.5 %) is measured on synthetic data. Real-image accuracy should be checked against a reference such as ESA WorldCover or field visits.
- A natural next step is to train a Random Forest or U-Net on these indices using ESA WorldCover labels.
