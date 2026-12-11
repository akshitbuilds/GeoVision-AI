"""
Demo scene generator: a realistic synthetic peri-urban landscape seen by
Sentinel-2 twice, 5 years apart (e.g. 2021 and 2026).

What happens between the two dates (the "ground truth" the model should find):
  * the town sprawls outwards and along the roads (vegetation/bare soil -> built-up)
  * a new housing layout replaces farmland in the south-east
  * a new ring road is built
  * the lake shrinks through encroachment (water -> bare soil / built-up)
  * part of the forest is cleared (vegetation -> bare soil)
  * a new tree plantation / park appears (bare soil -> vegetation)
  * normal crop rotation flips some fields between crop and fallow

Use this when no internet / no real satellite data is available. The output
is a pair of band dictionaries with the same keys as real Sentinel-2 data.
"""

import numpy as np
from scipy import ndimage

# surface reflectance x 10000 for B02, B03, B04, B08, B11
SPECTRA = {
    "water":       (600, 750, 450, 250, 120),
    "water_turbid": (800, 1000, 800, 500, 250),
    "forest":      (300, 600, 350, 3800, 1600),
    "crop":        (450, 850, 600, 3200, 1900),
    "scrub":       (600, 900, 900, 2600, 2300),
    "urban":       (1300, 1400, 1500, 1800, 2100),
    "roof":        (1900, 2000, 2100, 2400, 2600),
    "road":        (1100, 1150, 1200, 1350, 1500),
    "soil":        (1000, 1400, 1900, 2400, 3100),
    "fallow":      (900, 1200, 1600, 2200, 2800),
    "lakebed":     (1200, 1500, 1800, 2100, 2600),
}
TYPES = list(SPECTRA)
BANDS = ["B02", "B03", "B04", "B08", "B11"]


def _noise(shape, rng, scale, octaves=4):
    """Smooth fractal noise in [0, 1]."""
    H, W = shape
    out = np.zeros(shape, np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        s = max(2, int(scale * 2 ** o))
        small = rng.random((s, s)).astype(np.float32)
        big = ndimage.zoom(small, (H / s, W / s), order=3)[:H, :W]
        out += amp * big
        tot += amp
        amp *= 0.5
    out /= tot
    return (out - out.min()) / (out.max() - out.min() + 1e-6)


def _line_dist(fx, fy, p0, p1):
    (x0, y0), (x1, y1) = p0, p1
    dx, dy = x1 - x0, y1 - y0
    t = np.clip(((fx - x0) * dx + (fy - y0) * dy) / (dx * dx + dy * dy), 0, 1)
    return np.hypot(fx - (x0 + t * dx), fy - (y0 + t * dy))


def _landscape(size, rng_seed):
    rng = np.random.default_rng(rng_seed)
    H = W = size
    fy, fx = np.meshgrid(np.linspace(0, 1, H, dtype=np.float32),
                         np.linspace(0, 1, W, dtype=np.float32), indexing="ij")
    px = 1.0 / size
    n_big, n_mid, n_small = _noise((H, W), rng, 3), _noise((H, W), rng, 8), _noise((H, W), rng, 24)

    # farmland grid with jittered field boundaries
    warp_x = fx + 0.02 * (n_mid - 0.5)
    warp_y = fy + 0.02 * (_noise((H, W), rng, 8) - 0.5)
    fid = (np.floor(warp_x * 14).astype(int) * 31 + np.floor(warp_y * 11).astype(int) * 17) % 997
    field_r = np.random.default_rng(rng_seed + 1).random(1000)
    rot_r = np.random.default_rng(rng_seed + 2).random(1000)

    roads_old = [((0.0, 0.15), (1.0, 0.95)),            # highway
                 ((0.55, 0.0), (0.52, 1.0)),            # N-S road
                 ((0.0, 0.55), (1.0, 0.50))]            # E-W road
    road_new = [((0.25, 0.25), (0.85, 0.22)), ((0.85, 0.22), (0.88, 0.80))]   # new ring road
    d_road_old = np.min([_line_dist(fx, fy, *r) for r in roads_old], axis=0)
    d_road_new = np.min([_line_dist(fx, fy, *r) for r in road_new], axis=0)

    town_d = np.hypot(fx - 0.55, fy - 0.53) + 0.06 * (n_mid - 0.5)
    lake_d = np.hypot((fx - 0.22) / 1.2, fy - 0.72) + 0.05 * (n_mid - 0.5)
    river = np.abs(fx - (0.18 + 0.05 * np.sin(fy * 9))) < 0.007
    river &= fy < 0.62
    forest = (fx > 0.62) & (fy < 0.42) & (n_big + 0.3 * (fx - 0.6) > 0.45)

    def build(date):
        t = np.full((H, W), TYPES.index("crop"), np.int8)
        # fields: crop / fallow / scrub; crop rotation between dates
        r = field_r[fid] if date == 0 else np.where(rot_r[fid] < 0.18, 1 - field_r[fid], field_r[fid])
        t[r < 0.30] = TYPES.index("fallow")
        t[(r >= 0.30) & (r < 0.42)] = TYPES.index("scrub")
        t[(n_small > 0.78) & (r < 0.5)] = TYPES.index("soil")
        t[forest] = TYPES.index("forest")

        if date == 1:   # forest clearing + new plantation park
            clear = forest & (fx > 0.70) & (fx < 0.86) & (fy > 0.08) & (fy < 0.24)
            t[clear] = TYPES.index("soil")
            park = (np.hypot(fx - 0.33, fy - 0.38) < 0.045)
            t[park] = TYPES.index("forest")
        else:
            park = (np.hypot(fx - 0.33, fy - 0.38) < 0.045)
            t[park] = TYPES.index("soil")

        # town
        radius = 0.12 if date == 0 else 0.19
        town = town_d < radius
        sprawl = (d_road_old < (0.02 if date == 0 else 0.045)) & (town_d < (0.22 if date == 0 else 0.42)) \
            & (n_small > (0.55 if date == 0 else 0.35))
        urb = town | sprawl
        if date == 1:   # new housing layout replacing farmland (south-east)
            layout = (fx > 0.66) & (fx < 0.84) & (fy > 0.64) & (fy < 0.82)
            urb |= layout
        t[urb] = np.where(n_small[urb] > 0.6, TYPES.index("roof"), TYPES.index("urban"))
        if date == 1:   # parks inside the new layout
            t[layout & ((np.floor(fx * 60) + np.floor(fy * 60)) % 7 == 0)] = TYPES.index("crop")
        # town green patches
        t[town & (n_small < 0.12)] = TYPES.index("scrub")

        # lake + river
        lake_r = 0.13 if date == 0 else 0.085
        t[lake_d < lake_r + 0.01] = TYPES.index("water_turbid")
        t[lake_d < lake_r] = TYPES.index("water")
        if date == 1:   # encroached / dried part of the old lake
            dried = (lake_d < 0.13) & (lake_d >= lake_r + 0.01)
            t[dried] = TYPES.index("lakebed")
            t[dried & (fx > 0.26) & (n_mid > 0.45)] = TYPES.index("urban")
        t[river] = TYPES.index("water_turbid")

        # roads
        t[d_road_old < 1.6 * px] = TYPES.index("road")
        if date == 1:
            t[d_road_new < 1.6 * px] = TYPES.index("road")
        return t

    return build(0), build(1)


def _render(types, rng, gain=1.0):
    H, W = types.shape
    spec = np.array([SPECTRA[k] for k in TYPES], np.float32)
    tex = 1 + 0.10 * (_noise((H, W), rng, 40, 3) - 0.5)
    out = {}
    for i, b in enumerate(BANDS):
        band = spec[types, i] * tex * gain
        band = ndimage.gaussian_filter(band, 0.6)          # sensor blur / mixed pixels
        band += rng.normal(0, 60, (H, W))
        out[b] = np.clip(band, 1, 10000).astype(np.float32)
    return out


def generate_pair(size: int = 600, seed: int = 7):
    """Return (bands_before, bands_after, truth_before, truth_after)."""
    t0, t1 = _landscape(size, seed)
    rng = np.random.default_rng(seed + 99)
    before = _render(t0, rng, gain=1.00)
    after = _render(t1, rng, gain=1.04)        # slightly different illumination
    lut = np.array([{"water": 0, "water_turbid": 0, "forest": 1, "crop": 1, "scrub": 1,
                     "urban": 2, "roof": 2, "road": 2, "soil": 3, "fallow": 3,
                     "lakebed": 3}[k] for k in TYPES], np.uint8)
    return before, after, lut[t0], lut[t1]
