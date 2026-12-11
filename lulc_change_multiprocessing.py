"""
lulc_change_multiprocessing.py
CPU-parallel LULC change detection with Python multiprocessing + shared memory.

Same algorithm as lulc_change_cuda.cu, so both can be compared in the report:
  NDVI / NDWI / NDBI -> 4-class map for each date -> change mask
  -> 3x3 majority filter -> transition matrix -> sequential vs parallel timing.

Default scene: 6000 x 6000 = 36,000,000 pixels per band (8 bands total).
Run:  python lulc_change_multiprocessing.py 6000 6000
      python lulc_change_multiprocessing.py 10980 10980   # full Sentinel-2 tile
"""
import sys
import time
import numpy as np
from multiprocessing import Pool, cpu_count, shared_memory

NCLASS = 4
NAMES = ["Water", "Vegetation", "Built-up", "Bare soil"]
NDVI_T = 0.20
PIXEL_KM2 = 1e-4                       # 10 m Sentinel-2 pixel
BANDS = ["g0", "r0", "n0", "s0", "g1", "r1", "n1", "s1"]
BASE = np.array([[800, 500, 300, 150],     # water
                 [900, 600, 3500, 1500],   # vegetation
                 [1400, 1600, 2000, 2600], # built-up
                 [1500, 2000, 2400, 2200]],# bare soil
                dtype=np.int32)


# ---------------------------------------------------------------- data
def synth_scene(W, H, date, rng):
    """Old date: small city. Present: city grown + forest block cleared. 0.5 % speckle."""
    fy, fx = np.meshgrid(np.linspace(0, 1, H, dtype=np.float32),
                         np.linspace(0, 1, W, dtype=np.float32), indexing="ij")
    c = np.ones((H, W), np.uint8)                                  # vegetation
    city_r = 0.12 if date == 0 else 0.20
    c[(fx - 0.30) ** 2 + (fy - 0.35) ** 2 < city_r ** 2] = 2
    if date == 1:
        c[(fx > 0.65) & (fx < 0.85) & (fy > 0.60) & (fy < 0.80)] = 3
    c[np.abs(fx - (0.5 + 0.08 * np.sin(fy * 12.566))) < 0.015] = 0
    c[rng.random((H, W), dtype=np.float32) < 0.005] = 3            # speckle
    del fx, fy
    out = []
    for b in range(4):
        band = BASE[c, b] + rng.integers(-100, 101, (H, W), dtype=np.int32)
        out.append(band.astype(np.uint16))
    return out


# ---------------------------------------------------------------- core math
def classify(g, r, n, s):
    g, r, n, s = (x.astype(np.float32) for x in (g, r, n, s))
    ndvi = (n - r) / (n + r + 1e-6)
    ndwi = (g - n) / (g + n + 1e-6)
    ndbi = (s - n) / (s + n + 1e-6)
    cls = np.full(g.shape, 3, np.uint8)
    cls[ndbi > 0.05] = 2
    cls[ndvi > 0.40] = 1
    cls[ndwi > 0.20] = 0
    return cls, ndvi


def majority3x3(mask_with_halo):
    """mask_with_halo has one extra row above/below; returns the inner rows."""
    m = np.pad(mask_with_halo, ((0, 0), (1, 1)), mode="edge").astype(np.uint8)
    s = sum(m[dy:m.shape[0] - 2 + dy, dx:m.shape[1] - 2 + dx]
            for dy in range(3) for dx in range(3))
    return (s >= 5).astype(np.uint8)


def process_rows(arrs, y0, y1, H):
    """Process rows [y0, y1) with a 1-row halo for the 3x3 filter."""
    h0, h1 = max(y0 - 1, 0), min(y1 + 1, H)
    c0, v0 = classify(*(arrs[k][h0:h1] for k in BANDS[:4]))
    c1, v1 = classify(*(arrs[k][h0:h1] for k in BANDS[4:]))
    mask = ((c0 != c1) | (np.abs(v1 - v0) > NDVI_T)).astype(np.uint8)
    # replicate edge rows at image borders (same as clamped GPU filter)
    top = mask[:1] if y0 == 0 else np.empty((0, mask.shape[1]), np.uint8)
    bot = mask[-1:] if y1 == H else np.empty((0, mask.shape[1]), np.uint8)
    filt = majority3x3(np.vstack([top, mask, bot]))
    a, b = y0 - h0, y0 - h0 + (y1 - y0)
    inner = slice(a, b)
    trans = np.bincount((c0[inner].ravel().astype(np.int64) * NCLASS + c1[inner].ravel()),
                        minlength=NCLASS * NCLASS)
    return trans, float((v1[inner] - v0[inner]).sum(dtype=np.float64)), \
        int(mask[inner].sum()), filt


# ---------------------------------------------------------------- workers
_SHM = {}


def _init(meta):
    for name, (shm_name, shape) in meta.items():
        shm = shared_memory.SharedMemory(name=shm_name)
        _SHM[name] = (shm, np.ndarray(shape, np.uint16, buffer=shm.buf))


def _worker(args):
    y0, y1, H = args
    arrs = {k: v[1] for k, v in _SHM.items()}
    trans, s, raw, filt = process_rows(arrs, y0, y1, H)
    return y0, trans, s, raw, filt


# ---------------------------------------------------------------- main
def main():
    W = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
    H = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
    P = W * H
    workers = min(cpu_count(), 4)
    print(f"Scene {W} x {H} = {P:,} pixels/band | workers = {workers}")

    rng = np.random.default_rng(42)
    bands = dict(zip(BANDS, synth_scene(W, H, 0, rng) + synth_scene(W, H, 1, rng)))

    # ---- sequential baseline
    t = time.perf_counter()
    seq_trans, seq_sum, seq_raw, seq_filt = process_rows(bands, 0, H, H)
    t_seq = time.perf_counter() - t

    # ---- copy bands into shared memory (zero-copy for workers)
    shms, meta = [], {}
    for k, arr in bands.items():
        shm = shared_memory.SharedMemory(create=True, size=arr.nbytes)
        np.ndarray(arr.shape, arr.dtype, buffer=shm.buf)[:] = arr
        shms.append(shm)
        meta[k] = (shm.name, arr.shape)

    blocks = workers * 4                                  # over-decompose for load balance
    edges = np.linspace(0, H, blocks + 1, dtype=int)
    tasks = [(int(edges[i]), int(edges[i + 1]), H) for i in range(blocks) if edges[i] < edges[i + 1]]

    filt = np.empty((H, W), np.uint8)
    trans = np.zeros(NCLASS * NCLASS, np.int64)
    total, raw = 0.0, 0
    with Pool(workers, initializer=_init, initargs=(meta,)) as pool:
        t = time.perf_counter()
        for y0, tr, s, r, f in pool.imap_unordered(_worker, tasks):
            filt[y0:y0 + f.shape[0]] = f
            trans += tr
            total += s
            raw += r
        t_par = time.perf_counter() - t

    for shm in shms:
        shm.close(); shm.unlink()

    speedup = t_seq / t_par
    print("\n====== PERFORMANCE ======")
    print(f"Sequential : {t_seq:8.3f} s")
    print(f"Parallel   : {t_par:8.3f} s  ({len(tasks)} blocks on {workers} processes)")
    print(f"Speedup    : {speedup:8.2f} x   Efficiency: {100 * speedup / workers:6.1f} %")
    print(f"Throughput : {P / t_par / 1e6:8.1f} Mpixel/s")

    print("\n====== VERIFICATION ======")
    print("Transition matrix identical:", np.array_equal(trans, seq_trans))
    print("Filtered mask mismatches  :", int((filt != seq_filt).sum()))

    M = trans.reshape(NCLASS, NCLASS)
    print("\n====== TRANSITION MATRIX (old -> present, pixels) ======")
    print(" " * 11 + "".join(f"{n:>13}" for n in NAMES))
    for i, n in enumerate(NAMES):
        print(f"{n:<11}" + "".join(f"{v:>13,}" for v in M[i]))

    print("\n====== LAND COVER CHANGE ======")
    for c, n in enumerate(NAMES):
        before, after = M[c].sum(), M[:, c].sum()
        pct = 100 * (after - before) / before if before else 0
        print(f"{n:<11}{before:>12,} -> {after:>12,} px  "
              f"({(after - before) * PIXEL_KM2:+9.2f} km^2, {pct:+7.2f} %)")
    print(f"Mean dNDVI: {total / P:+.5f}")
    print(f"Changed raw: {raw:,} ({100 * raw / P:.2f} %) | after 3x3 filter: "
          f"{int(filt.sum()):,} ({100 * filt.mean():.2f} %)")

    try:                                                   # optional change map
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        step = max(1, max(W, H) // 2000)
        plt.figure(figsize=(7, 7))
        plt.imshow(filt[::step, ::step], cmap="Reds")
        plt.title("LULC change map (3x3 majority filtered)")
        plt.axis("off")
        plt.savefig("demo_change_map.png", dpi=150, bbox_inches="tight")
        print("Saved change_map.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
