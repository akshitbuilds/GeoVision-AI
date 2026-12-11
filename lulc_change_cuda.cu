/*
 * lulc_change_cuda.cu
 * GPU-parallel Land Use / Land Cover (LULC) change detection between two
 * satellite scenes (old date vs present date), with a sequential CPU baseline.
 *
 * Default scene: 8192 x 8192 = 67,108,864 pixels per band, 4 bands per date
 * (Green B3, Red B4, NIR B8, SWIR1 B11 - Sentinel-2 L2A scaled reflectance, uint16).
 *
 * Advanced techniques used:
 *   1. Fused per-pixel kernel: NDVI, NDWI, NDBI for both dates + classification
 *      + change flag + transition matrix + dNDVI sum in ONE pass over memory.
 *   2. Grid-stride loops, read-only cache loads (__ldg), __restrict__ pointers.
 *   3. Warp-aggregated shared-memory histogram (__match_any_sync + __popc):
 *      one atomic per group of identical bins in a warp instead of 32.
 *   4. Warp-shuffle (__shfl_down_sync) block reduction for the dNDVI sum.
 *   5. CUDA streams + pinned host memory: chunked H2D copy / compute / D2H
 *      overlap (like streaming a big GeoTIFF from disk to the GPU).
 *   6. Shared-memory tiled 3x3 majority filter with halo to remove speckle
 *      (isolated false changes) from the change mask.
 *   7. cudaEvent timing, CPU baseline, result verification, speedup report.
 *
 * Build : nvcc -O3 -arch=sm_75 -o lulc lulc_change_cuda.cu      (sm_70 or newer)
 * Run   : ./lulc                 -> 8192 x 8192
 *         ./lulc 10980 10980 4   -> full Sentinel-2 tile (120.5 M pixels), 4 streams
 */

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <chrono>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t e_ = (call);                                                \
        if (e_ != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error '%s' at %s:%d\n",                       \
                    cudaGetErrorString(e_), __FILE__, __LINE__);                \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

constexpr int   NCLASS        = 4;      // 0 water, 1 vegetation, 2 built-up, 3 bare soil
constexpr int   NBINS         = NCLASS * NCLASS;
constexpr float NDVI_CHANGE_T = 0.20f;  // |dNDVI| above this counts as change
constexpr int   TILE          = 32;     // majority-filter tile edge
constexpr double PIXEL_KM2    = 1e-4;   // 10 m x 10 m pixel = 100 m^2

static const char* CLASS_NAME[NCLASS] = {"Water", "Vegetation", "Built-up", "Bare soil"};

/* ------------------------------------------------------------------ */
/* Shared host/device helpers                                          */
/* ------------------------------------------------------------------ */
__host__ __device__ inline uint32_t hash32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352dU;
    x ^= x >> 15; x *= 0x846ca68bU;
    x ^= x >> 16; return x;
}

// Spectral-index rule-based classifier (same code runs on CPU and GPU).
__host__ __device__ inline uint8_t classify(float g, float r, float n, float s, float& ndvi) {
    ndvi       = (n - r) / (n + r + 1e-6f);   // vegetation
    float ndwi = (g - n) / (g + n + 1e-6f);   // water
    float ndbi = (s - n) / (s + n + 1e-6f);   // built-up
    if (ndwi > 0.20f) return 0;
    if (ndvi > 0.40f) return 1;
    if (ndbi > 0.05f) return 2;
    return 3;
}

/* ------------------------------------------------------------------ */
/* Kernel 1: fused classification + change detection + statistics      */
/* ------------------------------------------------------------------ */
__global__ void lulcChangeKernel(
    const uint16_t* __restrict__ g0, const uint16_t* __restrict__ r0,
    const uint16_t* __restrict__ n0, const uint16_t* __restrict__ s0,
    const uint16_t* __restrict__ g1, const uint16_t* __restrict__ r1,
    const uint16_t* __restrict__ n1, const uint16_t* __restrict__ s1,
    uint8_t* __restrict__ cls0, uint8_t* __restrict__ cls1, uint8_t* __restrict__ mask,
    size_t offset, size_t count,
    unsigned long long* __restrict__ gTrans, double* __restrict__ gSumDndvi)
{
    __shared__ unsigned int sTrans[NBINS];
    __shared__ double       sWarpSum[32];

    if (threadIdx.x < NBINS) sTrans[threadIdx.x] = 0;
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    double localSum = 0.0;

    const size_t end    = offset + count;
    const size_t stride = (size_t)blockDim.x * gridDim.x;

    for (size_t i = offset + (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < end; i += stride) {
        float ndvi0, ndvi1;
        uint8_t a = classify(__ldg(&g0[i]), __ldg(&r0[i]), __ldg(&n0[i]), __ldg(&s0[i]), ndvi0);
        uint8_t b = classify(__ldg(&g1[i]), __ldg(&r1[i]), __ldg(&n1[i]), __ldg(&s1[i]), ndvi1);
        float d = ndvi1 - ndvi0;

        cls0[i] = a;
        cls1[i] = b;
        mask[i] = (a != b) || (fabsf(d) > NDVI_CHANGE_T);
        localSum += (double)d;

        // Warp-aggregated atomic: lanes with the same transition bin elect a leader.
        int bin          = a * NCLASS + b;
        unsigned active  = __activemask();
        unsigned peers   = __match_any_sync(active, bin);
        if (lane == __ffs(peers) - 1) atomicAdd(&sTrans[bin], (unsigned)__popc(peers));
    }

    // Block reduction of dNDVI with warp shuffles
    for (int o = 16; o > 0; o >>= 1) localSum += __shfl_down_sync(0xffffffffu, localSum, o);
    if (lane == 0) sWarpSum[warp] = localSum;
    __syncthreads();
    if (warp == 0) {
        localSum = (lane < (int)(blockDim.x >> 5)) ? sWarpSum[lane] : 0.0;
        for (int o = 16; o > 0; o >>= 1) localSum += __shfl_down_sync(0xffffffffu, localSum, o);
        if (lane == 0) atomicAdd(gSumDndvi, localSum);
    }

    // Flush block-private histogram to global memory
    if (threadIdx.x < NBINS && sTrans[threadIdx.x])
        atomicAdd(&gTrans[threadIdx.x], (unsigned long long)sTrans[threadIdx.x]);
}

/* ------------------------------------------------------------------ */
/* Kernel 2: 3x3 majority filter with shared-memory tile + halo         */
/* ------------------------------------------------------------------ */
__global__ void majority3x3Kernel(const uint8_t* __restrict__ in, uint8_t* __restrict__ out, int W, int H) {
    __shared__ uint8_t tile[TILE + 2][TILE + 2];
    const int bx = blockIdx.x * TILE, by = blockIdx.y * TILE;

    // Cooperative load of (TILE+2)^2 values, edges clamped
    for (int ty = threadIdx.y; ty < TILE + 2; ty += blockDim.y)
        for (int tx = threadIdx.x; tx < TILE + 2; tx += blockDim.x) {
            int gx = min(max(bx + tx - 1, 0), W - 1);
            int gy = min(max(by + ty - 1, 0), H - 1);
            tile[ty][tx] = in[(size_t)gy * W + gx];
        }
    __syncthreads();

    for (int ty = threadIdx.y; ty < TILE; ty += blockDim.y) {
        int x = bx + threadIdx.x, y = by + ty;
        if (x < W && y < H) {
            int s = 0;
            #pragma unroll
            for (int dy = 0; dy < 3; ++dy)
                #pragma unroll
                for (int dx = 0; dx < 3; ++dx) s += tile[ty + dy][threadIdx.x + dx];
            out[(size_t)y * W + x] = (s >= 5);
        }
    }
}

/* ------------------------------------------------------------------ */
/* Synthetic scene generator (replace with GDAL/Rasterio band reads)    */
/* Old date: small city, intact forest. Present: city grown, forest     */
/* cleared in one block, plus random speckle noise in both dates.       */
/* ------------------------------------------------------------------ */
static void synthPixel(int x, int y, int W, int H, int date,
                       uint16_t& G, uint16_t& R, uint16_t& N, uint16_t& S) {
    static const int base[NCLASS][4] = {
        { 800,  500,  300,  150},   // water
        { 900,  600, 3500, 1500},   // vegetation
        {1400, 1600, 2000, 2600},   // built-up
        {1500, 2000, 2400, 2200}};  // bare soil

    float fx = (float)x / W, fy = (float)y / H;
    float riverX = 0.5f + 0.08f * sinf(fy * 12.566f);
    float cityR  = date == 0 ? 0.12f : 0.20f;
    float dx = fx - 0.30f, dy = fy - 0.35f;
    uint32_t h  = hash32((uint32_t)((size_t)y * W + x) ^ (date ? 0x9E3779B9u : 0x85EBCA6Bu));
    uint32_t h2 = hash32(h);

    int c;
    if (fabsf(fx - riverX) < 0.015f)                                c = 0;
    else if (dx * dx + dy * dy < cityR * cityR)                     c = 2;
    else if (date == 1 && fx > 0.65f && fx < 0.85f && fy > 0.60f && fy < 0.80f) c = 3;
    else                                                            c = 1;
    if (h2 % 1000 < 5) c = 3;                                       // 0.5 % speckle

    auto noise = [&](int k) { return (int)((h >> (k * 8)) & 0xFF) * 200 / 255 - 100; };
    G = (uint16_t)(base[c][0] + noise(0));
    R = (uint16_t)(base[c][1] + noise(1));
    N = (uint16_t)(base[c][2] + noise(2));
    S = (uint16_t)(base[c][3] + noise(3));
}

/* ------------------------------------------------------------------ */
/* Sequential CPU baseline (single core)                                */
/* ------------------------------------------------------------------ */
static void cpuPipeline(uint16_t* const* b, size_t P, int W, int H,
                        uint8_t* cls0, uint8_t* cls1, uint8_t* mask, uint8_t* filt,
                        unsigned long long* trans, double& sum) {
    std::fill(trans, trans + NBINS, 0ULL);
    sum = 0.0;
    for (size_t i = 0; i < P; ++i) {
        float v0, v1;
        uint8_t a = classify(b[0][i], b[1][i], b[2][i], b[3][i], v0);
        uint8_t c = classify(b[4][i], b[5][i], b[6][i], b[7][i], v1);
        float d = v1 - v0;
        cls0[i] = a; cls1[i] = c;
        mask[i] = (a != c) || (fabsf(d) > NDVI_CHANGE_T);
        trans[a * NCLASS + c]++;
        sum += d;
    }
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            int s = 0;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    int gx = std::min(std::max(x + dx, 0), W - 1);
                    int gy = std::min(std::max(y + dy, 0), H - 1);
                    s += mask[(size_t)gy * W + gx];
                }
            filt[(size_t)y * W + x] = (s >= 5);
        }
}

/* ------------------------------------------------------------------ */
int main(int argc, char** argv) {
    const int W        = argc > 1 ? atoi(argv[1]) : 8192;
    const int H        = argc > 2 ? atoi(argv[2]) : 8192;
    const int NSTREAMS = argc > 3 ? atoi(argv[3]) : 4;
    const size_t P     = (size_t)W * H;

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s | SMs: %d | Scene: %d x %d = %zu pixels/band, 8 bands\n",
           prop.name, prop.multiProcessorCount, W, H, P);

    // ---------- Pinned host buffers (needed for async overlapped copies) ----------
    uint16_t* hb[8];
    for (int k = 0; k < 8; ++k) CUDA_CHECK(cudaMallocHost(&hb[k], P * sizeof(uint16_t)));
    uint8_t *hCls0, *hCls1, *hFilt;
    CUDA_CHECK(cudaMallocHost(&hCls0, P));
    CUDA_CHECK(cudaMallocHost(&hCls1, P));
    CUDA_CHECK(cudaMallocHost(&hFilt, P));

    printf("Generating synthetic scenes...\n");
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            size_t i = (size_t)y * W + x;
            synthPixel(x, y, W, H, 0, hb[0][i], hb[1][i], hb[2][i], hb[3][i]);
            synthPixel(x, y, W, H, 1, hb[4][i], hb[5][i], hb[6][i], hb[7][i]);
        }

    // ---------- CPU sequential baseline ----------
    std::vector<uint8_t> cCls0(P), cCls1(P), cMask(P), cFilt(P);
    unsigned long long cTrans[NBINS];
    double cSum;
    auto t0 = std::chrono::high_resolution_clock::now();
    cpuPipeline(hb, P, W, H, cCls0.data(), cCls1.data(), cMask.data(), cFilt.data(), cTrans, cSum);
    auto t1 = std::chrono::high_resolution_clock::now();
    double cpuMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // ---------- Device buffers ----------
    uint16_t* db[8];
    for (int k = 0; k < 8; ++k) CUDA_CHECK(cudaMalloc(&db[k], P * sizeof(uint16_t)));
    uint8_t *dCls0, *dCls1, *dMask, *dFilt;
    CUDA_CHECK(cudaMalloc(&dCls0, P)); CUDA_CHECK(cudaMalloc(&dCls1, P));
    CUDA_CHECK(cudaMalloc(&dMask, P)); CUDA_CHECK(cudaMalloc(&dFilt, P));
    unsigned long long* dTrans; double* dSum;
    CUDA_CHECK(cudaMalloc(&dTrans, NBINS * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&dSum, sizeof(double)));

    std::vector<cudaStream_t> streams(NSTREAMS);
    for (auto& s : streams) CUDA_CHECK(cudaStreamCreate(&s));
    cudaEvent_t eStart, eStop;
    CUDA_CHECK(cudaEventCreate(&eStart)); CUDA_CHECK(cudaEventCreate(&eStop));

    const int threads = 256;
    const int maxBlocks = prop.multiProcessorCount * 16;
    const dim3 fBlock(32, 8), fGrid((W + TILE - 1) / TILE, (H + TILE - 1) / TILE);

    // ---------- GPU end-to-end: streamed H2D -> compute -> D2H ----------
    const int    nChunks   = NSTREAMS * 4;
    const size_t chunkPix  = (P + nChunks - 1) / nChunks;

    CUDA_CHECK(cudaEventRecord(eStart));
    CUDA_CHECK(cudaMemsetAsync(dTrans, 0, NBINS * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemsetAsync(dSum, 0, sizeof(double)));
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int c = 0; c < nChunks; ++c) {
        size_t off = (size_t)c * chunkPix;
        if (off >= P) break;
        size_t cnt = std::min(chunkPix, P - off);
        cudaStream_t s = streams[c % NSTREAMS];
        for (int k = 0; k < 8; ++k)
            CUDA_CHECK(cudaMemcpyAsync(db[k] + off, hb[k] + off, cnt * sizeof(uint16_t),
                                       cudaMemcpyHostToDevice, s));
        int blocks = (int)std::min<size_t>((cnt + threads - 1) / threads, (size_t)maxBlocks);
        lulcChangeKernel<<<blocks, threads, 0, s>>>(db[0], db[1], db[2], db[3], db[4], db[5], db[6], db[7],
                                                    dCls0, dCls1, dMask, off, cnt, dTrans, dSum);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(hCls0 + off, dCls0 + off, cnt, cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(hCls1 + off, dCls1 + off, cnt, cudaMemcpyDeviceToHost, s));
    }
    CUDA_CHECK(cudaDeviceSynchronize());       // whole mask needed before the stencil
    majority3x3Kernel<<<fGrid, fBlock>>>(dMask, dFilt, W, H);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(hFilt, dFilt, P, cudaMemcpyDeviceToHost));
    unsigned long long gTrans[NBINS]; double gSum;
    CUDA_CHECK(cudaMemcpy(gTrans, dTrans, sizeof(gTrans), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&gSum, dSum, sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(eStop));
    CUDA_CHECK(cudaEventSynchronize(eStop));
    float gpuE2eMs; CUDA_CHECK(cudaEventElapsedTime(&gpuE2eMs, eStart, eStop));

    // ---------- GPU compute only (data already resident) ----------
    CUDA_CHECK(cudaMemset(dTrans, 0, NBINS * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(dSum, 0, sizeof(double)));
    int fullBlocks = (int)std::min<size_t>((P + threads - 1) / threads, (size_t)maxBlocks);
    CUDA_CHECK(cudaEventRecord(eStart));
    lulcChangeKernel<<<fullBlocks, threads>>>(db[0], db[1], db[2], db[3], db[4], db[5], db[6], db[7],
                                              dCls0, dCls1, dMask, 0, P, dTrans, dSum);
    majority3x3Kernel<<<fGrid, fBlock>>>(dMask, dFilt, W, H);
    CUDA_CHECK(cudaEventRecord(eStop));
    CUDA_CHECK(cudaEventSynchronize(eStop));
    float gpuKerMs; CUDA_CHECK(cudaEventElapsedTime(&gpuKerMs, eStart, eStop));

    // ---------- Verification ----------
    size_t badCls = 0, badFilt = 0, rawChanged = 0, cleanChanged = 0;
    for (size_t i = 0; i < P; ++i) {
        badCls  += (hCls0[i] != cCls0[i]) || (hCls1[i] != cCls1[i]);
        badFilt += (hFilt[i] != cFilt[i]);
        rawChanged   += cMask[i];
        cleanChanged += hFilt[i];
    }
    bool transOk = std::equal(gTrans, gTrans + NBINS, cTrans);

    // ---------- Report ----------
    double bytes = (double)P * (8 * 2 + 4);   // 8 uint16 bands in, cls0/cls1/mask/filter out
    printf("\n================ PERFORMANCE ================\n");
    printf("CPU sequential (1 core)        : %10.2f ms\n", cpuMs);
    printf("GPU end-to-end (copies+kernels): %10.2f ms   speedup x%.1f\n", gpuE2eMs, cpuMs / gpuE2eMs);
    printf("GPU kernels only               : %10.2f ms   speedup x%.1f\n", gpuKerMs, cpuMs / gpuKerMs);
    printf("GPU throughput                 : %10.1f Mpixel/s, %.1f GB/s effective\n",
           P / (gpuKerMs * 1e3), bytes / (gpuKerMs * 1e6));

    printf("\n================ VERIFICATION ================\n");
    printf("Class-map mismatches : %zu\n", badCls);
    printf("Filtered-mask mismatches : %zu\n", badFilt);
    printf("Transition matrix    : %s\n", transOk ? "identical" : "DIFFERENT");
    printf("Mean dNDVI  CPU %.6f | GPU %.6f\n", cSum / P, gSum / P);

    printf("\n========= TRANSITION MATRIX (pixels, old -> present) =========\n%-11s", "");
    for (int j = 0; j < NCLASS; ++j) printf("%14s", CLASS_NAME[j]);
    printf("\n");
    for (int i = 0; i < NCLASS; ++i) {
        printf("%-11s", CLASS_NAME[i]);
        for (int j = 0; j < NCLASS; ++j) printf("%14llu", gTrans[i * NCLASS + j]);
        printf("\n");
    }

    printf("\n================ LAND COVER CHANGE ================\n");
    for (int c = 0; c < NCLASS; ++c) {
        unsigned long long before = 0, after = 0;
        for (int k = 0; k < NCLASS; ++k) { before += gTrans[c * NCLASS + k]; after += gTrans[k * NCLASS + c]; }
        double pct = before ? 100.0 * ((double)after - before) / before : 0.0;
        printf("%-11s %12llu -> %12llu px  (%+8.2f km^2, %+6.2f %%)\n", CLASS_NAME[c], before, after,
               ((double)after - before) * PIXEL_KM2, pct);
    }
    printf("Changed pixels raw     : %zu (%.2f %%)\n", rawChanged, 100.0 * rawChanged / P);
    printf("Changed after 3x3 filter: %zu (%.2f %%) -> speckle removed\n", cleanChanged, 100.0 * cleanChanged / P);

    // ---------- Cleanup ----------
    for (auto& s : streams) cudaStreamDestroy(s);
    for (int k = 0; k < 8; ++k) { cudaFree(db[k]); cudaFreeHost(hb[k]); }
    cudaFree(dCls0); cudaFree(dCls1); cudaFree(dMask); cudaFree(dFilt); cudaFree(dTrans); cudaFree(dSum);
    cudaFreeHost(hCls0); cudaFreeHost(hCls1); cudaFreeHost(hFilt);
    cudaEventDestroy(eStart); cudaEventDestroy(eStop);
    return 0;
}
