// Benchmark a complete risk request, including random draws and exact empirical ES.
#include "paths.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>
#include "tiled.hpp"
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#endif

using namespace mc;
using Clock = std::chrono::steady_clock;
constexpr int sums = fields + 3;
using Stats = std::array<double, sums>;
double ms(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
void finish(Stats &s, int n) {
    for (int f = 0; f < fields; f++)
        s[f] /= n;
    for (int f = 4; f < 7; f++)
        s[f] = std::sqrt(s[f]);
    for (int f = 9; f < 12; f++)
        s[f] /= -(n / 20);
}
void dump(const std::string &file, int n, const double *ptr) {
    std::ofstream out(file, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write(reinterpret_cast<const char *>(ptr), sizeof(double) * fields * n);
}

struct Cpu {
    int n;
    Schedule schedule;
    std::unique_ptr<double[]> paths;
    double sim_ms = 0, stage_ms = 0;
    bool tiled;
    int refinements = 0;
    explicit Cpu(int count, bool use_tiles)
        : n(count), paths(new double[size_t(count) * fields]), tiled(use_tiles) {}
    template <class T, class A> Stats compute(U seed, bool anti, const std::string &file) {
        auto start = Clock::now();
        if (tiled) {
#pragma omp parallel for schedule(static)
            for (int i = 0; i < n; i += lanes) {
                if (anti)
                    tile<T, A, true>(i, n, seed, schedule, paths.get());
                else
                    tile<T, A, false>(i, n, seed, schedule, paths.get());
            }
        } else {
#pragma omp parallel for schedule(static)
            for (int i = 0; i < n; ++i)
                simulate<T, A>(i, n, seed, anti, schedule, paths.get());
        }
        sim_ms = ms(start);
        if (!file.empty())
            dump(file, n, paths.get());
        Stats ans{};
#pragma omp parallel for schedule(dynamic)
        for (int f = 0; f < fields; f++) {
            double *v = paths.get() + size_t(f) * n;
            if (f >= 4 && f < 7) {
                ans[f] = std::inner_product(v, v + n, v, 0.);
                std::nth_element(v, v + n / 20, v + n);
                ans[f + 5] = std::accumulate(v, v + n / 20, 0.);
            } else
                ans[f] = std::accumulate(v, v + n, 0.);
        }
        finish(ans, n);
        stage_ms = ms(start) - sim_ms;
        return ans;
    }
};

#ifdef __CUDACC__
inline void checked(cudaError_t rc, const char *where) {
    if (rc != cudaSuccess)
        throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(rc));
}
#define CHECK(call) checked((call), #call)
template <class T> struct Device {
    T *ptr = nullptr;
    explicit Device(size_t size) {
        if (size)
            CHECK(cudaMalloc(&ptr, sizeof(T) * size));
    }
    ~Device() { cudaFree(ptr); }
    Device(const Device &) = delete;
};
__constant__ __align__(16) unsigned char calendar[sizeof(Schedule)];

// Small rounding differences can change a discrete knockout. Recompute
// uncertain paths from their counters in double rather than moving the barrier.
__noinline__ __device__ void replay_near_barrier(double *dest, int i, int n, U seed, bool anti) {
    simulate<double, double>(i, n, seed, anti, *reinterpret_cast<const Schedule *>(calendar), dest);
}

template <class T, class A, int guard = 0>
__global__ void run_paths(double *dest, int n, int first, U seed, bool anti, int *refined,
                          int *indices) {
    int i = first + int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n)
        return;
    T terminal = 0;
    auto low = simulate<T, A>(i, n, seed, anti, *reinterpret_cast<const Schedule *>(calendar), dest,
                              &terminal);
    if constexpr (guard != 0) {
        // Payout sign can also change at expiry, even with no close near B.
        if (fabsf(low - float(B)) < .001f || (guard == 3 && fabsf(terminal - float(K)) < .001f)) {
            int k = atomicAdd(refined, 1);
            if constexpr (guard == 1)
                replay_near_barrier(dest, i, n, seed, anti);
            else
                indices[k] = i;
        }
    }
}
// Scheduling a second grid keeps rare FP64 work out of the mixed kernel.
__global__ void refine_list(double *dest, int n, U seed, bool anti, const int *count,
                            const int *indices) {
    const int total = *count;
    for (int i = int(blockIdx.x * blockDim.x + threadIdx.x); i < total; i += blockDim.x * gridDim.x)
        replay_near_barrier(dest, indices[i], n, seed, anti);
}
constexpr int threads = 256;
__global__ void sum_blocks(const double *v, int n, bool square, double *results) {
    double sum = 0;
    for (int i = int(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += gridDim.x * blockDim.x) {
        double x = v[i];
        sum += square ? x * x : x;
    }
    __shared__ double warp[threads / 32];
    for (int j = 16; j; j /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, j);
    if (threadIdx.x % 32 == 0)
        warp[threadIdx.x / 32] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        sum = threadIdx.x < threads / 32 ? warp[threadIdx.x] : 0.;
        for (int j = 16; j; j /= 2)
            sum += __shfl_down_sync(0xffffffff, sum, j);
        if (!threadIdx.x)
            results[blockIdx.x] = sum;
    }
}

struct Gpu {
    int n, block;
    static constexpr int groups = 1024;
    Device<double> paths, sorted, partials;
    Device<int> count{1};
    int guarded;
    std::unique_ptr<Device<int>> indices;
    int refinements = 0;
    std::vector<double> host;
    size_t scratch_size = 0;
    std::unique_ptr<Device<char>> scratch;
    cudaEvent_t start{}, sim_done{}, all_done{};
    double sim_ms = 0, stage_ms = 0;
    Gpu(int size, int block_size, int guard)
        : n(size), block(block_size), paths(size_t(n) * fields), sorted(n), partials(groups * sums),
          guarded(guard), host(groups * sums) {
        if (guarded >= 2)
            indices = std::make_unique<Device<int>>(n);
        Schedule cfg;
        CHECK(cudaMemcpyToSymbol(calendar, &cfg, sizeof(cfg)));
        CHECK(cub::DeviceRadixSort::SortKeys(nullptr, scratch_size, paths.ptr, sorted.ptr, n));
        scratch = std::make_unique<Device<char>>(scratch_size);
        CHECK(cudaEventCreate(&start));
        CHECK(cudaEventCreate(&sim_done));
        CHECK(cudaEventCreate(&all_done));
    }
    ~Gpu() {
        cudaEventDestroy(start);
        cudaEventDestroy(sim_done);
        cudaEventDestroy(all_done);
    }
    size_t workspace() const {
        return sizeof(double) * (size_t(n) * (fields + 1) + groups * sums) + scratch_size +
               sizeof(int) * (1 + (guarded >= 2 ? size_t(n) : 0));
    }
    template <class T, class A> Stats compute(U seed, bool anti, const std::string &file) {
        CHECK(cudaEventRecord(start));
        if (guarded)
            CHECK(cudaMemset(count.ptr, 0, sizeof(int)));
        // Cap each launch to keep long jobs responsive under WDDM.
        constexpr int chunk = 1 << 20;
        for (int base = 0; base < n; base += chunk) {
            int grid = (std::min(chunk, n - base) + block - 1) / block;
            if (guarded == 1)
                run_paths<float, double, 1>
                    <<<grid, block>>>(paths.ptr, n, base, seed, anti, count.ptr, nullptr);
            else if (guarded == 3)
                run_paths<float, double, 3>
                    <<<grid, block>>>(paths.ptr, n, base, seed, anti, count.ptr, indices->ptr);
            else if (guarded == 2)
                run_paths<float, double, 2>
                    <<<grid, block>>>(paths.ptr, n, base, seed, anti, count.ptr, indices->ptr);
            else
                run_paths<T, A><<<grid, block>>>(paths.ptr, n, base, seed, anti, nullptr, nullptr);
            CHECK(cudaGetLastError());
        }
        if (guarded >= 2) {
            refine_list<<<128, 128>>>(paths.ptr, n, seed, anti, count.ptr, indices->ptr);
            CHECK(cudaGetLastError());
        }
        CHECK(cudaEventRecord(sim_done));
        for (int f = 0; f < fields; f++) {
            double *v = paths.ptr + size_t(f) * n;
            bool pnl = (f >= 4 && f < 7);
            sum_blocks<<<groups, threads>>>(v, n, pnl, partials.ptr + groups * f);
            if (pnl) {
                CHECK(cub::DeviceRadixSort::SortKeys(scratch->ptr, scratch_size, v, sorted.ptr, n));
                sum_blocks<<<groups, threads>>>(sorted.ptr, n / 20, false,
                                                partials.ptr + groups * (f + 5));
            }
        }
        CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(all_done));
        CHECK(cudaMemcpy(host.data(), partials.ptr, sizeof(double) * host.size(),
                         cudaMemcpyDeviceToHost));
        if (guarded)
            CHECK(cudaMemcpy(&refinements, count.ptr, sizeof(int), cudaMemcpyDeviceToHost));
        float elapsed = 0;
        CHECK(cudaEventElapsedTime(&elapsed, start, sim_done));
        sim_ms = elapsed;
        CHECK(cudaEventElapsedTime(&elapsed, sim_done, all_done));
        stage_ms = elapsed;
        if (!file.empty()) {
            std::vector<double> details(size_t(n) * fields);
            CHECK(cudaMemcpy(details.data(), paths.ptr, details.size() * sizeof(double),
                             cudaMemcpyDeviceToHost));
            dump(file, n, details.data());
        }
        Stats ans{};
        for (int i = 0; i < sums; ++i)
            ans[i] =
                std::accumulate(host.begin() + groups * i, host.begin() + groups * (i + 1), 0.);
        finish(ans, n);
        return ans;
    }
};
#endif

template <class Engine>
void run(Engine &engine, const std::string &backend, const std::string &mode, int reps, U seed,
         bool anti, const std::string &file, int workers, size_t workspace) {
    for (int k = -1; k < reps; ++k) {
        auto start = Clock::now();
        Stats result;
        U key = seed + U(k);
        const auto save = (k == 0 ? file : "");
        if (mode == "fp64")
            result = engine.template compute<double, double>(key, anti, save);
        else if (mode == "mixed" ||
                 ((mode == "guarded" || mode == "compact" || mode == "dual") && backend == "gpu"))
            result = engine.template compute<float, double>(key, anti, save);
        else if (mode == "fp32")
            result = engine.template compute<float, float>(key, anti, save);
        else
            throw std::invalid_argument(
                "precision must be fp64, mixed, fp32 or guarded/compact/dual (GPU only)");
        double total = ms(start);
        if (k < 0)
            continue;
        for (auto x : result)
            if (!std::isfinite(x))
                throw std::runtime_error("non-finite result");
        std::cout << std::setprecision(15) << "{\"engine\":\"" << backend << "\",\"mode\":\""
                  << mode << "\",\"n\":" << engine.n << ",\"seed\":" << key
                  << ",\"antithetic\":" << anti << ",\"refinements\":" << engine.refinements
                  << ",\"workers\":" << workers << ",\"workspace_bytes\":" << workspace
                  << ",\"path_ms\":" << engine.sim_ms << ",\"summary_ms\":" << engine.stage_ms
                  << ",\"total_ms\":" << total << ",\"stats\":[";
        for (int j = 0; j < sums; j++)
            std::cout << (j ? "," : "") << result[j];
        std::cout << "]}" << std::endl;
    }
}

int main(int argc, char **argv) try {
    if (argc < 8 || argc > 9)
        throw std::invalid_argument(
            "usage: risk cpu|tiled|gpu fp64|mixed|fp32|guarded|compact|dual paths "
            "repetitions seed anti(0|1) workers [audit.bin]");
    Words zero = random4(0, 0, 0);
    if (zero.x != 0x6627e8d5U || zero.y != 0xe169c58dU || zero.z != 0xbc57ac4cU ||
        zero.w != 0x9b00dbd8U)
        throw std::runtime_error("Philox known-answer test failed");
    std::string backend = argv[1], mode = argv[2], file = argc == 9 ? argv[8] : "";
    int n = std::stoi(argv[3]), reps = std::stoi(argv[4]), workers = std::stoi(argv[7]);
    U seed = U(std::stoul(argv[5]));
    int anti = std::stoi(argv[6]);
    if (n <= 0 || n > 100000000 || n % 20 || reps < 1 || workers <= 0 || workers > 1024 ||
        (anti != 0 && anti != 1))
        throw std::invalid_argument(
            "bad size or options, path count must be a positive multiple of 20 up to 100M");
    if (backend == "cpu" || backend == "tiled") {
        omp_set_dynamic(0);
        omp_set_num_threads(workers);
        Cpu engine(n, backend == "tiled");
        run(engine, backend, mode, reps, seed, anti, file, workers,
            size_t(n) * fields * sizeof(double));
    }
#ifdef __CUDACC__
    else if (backend == "gpu") {
        if (workers != 64 && workers != 128 && workers != 256 && workers != 512)
            throw std::invalid_argument("GPU block size must be 64, 128, 256 or 512");
        Gpu engine(n, workers, mode == "dual" ? 3 : mode == "compact" ? 2 : int(mode == "guarded"));
        run(engine, backend, mode, reps, seed, anti, file, workers, engine.workspace());
    }
#endif
    else
        throw std::invalid_argument("unknown or unavailable backend");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
