// Isolated FP16 prompt GEMM tile microbenchmark. Run separate processes with STRATA_GFX1100_PF_TILE=0..4.
// All completed output buffers are written as raw floats to --output for byte-for-byte hash comparison.
#include <cuda_runtime.h>
#include <hip/hip_fp16.h>

#include "wmma_gemm.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr float kGuard = -123456.25f;
constexpr int64_t kTValues[] = {64, 65, 80, 96, 127, 128, 160, 192, 256, 320, 384, 385};
int failures = 0;

#define HIP_CHECK(call) do { \
    const hipError_t e_ = (call); \
    if (e_ != hipSuccess) { \
        std::fprintf(stderr, "HIP error in %s: %s\n", #call, hipGetErrorString(e_)); \
        std::exit(2); \
    } \
} while (0)

struct DeviceBuffer {
    void* ptr = nullptr;
    explicit DeviceBuffer(size_t bytes) {
        HIP_CHECK(hipMalloc(&ptr, bytes));
    }
    ~DeviceBuffer() { if (ptr) (void) hipFree(ptr); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

uint16_t random_finite_half(std::mt19937& rng) {
    // Random normal-range binary16 values with varied mantissas; never integer-grid inputs.
    const uint16_t sign = (rng() & 1u) ? 0x8000u : 0u;
    const uint16_t exponent = (uint16_t) (115u + (rng() % 12u));
    uint16_t mantissa = (uint16_t) (rng() & 0x03ffu);
    if (mantissa == 0) mantissa = 1;
    return (uint16_t) (sign | (exponent << 10) | mantissa);
}

std::vector<uint16_t> make_matrix(int64_t rows, int64_t cols, int64_t ld, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint16_t> a((size_t) rows * ld, 0x3555u);
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t c = 0; c < cols; ++c)
            a[(size_t) r * ld + c] = random_finite_half(rng);
    return a;
}

struct Shape {
    const char* label;
    int64_t n, k;
};

struct CaseResult {
    std::vector<float> whole_output;
    float elapsed_us = 0.0f;
};

CaseResult execute_case(const Shape& shape, int64_t t, float beta, int64_t ldx, int64_t ldw,
                        int64_t ldy, uint32_t seed, int iterations, bool time_it,
                        std::vector<uint8_t>& raw) {
    constexpr size_t kGuardFloats = 16;
    const size_t x_count = (size_t) t * ldx;
    const size_t w_count = (size_t) shape.n * ldw;
    const size_t y_count = kGuardFloats + (size_t) t * ldy + kGuardFloats;
    const auto x = make_matrix(t, shape.k, ldx, seed);
    const auto w = make_matrix(shape.n, shape.k, ldw, seed ^ 0x91e10da5u);
    std::vector<float> initial_y(y_count, kGuard);
    for (int64_t row = 0; row < t; ++row) {
        for (int64_t col = 0; col < shape.n; ++col) {
            const int v = (int) ((row * 37 + col * 19 + (seed & 127u)) % 251u) - 125;
            initial_y[kGuardFloats + (size_t) row * ldy + col] = beta == 1.0f ? (float) v * 0.0137f : 0.0f;
        }
    }

    DeviceBuffer dx(x_count * sizeof(uint16_t)), dw(w_count * sizeof(uint16_t)), dy(y_count * sizeof(float));
    HIP_CHECK(hipMemcpy(dx.ptr, x.data(), x_count * sizeof(uint16_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dw.ptr, w.data(), w_count * sizeof(uint16_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dy.ptr, initial_y.data(), y_count * sizeof(float), hipMemcpyHostToDevice));
    auto* out = static_cast<float*>(dy.ptr) + kGuardFloats;
    auto invoke = [&]() {
        return strata_pf_gemm_f16_ld(static_cast<const uint16_t*>(dx.ptr), ldx,
                                     static_cast<const uint16_t*>(dw.ptr), ldw, out + 0,
                                     t, shape.n, shape.k, ldy, beta, nullptr);
    };

    CaseResult result;
    if (time_it) {
        for (int i = 0; i < 20; ++i) {
            if (!invoke()) {
                std::fprintf(stderr, "%s T=%lld: strata_pf_gemm_f16_ld declined warmup call\n",
                             shape.label, (long long) t);
                ++failures;
                return {};
            }
        }
        HIP_CHECK(hipDeviceSynchronize());
        hipEvent_t begin, end;
        HIP_CHECK(hipEventCreate(&begin));
        HIP_CHECK(hipEventCreate(&end));
        HIP_CHECK(hipEventRecord(begin, nullptr));
        for (int i = 0; i < iterations; ++i) {
            if (!invoke()) {
                std::fprintf(stderr, "%s T=%lld: strata_pf_gemm_f16_ld declined timed call\n",
                             shape.label, (long long) t);
                ++failures;
                break;
            }
        }
        HIP_CHECK(hipEventRecord(end, nullptr));
        HIP_CHECK(hipEventSynchronize(end));
        float ms = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms, begin, end));
        result.elapsed_us = ms * 1000.0f / iterations;
        HIP_CHECK(hipEventDestroy(begin));
        HIP_CHECK(hipEventDestroy(end));
    } else {
        if (!invoke()) {
            std::fprintf(stderr, "%s T=%lld beta=%.0f ldx=%lld ldw=%lld: call declined\n",
                         shape.label, (long long) t, beta, (long long) ldx, (long long) ldw);
            ++failures;
            return {};
        }
    }
    HIP_CHECK(hipDeviceSynchronize());

    result.whole_output.resize(y_count);
    HIP_CHECK(hipMemcpy(result.whole_output.data(), dy.ptr, y_count * sizeof(float), hipMemcpyDeviceToHost));
    bool valid = true;
    for (size_t i = 0; i < kGuardFloats; ++i)
        valid &= result.whole_output[i] == kGuard && result.whole_output[kGuardFloats + (size_t) t * ldy + i] == kGuard;
    for (int64_t row = 0; row < t; ++row) {
        for (int64_t col = 0; col < shape.n; ++col)
            valid &= std::isfinite(result.whole_output[kGuardFloats + (size_t) row * ldy + col]);
        for (int64_t col = shape.n; col < ldy; ++col)
            valid &= result.whole_output[kGuardFloats + (size_t) row * ldy + col] == kGuard;
    }
    if (!valid) {
        std::fprintf(stderr, "%s T=%lld beta=%.0f ldx=%lld ldw=%lld ldy=%lld: finite/guard/padding check failed\n",
                     shape.label, (long long) t, beta, (long long) ldx, (long long) ldw, (long long) ldy);
        ++failures;
    }
    const auto* bytes = reinterpret_cast<const uint8_t*>(result.whole_output.data());
    raw.insert(raw.end(), bytes, bytes + y_count * sizeof(float));
    return result;
}

}  // namespace

int main(int argc, char** argv) {
    std::string output_path;
    int iterations = 100;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--output" && i + 1 < argc) output_path = argv[++i];
        else if (arg == "--iters" && i + 1 < argc) iterations = std::max(1, std::atoi(argv[++i]));
        else {
            std::fprintf(stderr, "usage: %s --output <raw-float-file> [--iters N]\n", argv[0]);
            return 2;
        }
    }
    if (output_path.empty()) {
        std::fprintf(stderr, "usage: %s --output <raw-float-file> [--iters N]\n", argv[0]);
        return 2;
    }

    const Shape shapes[] = {{"GU", 1024, 2048}, {"D", 2048, 512}};
    std::vector<uint8_t> raw;
    for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); ++si) {
        const Shape& shape = shapes[si];
        for (int64_t t : kTValues) {
            const auto result = execute_case(shape, t, 0.0f, shape.k, shape.k, shape.n,
                                             0x6d2b79f5u + (uint32_t) (si * 101), iterations, true, raw);
            std::printf("%s T=%lld us=%.3f\n", shape.label, (long long) t, result.elapsed_us);
        }
        // Correctness and fallback probes are isolated from the compact beta=0 tile measurements.
        execute_case(shape, 128, 1.0f, shape.k, shape.k, shape.n, 0x12c4a7u + (uint32_t) si,
                     iterations, false, raw);
        execute_case(shape, 128, 0.0f, shape.k + 8, shape.k + 8, shape.n + 16,
                     0x773a91u + (uint32_t) si, iterations, false, raw);
    }

    std::ofstream output(output_path, std::ios::binary | std::ios::trunc);
    if (!output || !output.write(reinterpret_cast<const char*>(raw.data()), (std::streamsize) raw.size())) {
        std::fprintf(stderr, "cannot write raw float output: %s\n", output_path.c_str());
        return 2;
    }
    std::printf("raw_output=%s bytes=%zu\n", output_path.c_str(), raw.size());
    std::printf("hip_iq_prefill_tile failures=%d\n", failures);
    return failures ? 1 : 0;
}
