// src/kernels/native_expert_bench.cpp - the grouped native experts on real GGUF rows: one AMD layout against
// another, bit for bit, and each one's time.
//
//     build/native_expert_bench <shard1.gguf> <layer[,layer...]> <groups> <tokens per group> <ref mode> <mode> [iters]
//
// Modes are STRATA_EXP_MODE values.  A group is one expert (distinct blobs, ~2 MB each, so G >= 8 does not fit
// in L2); its entries read distinct tokens of an 8-token window.  The output must be bitwise equal to the
// reference mode's: the verify window's text depends on it.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include "ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace cpu = strata::kernels::cpu;
namespace K = strata::kernels;

#define CUDA_CHECK(call) do { \
    const cudaError_t status = (call); \
    if (status != cudaSuccess) { \
        std::fprintf(stderr, "CUDA/HIP runtime failure at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(status)); \
        std::exit(EXIT_FAILURE); \
    } \
} while (0)

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 7) {
        std::fprintf(stderr, "usage: native_expert_bench <shard1.gguf> <layer[,layer]> <groups> <tokens> <ref mode> <mode> [iters]\n");
        return 2;
    }
    strata::GgufFile gguf(argv[1]);
    std::vector<int> layers;
    {
        std::stringstream ss(argv[2]);
        std::string t;
        while (std::getline(ss, t, ',')) layers.push_back(std::atoi(t.c_str()));
    }
    const int G = std::atoi(argv[3]), T = std::atoi(argv[4]), mref = std::atoi(argv[5]), mode = std::atoi(argv[6]);
    const int iters = argc > 7 ? std::atoi(argv[7]) : 200;
    const int NTOK = 8;
    if (T < 1 || T > NTOK || G < 1 || iters < 1 || layers.empty()) { std::fprintf(stderr, "tokens 1..8, groups >= 1, iters >= 1, and at least one layer are required\n"); return 2; }
    // Flash-Next's expert geometry; [claude] q4lat: BENCH_H / BENCH_FF for another one (Qwen4: 2048 / 512)
    const int64_t H = std::getenv("BENCH_H") ? std::atoll(std::getenv("BENCH_H")) : 2560,
                  FF_FULL = std::getenv("BENCH_FF") ? std::atoll(std::getenv("BENCH_FF")) : 640, FF = FF_FULL;
    if (H <= 0 || FF_FULL <= 0 || H % 32 || FF_FULL % 32) { std::fprintf(stderr, "BENCH_H and BENCH_FF must be positive multiples of 32\n"); return 2; }
    int failures = 0;
    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreate(&s));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    for (int l : layers) {
        const strata::TensorInfo* t[3] = {};
        const char* roles[3] = {"gate", "up", "down"};
        for (const auto& ti : gguf.tensors())
            for (int r = 0; r < 3; ++r)
                if (ti.name == "blk." + std::to_string(l) + ".ffn_" + roles[r] + "_exps.weight") t[r] = &ti;
        if (!t[0] || !t[1] || !t[2]) { std::printf("layer %d: no expert tensors\n", l); ++failures; continue; }
        if (t[0]->type != t[1]->type) { std::fprintf(stderr, "layer %d: gate/up tensor types differ\n", l); ++failures; continue; }
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt((int) t[0]->type, (int) t[2]->type, H, FF, f, err)) {
            std::printf("layer %d: %s\n", l, err.c_str()); ++failures; continue;
        }
        cpu::NativeFmt ff;    // the full expert's geometry, for strides into the GGUF
        if (!cpu::native_fmt((int) t[0]->type, (int) t[2]->type, H, FF_FULL, ff, err)) {
            std::printf("layer %d: %s\n", l, err.c_str()); ++failures; continue;
        }
        // GGUF expert tensors are [H, FF, experts] for gate/up and [FF, H, experts] for down.
        // Validate both logical geometry and the byte ranges before deriving expert pointers.
        const uint64_t experts = t[0]->shape.size() == 3 ? t[0]->shape[2] : 0;
        const auto tensor_fits = [&](const strata::TensorInfo* ti, uint64_t bytes) {
            return ti && ti->offset <= gguf.file_size() - gguf.data_start() &&
                   bytes <= gguf.file_size() - gguf.data_start() - ti->offset;
        };
        if (t[0]->shape.size() != 3 || t[1]->shape.size() != 3 || t[2]->shape.size() != 3 ||
            t[0]->shape[0] != (uint64_t) H || t[1]->shape[0] != (uint64_t) H ||
            t[0]->shape[1] != (uint64_t) FF_FULL || t[1]->shape[1] != (uint64_t) FF_FULL ||
            t[2]->shape[0] != (uint64_t) FF_FULL || t[2]->shape[1] != (uint64_t) H ||
            t[1]->shape[2] != experts || t[2]->shape[2] != experts || experts < 256 ||
            experts > std::numeric_limits<uint64_t>::max() / ff.up_off ||
            experts > std::numeric_limits<uint64_t>::max() / (ff.bytes - ff.down_off) ||
            !tensor_fits(t[0], ff.up_off * experts) || !tensor_fits(t[1], ff.up_off * experts) ||
            !tensor_fits(t[2], (ff.bytes - ff.down_off) * experts)) {
            std::fprintf(stderr, "layer %d: GGUF expert geometry or data range does not match BENCH_H/BENCH_FF\n", l);
            ++failures; continue;
        }
        if ((uint64_t) G > std::numeric_limits<size_t>::max() / f.bytes ||
            (uint64_t) G > std::numeric_limits<size_t>::max() / f.bytes / (uint64_t) std::max(1, std::atoi(std::getenv("BENCH_ROT") ? std::getenv("BENCH_ROT") : "1")) ||
            (uint64_t) G > (uint64_t) INT_MAX / (uint64_t) T) {
            std::fprintf(stderr, "layer %d: requested benchmark size overflows\n", l); ++failures; continue;
        }
        const size_t dsz = f.bytes - f.down_off, dsz_full = ff.bytes - ff.down_off;
        const size_t drow = dsz / H, drow_full = dsz_full / H;
        std::vector<uint8_t> blobs((size_t) G * f.bytes);
        for (int g = 0; g < G; ++g) {
            const size_t E = (size_t) (((uint64_t) g * 37 + 5) % 256);
            uint8_t* b = blobs.data() + (size_t) g * f.bytes;
            std::memcpy(b, gguf.tensor_data(*t[0]) + E * ff.up_off, f.up_off);
            std::memcpy(b + f.up_off, gguf.tensor_data(*t[1]) + E * ff.up_off, f.up_off);
            for (int64_t r = 0; r < H; ++r)
                std::memcpy(b + f.down_off + r * drow, gguf.tensor_data(*t[2]) + E * dsz_full + r * drow_full, drow);
        }
        std::mt19937 rng(17 + l);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t) NTOK * H);
        for (auto& v : x) v = nd(rng);
        const int NE = G * T;
        // BENCH_CAP=n: the launch is sized for n possible groups (the engine passes n_tokens * K), G of them real: what the empty block rows cost
        const int CAP = std::getenv("BENCH_CAP") ? std::max(G, std::atoi(std::getenv("BENCH_CAP"))) : G, CAPE = std::max(NE, CAP);
        std::vector<unsigned long long> ptr(G);
        std::vector<int32_t> start(G + 1), dst(NE), tok(NE);
        const auto L = K::native_expert_layout(f.gu_type, f.d_type, H, FF);
        uint8_t* dblob;
        void *dx, *dxq, *dscr;
        float* dout;
        unsigned long long* dptr;
        int32_t *dstart, *dn, *ddst, *dtok;
        // [claude] q4exp: BENCH_ROT=n - n copies of the blobs, the calls rotate through them (n x G x ~2 MB > the 96 MB
        // Infinity Cache: the weights stream from DRAM as in the engine, where a layer's experts are not cache-resident)
        const int ROT = std::getenv("BENCH_ROT") ? std::max(1, std::atoi(std::getenv("BENCH_ROT"))) : 1;
        std::vector<unsigned long long*> dptrs(ROT);
        int rot_i = 0;
        CUDA_CHECK(cudaMalloc((void**) &dblob, blobs.size() * ROT));
        CUDA_CHECK(cudaMalloc(&dx, x.size() * 4));
        CUDA_CHECK(cudaMalloc(&dxq, (size_t) NTOK * H / 32 * 36));
        CUDA_CHECK(cudaMalloc(&dscr, K::native_expert_scratch_bytes(CAPE, FF)));
        CUDA_CHECK(cudaMalloc((void**) &dout, (size_t) NE * H * 4));
        CUDA_CHECK(cudaMalloc((void**) &dptr, (size_t) G * 8));
        CUDA_CHECK(cudaMalloc((void**) &dstart, (size_t) (G + 1) * 4));
        CUDA_CHECK(cudaMalloc((void**) &dn, 4));
        CUDA_CHECK(cudaMalloc((void**) &ddst, (size_t) NE * 4));
        CUDA_CHECK(cudaMalloc((void**) &dtok, (size_t) NE * 4));
        for (int g = 0; g < G; ++g) {
            ptr[g] = (unsigned long long) (dblob + (size_t) g * f.bytes);
            start[g] = g * T;
            for (int j = 0; j < T; ++j) {
                dst[g * T + j] = g * T + j;
                tok[g * T + j] = (g * 3 + j) % NTOK;
            }
        }
        start[G] = NE;
        for (int r = 0; r < ROT; ++r) {
            CUDA_CHECK(cudaMalloc((void**) &dptrs[r], (size_t) G * 8));
            std::vector<unsigned long long> pr(ptr);
            for (auto& v : pr) v += (unsigned long long) r * blobs.size();
            if (r) CUDA_CHECK(cudaMemcpy(dblob + (size_t) r * blobs.size(), blobs.data(), blobs.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dptrs[r], pr.data(), (size_t) G * 8, cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaMemcpy(dblob, blobs.data(), blobs.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dptr, ptr.data(), (size_t) G * 8, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dstart, start.data(), (size_t) (G + 1) * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dn, &G, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ddst, dst.data(), (size_t) NE * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dtok, tok.data(), (size_t) NE * 4, cudaMemcpyHostToDevice));
        K::quantize_q8_1_rows((const float*) dx, NTOK, H, dxq, s);
        CUDA_CHECK(cudaGetLastError());
        auto run = [&](int m, int phase) {
            K::native_expert_set_mode(m, phase);
            K::native_expert_grouped(L, dptrs[rot_i++ % ROT], dstart, dn, ddst, dtok, CAP, CAPE, dxq, dscr, dout, s);
            CUDA_CHECK(cudaGetLastError());
        };
        std::vector<float> ref((size_t) NE * H), got((size_t) NE * H);
        CUDA_CHECK(cudaMemsetAsync(dout, 0xff, got.size() * 4, s));
        run(mref, 0);
        CUDA_CHECK(cudaMemcpyAsync(ref.data(), dout, ref.size() * 4, cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemsetAsync(dout, 0xff, got.size() * 4, s));
        run(mode, 0);
        CUDA_CHECK(cudaMemcpyAsync(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        size_t ndiff = 0;
        double worst = 0;
        for (size_t i = 0; i < ref.size(); ++i)
            if (!std::isfinite(ref[i]) || !std::isfinite(got[i]) || std::memcmp(&ref[i], &got[i], 4) != 0) {
                ++ndiff;
                worst = std::fmax(worst, std::fabs((double) ref[i] - got[i]) / (std::fabs((double) ref[i]) + 1e-6));
            }
        static const bool graph = std::getenv("BENCH_GRAPH") != nullptr;   // [claude] q4lat: the calls captured in one graph (the engine's launch cost)
        auto time = [&](int m, int phase) {
            if (graph) {
                cudaGraph_t gr; cudaGraphExec_t ge;
                CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                for (int i = 0; i < iters; ++i) run(m, phase);
                CUDA_CHECK(cudaStreamEndCapture(s, &gr));
                CUDA_CHECK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphLaunch(ge, s)); CUDA_CHECK(cudaGraphLaunch(ge, s));
                CUDA_CHECK(cudaEventRecord(e0, s));
                CUDA_CHECK(cudaGraphLaunch(ge, s));
                CUDA_CHECK(cudaEventRecord(e1, s));
                CUDA_CHECK(cudaEventSynchronize(e1));
                float ms = 0;
                CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                CUDA_CHECK(cudaGraphExecDestroy(ge)); CUDA_CHECK(cudaGraphDestroy(gr));
                return 1e3 * ms / iters;
            }
            for (int i = 0; i < 10; ++i) run(m, phase);
            CUDA_CHECK(cudaEventRecord(e0, s));
            for (int i = 0; i < iters; ++i) run(m, phase);
            CUDA_CHECK(cudaEventRecord(e1, s));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            return 1e3 * ms / iters;
        };
        const double gu_b = (double) G * 2 * f.up_off, d_b = (double) G * dsz;
        double us[2][3] = {{1e30, 1e30, 1e30}, {1e30, 1e30, 1e30}};
        for (int round = 0; round < 3; ++round)   // interleaved, the minimum: the clocks wander between runs
            for (int k = 0; k < 2; ++k)
                for (int p = 0; p < 3; ++p) us[k][p] = std::fmin(us[k][p], time(k ? mode : mref, p));
        uint64_t fnv = 1469598103934665603ull;   // FNV-1a of the output bytes: equal hashes across two builds = bitwise equal outputs
        for (size_t i = 0; i < got.size() * 4; ++i) fnv = (fnv ^ reinterpret_cast<const uint8_t*>(got.data())[i]) * 1099511628211ull;
        std::printf("hash %016llx\n", (unsigned long long) fnv);
        if (const char* dp = std::getenv("BENCH_DUMP"))   // [claude] q4exp: the output floats, for a diff across builds
            if (FILE* df = std::fopen(dp, "wb")) { std::fwrite(got.data(), 4, got.size(), df); std::fclose(df); }
        std::printf("layer %2d %-7s/%-6s G %d T %d | mode %d: all %7.1f us  gu %7.1f us (%3.0f GB/s)  down %6.1f us (%3.0f GB/s)"
                    " | mode %d: all %7.1f us  gu %7.1f us (%3.0f GB/s)  down %6.1f us (%3.0f GB/s) | %s\n",
                    l, ggml_type_name((ggml_type) f.gu_type), ggml_type_name((ggml_type) f.d_type), G, T,
                    mref, us[0][0], us[0][1], gu_b / us[0][1] / 1e3, us[0][2], d_b / us[0][2] / 1e3,
                    mode, us[1][0], us[1][1], gu_b / us[1][1] / 1e3, us[1][2], d_b / us[1][2] / 1e3,
                    ndiff ? "DIFFERS" : "bitwise equal");
        if (ndiff) {
            std::printf("          %zu of %zu outputs differ, worst rel %.2e\n", ndiff, ref.size(), worst);
            ++failures;
        }
        K::native_expert_set_mode(-1, 0);
        CUDA_CHECK(cudaFree(dblob)); CUDA_CHECK(cudaFree(dx)); CUDA_CHECK(cudaFree(dxq)); CUDA_CHECK(cudaFree(dscr));
        CUDA_CHECK(cudaFree(dout)); CUDA_CHECK(cudaFree(dptr)); for (auto* d : dptrs) CUDA_CHECK(cudaFree(d));
        CUDA_CHECK(cudaFree(dstart)); CUDA_CHECK(cudaFree(dn)); CUDA_CHECK(cudaFree(ddst)); CUDA_CHECK(cudaFree(dtok));
    }
    std::printf("native_expert_bench: %d differing\n", failures);
    CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1)); CUDA_CHECK(cudaStreamDestroy(s));
    return failures ? 1 : 0;
}
