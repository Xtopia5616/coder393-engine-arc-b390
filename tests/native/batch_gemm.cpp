#include "vulkan_case.h"
#include "v33_spv.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <random>

namespace {
using b390_test::field;
constexpr unsigned MAX_N = 32;
constexpr float poison = -99.75e30f;

// Both quantizations take 110 bytes per 256 weights. IQ3_S is arranged in
// groups of eight rows. Q3_K keeps the ordinary 110-byte block order.
template<unsigned M, unsigned K, bool Q4 = false>
struct fixture {
    alignas(256) uint32_t a[M * (K/256) * 110/4];
    alignas(256) uint32_t b[(K + K/32 * 4) * MAX_N / 4];
    alignas(256) float out[M * MAX_N + 64];
    alignas(256) uint32_t grid[512];

    void fill(unsigned n) {
        std::mt19937 rng(674 + n);
        for (auto & v : a) v = rng();
        if constexpr (M == 19968) {
            // Scale bytes must contain finite half-precision values.
            for (size_t i = 216; i < std::size(a); i += 220) {
                for (unsigned j = 0; j < 4; ++j) a[i+j] = 0x24002400U | (rng() & 0x83ff83ffU);
            }
        } else {
            for (size_t i = 54; i < 2*std::size(a); i += 55) {
                const uint16_t scale = uint16_t(0x2400u | (rng() & 0x83ffu));
                std::memcpy(reinterpret_cast<uint8_t *>(a) + i*2, &scale, 2);
            }
        }
        for (auto & v : grid) v = 0x01010101u | (rng() & 0x0e0e0e0eu);
        for (auto & v : b) v = rng();
        for (unsigned i = K*n/4; i < K*n/4 + K/32*n; ++i) {
            const float scale = (int(rng()%601) - 300) * 0.00001221f;
            std::memcpy(&b[i], &scale, sizeof(scale));
        }
        std::fill(std::begin(out), std::end(out), poison);
    }
};

// Q4_K takes raw 144-byte blocks and FP16 activations. Generate
// nonzero scales and minima in the block header. Cover edge values of
// the packed 6-bit scales as well as pseudorandom values.
template<unsigned M, unsigned K>
struct fixture<M, K, true> {
    alignas(256) uint32_t a[M * (K/256) * 36];
    alignas(256) uint32_t b[K/2 * MAX_N];
    alignas(256) float out[M * MAX_N + 64];
    alignas(256) uint32_t grid[512];

    void fill(unsigned n) {
        std::mt19937 rng(27098 + n);
        for (auto & v : a) v = rng();
        for (size_t i = 0; i < std::size(a); i += 36) {
            a[i] = 0x24001400U | (rng() & 0x03ff03ffU);
            if ((i/36) % 8 < 2) {
                a[i+1] = a[i+2] = a[i+3] = (i/36) % 8 ? UINT32_MAX : 0;
            }
        }
        for (auto & v : b) v = 0x34003400U | (rng() & 0x83ff83ffU);
        std::fill(std::begin(out), std::end(out), poison);
    }
};

// Check every partial tile width, including the first column beyond the
// previous dispatch path. Compare bits as well as the untouched guard.
template<unsigned M, unsigned K, bool Q4 = false, size_t R, size_t S>
void verify(vk::PhysicalDevice gpu, const uint32_t (&ref)[R], unsigned rm,
            const uint32_t (&batch)[S], unsigned bm, unsigned start, unsigned last) {
    using sample = fixture<M, K, Q4>;
    const auto bindings = {
        field{offsetof(sample, a),    sizeof(sample::a)},
        field{offsetof(sample, b),    sizeof(sample::b)},
        field{offsetof(sample, out),  sizeof(sample::out)},
        field{offsetof(sample, grid), sizeof(sample::grid)},
    };
    auto mem = std::make_unique<sample>();
    auto & f = *mem;
    b390_test::kernel stock(gpu, sizeof(f), bindings, ref, true);
    b390_test::kernel selected(gpu, sizeof(f), bindings, batch, true);
    for (unsigned n = start; n <= last; ++n) {
        const uint32_t pc[16] = {M, n, K, Q4 ? 0u : K*n/4u};
        f.fill(n);
        stock.run(f, pc, M/rm, 1, 1);
        const std::vector<float> expected(std::begin(f.out), std::end(f.out));
        std::fill(std::begin(f.out), std::end(f.out), poison);
        selected.run(f, pc, M/bm, 1, 1);
        for (size_t i = 0; i < std::size(f.out); ++i) {
            if (!std::isfinite(f.out[i]) || ((i < M*n) == (f.out[i] == poison)) ||
                    std::memcmp(&f.out[i], &expected[i], sizeof(float))) {
                std::fprintf(stderr, "Mismatch M=%u K=%u N=%u at %zu expected=%g got=%g\n",
                             M, K, n, i, expected[i], f.out[i]);
                throw std::runtime_error("B390 batch GEMM");
            }
        }
        std::printf("M=%u K=%u N=%u verified %u outputs and %zu sentinels\n",
                    M, K, n, n*M, std::size(f.out)-n*M);
    }
}
} // namespace

int main() {
    return b390_test::on_device("test_batch_gemm", [](vk::PhysicalDevice gpu) {
        verify<19968, 6656>(gpu, spv_cmi8_64x16, 64, spv_b390_cmi8_32x16, 32, 9, 16);
        verify<19968, 6656>(gpu, spv_cmi8_64x32, 64, spv_b390_cmi8_32x32, 32, 17, 32);
        verify<6656, 19968>(gpu, spv_q3k_cmi8_64x16, 64, spv_b390_q3k_cmi8_64x16, 64, 9, 16);
        verify<6656, 19968>(gpu, spv_q3k_cmi8_128x32, 128, spv_b390_q3k_cmi8_64x32, 64, 17, 32);
        verify<4096, 6656, true>(gpu, spv_q4k_cmf_64x32, 64, spv_b390_q4k_cmf_64x32, 64, 17, 32);
        verify<6656, 19968, true>(gpu, spv_q4k_cmf_64x32, 64, spv_b390_q4k_cmf_64x32, 64, 17, 32);
        verify<6656, 4096, true>(gpu, spv_q4k_cmf_64x32, 64, spv_b390_q4k_cmf_64x32, 64, 17, 32);
    });
}
