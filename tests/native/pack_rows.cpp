// Dispatch the same SPIR-V as ggml-vulkan on a small, synthetic Q4_0 cache.
// No model, server, shader reimplementation on the device or inference logs.
#include "v46_spv.h"
#include "vulkan_case.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace {
constexpr uint32_t nq = 257, kv = 512, heads = 2, capacity = 768, tile = 128;
constexpr uint32_t blocks = 4, stride = blocks * 9, width = 128;

struct fixture {
    uint16_t k[capacity][heads][blocks][9];
    uint16_t v[capacity][heads][blocks][9];
    uint16_t mask[nq][kv];
    uint8_t ko[heads][kv][width];
    uint8_t vo[heads][kv/tile][width][tile];
    float scales[heads][kv/tile][8];
    int32_t map[kv];
};

// Exact powers of two in half precision. Tile 0 is positive, tile 1 contains
// larger negative than positive scales, tile 2 has just one negative row and
// tile 3 has no live rows. A negative scale reverses the signed nibble.
int factor(bool value, int h, int col, int block) {
    const int base = 1 << (int(value) + h + (block & 1));
    if (col >= 256) return -base;
    if (col >= 128 && col % 2 == 0) return -2*base;
    return base;
}

int nibble(bool value, int col, int block, int channel) {
    return ((col + 3*block + 5*channel + int(value)) % 16) - 8;
}

void prepare(fixture & f) {
    std::memset(&f, 0, sizeof(f));
    // Fill every inactive row with data that would dominate the live scales.
    std::memset(f.k, 0x50, sizeof(f.k));
    std::memset(f.v, 0x50, sizeof(f.v));
    for (auto & row : f.mask) std::fill_n(row, kv, uint16_t(0xfc00)); // -inf
    std::fill_n(f.map, kv, -1);
    for (int col = 0; col <= 256; ++col) {
        const int src = f.map[col] = 600 - 2*col; // scattered, reverse physical order
        f.mask[col ? nq-1 : 0][col] = 0;
        for (int h = 0; h < int(heads); ++h) {
            for (int b = 0; b < int(blocks); ++b) {
                for (bool value : {false, true}) {
                    auto * q = value ? f.v[src][h][b] : f.k[src][h][b];
                    const int d = factor(value, h, col, b);
                    q[0] = uint16_t((d < 0 ? 0x8000 : 0) | ((15 + std::ilogb(std::abs(d))) << 10));
                    for (int j = 0; j < 8; ++j) {
                        const auto code = [&](int c) { return nibble(value, col, b, c) + 8; };
                        q[j+1] = uint16_t(code(2*j) | (code(2*j+1) << 8) |
                                           (code(16+2*j) << 4) | (code(17+2*j) << 12));
                    }
                }
            }
        }
    }
    f.map[257] = 86; // allocated but invisible
    f.map[258] = capacity; // invalid even with a visible mask entry
    f.mask[0][258] = f.mask[nq-1][259] = 0;
    std::memset(f.ko, 0xa5, sizeof(f.ko));
    std::memset(f.vo, 0xa5, sizeof(f.vo));
}

void verify(const fixture & f) {
    unsigned wrong_scales = 0, wrong_bytes = 0;
    for (int h = 0; h < int(heads); ++h) {
        for (int t = 0; t < int(kv/tile); ++t) {
            const int start = t*tile;
            int maxima[5] = {};
            for (int i = start; i < start+int(tile) && i <= 256; ++i) {
                for (int b = 0; b < int(blocks); ++b) {
                    maxima[0] = std::max(maxima[0], std::abs(factor(false, h, i, b)));
                    maxima[b+1] = std::max(maxima[b+1], std::abs(factor(true, h, i, b)));
                }
            }
            for (int j = 0; j < 5; ++j) {
                const float actual = f.scales[h][t][j ? j+3 : 0];
                if (!(std::abs(actual - maxima[j]/15.0f) < 1e-6f)) ++wrong_scales;
            }
            for (int i = start; i < start+int(tile); ++i) {
                for (int c = 0; c < int(width); ++c) {
                    const int b = c/32;
                    const auto expected = [&](bool value) -> uint8_t {
                        if (i > 256) return 0;
                        const int raw = nibble(value, i, b, c%32) * factor(value, h, i, b);
                        return uint8_t(int(std::nearbyint(raw*15.0f / maxima[value ? b+1 : 0])));
                    };
                    wrong_bytes += f.ko[h][i][c] != expected(false);
                    wrong_bytes += f.vo[h][t][c][i-start] != expected(true);
                }
            }
        }
    }
    std::printf("scale mismatches %u/40, packed byte mismatches %u/%zu\n",
                wrong_scales, wrong_bytes, sizeof(f.ko) + sizeof(f.vo));
    if (wrong_scales || wrong_bytes) throw std::runtime_error("Q4_0 row packing differs from CPU reference");
}

void exercise(vk::PhysicalDevice gpu) {
    auto f = std::make_unique<fixture>();
    prepare(*f);
#define FIELD(member) {offsetof(fixture, member), sizeof(f->member)}
    b390_test::kernel kernel(gpu, sizeof(*f),
                             {FIELD(k), FIELD(v), FIELD(mask), FIELD(ko), FIELD(vo), FIELD(scales), FIELD(map)},
                             spv_b390_kv_i8_rows);
#undef FIELD
    // The last four words are float scale (unused), has_mask, physical extent and padding.
    const uint32_t pc[] = {nq, kv, 32, heads, 16, 0, 0, kv,
                           heads*stride, stride, heads*stride, stride, 0, 3, capacity, 0};
    kernel.run(*f, pc, kv/tile, heads, 1);
    verify(*f);
}
} // namespace

int main() {
    return b390_test::on_device("test_pack_rows", exercise);
}
