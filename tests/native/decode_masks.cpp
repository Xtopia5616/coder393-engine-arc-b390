// Verify the target's actual split attention shader before the final reduction.
// Every live row has the same logit within one query/head. The unnormalized
// output is therefore an integer sum. A missing or extra key changes the
// normalization count, even when two wrong value contributions cancel.
#include "v50_spv.h"
#include "vulkan_case.h"

#include <algorithm>
#include <cmath>
#include <memory>

namespace {
constexpr uint32_t queries = 16, capacity = 32768, splits_max = 12;
constexpr uint32_t heads = 2, gqa = 16, qheads = heads*gqa, dim = 128, stride = 36;
constexpr uint32_t parts = queries*qheads*splits_max, tile = 128;

struct fixture {
    float q[queries][qheads][dim];
    uint16_t k[capacity][heads][4][9];
    uint16_t v[capacity][heads][4][9];
    uint16_t mask[queries][capacity];
    float out[parts][dim];
    float ml[parts][2];
};

struct shape {
    uint32_t nq, kv, splits;
};

// One hidden element in a full tile, one live element in an empty tile,
// alternating slots, a short last group of queries and a partial key tile.
bool visible(shape s, uint32_t q, uint32_t k) {
    if (s.nq == 1) return k != 1273 && k != 6;
    if (s.nq == 7) {
        if (q == 2) return k == 2637;
        if (q == 3) return k == s.kv-1;
        if (q == 5) return false;
        return k % 3 == q % 3;
    }
    if (s.nq == 9) return q == 8 || (k/2048)%2 == q%2;
    return (k/8192 == q/4 && k != 8192*(q/4) + q*137 + 2) || (q == 6 && k == 31723);
}

int polarity(uint32_t index) { return index%2 ? -1 : 1; }
int feature(uint32_t index) { return int(index%5) - 2; }
int channel(uint32_t h, uint32_t d) { return int((d + 2*h)%3) - 1; }

void prepare(fixture & f, shape s) {
    std::memset(&f, 0, sizeof(f));
    for (uint32_t q = 0; q < s.nq; ++q) {
        for (uint32_t h = 0; h < qheads; ++h) {
            std::fill_n(f.q[q][h], dim, 0.5f*polarity(q+h));
        }
        for (uint32_t k = 0; k < s.kv; ++k) f.mask[q][k] = visible(s, q, k) ? 0 : 0xfc00;
    }
    for (uint32_t k = 0; k < s.kv; ++k) {
        bool any = false;
        for (uint32_t q = 0; q < s.nq; ++q) any |= visible(s, q, k);
        for (uint32_t h = 0; h < heads; ++h) {
            for (uint32_t b = 0; b < 4; ++b) {
                // Flip both the Q4_0 scale and nibble on alternating blocks.
                const int sign = polarity(k+b);
                for (bool value : {false, true}) {
                    auto * block = value ? f.v[k][h][b] : f.k[k][h][b];
                    block[0] = sign > 0 ? 0x3c00 : 0xbc00;
                    const auto nibble = [&](uint32_t d) {
                        const int v = value ? feature(k)*channel(h, b*32+d) : polarity(h);
                        return uint16_t(8 + sign*(any ? v : 7));
                    };
                    for (uint32_t j = 0; j < 8; ++j) {
                        block[j+1] = uint16_t(nibble(2*j) | (nibble(2*j+1) << 8) |
                                              (nibble(16+2*j) << 4) | (nibble(17+2*j) << 12));
                    }
                }
            }
        }
    }
    std::memset(f.out, 0xa5, sizeof(f.out));
    std::memset(f.ml, 0xa5, sizeof(f.ml));
}

void verify(const fixture & f, shape s) {
    const uint32_t tiles = (s.kv + tile-1)/tile;
    const uint32_t span = ((tiles+s.splits-1)/s.splits)*tile;
    uint32_t scores = 0, values = 0, total = 0;
    for (uint32_t q = 0; q < s.nq; ++q) {
        for (uint32_t split = 0; split < s.splits; ++split) {
            int count = 0, sum = 0;
            for (uint32_t k = span*split; k < std::min(s.kv, span*(split+1)); ++k) {
                if (visible(s, q, k)) {
                    ++count;
                    sum += feature(k);
                }
            }
            for (uint32_t h = 0; h < qheads; ++h) {
                const uint32_t i = (q*qheads+h)*s.splits+split;
                const float m = f.ml[i][0];
                const float expected = 8.0f * 1.44269504f * polarity(h+q) * polarity(h/gqa);
                scores += f.ml[i][1] != float(count) || !std::isfinite(m) ||
                          (count ? std::abs(m-expected) > 0.0001f : m > -1e29f);
                for (uint32_t d = 0; d < dim; ++d) {
                    values += f.out[i][d] != float(sum*channel(h/gqa, d));
                }
                ++total;
            }
        }
    }
    std::printf("queries=%u KV=%u split mismatches %u/%u, value mismatches %u/%u\n",
                s.nq, s.kv, scores, total, values, total*dim);
    if (total < parts) {
        const auto sentinel = [](const void * data, size_t bytes) {
            auto * p = static_cast<const unsigned char *>(data);
            return std::all_of(p, p + bytes, [](unsigned char b) { return b == 0xa5; });
        };
        if (!sentinel(f.out[total], (parts-total)*sizeof(f.out[0])) ||
                !sentinel(f.ml[total], (parts-total)*sizeof(f.ml[0]))) {
            throw std::runtime_error("Decode shader wrote past the last query");
        }
    }
    if (scores || values) throw std::runtime_error("Disjoint attention differs from CPU reference");
}

void exercise(vk::PhysicalDevice gpu) {
    auto f = std::make_unique<fixture>();
#define FIELD(member) {offsetof(fixture, member), sizeof(f->member)}
    b390_test::kernel kernel(gpu, sizeof(*f), {FIELD(q), FIELD(k), FIELD(v), FIELD(mask), FIELD(out), FIELD(ml)},
                             spv_v50_fa_dec_i8qk_t128, true);
#undef FIELD
    for (shape s : {shape{1,4096,10}, shape{7,8195,12}, shape{9,16384,12}, shape{16,32768,12}}) {
        prepare(*f, s);
        uint32_t pc[] = {s.nq, s.kv, qheads, heads, gqa, qheads*dim/4, dim/4, capacity,
                         heads*stride, stride, heads*stride, stride, 0, 2, s.splits, 0};
        const float scale = 0.125f;
        std::memcpy(&pc[12], &scale, sizeof(scale));
        kernel.run(*f, pc, heads, s.splits, (s.nq+7)/8);
        verify(*f, s);
    }
}
} // namespace

int main() {
    return b390_test::on_device("test_decode_masks", exercise);
}
