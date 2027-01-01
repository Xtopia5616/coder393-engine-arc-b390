// Verify the target's actual split attention shader before the final reduction.
// Every live row has the same logit within one query/head. The unnormalized
// output is therefore an integer sum. A missing or extra key changes the
// normalization count, even when two wrong value contributions cancel.
#include "v50_spv.h"
#include "vulkan_case.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <utility>
#include <vector>

namespace {
constexpr uint32_t queries = 32, capacity = 131072, splits_max = 12;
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
    if (s.kv > 32768) {
        if (q == 0) return k == s.kv-1;
        if (q == 1) return false;
        if (q == 2) return k != s.kv-7;
        return (k/128 + q)%4 == 0 || k == s.kv-11;
    }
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

template<class Element>
void write_block(uint16_t * block, int sign, uint16_t magnitude, Element element) {
    block[0] = uint16_t(magnitude | (sign < 0 ? 0x8000 : 0));
    const auto nibble = [&](uint32_t d) { return uint16_t(8 + sign*element(d)); };
    for (uint32_t i = 0; i < 8; ++i) {
        block[1+i] = uint16_t(nibble(2*i) | (nibble(2*i+16) << 4) |
                               (nibble(2*i+1) << 8) | (nibble(2*i+17) << 12));
    }
}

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
                    write_block(block, sign, 0x3c00, [&](uint32_t d) {
                        const int v = value ? feature(k)*channel(h, b*32+d) : polarity(h);
                        return any ? v : 7;
                    });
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

// Compare the same four logical histories before and after a physical
// permutation. In a separate run change every key and value of just one
// history while keeping its positions fixed. Nonuniform logits exercise the
// online softmax, including splits with no keys for the query being checked.
constexpr uint32_t histories = 4, per_slot = 3, nq = histories*per_slot;
constexpr uint32_t starts[] = {0, 512, 1035, 1569, 2114};

uint32_t logical(uint32_t k, bool scatter, uint32_t rows) {
    // The first history stays in place. 19 is coprime to each remaining span.
    return scatter && k >= 512 ? 512 + (k-512)*19 % (rows-512) : k;
}

uint32_t source(uint32_t k, bool edit) {
    return edit && k >= starts[1] && k < starts[2] ? k+937 : k;
}

int key_at(uint32_t k, uint32_t h) {
    return int((k*37u + h*5u + k*k/7u) % 15u) - 7;
}

int value_at(uint32_t k, uint32_t h, uint32_t d) {
    return int(((k+1)*(d+17) + h*3u + k/13u + d/7u) % 15u) - 7;
}

void prepare_layout(fixture & f, bool scatter, bool edit, uint32_t rows) {
    for (uint32_t q = 0; q < nq; ++q) {
        for (uint32_t h = 0; h < qheads; ++h) {
            std::fill_n(f.q[q][h], dim, 0.125f*polarity(q+h));
        }
        const uint32_t slot = q/per_slot;
        for (uint32_t k = 0; k < rows; ++k) {
            const uint32_t j = logical(k, scatter, rows);
            f.mask[q][k] = (j >= starts[slot] && j < starts[slot+1] - (per_slot-1-q%per_slot)) ? 0 : 0xfc00;
        }
    }
    for (uint32_t k = 0; k < rows; ++k) {
        const uint32_t j = source(logical(k, scatter, rows), edit);
        for (uint32_t h = 0; h < heads; ++h) {
            for (uint32_t b = 0; b < dim/32; ++b) {
                const int sign = polarity(j+h+b);
                for (bool value : {false, true}) {
                    auto * block = value ? f.v[k][h][b] : f.k[k][h][b];
                    // Magnitudes 1/8 for values, 1/4 for keys.
                    write_block(block, sign, value ? 0x3000 : 0x3400, [&](uint32_t d) {
                        return value ? value_at(j, h, b*32+d) : key_at(j, h);
                    });
                }
            }
        }
    }
}

// Recombine GPU partials in double precision. Compute the reference directly
// from the logical sequence without reading the GPU mask or emulating its tiles.
using output = std::vector<double>;
output check_layout(const fixture & f, bool edit) {
    constexpr uint32_t splits = 10;
    output result;
    double max_error = 0;
    for (uint32_t q = 0; q < nq; ++q) {
        const uint32_t seq = q/per_slot;
        const uint32_t end = starts[seq+1] - (per_slot-1-q%per_slot);
        for (uint32_t h = 0; h < qheads; ++h) {
            double ref[dim] = {}, actual[dim] = {}, denom = 0, weight = 0;
            for (uint32_t j = starts[seq]; j < end; ++j) {
                const uint32_t k = source(j, edit);
                // 128 identical terms * query (1/8) * key (1/4) * scale (1/8).
                const double w = std::exp(0.5*polarity(q+h)*key_at(k, h/gqa));
                denom += w;
                for (uint32_t d = 0; d < dim; ++d) ref[d] += w*0.125*value_at(k, h/gqa, d);
            }
            for (uint32_t s = 0; s < splits; ++s) {
                const uint32_t i = (q*qheads+h)*splits+s;
                const double w = std::exp2(f.ml[i][0]);
                weight += w*f.ml[i][1];
                for (uint32_t d = 0; d < dim; ++d) actual[d] += w*f.out[i][d];
            }
            if (!std::isfinite(weight) || std::abs(weight/denom-1) > 2e-5) {
                throw std::runtime_error("Wrong softmax denominator after relocating keys");
            }
            for (uint32_t d = 0; d < dim; ++d) {
                const double y = actual[d]/weight;
                if (!std::isfinite(y)) throw std::runtime_error("Non-finite attention");
                max_error = std::max(max_error, std::abs(y-ref[d]/denom));
                result.push_back(y);
            }
        }
    }
    std::printf("layout CPU check: %zu values, max absolute error %.8f\n", result.size(), max_error);
    // The matrix product accumulates values in half precision.
    if (max_error > 0.002) throw std::runtime_error("Attention differs from logical history");
    return result;
}

// Keep unwritten elements and empty tiles in the comparison. The two
// shaders change the representation of inputs, not the order of arithmetic.
void paired(b390_test::kernel & reference, b390_test::kernel & selected,
            fixture & f, uint32_t (&pc)[16], uint32_t splits, uint32_t groups) {
    auto original = std::make_unique<fixture>(f);
    reference.run(*original, pc, heads, splits, groups);
    selected.run(f, pc, heads, splits, groups);
    if (std::memcmp(f.out, original->out, sizeof(f.out)) || std::memcmp(f.ml, original->ml, sizeof(f.ml))) {
        throw std::runtime_error("Parallel attention changed partials or their padding");
    }
}

void relocate(b390_test::kernel & kernel, b390_test::kernel & selected, fixture & f, uint32_t rows) {
    uint32_t pc[] = {nq, rows, qheads, heads, gqa, qheads*dim/4, dim/4, capacity,
                     heads*stride, stride, heads*stride, stride, 0, 2, 10, 0};
    const float scale = 0.125f;
    std::memcpy(&pc[12], &scale, sizeof(scale));
    output first;
    for (bool scatter : {false, true}) {
        output before;
        for (bool edit : {false, true}) {
            prepare_layout(f, scatter, edit, rows);
            paired(kernel, selected, f, pc, 10, (nq+7)/8);
            auto values = check_layout(f, edit);
            if (!edit) {
                before = std::move(values);
                continue;
            }
            constexpr size_t group = per_slot*qheads*dim;
            for (size_t i = 0; i < histories; ++i) {
                const bool equal = std::equal(before.begin()+i*group, before.begin()+(i+1)*group,
                                              values.begin()+i*group);
                if (equal == (i == 1)) throw std::runtime_error("Peer edit affected wrong history");
            }
        }
        if (scatter) {
            size_t changes = 0;
            double delta = 0;
            for (size_t i = 0; i < first.size(); ++i) {
                if (i < per_slot*qheads*dim && first[i] != before[i]) {
                    throw std::runtime_error("Relocating peers changed the stationary history");
                }
                changes += first[i] != before[i];
                delta = std::max(delta, std::abs(first[i]-before[i]));
            }
            std::printf("layout changes: %zu/%zu, max delta %.8f\n", changes, first.size(), delta);
        }
        first = std::move(before);
    }
}

// Arbitrary finite inputs make differences in online softmax and rounding
// visible even if both kernels preserved the same number of keys.
void irregular(b390_test::kernel & kernel, b390_test::kernel & selected, fixture & f) {
    uint32_t state = 173;
    auto sample = [&]() {
        state = state * 1664525u + 1013904223u;
        return state >> 16u;
    };
    for (shape s : {shape{4,8448,12}, shape{28,98560,12}, shape{17,98816,12},
                    shape{14,65536,12}, shape{7,32831,12}, shape{3,131072,12}}) {
        std::printf("finite inputs, q=%u kv=%u\n", s.nq, s.kv);
        std::memset(&f, 0, sizeof(f));
        for (uint32_t i = 0; i < s.nq; ++i) {
            for (auto & head : f.q[i]) {
                for (auto & value : head) value = (int(sample()) - 32768) * 0.000013f;
            }
            const uint32_t start = (4*i/s.nq) * (s.kv/4-64);
            const uint32_t end = start + s.kv/4 - 56 + i;
            for (uint32_t j = 0; j < s.kv; ++j) {
                f.mask[i][j] = j >= start && j < end && j % 1607 != 49 ? 0 : 0xfc00;
            }
        }
        for (uint32_t j = 0; j < s.kv; ++j) {
            for (auto data : {f.k, f.v}) {
                for (auto & head : data[j]) {
                    for (auto & block : head) {
                        const auto magnitude = 0x1c00 + sample() % 0x1800;
                        block[0] = uint16_t(magnitude | (sample() & 0x8000));
                        for (int i = 1; i < 9; ++i) block[i] = uint16_t(sample());
                    }
                }
            }
        }
        uint32_t pc[] = {s.nq, s.kv, qheads, heads, gqa, qheads*dim/4, dim/4, capacity,
                         heads*stride, stride, heads*stride, stride, 0, 2, s.splits, 0};
        const float scale = 0.08838835f;
        std::memcpy(&pc[12], &scale, sizeof(scale));
        paired(kernel, selected, f, pc, s.splits, (s.nq+7)/8);
    }
}

void exercise(vk::PhysicalDevice gpu) {
    auto f = std::make_unique<fixture>();
#define FIELD(member) {offsetof(fixture, member), sizeof(f->member)}
    b390_test::kernel kernel(gpu, sizeof(*f), {FIELD(q), FIELD(k), FIELD(v), FIELD(mask), FIELD(out), FIELD(ml)},
                             spv_v50_fa_dec_i8qk_t128, true);
    b390_test::kernel selected(gpu, sizeof(*f), {FIELD(q), FIELD(k), FIELD(v), FIELD(mask), FIELD(out), FIELD(ml)},
                               spv_b390_fa_dec_i8qk_t128, true);
#undef FIELD
    for (shape s : {shape{1,4095,10}, shape{1,4096,10}, shape{7,8195,12}, shape{9,16384,12}, shape{16,32768,12},
                    shape{17,49151,12}, shape{32,49152,12}, shape{14,49153,12},
                    // Exactly 96 tiles per split, then force the shader fallback.
                    shape{7,122880,10}, shape{7,122881,10}, shape{28,65536,12},
                    shape{8,131071,12}, shape{3,131072,12}}) {
        prepare(*f, s);
        uint32_t pc[] = {s.nq, s.kv, qheads, heads, gqa, qheads*dim/4, dim/4, capacity,
                         heads*stride, stride, heads*stride, stride, 0, 2, s.splits, 0};
        const float scale = 0.125f;
        std::memcpy(&pc[12], &scale, sizeof(scale));
        paired(kernel, selected, *f, pc, s.splits, (s.nq+7)/8);
        verify(*f, s);
        if (s.nq == 9) {
            // Force fallback on a nonzero bias inside an otherwise
            // uniform row and on a visible key inside a hidden row.
            f->mask[8][92] = 0xb400;  // -0.25
            f->mask[8][99] = 0x8000;  // -0
            f->mask[0][3071] = 0x3800; // 0.5
            f->mask[0][3069] = 0xfbff; // finite, very negative
            paired(kernel, selected, *f, pc, s.splits, (s.nq+7)/8);
        }
    }
    irregular(kernel, selected, *f);
    // Repeat the same peer edit below the mask threshold, at the
    // threshold, and filling every one of the 96 plan entries per split.
    for (uint32_t rows : {2304u, 4096u, 122880u}) {
        std::printf("relocate KV=%u\n", rows);
        relocate(kernel, selected, *f, rows);
    }
}
} // namespace

int main() {
    return b390_test::on_device("test_decode_masks", exercise);
}
