#extension GL_EXT_integer_dot_product : require
layout(local_size_x = WG_SIZE, local_size_y = 1, local_size_z = 1) in;
layout(binding=1) readonly buffer BQ8 { uint b32[]; } bq8;
#if WG_SIZE > 16
shared float sh[NUM_COLS][NUM_ROWS][16];
#endif

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint first_row = gl_WorkGroupID.x * NUM_ROWS;
    uint itid = tid % TPB;
    uint ix = tid / TPB;
    uint blocks_per_wg = WG_SIZE / TPB;
    const uint NL = 32u / TPB;
    uint s = itid / (TPB / 8u);
    uint l0 = (itid % (TPB / 8u)) * NL;

    float temp[NUM_COLS][NUM_ROWS];
    [[unroll]] for (uint j = 0u; j < NUM_COLS; ++j)
        [[unroll]] for (uint r = 0u; r < NUM_ROWS; ++r)
            temp[j][r] = 0.0;

    uint k_u32 = p.K / 4u;
    uint nb = p.K / 32u;

    for (uint i = ix; i < 26u; i += blocks_per_wg) {
        uint base = ((first_row >> 7) * 26u + i) * 14080u + ((first_row & 127u) / 8u) * 880u;
        uint y = 64u * i + 8u * s;
        uint blk_idx = 8u * i + s;

        // Preload B scales + Q8 packed words once for this subblock!
        float bsd[NUM_COLS];
        [[unroll]] for (uint j = 0u; j < NUM_COLS; ++j) bsd[j] = bscale.bs[j * nb + blk_idx];

        [[unroll]] for (uint ll = 0u; ll < NL; ++ll) {
            uint l = l0 + ll;
            uvec2 bv[NUM_COLS];
            [[unroll]] for (uint j = 0u; j < NUM_COLS; ++j) {
                uint idx = j * k_u32 + y + 2u * l;
                bv[j] = uvec2(bq8.b32[idx], bq8.b32[idx + 1u]);
            }
            [[unroll]] for (uint n = 0u; n < NUM_ROWS; n += 2u) {
                uint m = ((first_row + n) & 7u) / 2u;
                uint stripe = s * 4u + m;
                vec2 d = unpackHalf2x16(a32.w32[base / 4u + 216u + m]);
                uint sc = uint(a8.w8[base + 832u + stripe]);
                vec2 db = d * vec2(1u + 2u * (sc & 15u), 1u + 2u * (sc >> 4));
                uint high = uint(a16.w16[base / 2u + 384u + stripe]);
#if ALT_LAYOUT
                uint q = a32.w32[base / 4u + s * 24u + 4u * m + l];
                uint sign = uint(a16.w16[base / 2u + s * 48u + 32u + 4u * m + l]);
#else
                uint lane = 4u * stripe + l;
                uint q = a32.w32[base / 4u + lane];
                uint sign = uint(a16.w16[base / 2u + 256u + lane]);
#endif
                [[unroll]] for (uint h = 0u; h < 2u; ++h) {
                    uint lo = q >> (16u * h);
                    uint hi = high >> (8u * h + 2u * l);
                    uint sg = sign >> (8u * h);
                    int g0 = int(signed_grid_p((lo & 255u) | ((hi & 1u) << 8), sg));
                    int g1 = int(signed_grid_p(((lo >> 8) & 255u) | ((hi & 2u) << 7), sg >> 4));
                    [[unroll]] for (uint j = 0u; j < NUM_COLS; ++j) {
                        int idot = dotPacked4x8EXT(g0, int(bv[j].x)) + dotPacked4x8EXT(g1, int(bv[j].y));
                        temp[j][n + h] = fma(db[h] * bsd[j], float(idot), temp[j][n + h]);
                    }
                }
            }
        }
    }

#if WG_SIZE == 16
    [[unroll]] for (uint j = 0u; j < NUM_COLS; ++j) {
        [[unroll]] for (uint r = 0u; r < NUM_ROWS; ++r) {
            float v = subgroupAdd(temp[j][r]);
            if (tid == 0u) dst.outd[j * p.M + first_row + r] = v;
        }
    }
#else
    [[unroll]] for (uint j = 0u; j < NUM_COLS; ++j) {
        [[unroll]] for (uint r = 0u; r < NUM_ROWS; ++r) {
            float v = subgroupAdd(temp[j][r]);
            if (gl_SubgroupInvocationID == 0u) sh[j][r][gl_SubgroupID] = v;
        }
    }
    barrier();
    if (tid == 0u) {
        [[unroll]] for (uint j = 0u; j < NUM_COLS; ++j) {
            [[unroll]] for (uint r = 0u; r < NUM_ROWS; ++r) {
                float v = 0.0;
                for (uint sg = 0u; sg < gl_NumSubgroups; ++sg) v += sh[j][r][sg];
                dst.outd[j * p.M + first_row + r] = v;
            }
        }
    }
#endif
}
