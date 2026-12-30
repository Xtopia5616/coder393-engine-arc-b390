#extension GL_EXT_integer_dot_product : require
// Ultra-fast Q3_K Q8_1 DP4A vec shader (WG=16, ZERO barrier(), ZERO sccache, direct GGUF!)
// Shares q8_soa buffer (binding 1) with IQ3_S dp4av -> single Q8 quantization per layer!
layout(local_size_x = 16, local_size_y = 1, local_size_z = 1) in;
layout(binding=1) readonly buffer BQ8 { uint q32[]; } bq8;

int dp4a_i8(uint a, uint b) {
    return dotPacked4x8EXT(int(a), int(b));
}

void main() {
    uint tid = gl_LocalInvocationID.x;      // 0..15
    uint first_row = gl_WorkGroupID.x * NUM_ROWS;
    uint nb_k = p.K >> 8;                   // K / 256 (78 for 19968)
    uint nb32 = p.K >> 5;
    uint k_u32 = p.K >> 2;
    uint g = tid >> 3;                      // 0 or 1 (two 128-elem halves)
    uint r8 = tid & 7u;                     // 0..7 -> 4 bytes inside qs/hmask (32 bytes total)
    uint is_half = r8 >> 2;                 // 0 (bytes 0..15) or 1 (bytes 16..31)

    float temp[NUM_COLS][NUM_ROWS];
    [[unroll]] for (uint j = 0u; j < NUM_COLS; ++j)
        [[unroll]] for (uint r = 0u; r < NUM_ROWS; ++r)
            temp[j][r] = 0.0;

    for (uint i = 0u; i < nb_k; ++i) {
        uint sub0 = i * 8u + g * 4u;
        [[unroll]] for (uint r = 0u; r < NUM_ROWS; ++r) {
            uint b16 = ((first_row + r) * nb_k + i) * 55u;
            uint qs_u = b16 + 16u + g * 16u + r8 * 2u;
            uint hm_u = b16 + r8 * 2u;
            uint qs = uint(a16.w16[qs_u]) | (uint(a16.w16[qs_u + 1u]) << 16);
            uint hm = uint(a16.w16[hm_u]) | (uint(a16.w16[hm_u + 1u]) << 16);

            uint lo_all  = uint(a16.w16[b16 + 48u]) | (uint(a16.w16[b16 + 49u]) << 16);
            uint lo_all2 = uint(a16.w16[b16 + 50u]) | (uint(a16.w16[b16 + 51u]) << 16);
            uint hi_all  = uint(a16.w16[b16 + 52u]) | (uint(a16.w16[b16 + 53u]) << 16);
            uint lo0 = (g == 0u ? lo_all : (lo_all >> 4)) & 0x0F0F0F0Fu;
            uint lo1 = (g == 0u ? lo_all2 : (lo_all2 >> 4)) & 0x0F0F0F0Fu;
            uint sc_lo4 = lo0 | (((hi_all >> (g * 4u)) & 0x03030303u) << 4);
            uint sc_hi4 = lo1 | (((hi_all >> (g * 4u + 2u)) & 0x03030303u) << 4);
            float d = unpackHalf2x16(uint(a16.w16[b16 + 54u])).x;

            uint w[4];
            float scf[4];
            [[unroll]] for (uint jj = 0u; jj < 4u; ++jj) {
                uint hm_bit = jj + g * 4u;
                uint v = ((qs >> (jj * 2u)) & 0x03030303u) | (((hm >> hm_bit) & 0x01010101u) << 2);
                w[jj] = ((v | 0x80808080u) - 0x04040404u) ^ 0x80808080u;
                uint sc_src = (jj < 2u) ? sc_lo4 : sc_hi4;
                uint sc_idx = (jj & 1u) * 2u + is_half;
                scf[jj] = float(int((sc_src >> (sc_idx * 8u)) & 255u) - 32);
            }

            [[unroll]] for (uint j = 0u; j < NUM_COLS; ++j) {
                uint bbase = j * k_u32 + sub0 * 8u + r8;
                uint sbase = j * nb32 + sub0;
                float s = 0.0;
                [[unroll]] for (uint jj = 0u; jj < 4u; ++jj) {
                    int ip = dp4a_i8(w[jj], bq8.q32[bbase + jj * 8u]);
                    s = fma(float(ip) * scf[jj], get_bscale(sbase + jj), s);
                }
                temp[j][r] = fma(d, s, temp[j][r]);
            }
        }
    }

    [[unroll]] for (uint j = 0u; j < NUM_COLS; ++j) {
        [[unroll]] for (uint r = 0u; r < NUM_ROWS; ++r) {
            float v = subgroupAdd(temp[j][r]);
            if (tid == 0u) dst.outd[j * p.M + first_row + r] = v;
        }
    }
}
