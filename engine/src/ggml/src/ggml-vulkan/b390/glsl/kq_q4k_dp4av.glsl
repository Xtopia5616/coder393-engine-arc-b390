#extension GL_EXT_integer_dot_product : require
// Ultra-fast Q4_K Q8_1 DP4A vec shader (WG=16, ZERO barrier(), coalesced u32 loads!)
// Shares q8_soa_ds buffer (binding 1) with Q5_K/Q4_K!
layout(local_size_x = 16, local_size_y = 1, local_size_z = 1) in;
layout(binding=1) readonly buffer BQ8 { uint q32[]; } bq8;

int dp4a_i8(uint a, uint b) {
    return dotPacked4x8EXT(int(a), int(b));
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint first_row = gl_WorkGroupID.x * NUM_ROWS;
    uint nb_k = p.K >> 8;
    uint nb32 = p.K >> 5;
    uint k_u32 = p.K >> 2;
    uint h = tid >> 3;   // 0 or 1
    uint l = tid & 7u;   // 0..7 -> 4 bytes = 4 low + 4 high

    float temp[NUM_COLS][NUM_ROWS];
    [[unroll]] for (uint j = 0u; j < NUM_COLS; ++j)
        [[unroll]] for (uint r = 0u; r < NUM_ROWS; ++r)
            temp[j][r] = 0.0;

    for (uint i = 0u; i < nb_k; ++i) {
        [[unroll]] for (uint r = 0u; r < NUM_ROWS; ++r) {
            uint b32 = ((first_row + r) * nb_k + i) * 36u;
            vec2 dm = unpackHalf2x16(a32.w32[b32]);
            uint sc0 = a32.w32[b32 + 1u], sc1 = a32.w32[b32 + 2u], sc2 = a32.w32[b32 + 3u];
            [[unroll]] for (uint p2 = 0u; p2 < 2u; ++p2) {
                uint g = p2 * 2u + h;
                uint raw = a32.w32[b32 + 4u + g * 8u + l];
                uint qlo =  raw       & 0x0F0F0F0Fu;
                uint qhi = (raw >> 4) & 0x0F0F0F0Fu;
                uint s0 = 2u * g, s1 = s0 + 1u;
                uint sh0 = (s0 & 3u) * 8u, sh1 = (s1 & 3u) * 8u;
                uint j0 = (sc0 >> sh0) & 255u, j0_4 = (sc1 >> sh0) & 255u, j0_8 = (sc2 >> sh0) & 255u;
                uint j1 = (sc0 >> sh1) & 255u, j1_4 = (sc1 >> sh1) & 255u, j1_8 = (sc2 >> sh1) & 255u;
                float d_lo = dm.x * float((s0 < 4u) ? (j0 & 63u) : ((j0_8 & 15u) | ((j0 >> 6) << 4)));
                float m_lo = -dm.y * float((s0 < 4u) ? (j0_4 & 63u) : ((j0_8 >> 4) | ((j0_4 >> 6) << 4)));
                float d_hi = dm.x * float((s1 < 4u) ? (j1 & 63u) : ((j1_8 & 15u) | ((j1 >> 6) << 4)));
                float m_hi = -dm.y * float((s1 < 4u) ? (j1_4 & 63u) : ((j1_8 >> 4) | ((j1_4 >> 6) << 4)));
                uint sub0 = i * 8u + s0;
                uint sub1 = sub0 + 1u;
                [[unroll]] for (uint j = 0u; j < NUM_COLS; ++j) {
                    int i0 = dp4a_i8(qlo, bq8.q32[j * k_u32 + sub0 * 8u + l]);
                    int i1 = dp4a_i8(qhi, bq8.q32[j * k_u32 + sub1 * 8u + l]);
                    vec2 bds0 = get_bds(j * nb32 + sub0);
                    vec2 bds1 = get_bds(j * nb32 + sub1);
                    // Wait: bds.y = d_b * sum(q_b over 32 elems), shared by 8 lanes (divide by 8.0)!
                    float t0 = fma(float(i0) * d_lo, bds0.x, m_lo * bds0.y * 0.125);
                    float t1 = fma(float(i1) * d_hi, bds1.x, m_hi * bds1.y * 0.125);
                    temp[j][r] += t0 + t1;
                }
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
