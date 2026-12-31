#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : enable
// Zero-amplification Q3_K XMX INT8 8x16x32 coopmat!
// BK=256 (full superblock!): reads EVERY byte of Q3_K (hmask 32B, qs 64B, scales 12B, d 2B)
// EXACTLY ONCE per row (vs 3.35x amplification in v1!), pre-scales q*sc clamped to [-127, 127]!
// Note: K_GROUPS = BK / 32 (4 for BK=128, 8 for BK=256).
layout(local_size_x = WG_SIZE, local_size_y = 1, local_size_z = 1) in;
layout(binding=1) readonly buffer BQ8 { uvec4 b128[]; } bq8;

const uint TM = 8u;
const uint TN = 16u;
const uint TK = 32u;
#ifndef BK_SUB
#define BK_SUB 8  // 8 = 256 elems (full superblock), 4 = 128 elems (half superblock)
#endif
#ifndef DBUF
#define DBUF 0
#endif
const uint APITCH = BK_SUB * 8u;
const uint BPITCH = BK_SUB * 8u; // mult of 4

shared uint  buf_a_q[BM * APITCH];
shared float buf_a_d[BM];          // ONE scale per full 256-elem superblock!
shared uvec4 buf_b_q[BN * (BPITCH / 4u)];
shared float buf_b_d[BN * BK_SUB];

#ifdef B390_SCALE_PAIRS
uint mul_i8_packed(uint q, int sc) {
    // q holds four 3-bit unsigned codes, sc is in [-32,31].
    // Multiply two byte lanes at a time. Every 16-bit lane of a
    // product after bias is 256 + (code-4)*sc, in [132,384].
    // No carry crosses the 16-bit lanes. The low byte is the signed product.
    const uint pairs = 0x00ff00ffu;
    uint bias = uint(256 - 4 * sc) * 0x00010001u;
    uint lo = (q & pairs) * uint(sc) + bias;
    uint hi = ((q >> 8) & pairs) * uint(sc) + bias;
    uint result = (lo & pairs) | ((hi & pairs) << 8);
    // Only -4 * -32 needs saturation, from 128 down to 127.
    uint over = ~(q | (q >> 1) | (q >> 2)) & 0x01010101u;
    return result - (sc == -32 ? over : 0u);
}
#else
uint mul_i8_packed(uint q_u32, int sc) {
    ivec4 q = ivec4(unpack8(int(q_u32)));
    ivec4 v = clamp(q * sc, ivec4(-127), ivec4(127));
    return (uint(v.x) & 255u) | ((uint(v.y) & 255u) << 8) | ((uint(v.z) & 255u) << 16) | ((uint(v.w) & 255u) << 24);
}
#endif

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint tile = gl_WorkGroupID.x;
    uint sg = gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID;

    const uint cms_r = WM / TM;
    const uint cms_c = WN / TN;
    const uint wr = sg % (BM / WM);
    const uint wc = sg / (BM / WM);

    const uint nb_k = p.K >> 8;
    const uint nb = p.K >> 5;
    const uint k_u16 = p.K >> 4;

    float sums[cms_r * cms_c * 8];
    [[unroll]] for (uint i = 0u; i < cms_r * cms_c * 8; ++i) sums[i] = 0.0;

    // 8 threads per row per g=0..1 -> 16 threads read an ENTIRE 256-elem superblock (or 8 threads for BK_SUB=4)!
    // Each thread reads 1 u32 of qs (4 bytes) + 1 u32 of hmask (4 bytes) -> expands to 4 subblocks x 4 elems = 16 i8!
    const uint G_CNT = (BK_SUB == 8) ? 2u : 1u;
    const uint A_THREADS = BM * G_CNT * 8u;
    const uint A_ITERS = (A_THREADS + WG_SIZE - 1u) / WG_SIZE;
    const uint B_TOTAL = BN * BK_SUB * 2u;
    const uint B_ITERS = (B_TOTAL + WG_SIZE - 1u) / WG_SIZE;

    const uint TOTAL_CHUNKS = (BK_SUB == 8) ? nb_k : (nb_k * 2u);

    for (uint ch = 0u; ch < TOTAL_CHUNKS; ++ch) {
        uint ib_k = (BK_SUB == 8) ? ch : (ch >> 1);
        uint g_base = (BK_SUB == 8) ? 0u : (ch & 1u);
        uint b_blk0 = (BK_SUB == 8) ? (ib_k * 8u) : (ch * 4u);

        [[unroll]] for (uint ai = 0u; ai < A_ITERS; ++ai) {
            uint idx = ai * WG_SIZE + tid;
            if (idx < A_THREADS) {
                uint r8 = idx & 7u;                      // 0..7 -> 4 bytes inside qs/hmask
                uint row_g = idx >> 3;
                uint g = (BK_SUB == 8) ? (row_g & 1u) : g_base;
                uint row = (BK_SUB == 8) ? (row_g >> 1) : row_g;
                uint gm = tile * BM + row;
                uint b16 = (gm * nb_k + ib_k) * 55u;

                // Coalesced reads: 8 consecutive threads read 32 contiguous bytes of qs[g] and 32 bytes of hmask!
                uint qs_u = b16 + 16u + g * 16u + r8 * 2u;
                uint hm_u = b16 + r8 * 2u;
                uint qs = uint(a16.w16[qs_u]) | (uint(a16.w16[qs_u + 1u]) << 16);
                uint hm = uint(a16.w16[hm_u]) | (uint(a16.w16[hm_u + 1u]) << 16);

                // Decode scales for g (all 4 subblocks x 2 halves = 8 bytes)
                uint s01 = uint(a16.w16[b16 + 48u + (g == 0u ? 0u : 2u)]);
                uint s23 = uint(a16.w16[b16 + 48u + (g == 0u ? 1u : 3u)]);
                uint lo_pack = (g == 0u)
                    ? ((uint(a16.w16[b16 + 48u]) | (uint(a16.w16[b16 + 49u]) << 16)) & 0x0F0F0F0Fu)
                    : (((uint(a16.w16[b16 + 48u]) | (uint(a16.w16[b16 + 49u]) << 16)) >> 4) & 0x0F0F0F0Fu);
                uint lo_pack2 = (g == 0u)
                    ? ((uint(a16.w16[b16 + 50u]) | (uint(a16.w16[b16 + 51u]) << 16)) & 0x0F0F0F0Fu)
                    : (((uint(a16.w16[b16 + 50u]) | (uint(a16.w16[b16 + 51u]) << 16)) >> 4) & 0x0F0F0F0Fu);
                uint hi_all = uint(a16.w16[b16 + 52u]) | (uint(a16.w16[b16 + 53u]) << 16);
                uint hi0 = ((hi_all >> (g * 4u)) & 0x03030303u) << 4;
                uint hi1 = ((hi_all >> (g * 4u + 2u)) & 0x03030303u) << 4;
                uint sc_lo4 = lo_pack | hi0;   // bytes for is = 8*g + {0,1,2,3}
                uint sc_hi4 = lo_pack2 | hi1;  // bytes for is = 8*g + {4,5,6,7}
                uint is_half = r8 >> 2;        // 0 (bytes 0..15) or 1 (bytes 16..31)
                uint ks_base = (BK_SUB == 8) ? (g * 4u) : 0u;

                [[unroll]] for (uint j = 0u; j < 4u; ++j) {
                    uint hm_bit = j + g * 4u;
                    uint v = ((qs >> (j * 2u)) & 0x03030303u) | (((hm >> hm_bit) & 0x01010101u) << 2);
#ifndef B390_SCALE_PAIRS
                    v = ((v | 0x80808080u) - 0x04040404u) ^ 0x80808080u;
#endif
                    uint sc_src = (j < 2u) ? sc_lo4 : sc_hi4;
                    uint sc_idx = (j & 1u) * 2u + is_half;
                    int sc = int((sc_src >> (sc_idx * 8u)) & 255u) - 32;
                    buf_a_q[row * APITCH + (ks_base + j) * 8u + r8] = mul_i8_packed(v, sc);
                }
                if (g == g_base && r8 == 0u) {
                    buf_a_d[row] = unpackHalf2x16(uint(a16.w16[b16 + 54u])).x;
                }
            }
        }

        [[unroll]] for (uint bi = 0u; bi < B_ITERS; ++bi) {
            uint idx = bi * WG_SIZE + tid;
            if (idx < B_TOTAL) {
                uint hk = idx & 1u;
                uint ck = idx >> 1;
                uint ks = ck % BK_SUB;
                uint c  = ck / BK_SUB;
                uint fc = min(c, p.N - 1u);
                uint kblk = b_blk0 + ks;
                buf_b_q[c * (BPITCH / 4u) + ks * 2u + hk] = bq8.b128[fc * k_u16 + kblk * 2u + hk];
                if (hk == 0u) buf_b_d[ks * BN + c] = get_bscale(fc * nb + kblk);
            }
        }
        barrier();

        [[unroll]] for (uint ks = 0u; ks < BK_SUB; ++ks) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[cms_r];
            coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[cms_c];
            float sb[cms_c];
            [[unroll]] for (uint r = 0u; r < cms_r; ++r)
                coopMatLoad(ca[r], buf_a_q, (wr * WM + r * TM) * APITCH + ks * 8u, APITCH, gl_CooperativeMatrixLayoutRowMajor);
            [[unroll]] for (uint c = 0u; c < cms_c; ++c) {
                coopMatLoad(cb[c], buf_b_q, (wc * WN + c * TN) * (BPITCH / 4u) + ks * 2u, BPITCH / 4u, gl_CooperativeMatrixLayoutColumnMajor);
                sb[c] = buf_b_d[ks * BN + wc * WN + c * TN + lane];
            }
            [[unroll]] for (uint r = 0u; r < cms_r; ++r) {
                float sa[8];
                [[unroll]] for (uint e = 0u; e < 8u; ++e) sa[e] = buf_a_d[wr * WM + r * TM + e];
                [[unroll]] for (uint c = 0u; c < cms_c; ++c) {
                    coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> acc =
                        coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
                    acc = coopMatMulAdd(ca[r], cb[c], acc);
                    uint ti = r * cms_c + c;
                    [[unroll]] for (uint e = 0u; e < 8u; ++e) {
                        sums[ti * 8u + e] = fma(float(acc[e]) * sa[e], sb[c], sums[ti * 8u + e]);
                    }
                }
            }
        }
        barrier();
    }

    [[unroll]] for (uint r = 0u; r < cms_r; ++r) {
        [[unroll]] for (uint c = 0u; c < cms_c; ++c) {
            uint col = wc * WN + c * TN + lane;
            if (col < p.N) {
                uint ti = r * cms_c + c;
                [[unroll]] for (uint e = 0u; e < 8u; ++e) {
                    uint row = tile * BM + wr * WM + r * TM + e;
                    dst.outd[col * p.M + row] = sums[ti * 8u + e];
                }
            }
        }
    }
}
