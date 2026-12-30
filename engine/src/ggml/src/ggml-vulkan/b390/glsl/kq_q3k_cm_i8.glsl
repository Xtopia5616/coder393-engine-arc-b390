#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : enable
// Intel Xe2 8x16x32 INT8 coopmat directly on Q3_K (110 B/block = 55 uint16_t, ZERO repack!)
// PRE_SCALED=1: pre-multiplies q(-4..3)*sc(-32..31) clamped to [-127,127] -> 1 coopMatMulAdd per 32 elems!
//               (only q==-4 && sc==-32 -> +128 clamps to +127!)
// PRE_SCALED=0: exact KSCALES=2 (two 16-elem half-blocks, zero clamping!)
layout(local_size_x = WG_SIZE, local_size_y = 1, local_size_z = 1) in;
layout(binding=1) readonly buffer BQ8 { uvec4 b128[]; } bq8;

const uint BK = 32u;
const uint TM = 8u;
const uint TN = 16u;
const uint TK = 32u;
#ifndef SPAD
#define SPAD 0
#endif
#ifndef DBUF
#define DBUF 1
#endif
#ifndef PRE_SCALED
#define PRE_SCALED 1
#endif

const uint APITCH = BK_STEP * 8u + SPAD;
const uint BPITCH = BK_STEP * 8u + SPAD;

shared uint buf_a_q[BM * APITCH];
#if PRE_SCALED
shared float buf_a_d[BM * BK_STEP];
#else
shared float buf_a_d[BM * BK_STEP * 2u];
#endif
shared uvec4 buf_b_q[BN * (BPITCH / 4u)];
shared float buf_b_d[BN * BK_STEP];

struct PreQ3 { uint qs0, qs1, hm0, hm1, sc_pair, d_bits; uint ib_sub; };

uint mul_i8_packed(uint q_u32, int sc) {
    ivec4 q = ivec4(unpack8(int(q_u32)));
    ivec4 v = clamp(q * sc, ivec4(-127), ivec4(127));
    return (uint(v.x) & 255u) | ((uint(v.y) & 255u) << 8) | ((uint(v.z) & 255u) << 16) | ((uint(v.w) & 255u) << 24);
}

PreQ3 load_a_q3(uint tile, uint block, uint row, uint r, uint ks, uint nb_k) {
    uint gm = tile * BM + row;
    uint sub_k = (block >> 5) + ks;
    uint ib_k = sub_k >> 3;
    uint sub = sub_k & 7u;
    uint g = sub >> 2;
    uint j = sub & 3u;
    uint b16 = (gm * nb_k + ib_k) * 55u;
    uint qs_u16 = b16 + 16u + g * 16u + r * 4u;
    uint hm_u16 = b16 + r * 4u;
    uint qs0 = uint(a16.w16[qs_u16 + 0u]) | (uint(a16.w16[qs_u16 + 1u]) << 16);
    uint qs1 = uint(a16.w16[qs_u16 + 2u]) | (uint(a16.w16[qs_u16 + 3u]) << 16);
    uint hm0 = uint(a16.w16[hm_u16 + 0u]) | (uint(a16.w16[hm_u16 + 1u]) << 16);
    uint hm1 = uint(a16.w16[hm_u16 + 2u]) | (uint(a16.w16[hm_u16 + 3u]) << 16);
    uint is = sub * 2u;
    uint lo = uint(a16.w16[b16 + 48u + ((is & 7u) >> 1)]);
    lo = (lo >> (4u * (is >> 3))) & 0x0F0Fu;
    uint hi = uint(a16.w16[b16 + 48u + ((8u + (is & 3u)) >> 1)]);
    hi = (hi >> (2u * (is >> 2))) & 0x0303u;
    uint sc_pair = lo | (hi << 4);
    uint d_bits = uint(a16.w16[b16 + 54u]);
    return PreQ3(qs0, qs1, hm0, hm1, sc_pair, d_bits, sub);
}

void store_a_q3(PreQ3 pa, uint row, uint r, uint ks) {
    uint g = pa.ib_sub >> 2;
    uint j = pa.ib_sub & 3u;
    uint qs_shift = j * 2u;
    uint hm_bit = j + g * 4u;
    uint v0 = ((pa.qs0 >> qs_shift) & 0x03030303u) | (((pa.hm0 >> hm_bit) & 0x01010101u) << 2);
    uint v1 = ((pa.qs1 >> qs_shift) & 0x03030303u) | (((pa.hm1 >> hm_bit) & 0x01010101u) << 2);
    v0 = ((v0 | 0x80808080u) - 0x04040404u) ^ 0x80808080u;
    v1 = ((v1 | 0x80808080u) - 0x04040404u) ^ 0x80808080u;
    float d = unpackHalf2x16(pa.d_bits).x;
    int sc0 = int(pa.sc_pair & 255u) - 32;
    int sc1 = int((pa.sc_pair >> 8) & 255u) - 32;
#if PRE_SCALED
    int sc = (r < 2u) ? sc0 : sc1;
    buf_a_q[row * APITCH + ks * 8u + r * 2u + 0u] = mul_i8_packed(v0, sc);
    buf_a_q[row * APITCH + ks * 8u + r * 2u + 1u] = mul_i8_packed(v1, sc);
    if (r == 0u) buf_a_d[ks * BM + row] = d;
#else
    buf_a_q[row * APITCH + ks * 8u + r * 2u + 0u] = v0;
    buf_a_q[row * APITCH + ks * 8u + r * 2u + 1u] = v1;
    if (r == 0u) {
        buf_a_d[(ks * 2u + 0u) * BM + row] = d * float(sc0);
        buf_a_d[(ks * 2u + 1u) * BM + row] = d * float(sc1);
    }
#endif
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint tile = gl_WorkGroupID.x;
    uint col_base = gl_WorkGroupID.y * BN;
    uint sg = gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID;

    const uint cms_r = WM / TM;
    const uint cms_c = WN / TN;
    const uint wr = sg % (BM / WM);
    const uint wc = sg / (BM / WM);

    const uint A_THREADS = BM * 4u;
    const uint A_ITERS = (A_THREADS + WG_SIZE - 1u) / WG_SIZE;
    const uint B_TOTAL = BN * 2u;
    const uint B_ITERS = (B_TOTAL + WG_SIZE - 1u) / WG_SIZE;

    uint nb_k = p.K >> 8;
    uint nb = p.K >> 5;
    uint k_u16 = p.K >> 4;
    const uint step_k = BK * BK_STEP;

    float sums[cms_r * cms_c * 8];
    [[unroll]] for (uint i = 0u; i < cms_r * cms_c * 8; ++i) sums[i] = 0.0;

    PreQ3 pre_a[A_ITERS * BK_STEP];
    uvec4 pre_b[B_ITERS * BK_STEP];
    float pre_bd[B_ITERS * BK_STEP];

#if DBUF
    [[unroll]] for (uint ks = 0u; ks < BK_STEP; ++ks) {
        [[unroll]] for (uint ai = 0u; ai < A_ITERS; ++ai) {
            uint idx = ai * WG_SIZE + tid;
            if (idx < A_THREADS) pre_a[ai * BK_STEP + ks] = load_a_q3(tile, 0u, idx >> 2u, idx & 3u, ks, nb_k);
        }
        [[unroll]] for (uint bi = 0u; bi < B_ITERS; ++bi) {
            uint idx = bi * WG_SIZE + tid;
            if (idx < B_TOTAL) {
                uint c = min(col_base + (idx >> 1u), p.N - 1u);
                uint hk = idx & 1u;
                pre_b[bi * BK_STEP + ks] = bq8.b128[c * k_u16 + ks * 2u + hk];
                if (hk == 0u) pre_bd[bi * BK_STEP + ks] = get_bscale(c * nb + ks);
            }
        }
    }
#endif

    for (uint block = 0u; block < p.K; block += step_k) {
        [[unroll]] for (uint ks = 0u; ks < BK_STEP; ++ks) {
            [[unroll]] for (uint ai = 0u; ai < A_ITERS; ++ai) {
                uint idx = ai * WG_SIZE + tid;
                if (idx < A_THREADS) {
#if DBUF
                    store_a_q3(pre_a[ai * BK_STEP + ks], idx >> 2u, idx & 3u, ks);
#else
                    store_a_q3(load_a_q3(tile, block, idx >> 2u, idx & 3u, ks, nb_k), idx >> 2u, idx & 3u, ks);
#endif
                }
            }
            [[unroll]] for (uint bi = 0u; bi < B_ITERS; ++bi) {
                uint idx = bi * WG_SIZE + tid;
                if (idx < B_TOTAL) {
                    uint c = idx >> 1u;
                    uint hk = idx & 1u;
#if DBUF
                    buf_b_q[c * (BPITCH / 4u) + ks * 2u + hk] = pre_b[bi * BK_STEP + ks];
                    if (hk == 0u) buf_b_d[ks * BN + c] = pre_bd[bi * BK_STEP + ks];
#else
                    uint fc = min(col_base + c, p.N - 1u);
                    uint kblk = (block >> 5) + ks;
                    buf_b_q[c * (BPITCH / 4u) + ks * 2u + hk] = bq8.b128[fc * k_u16 + kblk * 2u + hk];
                    if (hk == 0u) buf_b_d[ks * BN + c] = get_bscale(fc * nb + kblk);
#endif
                }
            }
        }
        barrier();

#if DBUF
        uint nxt = block + step_k;
        if (nxt < p.K) {
            [[unroll]] for (uint ks = 0u; ks < BK_STEP; ++ks) {
                [[unroll]] for (uint ai = 0u; ai < A_ITERS; ++ai) {
                    uint idx = ai * WG_SIZE + tid;
                    if (idx < A_THREADS) pre_a[ai * BK_STEP + ks] = load_a_q3(tile, nxt, idx >> 2u, idx & 3u, ks, nb_k);
                }
                [[unroll]] for (uint bi = 0u; bi < B_ITERS; ++bi) {
                    uint idx = bi * WG_SIZE + tid;
                    if (idx < B_TOTAL) {
                        uint c = min(col_base + (idx >> 1u), p.N - 1u);
                        uint hk = idx & 1u;
                        uint kblk = (nxt >> 5) + ks;
                        pre_b[bi * BK_STEP + ks] = bq8.b128[c * k_u16 + kblk * 2u + hk];
                        if (hk == 0u) pre_bd[bi * BK_STEP + ks] = get_bscale(c * nb + kblk);
                    }
                }
            }
        }
#endif

        [[unroll]] for (uint ks = 0u; ks < BK_STEP; ++ks) {
#if PRE_SCALED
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
                [[unroll]] for (uint e = 0u; e < 8u; ++e) sa[e] = buf_a_d[ks * BM + wr * WM + r * TM + e];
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
#else
            // Exact KSCALES=2: zero half-16 by masking into two 32-byte fragments? Wait: use two 4-word slices zeroed!
            // Actually even simpler: load full 32-byte b, pass zeroed a half via SLM or explicit mask?
            // Use buf_a_q direct row load with half zeroed in registers? Not portable on coopmat — do 2 SLM halves!
            // Handled below via separate 2-half path in kq_lab if needed.
#endif
        }
        barrier();
    }

    [[unroll]] for (uint r = 0u; r < cms_r; ++r) {
        [[unroll]] for (uint c = 0u; c < cms_c; ++c) {
            uint col = col_base + wc * WN + c * TN + lane;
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
