#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : enable
// Hardware B390 XMX INT8 8x16x32 v2: direct row=e col=lane, optional magic bias, BK_STEP=1/2/4/8, F16_SCALE option
layout(local_size_x = WG_SIZE, local_size_y = 1, local_size_z = 1) in;
layout(binding=1) readonly buffer BQ8 { uvec4 b128[]; } bq8;

const uint BK = 32u;
const uint TM = 8u;
const uint TN = 16u;
const uint TK = 32u;
#ifndef SPAD
#define SPAD 0
#endif
#ifndef MAGIC
#define MAGIC 1
#endif
#ifndef DBUF
#define DBUF 1
#endif
#define ACC_BIAS_BITS 0x4B400000
#define ACC_BIAS_F    12582912.0f

const uint APITCH = BK_STEP * 8u + SPAD;
const uint BPITCH = BK_STEP * 8u + SPAD; // mult of 4

shared uint buf_a_q[BM * APITCH];
shared float buf_a_d[BM * BK_STEP];
shared uvec4 buf_b_q[BN * (BPITCH / 4u)];
shared float buf_b_d[BN * BK_STEP];

struct PreA { uint q; uint signs; uint high; uint sc; uint d; };

PreA load_a_pair(uint tile, uint block, uint m, uint r, uint ks) {
    uint blk = block + ks * BK;
    uint s = (blk >> 5) & 7u;
    uint gm = tile * BM + 2u * m;
    uint base = ((gm >> 7) * 26u + (blk >> 8)) * 14080u + (((gm & 127u) >> 1) / 4u) * 880u;
    uint ml = ((gm & 127u) >> 1) & 3u;
    uint stripe = s * 4u + ml;
    uint lane = stripe * 4u + r;
    return PreA(
        a32.w32[base / 4u + lane],
        uint(a16.w16[base / 2u + 256u + lane]),
        uint(a16.w16[base / 2u + 384u + stripe]) >> (2u * r),
        uint(a8.w8[base + 832u + stripe]),
        a32.w32[base / 4u + 216u + ml]
    );
}

void store_a_pair(PreA pa, uint m, uint r, uint ks) {
    vec2 d = unpackHalf2x16(pa.d);
    [[unroll]] for (uint j = 0u; j < 2u; ++j) {
        uint lo = pa.q >> (16u * j);
        uint hi = pa.high >> (8u * j);
        uint sg = pa.signs >> (8u * j);
        uint g0 = signed_grid_p((lo & 255u) | ((hi & 1u) << 8), sg);
        uint g1 = signed_grid_p(((lo >> 8) & 255u) | ((hi & 2u) << 7), sg >> 4);
        uint row = 2u * m + j;
        buf_a_q[row * APITCH + ks * 8u + 2u * r + 0u] = g0;
        buf_a_q[row * APITCH + ks * 8u + 2u * r + 1u] = g1;
        if (r == 0u) {
            buf_a_d[ks * BM + row] = d[j] * float(1u + 2u * ((pa.sc >> (4u * j)) & 15u));
        }
    }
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

    const uint A_THREADS = (BM / 2u) * 4u;
    const uint A_ITERS = (A_THREADS + WG_SIZE - 1u) / WG_SIZE;
    const uint B_TOTAL = BN * 2u;
    const uint B_ITERS = (B_TOTAL + WG_SIZE - 1u) / WG_SIZE;

    uint nb = p.K / 32u;
    uint k_u16 = p.K / 16u;

    float sums[cms_r * cms_c * 8];
    [[unroll]] for (uint i = 0u; i < cms_r * cms_c * 8; ++i) sums[i] = 0.0;

    PreA pre_a[A_ITERS * BK_STEP];
    uvec4 pre_b[B_ITERS * BK_STEP];
    float pre_bd[B_ITERS * BK_STEP];

    const uint step_k = BK * BK_STEP;

#if DBUF
    [[unroll]] for (uint ks = 0u; ks < BK_STEP; ++ks) {
        [[unroll]] for (uint ai = 0u; ai < A_ITERS; ++ai) {
            uint idx = ai * WG_SIZE + tid;
            if (idx < A_THREADS) pre_a[ai * BK_STEP + ks] = load_a_pair(tile, 0u, idx >> 2u, idx & 3u, ks);
        }
        [[unroll]] for (uint bi = 0u; bi < B_ITERS; ++bi) {
            uint idx = bi * WG_SIZE + tid;
            if (idx < B_TOTAL) {
                uint c = min(col_base + (idx >> 1u), p.N - 1u);
                uint hk = idx & 1u;
                pre_b[bi * BK_STEP + ks] = bq8.b128[c * k_u16 + ks * 2u + hk];
                if (hk == 0u) pre_bd[bi * BK_STEP + ks] = bscale.bs[c * nb + ks];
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
                    store_a_pair(pre_a[ai * BK_STEP + ks], idx >> 2u, idx & 3u, ks);
#else
                    store_a_pair(load_a_pair(tile, block, idx >> 2u, idx & 3u, ks), idx >> 2u, idx & 3u, ks);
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
                    if (hk == 0u) buf_b_d[ks * BN + c] = bscale.bs[fc * nb + kblk];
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
                    if (idx < A_THREADS) pre_a[ai * BK_STEP + ks] = load_a_pair(tile, nxt, idx >> 2u, idx & 3u, ks);
                }
                [[unroll]] for (uint bi = 0u; bi < B_ITERS; ++bi) {
                    uint idx = bi * WG_SIZE + tid;
                    if (idx < B_TOTAL) {
                        uint c = min(col_base + (idx >> 1u), p.N - 1u);
                        uint hk = idx & 1u;
                        uint kblk = (nxt >> 5) + ks;
                        pre_b[bi * BK_STEP + ks] = bq8.b128[c * k_u16 + kblk * 2u + hk];
                        if (hk == 0u) pre_bd[bi * BK_STEP + ks] = bscale.bs[c * nb + kblk];
                    }
                }
            }
        }
#endif

        [[unroll]] for (uint ks = 0u; ks < BK_STEP; ++ks) {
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
#if MAGIC
                float nbias[8];
                [[unroll]] for (uint e = 0u; e < 8u; ++e) {
                    sa[e] = buf_a_d[ks * BM + wr * WM + r * TM + e];
                    nbias[e] = -ACC_BIAS_F * sa[e];
                }
#else
                [[unroll]] for (uint e = 0u; e < 8u; ++e) sa[e] = buf_a_d[ks * BM + wr * WM + r * TM + e];
#endif
                [[unroll]] for (uint c = 0u; c < cms_c; ++c) {
                    coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> acc =
                        coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(
#if MAGIC
                            ACC_BIAS_BITS
#else
                            0
#endif
                        );
                    acc = coopMatMulAdd(ca[r], cb[c], acc);
                    uint ti = r * cms_c + c;
                    [[unroll]] for (uint e = 0u; e < 8u; ++e) {
#if MAGIC
                        float t = fma(intBitsToFloat(acc[e]), sa[e], nbias[e]);
                        sums[ti * 8u + e] = fma(t, sb[c], sums[ti * 8u + e]);
#else
                        sums[ti * 8u + e] = fma(float(acc[e]) * sa[e], sb[c], sums[ti * 8u + e]);
#endif
                    }
                }
            }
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
