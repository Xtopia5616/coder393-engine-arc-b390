#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : enable
// Intel Xe2 8x16x32 INT8 coopmat directly on Q5_K (176 B/block = 44 uint32_t, ZERO repack!)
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

const uint APITCH = BK_STEP * 8u + SPAD;
const uint BPITCH = BK_STEP * 8u + SPAD;

shared uint buf_a_q[BM * APITCH];
shared vec2 buf_a_dm[BM * BK_STEP];
shared uvec4 buf_b_q[BN * (BPITCH / 4u)];
shared vec2 buf_b_ds[BN * BK_STEP];

struct PreQ5 { uint v0, v1, dm_u, sc0, sc1, sc2, sub; };

PreQ5 load_a_q5(uint tile, uint block, uint row, uint r, uint ks, uint nb_k) {
    uint gm = tile * BM + row;
    uint sub_k = (block >> 5) + ks;
    uint ib_k = sub_k >> 3;
    uint sub = sub_k & 7u;
    uint b32 = (gm * nb_k + ib_k) * 44u;
    uint qs_base = b32 + 12u + (sub >> 1) * 8u + r * 2u;
    uint sh = (sub & 1u) * 4u;
    uint q0 = (a32.w32[qs_base + 0u] >> sh) & 0x0F0F0F0Fu;
    uint q1 = (a32.w32[qs_base + 1u] >> sh) & 0x0F0F0F0Fu;
    uint h0 = ((a32.w32[b32 + 4u + r * 2u + 0u] >> sub) & 0x01010101u) << 4;
    uint h1 = ((a32.w32[b32 + 4u + r * 2u + 1u] >> sub) & 0x01010101u) << 4;
    return PreQ5(q0 | h0, q1 | h1, a32.w32[b32], a32.w32[b32 + 1u], a32.w32[b32 + 2u], a32.w32[b32 + 3u], sub);
}

void store_a_q5(PreQ5 pa, uint row, uint r, uint ks) {
    buf_a_q[row * APITCH + ks * 8u + r * 2u + 0u] = pa.v0;
    buf_a_q[row * APITCH + ks * 8u + r * 2u + 1u] = pa.v1;
    if (r == 0u) {
        uint sub = pa.sub;
        uint sh = (sub & 3u) * 8u;
        uint s_j  = (pa.sc0 >> sh) & 255u;
        uint s_j4 = (pa.sc1 >> sh) & 255u;
        uint s_j8 = (pa.sc2 >> sh) & 255u;
        uint sc = (sub < 4u) ? (s_j  & 0x3Fu) : ((s_j8 & 0x0Fu) | ((s_j  >> 6) << 4));
        uint mn = (sub < 4u) ? (s_j4 & 0x3Fu) : ((s_j8 >> 4)    | ((s_j4 >> 6) << 4));
        vec2 dm = unpackHalf2x16(pa.dm_u);
        buf_a_dm[ks * BM + row] = vec2(dm.x * float(sc), -(dm.y * float(mn)));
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

    PreQ5 pre_a[A_ITERS * BK_STEP];
    uvec4 pre_b[B_ITERS * BK_STEP];
    vec2 pre_bds[B_ITERS * BK_STEP];

#if DBUF
    [[unroll]] for (uint ks = 0u; ks < BK_STEP; ++ks) {
        [[unroll]] for (uint ai = 0u; ai < A_ITERS; ++ai) {
            uint idx = ai * WG_SIZE + tid;
            if (idx < A_THREADS) pre_a[ai * BK_STEP + ks] = load_a_q5(tile, 0u, idx >> 2u, idx & 3u, ks, nb_k);
        }
        [[unroll]] for (uint bi = 0u; bi < B_ITERS; ++bi) {
            uint idx = bi * WG_SIZE + tid;
            if (idx < B_TOTAL) {
                uint c = min(col_base + (idx >> 1u), p.N - 1u);
                uint hk = idx & 1u;
                pre_b[bi * BK_STEP + ks] = bq8.b128[c * k_u16 + ks * 2u + hk];
                if (hk == 0u) pre_bds[bi * BK_STEP + ks] = get_bds(c * nb + ks);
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
                    store_a_q5(pre_a[ai * BK_STEP + ks], idx >> 2u, idx & 3u, ks);
#else
                    store_a_q5(load_a_q5(tile, block, idx >> 2u, idx & 3u, ks, nb_k), idx >> 2u, idx & 3u, ks);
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
                    if (hk == 0u) buf_b_ds[ks * BN + c] = pre_bds[bi * BK_STEP + ks];
#else
                    uint fc = min(col_base + c, p.N - 1u);
                    uint kblk = (block >> 5) + ks;
                    buf_b_q[c * (BPITCH / 4u) + ks * 2u + hk] = bq8.b128[fc * k_u16 + kblk * 2u + hk];
                    if (hk == 0u) buf_b_ds[ks * BN + c] = get_bds(fc * nb + kblk);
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
                    if (idx < A_THREADS) pre_a[ai * BK_STEP + ks] = load_a_q5(tile, nxt, idx >> 2u, idx & 3u, ks, nb_k);
                }
                [[unroll]] for (uint bi = 0u; bi < B_ITERS; ++bi) {
                    uint idx = bi * WG_SIZE + tid;
                    if (idx < B_TOTAL) {
                        uint c = min(col_base + (idx >> 1u), p.N - 1u);
                        uint hk = idx & 1u;
                        uint kblk = (nxt >> 5) + ks;
                        pre_b[bi * BK_STEP + ks] = bq8.b128[c * k_u16 + kblk * 2u + hk];
                        if (hk == 0u) pre_bds[bi * BK_STEP + ks] = get_bds(c * nb + kblk);
                    }
                }
            }
        }
#endif

        [[unroll]] for (uint ks = 0u; ks < BK_STEP; ++ks) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[cms_r];
            coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[cms_c];
            vec2 bds[cms_c];
            [[unroll]] for (uint r = 0u; r < cms_r; ++r)
                coopMatLoad(ca[r], buf_a_q, (wr * WM + r * TM) * APITCH + ks * 8u, APITCH, gl_CooperativeMatrixLayoutRowMajor);
            [[unroll]] for (uint c = 0u; c < cms_c; ++c) {
                coopMatLoad(cb[c], buf_b_q, (wc * WN + c * TN) * (BPITCH / 4u) + ks * 2u, BPITCH / 4u, gl_CooperativeMatrixLayoutColumnMajor);
                bds[c] = buf_b_ds[ks * BN + wc * WN + c * TN + lane];
            }
            [[unroll]] for (uint r = 0u; r < cms_r; ++r) {
                vec2 dm[8];
                [[unroll]] for (uint e = 0u; e < 8u; ++e) dm[e] = buf_a_dm[ks * BM + wr * WM + r * TM + e];
                [[unroll]] for (uint c = 0u; c < cms_c; ++c) {
                    coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> acc =
                        coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
                    acc = coopMatMulAdd(ca[r], cb[c], acc);
                    uint ti = r * cms_c + c;
                    [[unroll]] for (uint e = 0u; e < 8u; ++e) {
                        sums[ti * 8u + e] = fma(float(acc[e]) * dm[e].x, bds[c].x, fma(dm[e].y, bds[c].y, sums[ti * 8u + e]));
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
