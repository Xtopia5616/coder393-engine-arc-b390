#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : enable
// Lossless FP16 8x16x16 coopmat — ZERO acc_stage, arbitrary BM/BN/WM/WN, optional F16 acc & DBUF!
layout(local_size_x = WG_SIZE, local_size_y = 1, local_size_z = 1) in;
layout(binding=1) readonly buffer BF16 { f16vec4 b4[]; } bf16_v;
layout(binding=1) readonly buffer BF16U { uvec4 b8[]; } bf16;

const uint BK = 32u;
const uint TM = 8u;
const uint TN = 16u;
const uint TK = 16u;
#ifndef SPAD
#define SPAD 0
#endif
const uint SH_STRIDE = BK / 2u + SPAD;

shared f16vec2 buf_a[BM * SH_STRIDE];
shared uvec4 buf_b_u[BN * (SH_STRIDE / 4u)];

#ifndef ACC_F16
#define ACC_T float
#else
#define ACC_T float16_t
#endif

struct PreA { uint q; uint signs; uint high; uint sc; uint d; };

PreA load_a_pair(uint tile, uint block, uint m, uint r) {
    uint s = (block >> 5) & 7u;
    uint gm = tile * BM + 2u * m;
    uint base = ((gm >> 7) * 26u + (block >> 8)) * 14080u + (((gm & 127u) >> 1) / 4u) * 880u;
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

void store_a_pair(PreA pa, uint m, uint r) {
    vec2 d = unpackHalf2x16(pa.d);
    [[unroll]] for (uint j = 0u; j < 2u; ++j) {
        uint lo = pa.q >> (16u * j);
        uint hi = pa.high >> (8u * j);
        uint sg = pa.signs >> (8u * j);
        float db = d[j] * float(1u + 2u * ((pa.sc >> (4u * j)) & 15u));
        vec4 v0 = db * signed_grid((lo & 255u) | ((hi & 1u) << 8), sg);
        vec4 v1 = db * signed_grid(((lo >> 8) & 255u) | ((hi & 2u) << 7), sg >> 4);
        uint idx = (2u * m + j) * SH_STRIDE + 4u * r;
        buf_a[idx + 0u] = f16vec2(v0.xy);
        buf_a[idx + 1u] = f16vec2(v0.zw);
        buf_a[idx + 2u] = f16vec2(v1.xy);
        buf_a[idx + 3u] = f16vec2(v1.zw);
    }
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint tile = gl_WorkGroupID.x;
    uint sg = gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID;

    const uint cms_r = WM / TM;
    const uint cms_c = WN / TN;
    const uint wr = sg % (BM / WM);
    const uint wc = sg / (BM / WM);

    const uint A_THREADS = (BM / 2u) * 4u;
    const uint A_ITERS = (A_THREADS + WG_SIZE - 1u) / WG_SIZE;
    const uint B_TOTAL = BN * 4u;
    const uint B_ITERS = (B_TOTAL + WG_SIZE - 1u) / WG_SIZE;
    uint k_u8 = p.K / 8u;

    coopmat<ACC_T, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> sums[cms_r * cms_c];
    [[unroll]] for (uint i = 0u; i < cms_r * cms_c; ++i)
        sums[i] = coopmat<ACC_T, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(ACC_T(0.0));

#if DBUF
    PreA pre_a[A_ITERS];
    [[unroll]] for (uint ai = 0u; ai < A_ITERS; ++ai) {
        uint idx = ai * WG_SIZE + tid;
        if (idx < A_THREADS) pre_a[ai] = load_a_pair(tile, 0u, idx >> 2u, idx & 3u);
    }
    uvec4 pre_b[B_ITERS];
    [[unroll]] for (uint bi = 0u; bi < B_ITERS; ++bi) {
        uint idx = bi * WG_SIZE + tid;
        if (idx < B_TOTAL) {
            uint c = min(idx >> 2u, p.N - 1u);
            pre_b[bi] = bf16.b8[c * k_u8 + (idx & 3u)];
        }
    }
#endif

    for (uint block = 0u; block < p.K; block += BK) {
        [[unroll]] for (uint ai = 0u; ai < A_ITERS; ++ai) {
            uint idx = ai * WG_SIZE + tid;
            if (idx < A_THREADS) {
#if DBUF
                store_a_pair(pre_a[ai], idx >> 2u, idx & 3u);
#else
                store_a_pair(load_a_pair(tile, block, idx >> 2u, idx & 3u), idx >> 2u, idx & 3u);
#endif
            }
        }
        [[unroll]] for (uint bi = 0u; bi < B_ITERS; ++bi) {
            uint idx = bi * WG_SIZE + tid;
            if (idx < B_TOTAL) {
                uint c = idx >> 2u;
                uint r = idx & 3u;
#if DBUF
                uvec4 v = pre_b[bi];
#else
                uint fc = min(c, p.N - 1u);
                uvec4 v = bf16.b8[fc * k_u8 + (block >> 3) + r];
#endif
                buf_b_u[c * (SH_STRIDE / 4u) + r] = v;
            }
        }
        barrier();
#if DBUF
        uint nxt = block + BK;
        if (nxt < p.K) {
            [[unroll]] for (uint ai = 0u; ai < A_ITERS; ++ai) {
                uint idx = ai * WG_SIZE + tid;
                if (idx < A_THREADS) pre_a[ai] = load_a_pair(tile, nxt, idx >> 2u, idx & 3u);
            }
            [[unroll]] for (uint bi = 0u; bi < B_ITERS; ++bi) {
                uint idx = bi * WG_SIZE + tid;
                if (idx < B_TOTAL) {
                    uint c = min(idx >> 2u, p.N - 1u);
                    pre_b[bi] = bf16.b8[c * k_u8 + (nxt >> 3) + (idx & 3u)];
                }
            }
        }
#endif
        [[unroll]] for (uint kk = 0u; kk < 2u; ++kk) {
            coopmat<float16_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca;
            coopmat<float16_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb;
            [[unroll]] for (uint r = 0u; r < cms_r; ++r) {
                coopMatLoad(ca, buf_a, (wr * WM + r * TM) * SH_STRIDE + kk * 8u, SH_STRIDE, gl_CooperativeMatrixLayoutRowMajor);
                [[unroll]] for (uint c = 0u; c < cms_c; ++c) {
                    coopMatLoad(cb, buf_b_u, (wc * WN + c * TN) * (SH_STRIDE / 4u) + kk * 2u, SH_STRIDE / 4u, gl_CooperativeMatrixLayoutColumnMajor);
                    sums[r * cms_c + c] = coopMatMulAdd(ca, cb, sums[r * cms_c + c]);
                }
            }
        }
        barrier();
    }

    [[unroll]] for (uint r = 0u; r < cms_r; ++r) {
        [[unroll]] for (uint c = 0u; c < cms_c; ++c) {
            uint col0 = wc * WN + c * TN;
            if (col0 + TN <= p.N) {
#ifdef ACC_F16
                coopmat<float, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> f = coopmat<float, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(sums[r * cms_c + c]);
                coopMatStore(f, dst.outd, col0 * p.M + tile * BM + wr * WM + r * TM, p.M, gl_CooperativeMatrixLayoutColumnMajor);
#else
                coopMatStore(sums[r * cms_c + c], dst.outd, col0 * p.M + tile * BM + wr * WM + r * TM, p.M, gl_CooperativeMatrixLayoutColumnMajor);
#endif
            } else {
                uint col = col0 + lane;
                if (col < p.N) {
                    [[unroll]] for (uint e = 0u; e < 8u; ++e) {
                        dst.outd[col * p.M + tile * BM + wr * WM + r * TM + e] = float(sums[r * cms_c + c][e]);
                    }
                }
            }
        }
    }
}
