#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : enable
// Lossless Q4_K FP16 8x16x16 coopmat (BK=64 = 2 subblocks sharing 32B qs[g] -> single read!)
layout(local_size_x = WG_SIZE, local_size_y = 1, local_size_z = 1) in;
layout(binding=1) readonly buffer BF16U { uvec4 b8[]; } bf16;

const uint TM = 8u;
const uint TN = 16u;
const uint TK = 16u;
const uint SH_STRIDE = 32u; // 64 f16 = 32 f16vec2 = 8 uvec4 per chunk (BK=64)
shared f16vec2 buf_a[BM * SH_STRIDE];
shared uvec4   buf_b[BN * (SH_STRIDE / 4u)];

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

    const uint nb_k = p.K >> 8;
    const uint k_u8 = p.K >> 3;
    const uint TOTAL_CHUNKS = p.K >> 6; // K / 64
    const uint A_THREADS = BM * 8u;
    const uint A_ITERS = (A_THREADS + WG_SIZE - 1u) / WG_SIZE;
    const uint B_TOTAL = BN * 8u;
    const uint B_ITERS = (B_TOTAL + WG_SIZE - 1u) / WG_SIZE;

#ifndef ACC_F16
#define ACC_T float
#else
#define ACC_T float16_t
#endif

    coopmat<ACC_T, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> sums[cms_r * cms_c];
    [[unroll]] for (uint i = 0u; i < cms_r * cms_c; ++i)
        sums[i] = coopmat<ACC_T, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(ACC_T(0.0));

#ifdef B390_SUBBLOCKS
    for (uint ib_k = 0u; ib_k < nb_k; ++ib_k) {
        [[unroll]] for (uint g = 0u; g < 4u; ++g) {
        uint ch = 4u * ib_k + g;
#else
    for (uint ch = 0u; ch < TOTAL_CHUNKS; ++ch) {
        uint ib_k = ch >> 2;
        uint g = ch & 3u;
#endif

        [[unroll]] for (uint ai = 0u; ai < A_ITERS; ++ai) {
            uint idx = ai * WG_SIZE + tid;
            if (idx < A_THREADS) {
                uint r8 = idx & 7u;
                uint row = idx >> 3;
                uint b32 = ((tile * BM + row) * nb_k + ib_k) * 36u;
                uint raw = a32.w32[b32 + 4u + g * 8u + r8];
                vec2 dm = unpackHalf2x16(a32.w32[b32]);
                uint sc0 = a32.w32[b32 + 1u], sc1 = a32.w32[b32 + 2u], sc2 = a32.w32[b32 + 3u];
                uint s0 = 2u * g, s1 = s0 + 1u;
                uint sh0 = (s0 & 3u) * 8u, sh1 = (s1 & 3u) * 8u;
                uint j0 = (sc0 >> sh0) & 255u, j0_4 = (sc1 >> sh0) & 255u, j0_8 = (sc2 >> sh0) & 255u;
                uint j1 = (sc0 >> sh1) & 255u, j1_4 = (sc1 >> sh1) & 255u, j1_8 = (sc2 >> sh1) & 255u;
                float d0 = dm.x * float((s0 < 4u) ? (j0 & 63u) : ((j0_8 & 15u) | ((j0 >> 6) << 4)));
                float m0 = -dm.y * float((s0 < 4u) ? (j0_4 & 63u) : ((j0_8 >> 4) | ((j0_4 >> 6) << 4)));
                float d1 = dm.x * float((s1 < 4u) ? (j1 & 63u) : ((j1_8 & 15u) | ((j1 >> 6) << 4)));
                float m1 = -dm.y * float((s1 < 4u) ? (j1_4 & 63u) : ((j1_8 >> 4) | ((j1_4 >> 6) << 4)));
                vec4 v0 = fma(vec4(unpack8( raw       & 0x0F0F0F0Fu)), vec4(d0), vec4(m0));
                vec4 v1 = fma(vec4(unpack8((raw >> 4) & 0x0F0F0F0Fu)), vec4(d1), vec4(m1));
                uint off0 = row * SH_STRIDE + r8 * 2u;
                buf_a[off0 +  0u] = f16vec2(v0.xy);
                buf_a[off0 +  1u] = f16vec2(v0.zw);
                buf_a[off0 + 16u] = f16vec2(v1.xy);
                buf_a[off0 + 17u] = f16vec2(v1.zw);
            }
        }

        [[unroll]] for (uint bi = 0u; bi < B_ITERS; ++bi) {
            uint idx = bi * WG_SIZE + tid;
            if (idx < B_TOTAL) {
                uint c = idx >> 3;
                uint r = idx & 7u;
                uint fc = min(col_base + c, p.N - 1u);
                buf_b[c * (SH_STRIDE / 4u) + r] = bf16.b8[fc * k_u8 + ch * 8u + r];
            }
        }
        barrier();

        [[unroll]] for (uint kk = 0u; kk < 4u; ++kk) {
            coopmat<float16_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca;
            coopmat<float16_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb;
            [[unroll]] for (uint r = 0u; r < cms_r; ++r) {
                coopMatLoad(ca, buf_a, (wr * WM + r * TM) * SH_STRIDE + kk * 8u, SH_STRIDE, gl_CooperativeMatrixLayoutRowMajor);
                [[unroll]] for (uint c = 0u; c < cms_c; ++c) {
                    coopMatLoad(cb, buf_b, (wc * WN + c * TN) * (SH_STRIDE / 4u) + kk * 2u, SH_STRIDE / 4u, gl_CooperativeMatrixLayoutColumnMajor);
                    sums[r * cms_c + c] = coopMatMulAdd(ca, cb, sums[r * cms_c + c]);
                }
            }
        }
        barrier();
#ifdef B390_SUBBLOCKS
        }
#endif
    }

    [[unroll]] for (uint r = 0u; r < cms_r; ++r) {
        [[unroll]] for (uint c = 0u; c < cms_c; ++c) {
            uint col0 = col_base + wc * WN + c * TN;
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
                    [[unroll]] for (uint e = 0u; e < 8u; ++e)
                        dst.outd[col * p.M + tile * BM + wr * WM + r * TM + e] = float(sums[r * cms_c + c][e]);
                }
            }
        }
    }
}
