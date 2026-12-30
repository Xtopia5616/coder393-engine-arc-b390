#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : enable
// Lossless Q3_K FP16 8x16x16 coopmat (ZERO Q8_1, ZERO repack, BK_SUB=4 = 128 elems -> single qs read!)
layout(local_size_x = WG_SIZE, local_size_y = 1, local_size_z = 1) in;
layout(binding=1) readonly buffer BF16U { uvec4 b8[]; } bf16;

const uint TM = 8u;
const uint TN = 16u;
const uint TK = 16u;
const uint SH_STRIDE = 64u; // 128 f16 = 64 f16vec2 = 16 uvec4 per chunk (BK=128)
shared f16vec2 buf_a[BM * SH_STRIDE];
shared uvec4   buf_b[BN * (SH_STRIDE / 4u)];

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
    const uint k_u8 = p.K >> 3;
    const uint TOTAL_CHUNKS = nb_k * 2u;
    const uint A_THREADS = BM * 8u;
    const uint A_ITERS = (A_THREADS + WG_SIZE - 1u) / WG_SIZE;
    const uint B_TOTAL = BN * 16u;
    const uint B_ITERS = (B_TOTAL + WG_SIZE - 1u) / WG_SIZE;

#ifndef ACC_F16
#define ACC_T float
#else
#define ACC_T float16_t
#endif

    coopmat<ACC_T, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> sums[cms_r * cms_c];
    [[unroll]] for (uint i = 0u; i < cms_r * cms_c; ++i)
        sums[i] = coopmat<ACC_T, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(ACC_T(0.0));

    for (uint ch = 0u; ch < TOTAL_CHUNKS; ++ch) {
        uint ib_k = ch >> 1;
        uint g = ch & 1u;

        [[unroll]] for (uint ai = 0u; ai < A_ITERS; ++ai) {
            uint idx = ai * WG_SIZE + tid;
            if (idx < A_THREADS) {
                uint r8 = idx & 7u;
                uint row = idx >> 3;
                uint b16 = ((tile * BM + row) * nb_k + ib_k) * 55u;
                uint qs_u = b16 + 16u + g * 16u + r8 * 2u;
                uint hm_u = b16 + r8 * 2u;
                uint qs = uint(a16.w16[qs_u]) | (uint(a16.w16[qs_u + 1u]) << 16);
                uint hm = uint(a16.w16[hm_u]) | (uint(a16.w16[hm_u + 1u]) << 16);
                uint lo_all = uint(a16.w16[b16 + 48u]) | (uint(a16.w16[b16 + 49u]) << 16);
                uint lo_all2 = uint(a16.w16[b16 + 50u]) | (uint(a16.w16[b16 + 51u]) << 16);
                uint hi_all = uint(a16.w16[b16 + 52u]) | (uint(a16.w16[b16 + 53u]) << 16);
                uint lo0 = (g == 0u ? lo_all : (lo_all >> 4)) & 0x0F0F0F0Fu;
                uint lo1 = (g == 0u ? lo_all2 : (lo_all2 >> 4)) & 0x0F0F0F0Fu;
                uint sc_lo4 = lo0 | (((hi_all >> (g * 4u)) & 0x03030303u) << 4);
                uint sc_hi4 = lo1 | (((hi_all >> (g * 4u + 2u)) & 0x03030303u) << 4);
                uint is_half = r8 >> 2;
                float d = unpackHalf2x16(uint(a16.w16[b16 + 54u])).x;
                [[unroll]] for (uint j = 0u; j < 4u; ++j) {
                    uint hm_bit = j + g * 4u;
                    uint v = ((qs >> (j * 2u)) & 0x03030303u) | (((hm >> hm_bit) & 0x01010101u) << 2);
                    vec4 vf = vec4(unpack8(v)) - 4.0;
                    uint sc_src = (j < 2u) ? sc_lo4 : sc_hi4;
                    float dl = d * float(int((sc_src >> (((j & 1u) * 2u + is_half) * 8u)) & 255u) - 32);
                    vf *= dl;
                    uint off = row * SH_STRIDE + j * 16u + r8 * 2u;
                    buf_a[off + 0u] = f16vec2(vf.xy);
                    buf_a[off + 1u] = f16vec2(vf.zw);
                }
            }
        }

        [[unroll]] for (uint bi = 0u; bi < B_ITERS; ++bi) {
            uint idx = bi * WG_SIZE + tid;
            if (idx < B_TOTAL) {
                uint c = idx >> 4;
                uint r = idx & 15u;
                uint fc = min(c, p.N - 1u);
                buf_b[c * (SH_STRIDE / 4u) + r] = bf16.b8[fc * k_u8 + ch * 16u + r];
            }
        }
        barrier();

        [[unroll]] for (uint kk = 0u; kk < 8u; ++kk) {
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
                    [[unroll]] for (uint e = 0u; e < 8u; ++e)
                        dst.outd[col * p.M + tile * BM + wr * WM + r * TM + e] = float(sums[r * cms_c + c][e]);
                }
            }
        }
    }
}
