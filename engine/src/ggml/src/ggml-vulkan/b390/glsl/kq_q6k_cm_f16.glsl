#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : enable
// Exact lossless Q6_K FP16 8x16x16 coopmat (f32acc, ZERO Q8_1, split_m safe via p.bscale_off = stride_d!)
// Each Q6_K superblock = 256 elems = 16x16 sub-blocks; BK=64 (4 sub-blocks = 1 half-n's ql0+ql1 low/high).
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
    const uint TOTAL_CHUNKS = p.K >> 6; // K / 64 (4 chunks per 256-elem superblock)
    // 16 threads per row for BK=64 -> each thread reads 4 bytes (ql0 or ql1) + qh -> 4 elems? No, 8 threads read 32B ql0 + 32B qh -> 8 elems (4 low + 4 high)?
    // Cleanest: 8 threads per row (r8=0..7, 4 bytes each -> 32 elems in ql0[0..31] + 32 elems in ql1[0..31] = 64 elems!)
    // For ch % 4 == 0: n=0, lo-nib (p4=0: ql0 lo, p4=1: ql1 lo) -> wait, in Q6_K memory order:
    //   n=0: [0..31]=ql0 lo, [32..63]=ql1 lo, [64..95]=ql0 hi, [96..127]=ql1 hi!
    //   So ch%4 == 0 -> n=0, ql lo (offsets 0..63);  ch%4 == 1 -> n=0, ql hi (offsets 64..127)
    //      ch%4 == 2 -> n=1, ql lo (offsets 128..191); ch%4 == 3 -> n=1, ql hi (offsets 192..255)!
    const uint A_THREADS = BM * 8u;
    const uint A_ITERS = (A_THREADS + WG_SIZE - 1u) / WG_SIZE;
    const uint B_TOTAL = BN * 8u;
    const uint B_ITERS = (B_TOTAL + WG_SIZE - 1u) / WG_SIZE;

    coopmat<float, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> sums[cms_r * cms_c];
    [[unroll]] for (uint i = 0u; i < cms_r * cms_c; ++i)
        sums[i] = coopmat<float, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0.0);

    for (uint ch = 0u; ch < TOTAL_CHUNKS; ++ch) {
        uint ib_k = ch >> 2;
        uint c4 = ch & 3u;
        uint n = c4 >> 1;      // 0 or 1
        uint hi = c4 & 1u;     // 0 (lo nib) or 1 (hi nib)

        [[unroll]] for (uint ai = 0u; ai < A_ITERS; ++ai) {
            uint idx = ai * WG_SIZE + tid;
            if (idx < A_THREADS) {
                uint r8 = idx & 7u;
                uint row = idx >> 3;
                uint gm = tile * BM + row;
                if (gm < p.M) {
                    uint b16 = (gm * nb_k + ib_k) * 105u;
                    uint ql0_u = b16 + n * 32u + r8 * 2u;
                    uint ql1_u = ql0_u + 16u;
                    uint qh_u  = b16 + 64u + n * 16u + r8 * 2u;
                    uint ql0 = uint(a16.w16[ql0_u]) | (uint(a16.w16[ql0_u + 1u]) << 16);
                    uint ql1 = uint(a16.w16[ql1_u]) | (uint(a16.w16[ql1_u + 1u]) << 16);
                    uint qh  = uint(a16.w16[qh_u])  | (uint(a16.w16[qh_u  + 1u]) << 16);
                    float d = unpackHalf2x16(uint(a16.w16[b16 + 104u])).x;
                    uint is_h = r8 >> 2; // 0 (elems 0..15) or 1 (elems 16..31)
                    uint sb = b16 * 2u + 192u + n * 8u + hi * 4u + is_h;
                    float s0 = d * float(int(int8_t(a8.w8[sb + 0u])));
                    float s1 = d * float(int(int8_t(a8.w8[sb + 2u])));
                    uint q_sh = hi * 4u;
                    uint h_sh0 = hi * 4u;
                    uint h_sh1 = hi * 4u + 2u;
                    vec4 v0 = (vec4(ivec4(unpack8((ql0 >> q_sh) & 0x0F0F0F0Fu)) | ivec4(unpack8(((qh >> h_sh0) & 0x03030303u) << 4))) - 32.0) * s0;
                    vec4 v1 = (vec4(ivec4(unpack8((ql1 >> q_sh) & 0x0F0F0F0Fu)) | ivec4(unpack8(((qh >> h_sh1) & 0x03030303u) << 4))) - 32.0) * s1;
                    uint off0 = row * SH_STRIDE + r8 * 2u;
                    buf_a[off0 +  0u] = f16vec2(v0.xy);
                    buf_a[off0 +  1u] = f16vec2(v0.zw);
                    buf_a[off0 + 16u] = f16vec2(v1.xy);
                    buf_a[off0 + 17u] = f16vec2(v1.zw);
                } else {
                    uint off0 = row * SH_STRIDE + r8 * 2u;
                    buf_a[off0 +  0u] = f16vec2(0.0);
                    buf_a[off0 +  1u] = f16vec2(0.0);
                    buf_a[off0 + 16u] = f16vec2(0.0);
                    buf_a[off0 + 17u] = f16vec2(0.0);
                }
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
    }

    uint stride_d = p.bscale_off > 0u ? p.bscale_off : p.M;
    [[unroll]] for (uint r = 0u; r < cms_r; ++r) {
        [[unroll]] for (uint c = 0u; c < cms_c; ++c) {
            uint col0 = col_base + wc * WN + c * TN;
            uint row0 = tile * BM + wr * WM + r * TM;
            if (col0 + TN <= p.N && row0 + TM <= p.M) {
                coopMatStore(sums[r * cms_c + c], dst.outd, col0 * stride_d + row0, stride_d, gl_CooperativeMatrixLayoutColumnMajor);
            } else {
                uint col = col0 + lane;
                if (col < p.N) {
                    [[unroll]] for (uint e = 0u; e < 8u; ++e) {
                        uint row = row0 + e;
                        if (row < p.M) dst.outd[col * stride_d + row] = sums[r * cms_c + c][e];
                    }
                }
            }
        }
    }
}
