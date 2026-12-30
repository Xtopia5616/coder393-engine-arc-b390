// Generate v35_spv.h containing:
//   - spv_q8_256                 : fast WG=64 per-256 Q8 quantizer (4 elems/thr, 16-lane subgroupMax)
//   - spv_q3k_raw_k256_pp2_64x256: Q3_K RAW K256 ping-pong SLM 64x256 w512 16x32 (2.310 ms / 29.5 TOPS, zero repack!)
//   - spv_iq3s_cmi8_128x128_k1d1 : IQ3_S p4 per-32 INT8 128x128 w256 32x32 k1 d1 (2.396 ms / 28.4 TOPS, shared weights!)
//   - spv_q4k_cmi8_128x128_k2d0  : Q4_K RAW per-32 exact INT8 128x128 w256 32x32 k2 d0 (3.041 ms / 22.4 TOPS, zero repack!)
#include <shaderc/shaderc.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static std::vector<uint32_t> comp(const std::string &src, const char *name,
        const std::vector<std::pair<std::string,std::string>> &defs) {
    shaderc_compiler_t c = shaderc_compiler_initialize();
    shaderc_compile_options_t o = shaderc_compile_options_initialize();
    shaderc_compile_options_set_target_env(o, shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_3);
    shaderc_compile_options_set_target_spirv(o, shaderc_spirv_version_1_6);
    shaderc_compile_options_set_optimization_level(o, shaderc_optimization_level_performance);
    for (auto &kv : defs) shaderc_compile_options_add_macro_definition(o, kv.first.c_str(), kv.first.size(), kv.second.c_str(), kv.second.size());
    auto r = shaderc_compile_into_spv(c, src.c_str(), src.size(), shaderc_compute_shader, name, "main", o);
    if (shaderc_result_get_compilation_status(r) != shaderc_compilation_status_success) {
        std::fprintf(stderr, "Compile error %s:\n%s\n", name, shaderc_result_get_error_message(r));
        std::exit(1);
    }
    std::vector<uint32_t> spv(shaderc_result_get_length(r) / 4);
    std::memcpy(spv.data(), shaderc_result_get_bytes(r), spv.size() * 4);
    shaderc_result_release(r); shaderc_compile_options_release(o); shaderc_compiler_release(c);
    return spv;
}

static void emit(FILE *f, const char *name, const std::vector<uint32_t> &spv) {
    std::fprintf(f, "static const uint32_t %s[%zu] = {\n", name, spv.size());
    for (size_t i = 0; i < spv.size(); ++i) {
        std::fprintf(f, "0x%08xu%s", spv[i], i + 1 < spv.size() ? "," : "");
        if ((i & 7) == 7) std::fprintf(f, "\n");
    }
    std::fprintf(f, "\n};\n");
}

int main() {
    FILE *out = std::fopen("v35_spv.h", "w");
    if (!out) return 2;
    std::fprintf(out, "#pragma once\n#include <cstdint>\n");

    // 1. q8_256: 64 threads (4 subgroups of 16) per 256-element block (4 contiguous floats/thread!)
    //    Binding 0=F32 src, 1=Q8 dst (int8 bytes [0..K*N) + float scales [bscale_off..))
    //    push_constant: { K, N, bscale_off_u32, pad }
    const std::string q8_256_glsl = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=64, local_size_y=1, local_size_z=1) in;
layout(binding=0) readonly buffer Src { vec4 x[]; } src;
layout(binding=1) writeonly buffer DstU { uint q[]; } dst_u;
layout(binding=1) writeonly buffer DstF { float d[]; } dst_f;
layout(push_constant) uniform PC { uint K; uint N; uint bscale_off; uint pad; } p;
shared float smax[4];
void main() {
    uint blk = gl_WorkGroupID.x;
    uint col = gl_WorkGroupID.y;
    uint tid = gl_LocalInvocationID.x;
    uint sg  = gl_SubgroupID;
    uint nb_k = p.K >> 8;
    uint idx4 = (col * p.K) / 4u + blk * 64u + tid;
    vec4 v = src.x[idx4];
    vec4 av = abs(v);
    float m = max(max(av.x, av.y), max(av.z, av.w));
    m = subgroupMax(m);
    if (gl_SubgroupInvocationID == 0u) smax[sg] = m;
    barrier();
    float amax = max(max(smax[0], smax[1]), max(smax[2], smax[3]));
    float d = amax / 127.0;
    float id = d > 0.0 ? (1.0 / d) : 0.0;
    ivec4 qv = clamp(ivec4(roundEven(v * id)), ivec4(-127), ivec4(127));
    dst_u.q[idx4] = (uint(qv.x) & 255u) | ((uint(qv.y) & 255u) << 8) | ((uint(qv.z) & 255u) << 16) | ((uint(qv.w) & 255u) << 24);
    if (tid == 0u) dst_f.d[p.bscale_off + col * nb_k + blk] = d;
}
)";
    emit(out, "spv_q8_256", comp(q8_256_glsl, "q8_256", {}));

    // Shared header for V3.5 matmul kernels (matches v33 descriptor layout: 0=A, 1=B, 2=D, 3=iq3s_grid)
    const std::string hdr = R"(
#version 450
#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : enable
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=0) readonly buffer A16 { uint16_t w16[]; } a16;
layout(binding=0) readonly buffer A8  { uint8_t w8[]; } a8;
layout(binding=1) readonly buffer BQ8 { uvec4 b128[]; } bq8;
layout(binding=1) readonly buffer BS  { float bs[]; } bscale_raw;
layout(binding=2) writeonly buffer D { float outd[]; } dst;
layout(binding=3) readonly buffer G  { uint g[]; } grid_s;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint bscale_off; } p;
uint sg_p(uint idx, uint nib) {
    uint b = ((nib & 15u) * 0x00204081u) & 0x01010101u;
    return (grid_s.g[idx] ^ (b * 255u)) + b;
}
)";

    // 2. Q3_K RAW K256 ping-pong SLM 64x256 w512 16x32 (2.310 ms / 29.5 TOPS, zero repack!)
    const std::string q3k_pp2_glsl = R"(
layout(local_size_x = 512, local_size_y = 1, local_size_z = 1) in;
const uint BM = 64u, BN = 256u, WM = 16u, WN = 32u, TM = 8u, TN = 16u, TK = 32u;
shared uint  buf_a_q[2][BM * 8u];
shared uvec4 buf_b_q[2][BN * 2u];
shared float buf_a_d[BM];
shared float buf_b_d[BN];

void load_a_q3(uint st, uint gm_base, uint ib_k, uint sub, uint tid, uint nb_k) {
    if (tid < 256u) {
        uint row = tid >> 2u, r = tid & 3u, g = sub >> 2, j = sub & 3u;
        uint b16 = ((gm_base + row) * nb_k + ib_k) * 55u;
        uint qo = b16 + 16u + g * 16u + r * 4u, ho = b16 + r * 4u;
        uint q0 = uint(a16.w16[qo]) | (uint(a16.w16[qo+1u]) << 16);
        uint q1 = uint(a16.w16[qo+2u]) | (uint(a16.w16[qo+3u]) << 16);
        uint h0 = uint(a16.w16[ho]) | (uint(a16.w16[ho+1u]) << 16);
        uint h1 = uint(a16.w16[ho+2u]) | (uint(a16.w16[ho+3u]) << 16);
        uint qs_sh = j * 2u, hm_b = j + g * 4u;
        uint v0 = ((q0 >> qs_sh) & 0x03030303u) | (((h0 >> hm_b) & 0x01010101u) << 2);
        uint v1 = ((q1 >> qs_sh) & 0x03030303u) | (((h1 >> hm_b) & 0x01010101u) << 2);
        v0 = ((v0 | 0x80808080u) - 0x04040404u) ^ 0x80808080u;
        v1 = ((v1 | 0x80808080u) - 0x04040404u) ^ 0x80808080u;
        uint is = sub * 2u + (r >> 1);
        uint lo = (uint(a16.w16[b16 + 48u + ((is & 7u) >> 1)]) >> (4u * (is >> 3) + 8u * (is & 1u))) & 15u;
        uint hi = (uint(a16.w16[b16 + 48u + ((8u + (is & 3u)) >> 1)]) >> (2u * (is >> 2) + 8u * (is & 1u))) & 3u;
        int sc = int(lo | (hi << 4)) - 32;
        ivec4 s0 = clamp(ivec4(unpack8(int(v0))) * sc, ivec4(-127), ivec4(127));
        ivec4 s1 = clamp(ivec4(unpack8(int(v1))) * sc, ivec4(-127), ivec4(127));
        buf_a_q[st][row * 8u + r * 2u + 0u] = (uint(s0.x)&255u)|((uint(s0.y)&255u)<<8)|((uint(s0.z)&255u)<<16)|((uint(s0.w)&255u)<<24);
        buf_a_q[st][row * 8u + r * 2u + 1u] = (uint(s1.x)&255u)|((uint(s1.y)&255u)<<8)|((uint(s1.z)&255u)<<16)|((uint(s1.w)&255u)<<24);
    }
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint tile = gl_WorkGroupID.x, col_base = gl_WorkGroupID.y * BN;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    const uint cms_r = WM / TM, cms_c = WN / TN;
    const uint wr = sg % (BM / WM), wc = sg / (BM / WM);
    uint nb_k = p.K >> 8, k_u16 = p.K >> 4, gm_base = tile * BM;
    float sums[cms_r * cms_c * 8];
    [[unroll]] for (uint i = 0u; i < cms_r * cms_c * 8; ++i) sums[i] = 0.0;

    for (uint ib_k = 0u; ib_k < nb_k; ++ib_k) {
        coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> i_cm[cms_r * cms_c];
        [[unroll]] for (uint i = 0u; i < cms_r * cms_c; ++i)
            i_cm[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
        if (tid < BN) buf_b_d[tid] = bscale_raw.bs[p.bscale_off + min(col_base + tid, p.N - 1u) * nb_k + ib_k];
        if (tid < BM) buf_a_d[tid] = unpackHalf2x16(uint(a16.w16[((gm_base + tid) * nb_k + ib_k) * 55u + 54u])).x;
        load_a_q3(0u, gm_base, ib_k, 0u, tid, nb_k);
        {
            uint c = tid >> 1u, hk = tid & 1u, fc = min(col_base + c, p.N - 1u);
            buf_b_q[0][c * 2u + hk] = bq8.b128[fc * k_u16 + (ib_k * 8u) * 2u + hk];
        }
        barrier();
        for (uint sub = 0u; sub < 8u; ++sub) {
            uint cur = sub & 1u, nxt = cur ^ 1u;
            if (sub + 1u < 8u) {
                load_a_q3(nxt, gm_base, ib_k, sub + 1u, tid, nb_k);
                uint c = tid >> 1u, hk = tid & 1u, fc = min(col_base + c, p.N - 1u);
                buf_b_q[nxt][c * 2u + hk] = bq8.b128[fc * k_u16 + (ib_k * 8u + sub + 1u) * 2u + hk];
            }
            [[unroll]] for (uint r = 0u; r < cms_r; ++r) {
                coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca;
                coopMatLoad(ca, buf_a_q[cur], (wr * WM + r * TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
                [[unroll]] for (uint c = 0u; c < cms_c; ++c) {
                    coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb;
                    coopMatLoad(cb, buf_b_q[cur], (wc * WN + c * TN) * 2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
                    i_cm[r * cms_c + c] = coopMatMulAdd(ca, cb, i_cm[r * cms_c + c]);
                }
            }
            if (sub < 7u) barrier();
        }
        [[unroll]] for (uint r = 0u; r < cms_r; ++r) for (uint c = 0u; c < cms_c; ++c) {
            float db = buf_b_d[wc * WN + c * TN + lane];
            uint ti = r * cms_c + c;
            [[unroll]] for (uint e = 0u; e < 8u; ++e)
                sums[ti * 8u + e] = fma(float(i_cm[ti][e]) * buf_a_d[wr * WM + r * TM + e], db, sums[ti * 8u + e]);
        }
        // All subgroups must finish reading both scales before the next K block overwrites them.
        barrier();
    }
    [[unroll]] for (uint r = 0u; r < cms_r; ++r) for (uint c = 0u; c < cms_c; ++c) {
        uint col = col_base + wc * WN + c * TN + lane;
        if (col < p.N) {
            uint ti = r * cms_c + c;
            [[unroll]] for (uint e = 0u; e < 8u; ++e)
                dst.outd[col * p.M + gm_base + wr * WM + r * TM + e] = sums[ti * 8u + e];
        }
    }
}
)";
    emit(out, "spv_q3k_raw_k256_pp2_64x256", comp(hdr + q3k_pp2_glsl, "q3k_raw_k256_pp2_64x256", {}));

    // 3. IQ3_S p4 per-32 INT8 128x128 w256 32x32 k1 d1 (2.396 ms / 28.4 TOPS, shared weights!)
    const std::string iq3s_128_glsl = R"(
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
const uint BM = 128u, BN = 128u, WM = 32u, WN = 32u, TM = 8u, TN = 16u, TK = 32u;
shared uint  buf_a_q[BM * 8u];
shared float buf_a_d[BM];
shared uvec4 buf_b_q[BN * 2u];
shared float buf_b_d[BN];
struct PreA { uint q, signs, high, sc, d; };
PreA load_a_pair(uint tile, uint block, uint m, uint r, uint nb_k) {
    uint s = (block >> 5) & 7u, gm = tile * BM + 2u * m;
    uint base = ((gm >> 7) * nb_k + (block >> 8)) * 14080u + (((gm & 127u) >> 1) / 4u) * 880u;
    uint ml = ((gm & 127u) >> 1) & 3u, stripe = s * 4u + ml, ln = stripe * 4u + r;
    return PreA(a32.w32[base/4u + ln], uint(a16.w16[base/2u + 256u + ln]),
                uint(a16.w16[base/2u + 384u + stripe]) >> (2u * r),
                uint(a8.w8[base + 832u + stripe]), a32.w32[base/4u + 216u + ml]);
}
void store_a_pair(PreA pa, uint m, uint r) {
    vec2 d = unpackHalf2x16(pa.d);
    [[unroll]] for (uint j = 0u; j < 2u; ++j) {
        uint lo = pa.q >> (16u * j), hi = pa.high >> (8u * j), sg = pa.signs >> (8u * j), row = 2u * m + j;
        buf_a_q[row * 8u + 2u * r + 0u] = sg_p((lo & 255u) | ((hi & 1u) << 8), sg);
        buf_a_q[row * 8u + 2u * r + 1u] = sg_p(((lo >> 8) & 255u) | ((hi & 2u) << 7), sg >> 4);
        if (r == 0u) buf_a_d[row] = d[j] * float(1u + 2u * ((pa.sc >> (4u * j)) & 15u));
    }
}
void main() {
    uint tid = gl_LocalInvocationID.x, tile = gl_WorkGroupID.x, col_base = gl_WorkGroupID.y * BN;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    const uint cms_r = WM / TM, cms_c = WN / TN;
    const uint wr = sg % (BM / WM), wc = sg / (BM / WM);
    uint nb_k = p.K >> 8, nb = p.K >> 5, k_u16 = p.K >> 4;
    float sums[cms_r * cms_c * 8];
    [[unroll]] for (uint i = 0u; i < cms_r * cms_c * 8; ++i) sums[i] = 0.0;
    PreA pre_a = load_a_pair(tile, 0u, tid >> 2u, tid & 3u, nb_k);
    uint bc = min(col_base + (tid >> 1u), p.N - 1u), bhk = tid & 1u;
    uvec4 pre_b = bq8.b128[bc * k_u16 + bhk];
    float pre_bd = (bhk == 0u) ? bscale_raw.bs[p.bscale_off + bc * nb] : 0.0;
    for (uint block = 0u; block < p.K; block += 32u) {
        store_a_pair(pre_a, tid >> 2u, tid & 3u);
        buf_b_q[(tid >> 1u) * 2u + bhk] = pre_b;
        if (bhk == 0u) buf_b_d[tid >> 1u] = pre_bd;
        barrier();
        uint nxt = block + 32u;
        if (nxt < p.K) {
            pre_a = load_a_pair(tile, nxt, tid >> 2u, tid & 3u, nb_k);
            uint kblk = nxt >> 5;
            pre_b = bq8.b128[bc * k_u16 + kblk * 2u + bhk];
            if (bhk == 0u) pre_bd = bscale_raw.bs[p.bscale_off + bc * nb + kblk];
        }
        coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[cms_r];
        coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[cms_c];
        float sb[cms_c];
        [[unroll]] for (uint r = 0u; r < cms_r; ++r)
            coopMatLoad(ca[r], buf_a_q, (wr * WM + r * TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
        [[unroll]] for (uint c = 0u; c < cms_c; ++c) {
            coopMatLoad(cb[c], buf_b_q, (wc * WN + c * TN) * 2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
            sb[c] = buf_b_d[wc * WN + c * TN + lane];
        }
        [[unroll]] for (uint r = 0u; r < cms_r; ++r) {
            float sa[8];
            [[unroll]] for (uint e = 0u; e < 8u; ++e) sa[e] = buf_a_d[wr * WM + r * TM + e];
            [[unroll]] for (uint c = 0u; c < cms_c; ++c) {
                coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> acc = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
                acc = coopMatMulAdd(ca[r], cb[c], acc);
                uint ti = r * cms_c + c;
                [[unroll]] for (uint e = 0u; e < 8u; ++e)
                    sums[ti * 8u + e] = fma(float(acc[e]) * sa[e], sb[c], sums[ti * 8u + e]);
            }
        }
        barrier();
    }
    [[unroll]] for (uint r = 0u; r < cms_r; ++r) for (uint c = 0u; c < cms_c; ++c) {
        uint col = col_base + wc * WN + c * TN + lane;
        if (col < p.N) { uint ti = r * cms_c + c; [[unroll]] for (uint e = 0u; e < 8u; ++e) dst.outd[col * p.M + tile * BM + wr * WM + r * TM + e] = sums[ti * 8u + e]; }
    }
}
)";
    emit(out, "spv_iq3s_cmi8_128x128_k1d1", comp(hdr + iq3s_128_glsl, "iq3s_cmi8_128x128_k1d1", {}));

    // 4. Q4_K RAW per-32 exact INT8 128x128 w256 32x32 k2 d0 (3.041 ms / 22.4 TOPS, zero repack!)
    const std::string q4k_128_glsl = R"(
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
const uint BM = 128u, BN = 128u, BK_STEP = 2u, TM = 8u, TN = 16u, TK = 32u;
const uint APITCH = 16u, BPITCH = 16u;
shared uint  buf_a_q[BM * APITCH];
shared vec2  buf_a_dm[BM * BK_STEP];
shared uvec4 buf_b_q[BN * (BPITCH / 4u)];
shared vec2  buf_b_ds[BN * BK_STEP];
void main() {
    uint tid = gl_LocalInvocationID.x, tile = gl_WorkGroupID.x, col_base = gl_WorkGroupID.y * BN;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    const uint cms_r = 4u, cms_c = 2u; // WM=32, WN=32
    const uint wr = sg % 4u, wc = sg / 4u;
    uint nb_k = p.K >> 8, nb = p.K >> 5, k_u16 = p.K >> 4;
    float sums[cms_r * cms_c * 8];
    [[unroll]] for (uint i = 0u; i < cms_r * cms_c * 8; ++i) sums[i] = 0.0;
    for (uint block = 0u; block < p.K; block += 64u) {
        [[unroll]] for (uint ks = 0u; ks < 2u; ++ks) {
            [[unroll]] for (uint ai = 0u; ai < 2u; ++ai) {
                uint idx = ai * 256u + tid, row = idx >> 2u, r = idx & 3u;
                uint sub_k = (block >> 5) + ks, ib_k = sub_k >> 3, sub = sub_k & 7u, g = sub >> 1, sh = (sub & 1u) * 4u;
                uint b32 = ((tile * BM + row) * nb_k + ib_k) * (Q5 ? 44u : 36u);
                uint qoff = b32 + (Q5 ? 12u : 4u) + g * 8u + r * 2u;
                buf_a_q[row * APITCH + ks * 8u + r * 2u + 0u] = ((a32.w32[qoff] >> sh) & 0x0F0F0F0Fu)
                    | (Q5 ? (((a32.w32[b32 + 4u + r*2u] >> sub) & 0x01010101u) << 4u) : 0u);
                buf_a_q[row * APITCH + ks * 8u + r * 2u + 1u] = ((a32.w32[qoff + 1u] >> sh) & 0x0F0F0F0Fu)
                    | (Q5 ? (((a32.w32[b32 + 5u + r*2u] >> sub) & 0x01010101u) << 4u) : 0u);
                if (r == 0u) {
                    vec2 dm = unpackHalf2x16(a32.w32[b32]);
                    uint sc0 = a32.w32[b32 + 1u], sc1 = a32.w32[b32 + 2u], sc2 = a32.w32[b32 + 3u];
                    uint s8 = (sub & 3u) * 8u;
                    uint j0 = (sc0 >> s8) & 255u, j4 = (sc1 >> s8) & 255u, j8 = (sc2 >> s8) & 255u;
                    float sc = float((sub < 4u) ? (j0 & 63u) : ((j8 & 15u) | ((j0 >> 6) << 4)));
                    float mn = float((sub < 4u) ? (j4 & 63u) : ((j8 >> 4) | ((j4 >> 6) << 4)));
                    buf_a_dm[ks * BM + row] = vec2(dm.x * sc, -dm.y * mn);
                }
            }
            {
                uint c = tid >> 1u, hk = tid & 1u, fc = min(col_base + c, p.N - 1u), kblk = (block >> 5) + ks;
                buf_b_q[c * (BPITCH / 4u) + ks * 2u + hk] = bq8.b128[fc * k_u16 + kblk * 2u + hk];
                if (hk == 0u) {
                    uint o = p.bscale_off + (fc * nb + kblk) * 2u;
                    buf_b_ds[ks * BN + c] = vec2(bscale_raw.bs[o], bscale_raw.bs[o + 1u]);
                }
            }
        }
        barrier();
        [[unroll]] for (uint ks = 0u; ks < 2u; ++ks) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[cms_r];
            coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[cms_c];
            vec2 sb[cms_c];
            [[unroll]] for (uint r = 0u; r < cms_r; ++r)
                coopMatLoad(ca[r], buf_a_q, (wr * 32u + r * TM) * APITCH + ks * 8u, APITCH, gl_CooperativeMatrixLayoutRowMajor);
            [[unroll]] for (uint c = 0u; c < cms_c; ++c) {
                coopMatLoad(cb[c], buf_b_q, (wc * 32u + c * TN) * (BPITCH / 4u) + ks * 2u, BPITCH / 4u, gl_CooperativeMatrixLayoutColumnMajor);
                sb[c] = buf_b_ds[ks * BN + wc * 32u + c * TN + lane];
            }
            [[unroll]] for (uint r = 0u; r < cms_r; ++r) {
                vec2 dm[8];
                [[unroll]] for (uint e = 0u; e < 8u; ++e) dm[e] = buf_a_dm[ks * BM + wr * 32u + r * TM + e];
                [[unroll]] for (uint c = 0u; c < cms_c; ++c) {
                    coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> acc = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
                    acc = coopMatMulAdd(ca[r], cb[c], acc);
                    uint ti = r * cms_c + c;
                    [[unroll]] for (uint e = 0u; e < 8u; ++e)
                        sums[ti * 8u + e] = fma(float(acc[e]) * dm[e].x, sb[c].x, fma(dm[e].y, sb[c].y, sums[ti * 8u + e]));
                }
            }
        }
        barrier();
    }
    [[unroll]] for (uint r = 0u; r < cms_r; ++r) for (uint c = 0u; c < cms_c; ++c) {
        uint col = col_base + wc * 32u + c * TN + lane;
        if (col < p.N) { uint ti = r * cms_c + c; [[unroll]] for (uint e = 0u; e < 8u; ++e) dst.outd[col * p.M + tile * BM + wr * 32u + r * TM + e] = sums[ti * 8u + e]; }
    }
}
)";
    emit(out, "spv_q4k_cmi8_128x128_k2d0", comp(hdr + q4k_128_glsl, "q4k_cmi8_128x128_k2d0", {{"Q5","false"}}));
    emit(out, "spv_q5k_cmi8_128x128_k2d0", comp(hdr + q4k_128_glsl, "q5k_cmi8_128x128_k2d0", {{"Q5","true"}}));

    // 5. V3.5.1 SwiGLU + q8_256 fused (64 threads/block, 4 contiguous floats/thr -> ZERO 20.45 MB F32 intermediate!)
    //    Binding 0=gate F32, 1=up F32, 2=Q8 dst (int8 [0..K*N) + float scales [bscale_off..))
    //    push_constant: { K, N, bscale_off_u32, pad }
    const std::string swiglu_q8_256_glsl = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=64, local_size_y=1, local_size_z=1) in;
layout(binding=0) readonly buffer Gate { vec4 x[]; } gate;
layout(binding=1) readonly buffer Up   { vec4 x[]; } up;
layout(binding=2) writeonly buffer DstU { uint q[]; } dst_u;
layout(binding=2) writeonly buffer DstF { float d[]; } dst_f;
layout(push_constant) uniform PC { uint K; uint N; uint bscale_off; uint pad; } p;
shared float smax[4];
void main() {
    uint blk = gl_WorkGroupID.x;
    uint col = gl_WorkGroupID.y;
    uint tid = gl_LocalInvocationID.x;
    uint sg  = gl_SubgroupID;
    uint nb_k = p.K >> 8;
    uint idx4 = (col * p.K) / 4u + blk * 64u + tid;
    vec4 a = gate.x[idx4];
    vec4 b = up.x[idx4];
    vec4 v = (a / (vec4(1.0) + exp(-a))) * b;
    vec4 av = abs(v);
    float m = max(max(av.x, av.y), max(av.z, av.w));
    m = subgroupMax(m);
    if (gl_SubgroupInvocationID == 0u) smax[sg] = m;
    barrier();
    float amax = max(max(smax[0], smax[1]), max(smax[2], smax[3]));
    float d = amax / 127.0;
    float id = d > 0.0 ? (1.0 / d) : 0.0;
    ivec4 qv = clamp(ivec4(roundEven(v * id)), ivec4(-127), ivec4(127));
    dst_u.q[idx4] = (uint(qv.x) & 255u) | ((uint(qv.y) & 255u) << 8) | ((uint(qv.z) & 255u) << 16) | ((uint(qv.w) & 255u) << 24);
    if (tid == 0u) dst_f.d[p.bscale_off + col * nb_k + blk] = d;
}
)";
    emit(out, "spv_swiglu_q8_256", comp(swiglu_q8_256_glsl, "swiglu_q8_256", {}));

    // 6. V3.5.1 SwiGLU + to_fp16 fused (exact FP16, ZERO 20.45 MB F32 intermediate!)
    //    Binding 0=gate F32, 1=up F32, 2=FP16 dst (uvec2 = 4 f16)
    //    push_constant: { n_vec4, 0, 0, 0 }
    const std::string swiglu_f16_glsl = R"(
#version 450
layout(local_size_x=256, local_size_y=1, local_size_z=1) in;
layout(binding=0) readonly buffer Gate { vec4 x[]; } gate;
layout(binding=1) readonly buffer Up   { vec4 x[]; } up;
layout(binding=2) writeonly buffer Dst { uvec2 y[]; } dst;
layout(push_constant) uniform PC { uint n4; uint p1; uint p2; uint p3; } p;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= p.n4) return;
    vec4 a = gate.x[i];
    vec4 b = up.x[i];
    vec4 v = (a / (vec4(1.0) + exp(-a))) * b;
    dst.y[i] = uvec2(packHalf2x16(v.xy), packHalf2x16(v.zw));
}
)";
    emit(out, "spv_swiglu_to_fp16", comp(swiglu_f16_glsl, "swiglu_to_fp16", {}));

    // 7. V3.5.1 Q3_K RAW K256 64x128 w256 16x32 (for N=65..128 tail: 1.466 ms vs 2.66 ms stock!)
    const std::string q3k_128_glsl = R"(
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
const uint BM = 64u, BN = 128u, WM = 16u, WN = 32u, TM = 8u, TN = 16u, TK = 32u;
shared uint  buf_a_q[2][BM * 8u];
shared uvec4 buf_b_q[2][BN * 2u];
shared float buf_a_d[BM];
shared float buf_b_d[BN];

void load_a_q3(uint st, uint gm_base, uint ib_k, uint sub, uint tid, uint nb_k) {
    uint row = tid >> 2u, r = tid & 3u, g = sub >> 2, j = sub & 3u;
    uint b16 = ((gm_base + row) * nb_k + ib_k) * 55u;
    uint qo = b16 + 16u + g * 16u + r * 4u, ho = b16 + r * 4u;
    uint q0 = uint(a16.w16[qo]) | (uint(a16.w16[qo+1u]) << 16);
    uint q1 = uint(a16.w16[qo+2u]) | (uint(a16.w16[qo+3u]) << 16);
    uint h0 = uint(a16.w16[ho]) | (uint(a16.w16[ho+1u]) << 16);
    uint h1 = uint(a16.w16[ho+2u]) | (uint(a16.w16[ho+3u]) << 16);
    uint qs_sh = j * 2u, hm_b = j + g * 4u;
    uint v0 = ((q0 >> qs_sh) & 0x03030303u) | (((h0 >> hm_b) & 0x01010101u) << 2);
    uint v1 = ((q1 >> qs_sh) & 0x03030303u) | (((h1 >> hm_b) & 0x01010101u) << 2);
    v0 = ((v0 | 0x80808080u) - 0x04040404u) ^ 0x80808080u;
    v1 = ((v1 | 0x80808080u) - 0x04040404u) ^ 0x80808080u;
    uint is = sub * 2u + (r >> 1);
    uint lo = (uint(a16.w16[b16 + 48u + ((is & 7u) >> 1)]) >> (4u * (is >> 3) + 8u * (is & 1u))) & 15u;
    uint hi = (uint(a16.w16[b16 + 48u + ((8u + (is & 3u)) >> 1)]) >> (2u * (is >> 2) + 8u * (is & 1u))) & 3u;
    int sc = int(lo | (hi << 4)) - 32;
    ivec4 s0 = clamp(ivec4(unpack8(int(v0))) * sc, ivec4(-127), ivec4(127));
    ivec4 s1 = clamp(ivec4(unpack8(int(v1))) * sc, ivec4(-127), ivec4(127));
    buf_a_q[st][row * 8u + r * 2u + 0u] = (uint(s0.x)&255u)|((uint(s0.y)&255u)<<8)|((uint(s0.z)&255u)<<16)|((uint(s0.w)&255u)<<24);
    buf_a_q[st][row * 8u + r * 2u + 1u] = (uint(s1.x)&255u)|((uint(s1.y)&255u)<<8)|((uint(s1.z)&255u)<<16)|((uint(s1.w)&255u)<<24);
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint tile = gl_WorkGroupID.x, col_base = gl_WorkGroupID.y * BN;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    const uint cms_r = WM / TM, cms_c = WN / TN;
    const uint wr = sg % (BM / WM), wc = sg / (BM / WM);
    uint nb_k = p.K >> 8, k_u16 = p.K >> 4, gm_base = tile * BM;
    float sums[cms_r * cms_c * 8];
    [[unroll]] for (uint i = 0u; i < cms_r * cms_c * 8; ++i) sums[i] = 0.0;

    for (uint ib_k = 0u; ib_k < nb_k; ++ib_k) {
        coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> i_cm[cms_r * cms_c];
        [[unroll]] for (uint i = 0u; i < cms_r * cms_c; ++i)
            i_cm[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
        if (tid < BN) buf_b_d[tid] = bscale_raw.bs[p.bscale_off + min(col_base + tid, p.N - 1u) * nb_k + ib_k];
        if (tid < BM) buf_a_d[tid] = unpackHalf2x16(uint(a16.w16[((gm_base + tid) * nb_k + ib_k) * 55u + 54u])).x;
        load_a_q3(0u, gm_base, ib_k, 0u, tid, nb_k);
        {
            uint c = tid >> 1u, hk = tid & 1u, fc = min(col_base + c, p.N - 1u);
            buf_b_q[0][c * 2u + hk] = bq8.b128[fc * k_u16 + (ib_k * 8u) * 2u + hk];
        }
        barrier();
        for (uint sub = 0u; sub < 8u; ++sub) {
            uint cur = sub & 1u, nxt = cur ^ 1u;
            if (sub + 1u < 8u) {
                load_a_q3(nxt, gm_base, ib_k, sub + 1u, tid, nb_k);
                uint c = tid >> 1u, hk = tid & 1u, fc = min(col_base + c, p.N - 1u);
                buf_b_q[nxt][c * 2u + hk] = bq8.b128[fc * k_u16 + (ib_k * 8u + sub + 1u) * 2u + hk];
            }
            [[unroll]] for (uint r = 0u; r < cms_r; ++r) {
                coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca;
                coopMatLoad(ca, buf_a_q[cur], (wr * WM + r * TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
                [[unroll]] for (uint c = 0u; c < cms_c; ++c) {
                    coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb;
                    coopMatLoad(cb, buf_b_q[cur], (wc * WN + c * TN) * 2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
                    i_cm[r * cms_c + c] = coopMatMulAdd(ca, cb, i_cm[r * cms_c + c]);
                }
            }
            if (sub < 7u) barrier();
        }
        [[unroll]] for (uint r = 0u; r < cms_r; ++r) for (uint c = 0u; c < cms_c; ++c) {
            float db = buf_b_d[wc * WN + c * TN + lane];
            uint ti = r * cms_c + c;
            [[unroll]] for (uint e = 0u; e < 8u; ++e)
                sums[ti * 8u + e] = fma(float(i_cm[ti][e]) * buf_a_d[wr * WM + r * TM + e], db, sums[ti * 8u + e]);
        }
        // All subgroups must finish reading both scales before the next K block overwrites them.
        barrier();
    }
    [[unroll]] for (uint r = 0u; r < cms_r; ++r) for (uint c = 0u; c < cms_c; ++c) {
        uint col = col_base + wc * WN + c * TN + lane;
        if (col < p.N) {
            uint ti = r * cms_c + c;
            [[unroll]] for (uint e = 0u; e < 8u; ++e)
                dst.outd[col * p.M + gm_base + wr * WM + r * TM + e] = sums[ti * 8u + e];
        }
    }
}
)";
    emit(out, "spv_q3k_raw_k256_64x128", comp(hdr + q3k_128_glsl, "q3k_raw_k256_64x128", {}));

    // 8. V3.7 Q4_K N=7 WG=16 NR=2 register-hoisted B (99.6 GB/s ffn_down, 90.2 GB/s attn_q!)
    const std::string q4k_v7_r2_glsl = R"(
#version 450
#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_integer_dot_product : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=1) readonly buffer BQ8 { uint q32[]; } bq8;
layout(binding=1) readonly buffer BS2 { vec2 bs[]; } bs2;
layout(binding=2) writeonly buffer D  { float outd[]; } dst;
layout(binding=3) readonly buffer G   { uint g[]; } grid_s;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint bscale_off; } p;
layout(local_size_x = 16, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint tid = gl_LocalInvocationID.x;
    uint first_row = gl_WorkGroupID.x * 2u;
    uint nb_k = p.K >> 8u, nb32 = p.K >> 5u, k_u32 = p.K >> 2u;
    uint h = tid >> 3u, l = tid & 7u;
    uint boff2 = p.bscale_off >> 1u;
    float temp[7][2];
    [[unroll]] for (uint j = 0u; j < 7u; ++j) { temp[j][0] = 0.0; temp[j][1] = 0.0; }
    for (uint i = 0u; i < nb_k; ++i) {
        [[unroll]] for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint g = p2 * 2u + h;
            uint s0 = 2u * g, s1 = s0 + 1u;
            uint sub0 = i * 8u + s0, sub1 = sub0 + 1u;
            uint bq0[7], bq1[7];
            vec2 bds0[7], bds1[7];
            [[unroll]] for (uint j = 0u; j < 7u; ++j) {
                bq0[j] = bq8.q32[j * k_u32 + sub0 * 8u + l];
                bq1[j] = bq8.q32[j * k_u32 + sub1 * 8u + l];
                bds0[j] = bs2.bs[boff2 + j * nb32 + sub0];
                bds1[j] = bs2.bs[boff2 + j * nb32 + sub1];
            }
            [[unroll]] for (uint r = 0u; r < 2u; ++r) {
                uint b32 = ((first_row + r) * nb_k + i) * 36u;
                vec2 dm = unpackHalf2x16(a32.w32[b32]);
                uint sc0 = a32.w32[b32 + 1u], sc1 = a32.w32[b32 + 2u], sc2 = a32.w32[b32 + 3u];
                uint raw = a32.w32[b32 + 4u + g * 8u + l];
                uint qlo = raw & 0x0F0F0F0Fu, qhi = (raw >> 4u) & 0x0F0F0F0Fu;
                uint sh0 = (s0 & 3u) * 8u, sh1 = (s1 & 3u) * 8u;
                uint j0 = (sc0 >> sh0) & 255u, j0_4 = (sc1 >> sh0) & 255u, j0_8 = (sc2 >> sh0) & 255u;
                uint j1 = (sc0 >> sh1) & 255u, j1_4 = (sc1 >> sh1) & 255u, j1_8 = (sc2 >> sh1) & 255u;
                float d_lo = dm.x * float((s0 < 4u) ? (j0 & 63u) : ((j0_8 & 15u) | ((j0 >> 6) << 4)));
                float m_lo = -dm.y * float((s0 < 4u) ? (j0_4 & 63u) : ((j0_8 >> 4) | ((j0_4 >> 6) << 4)));
                float d_hi = dm.x * float((s1 < 4u) ? (j1 & 63u) : ((j1_8 & 15u) | ((j1 >> 6) << 4)));
                float m_hi = -dm.y * float((s1 < 4u) ? (j1_4 & 63u) : ((j1_8 >> 4) | ((j1_4 >> 6) << 4)));
                [[unroll]] for (uint j = 0u; j < 7u; ++j) {
                    int i0 = dotPacked4x8EXT(int(qlo), int(bq0[j]));
                    int i1 = dotPacked4x8EXT(int(qhi), int(bq1[j]));
                    temp[j][r] += fma(float(i0) * d_lo, bds0[j].x, m_lo * bds0[j].y * 0.125)
                                + fma(float(i1) * d_hi, bds1[j].x, m_hi * bds1[j].y * 0.125);
                }
            }
        }
    }
    [[unroll]] for (uint j = 0u; j < 7u; ++j)
        [[unroll]] for (uint r = 0u; r < 2u; ++r) {
            float v = subgroupAdd(temp[j][r]);
            if (tid == 0u) dst.outd[j * p.M + first_row + r] = v;
        }
}
)";
    emit(out, "spv_q4k_dp4av_7_r2", comp(q4k_v7_r2_glsl, "q4k_dp4av_7_r2", {}));

    // 9. V3.7 SwiGLU + q8_soa_ds fused (16 threads/subgroup = 2 blocks of 32 elems, vec4/thread, ZERO barriers!)
    //    Binding 0=gate vec4, 1=up vec4, 2=Q8 dst (int8 [0..K*N) + vec2(d, d*sum_q) [bscale_off..))
    //    push_constant: { K, N, bscale_off_u32, pad }, grid: { K/64u, N, 1u }
    const std::string swiglu_q8_ds_glsl = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
layout(local_size_x=16, local_size_y=1, local_size_z=1) in;
layout(binding=0) readonly buffer Gate { vec4 x[]; } gate;
layout(binding=1) readonly buffer Up   { vec4 x[]; } up;
layout(binding=2) writeonly buffer DstU { uint q[]; } dst_u;
layout(binding=2) writeonly buffer DstS { vec2 ds[]; } dst_ds;
layout(push_constant) uniform PC { uint K; uint N; uint bscale_off; uint pad; } p;
void main() {
    uint grp = gl_WorkGroupID.x;
    uint col = gl_WorkGroupID.y;
    uint tid = gl_LocalInvocationID.x;
    uint half_id = tid >> 3u; // 0 or 1 (each 8 threads = 32 elems)
    uint blk = grp * 2u + half_id;
    uint idx4 = (col * p.K) / 4u + grp * 16u + tid;
    vec4 a = gate.x[idx4];
    vec4 b = up.x[idx4];
    vec4 v = (a / (vec4(1.0) + exp(-a))) * b;
    vec4 av = abs(v);
    float m = max(max(av.x, av.y), max(av.z, av.w));
    m = max(m, subgroupShuffleXor(m, 1u));
    m = max(m, subgroupShuffleXor(m, 2u));
    m = max(m, subgroupShuffleXor(m, 4u));
    float d = m / 127.0;
    float id = d > 0.0 ? (1.0 / d) : 0.0;
    ivec4 qv = clamp(ivec4(roundEven(v * id)), ivec4(-127), ivec4(127));
    dst_u.q[idx4] = (uint(qv.x) & 255u) | ((uint(qv.y) & 255u) << 8) | ((uint(qv.z) & 255u) << 16) | ((uint(qv.w) & 255u) << 24);
    int s = qv.x + qv.y + qv.z + qv.w;
    s += subgroupShuffleXor(s, 1u);
    s += subgroupShuffleXor(s, 2u);
    s += subgroupShuffleXor(s, 4u);
    if ((tid & 7u) == 0u) {
        uint nb32 = p.K >> 5u;
        dst_ds.ds[(p.bscale_off >> 1u) + col * nb32 + blk] = vec2(d, d * float(s));
    }
}
)";
    emit(out, "spv_swiglu_q8_soa_ds", comp(swiglu_q8_ds_glsl, "swiglu_q8_soa_ds", {}));

    // 10. V3.8 IQ3_S N=7 WG=64 NR=4 (107.4 GB/s = 96.3% of raw LPDDR5X peak!)
    const std::string iq3s_v7_w64_glsl = R"(
#version 450
#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_integer_dot_product : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=0) readonly buffer A16 { uint16_t w16[]; } a16;
layout(binding=0) readonly buffer A8  { uint8_t w8[]; } a8;
layout(binding=1) readonly buffer BQ8 { uint q32[]; } bq8;
layout(binding=1) readonly buffer BS  { float bs[]; } bsf;
layout(binding=2) writeonly buffer D  { float outd[]; } dst;
layout(binding=3) readonly buffer G   { uint g[]; } grid_s;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
shared float sh[7][4][4];
uint sg_p(uint idx, uint nib) {
    uint b = ((nib & 15u) * 0x00204081u) & 0x01010101u;
    return (grid_s.g[idx] ^ (b * 255u)) + b;
}
void main() {
    uint tid = gl_LocalInvocationID.x;
    uint first_row = gl_WorkGroupID.x * 4u;
    uint itid = tid & 15u, ix = tid >> 4u;
    uint s = itid >> 1u, l0 = (itid & 1u) * 2u;
    uint k_u32 = p.K >> 2u, nb = p.K >> 5u;
    float temp[7][4];
    [[unroll]] for (uint j = 0u; j < 7u; ++j)
        [[unroll]] for (uint r = 0u; r < 4u; ++r) temp[j][r] = 0.0;
    for (uint i = ix; i < 26u; i += 4u) {
        uint base = ((first_row >> 7u) * 26u + i) * 14080u + ((first_row & 127u) / 8u) * 880u;
        uint y = 64u * i + 8u * s, blk_idx = 8u * i + s;
        float bsd[7]; [[unroll]] for (uint j = 0u; j < 7u; ++j) bsd[j] = bsf.bs[p.boff + j * nb + blk_idx];
        [[unroll]] for (uint ll = 0u; ll < 2u; ++ll) {
            uint l = l0 + ll;
            uvec2 bv[7];
            [[unroll]] for (uint j = 0u; j < 7u; ++j) {
                uint idx = j * k_u32 + y + 2u * l;
                bv[j] = uvec2(bq8.q32[idx], bq8.q32[idx + 1u]);
            }
            [[unroll]] for (uint n = 0u; n < 4u; n += 2u) {
                uint m = ((first_row + n) & 7u) >> 1u, stripe = s * 4u + m, lane = 4u * stripe + l;
                vec2 d = unpackHalf2x16(a32.w32[base / 4u + 216u + m]);
                uint sc = uint(a8.w8[base + 832u + stripe]);
                vec2 db = d * vec2(1u + 2u * (sc & 15u), 1u + 2u * (sc >> 4u));
                uint high = uint(a16.w16[base / 2u + 384u + stripe]);
                uint q = a32.w32[base / 4u + lane];
                uint sign = uint(a16.w16[base / 2u + 256u + lane]);
                [[unroll]] for (uint h = 0u; h < 2u; ++h) {
                    uint lo = q >> (16u * h), hi = high >> (8u * h + 2u * l), sg = sign >> (8u * h);
                    int g0 = int(sg_p((lo & 255u) | ((hi & 1u) << 8u), sg));
                    int g1 = int(sg_p(((lo >> 8u) & 255u) | ((hi & 2u) << 7u), sg >> 4u));
                    [[unroll]] for (uint j = 0u; j < 7u; ++j) {
                        int idot = dotPacked4x8EXT(g0, int(bv[j].x)) + dotPacked4x8EXT(g1, int(bv[j].y));
                        temp[j][n + h] = fma(db[h] * bsd[j], float(idot), temp[j][n + h]);
                    }
                }
            }
        }
    }
    [[unroll]] for (uint j = 0u; j < 7u; ++j)
        [[unroll]] for (uint r = 0u; r < 4u; ++r) {
            float v = subgroupAdd(temp[j][r]);
            if (gl_SubgroupInvocationID == 0u) sh[j][r][gl_SubgroupID] = v;
        }
    barrier();
    if (tid == 0u) {
        [[unroll]] for (uint j = 0u; j < 7u; ++j)
            [[unroll]] for (uint r = 0u; r < 4u; ++r)
                dst.outd[j * p.M + first_row + r] = sh[j][r][0] + sh[j][r][1] + sh[j][r][2] + sh[j][r][3];
    }
}
)";
    emit(out, "spv_iq3s_dp4av_7_w64", comp(iq3s_v7_w64_glsl, "iq3s_dp4av_7_w64", {}));

    // 11. V3.8 Q3_K N=7 WG=16 NR=2 hoisted B (91.9 GB/s)
    const std::string q3k_v7_r2_glsl = R"(
#version 450
#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_integer_dot_product : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(binding=0) readonly buffer A16 { uint16_t w16[]; } a16;
layout(binding=1) readonly buffer BQ8 { uint q32[]; } bq8;
layout(binding=1) readonly buffer BS  { float bs[]; } bsf;
layout(binding=2) writeonly buffer D  { float outd[]; } dst;
layout(binding=3) readonly buffer G   { uint g[]; } grid_s;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
layout(local_size_x = 16, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint tid = gl_LocalInvocationID.x;
    uint first_row = gl_WorkGroupID.x * 2u;
    uint nb_k = p.K >> 8u, nb32 = p.K >> 5u, k_u32 = p.K >> 2u;
    uint g = tid >> 3u, r8 = tid & 7u, is_half = r8 >> 2u;
    float temp[7][2];
    [[unroll]] for (uint j = 0u; j < 7u; ++j) { temp[j][0] = 0.0; temp[j][1] = 0.0; }
    for (uint i = 0u; i < nb_k; ++i) {
        uint sub0 = i * 8u + g * 4u;
        uint bq[7][4]; float bd[7][4];
        [[unroll]] for (uint j = 0u; j < 7u; ++j) {
            uint bbase = j * k_u32 + sub0 * 8u + r8;
            uint sbase = p.boff + j * nb32 + sub0;
            [[unroll]] for (uint jj = 0u; jj < 4u; ++jj) {
                bq[j][jj] = bq8.q32[bbase + jj * 8u];
                bd[j][jj] = bsf.bs[sbase + jj];
            }
        }
        [[unroll]] for (uint r = 0u; r < 2u; ++r) {
            uint b16 = ((first_row + r) * nb_k + i) * 55u;
            uint qs_u = b16 + 16u + g * 16u + r8 * 2u, hm_u = b16 + r8 * 2u;
            uint qs = uint(a16.w16[qs_u]) | (uint(a16.w16[qs_u + 1u]) << 16u);
            uint hm = uint(a16.w16[hm_u]) | (uint(a16.w16[hm_u + 1u]) << 16u);
            uint lo_all  = uint(a16.w16[b16 + 48u]) | (uint(a16.w16[b16 + 49u]) << 16u);
            uint lo_all2 = uint(a16.w16[b16 + 50u]) | (uint(a16.w16[b16 + 51u]) << 16u);
            uint hi_all  = uint(a16.w16[b16 + 52u]) | (uint(a16.w16[b16 + 53u]) << 16u);
            uint lo0 = (g == 0u ? lo_all : (lo_all >> 4u)) & 0x0F0F0F0Fu;
            uint lo1 = (g == 0u ? lo_all2 : (lo_all2 >> 4u)) & 0x0F0F0F0Fu;
            uint sc_lo4 = lo0 | (((hi_all >> (g * 4u)) & 0x03030303u) << 4u);
            uint sc_hi4 = lo1 | (((hi_all >> (g * 4u + 2u)) & 0x03030303u) << 4u);
            float d = unpackHalf2x16(uint(a16.w16[b16 + 54u])).x;
            uint w[4]; float scf[4];
            [[unroll]] for (uint jj = 0u; jj < 4u; ++jj) {
                uint v = ((qs >> (jj * 2u)) & 0x03030303u) | (((hm >> (jj + g * 4u)) & 0x01010101u) << 2u);
                w[jj] = ((v | 0x80808080u) - 0x04040404u) ^ 0x80808080u;
                uint sc_src = (jj < 2u) ? sc_lo4 : sc_hi4;
                scf[jj] = float(int((sc_src >> (((jj & 1u) * 2u + is_half) * 8u)) & 255u) - 32);
            }
            [[unroll]] for (uint j = 0u; j < 7u; ++j) {
                float s = 0.0;
                [[unroll]] for (uint jj = 0u; jj < 4u; ++jj)
                    s = fma(float(dotPacked4x8EXT(int(w[jj]), int(bq[j][jj]))) * scf[jj], bd[j][jj], s);
                temp[j][r] = fma(d, s, temp[j][r]);
            }
        }
    }
    [[unroll]] for (uint j = 0u; j < 7u; ++j)
        [[unroll]] for (uint r = 0u; r < 2u; ++r) {
            float v = subgroupAdd(temp[j][r]);
            if (tid == 0u) dst.outd[j * p.M + first_row + r] = v;
        }
}
)";
    emit(out, "spv_q3k_dp4av_7_r2", comp(q3k_v7_r2_glsl, "q3k_dp4av_7_r2", {}));

    // 12. V3.8 Q5_K N=7 WG=16 NR=2 hoisted B (96.5 GB/s)
    const std::string q5k_v7_r2_glsl = R"(
#version 450
#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_integer_dot_product : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=1) readonly buffer BQ8 { uint q32[]; } bq8;
layout(binding=1) readonly buffer BS2 { vec2 bs[]; } bs2;
layout(binding=2) writeonly buffer D  { float outd[]; } dst;
layout(binding=3) readonly buffer G   { uint g[]; } grid_s;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
layout(local_size_x = 16, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint tid = gl_LocalInvocationID.x;
    uint first_row = gl_WorkGroupID.x * 2u;
    uint nb_k = p.K >> 8u, nb32 = p.K >> 5u, k_u32 = p.K >> 2u;
    uint h = tid >> 3u, l = tid & 7u, boff2 = p.boff >> 1u;
    float temp[7][2];
    [[unroll]] for (uint j = 0u; j < 7u; ++j) { temp[j][0] = 0.0; temp[j][1] = 0.0; }
    for (uint i = 0u; i < nb_k; ++i) {
        [[unroll]] for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint g = p2 * 2u + h, s0 = 2u * g, s1 = s0 + 1u;
            uint sub0 = i * 8u + s0, sub1 = sub0 + 1u;
            uint bq0[7], bq1[7]; vec2 bds0[7], bds1[7];
            [[unroll]] for (uint j = 0u; j < 7u; ++j) {
                bq0[j] = bq8.q32[j * k_u32 + sub0 * 8u + l];
                bq1[j] = bq8.q32[j * k_u32 + sub1 * 8u + l];
                bds0[j] = bs2.bs[boff2 + j * nb32 + sub0];
                bds1[j] = bs2.bs[boff2 + j * nb32 + sub1];
            }
            [[unroll]] for (uint r = 0u; r < 2u; ++r) {
                uint b32 = ((first_row + r) * nb_k + i) * 44u;
                vec2 dm = unpackHalf2x16(a32.w32[b32]);
                uint sc0 = a32.w32[b32 + 1u], sc1 = a32.w32[b32 + 2u], sc2 = a32.w32[b32 + 3u];
                uint hraw = a32.w32[b32 + 4u + l];
                uint raw = a32.w32[b32 + 12u + g * 8u + l];
                uint qlo = (raw & 0x0F0F0F0Fu) | (((hraw >> s0) & 0x01010101u) << 4u);
                uint qhi = ((raw >> 4u) & 0x0F0F0F0Fu) | (((hraw >> s1) & 0x01010101u) << 4u);
                uint sh0 = (s0 & 3u) * 8u, sh1 = (s1 & 3u) * 8u;
                uint j0 = (sc0 >> sh0) & 255u, j0_4 = (sc1 >> sh0) & 255u, j0_8 = (sc2 >> sh0) & 255u;
                uint j1 = (sc0 >> sh1) & 255u, j1_4 = (sc1 >> sh1) & 255u, j1_8 = (sc2 >> sh1) & 255u;
                float d_lo = dm.x * float((s0 < 4u) ? (j0 & 63u) : ((j0_8 & 15u) | ((j0 >> 6) << 4)));
                float m_lo = -dm.y * float((s0 < 4u) ? (j0_4 & 63u) : ((j0_8 >> 4) | ((j0_4 >> 6) << 4)));
                float d_hi = dm.x * float((s1 < 4u) ? (j1 & 63u) : ((j1_8 & 15u) | ((j1 >> 6) << 4)));
                float m_hi = -dm.y * float((s1 < 4u) ? (j1_4 & 63u) : ((j1_8 >> 4) | ((j1_4 >> 6) << 4)));
                [[unroll]] for (uint j = 0u; j < 7u; ++j) {
                    int i0 = dotPacked4x8EXT(int(qlo), int(bq0[j]));
                    int i1 = dotPacked4x8EXT(int(qhi), int(bq1[j]));
                    temp[j][r] += fma(float(i0) * d_lo, bds0[j].x, m_lo * bds0[j].y * 0.125)
                                + fma(float(i1) * d_hi, bds1[j].x, m_hi * bds1[j].y * 0.125);
                }
            }
        }
    }
    [[unroll]] for (uint j = 0u; j < 7u; ++j)
        [[unroll]] for (uint r = 0u; r < 2u; ++r) {
            float v = subgroupAdd(temp[j][r]);
            if (tid == 0u) dst.outd[j * p.M + first_row + r] = v;
        }
}
)";
    emit(out, "spv_q5k_dp4av_7_r2", comp(q5k_v7_r2_glsl, "q5k_dp4av_7_r2", {}));

    std::fclose(out);
    std::printf("Wrote v35_spv.h successfully!\n");
    return 0;
}
