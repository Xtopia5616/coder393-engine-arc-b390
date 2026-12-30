// Generate v39_spv.h containing ALL verified B390 V3.9 shaders:
//   - spv_iq3s_fused_i8_128x256 : IQ3_S i8 FUSED gate+up+SwiGLU DISJ 128x256 w1024 -> FP16 (4.737 ms, rel=5.45e-03)
//   - spv_fp16_to_q8_256        : FP16 -> q8_256 (0.179 ms for 10.22 MB -> 5.11 MB)
//   - spv_q4k_qg_f16_128x256    : Q4_K attn_q + attn_gate + SIGMOID 128x256 w512 BK=32 (1.133 ms @256, 1.052/256 @512)
//   - spv_q5k_qg_f16_128x256    : Q5_K attn_q + attn_gate + SIGMOID 128x256 w512 BK=32 (1.192 ms @256, 1.141/256 @512)
//   - spv_rms_add_rms_q8        : RMS_NORM_MUL_ADD + RMS_NORM_MUL -> res_out F32 + q8_32 (SLM s_x[6656])
//   - spv_rms_add_rms_f16       : RMS_NORM_MUL_ADD + RMS_NORM_MUL -> res_out F32 + FP16  (SLM s_x[6656])
//   - spv_rms_mul_q8            : RMS_NORM_MUL -> q8_32
//   - spv_rms_mul_f16           : RMS_NORM_MUL -> FP16
//   - spv_q3k_pp2_gxn           : Q3_K RAW K256 ping-pong SLM 64x256 w512 with gx=N, gy=M (for N=257..512!)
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
    FILE *out = std::fopen("v39_spv.h", "w");
    if (!out) return 2;
    std::fprintf(out, "#pragma once\n#include <cstdint>\n");

    // 1. IQ3_S i8 FUSED gate+up+SwiGLU DISJ 128x256 w1024 16x32 -> FP16 (gx=N, gy=M!)
    const std::string iq3s_fused = R"(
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
layout(local_size_x = 1024, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer AG32 { uint w32[]; } ag32;
layout(binding=0) readonly buffer AG16 { uint16_t w16[]; } ag16;
layout(binding=0) readonly buffer AG8  { uint8_t w8[]; } ag8;
layout(binding=1) readonly buffer AU32 { uint w32[]; } au32;
layout(binding=1) readonly buffer AU16 { uint16_t w16[]; } au16;
layout(binding=1) readonly buffer AU8  { uint8_t w8[]; } au8;
layout(binding=2) readonly buffer BQ8  { uvec4 b128[]; } bq8;
layout(binding=2) readonly buffer BS   { float bs[]; } bscale;
layout(binding=3) writeonly buffer D_U32 { uvec2 outu[]; } du2;
layout(binding=4) readonly buffer G { uint g[]; } grid_s;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
const uint BM = 128u, BN = 256u, WM = 16u, WN = 32u, TM = 8u, TN = 16u, TK = 32u;
shared uint s_grid[512];
shared uint  buf_ag[BM * 8u];
shared float buf_dag[BM];
shared uint  buf_au[BM * 8u];
shared float buf_dau[BM];
shared uvec4 buf_b[BN * 2u];
shared float buf_db[BN];
struct PreA { uint q, signs, high, sc, d; };
uint sg_p(uint idx, uint nib) {
    uint b = ((nib & 15u) * 0x00204081u) & 0x01010101u;
    return (s_grid[idx] ^ (b * 255u)) + b;
}
PreA fetch_ag(uint kblk, uint tile, uint m, uint r, uint nb_k) {
    uint s = kblk & 7u, gm = tile * BM + 2u * m;
    uint base = ((gm >> 7) * nb_k + (kblk >> 3)) * 14080u + (((gm & 127u) >> 1) / 4u) * 880u;
    uint ml = ((gm & 127u) >> 1) & 3u, stripe = s * 4u + ml, ln = stripe * 4u + r;
    return PreA(ag32.w32[base/4u+ln], uint(ag16.w16[base/2u+256u+ln]),
                uint(ag16.w16[base/2u+384u+stripe]) >> (2u * r),
                uint(ag8.w8[base+832u+stripe]), ag32.w32[base/4u+216u+ml]);
}
PreA fetch_au(uint kblk, uint tile, uint m, uint r, uint nb_k) {
    uint s = kblk & 7u, gm = tile * BM + 2u * m;
    uint base = ((gm >> 7) * nb_k + (kblk >> 3)) * 14080u + (((gm & 127u) >> 1) / 4u) * 880u;
    uint ml = ((gm & 127u) >> 1) & 3u, stripe = s * 4u + ml, ln = stripe * 4u + r;
    return PreA(au32.w32[base/4u+ln], uint(au16.w16[base/2u+256u+ln]),
                uint(au16.w16[base/2u+384u+stripe]) >> (2u * r),
                uint(au8.w8[base+832u+stripe]), au32.w32[base/4u+216u+ml]);
}
void main() {
    uint tid = gl_LocalInvocationID.x;
    if (tid < 512u) s_grid[tid] = grid_s.g[tid];
    barrier();
    uint tile = gl_WorkGroupID.y, col_base = gl_WorkGroupID.x * BN;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    const uint wr = sg & 7u, wc = sg >> 3u;
    uint nb_k = p.K >> 8, nb = p.K >> 5, k_u16 = p.K >> 4;
    float sg_acc[32], su_acc[32];
    [[unroll]] for (uint i = 0u; i < 32u; ++i) { sg_acc[i] = 0.0; su_acc[i] = 0.0; }
    bool is_g = (tid < 256u), is_u = (tid >= 256u && tid < 512u), is_b = (tid >= 512u);
    uint am = is_g ? (tid >> 2u) : (is_u ? ((tid - 256u) >> 2u) : 0u), ar = tid & 3u;
    uint bi = is_b ? (tid - 512u) : 0u;
    uint bc = is_b ? min(col_base + (bi >> 1u), p.N - 1u) : 0u, bhk = bi & 1u;
    PreA pag = is_g ? fetch_ag(0u, tile, am, ar, nb_k) : PreA(0u,0u,0u,0u,0u);
    PreA pau = is_u ? fetch_au(0u, tile, am, ar, nb_k) : PreA(0u,0u,0u,0u,0u);
    uvec4 pb = is_b ? bq8.b128[bc * k_u16 + bhk] : uvec4(0u);
    float pbd = (is_b && bhk == 0u) ? bscale.bs[p.boff + bc * nb] : 0.0;
    for (uint kblk = 0u; kblk < nb; ++kblk) {
        if (is_g) {
            vec2 d = unpackHalf2x16(pag.d);
            [[unroll]] for (uint j = 0u; j < 2u; ++j) {
                uint lo = pag.q >> (16u*j), hi = pag.high >> (8u*j), sg_ = pag.signs >> (8u*j), row = 2u*am + j;
                buf_ag[row*8u+2u*ar+0u] = sg_p((lo&255u)|((hi&1u)<<8), sg_);
                buf_ag[row*8u+2u*ar+1u] = sg_p(((lo>>8)&255u)|((hi&2u)<<7), sg_>>4);
                if (ar == 0u) buf_dag[row] = d[j] * float(1u + 2u * ((pag.sc >> (4u*j)) & 15u));
            }
        }
        if (is_u) {
            vec2 d = unpackHalf2x16(pau.d);
            [[unroll]] for (uint j = 0u; j < 2u; ++j) {
                uint lo = pau.q >> (16u*j), hi = pau.high >> (8u*j), sg_ = pau.signs >> (8u*j), row = 2u*am + j;
                buf_au[row*8u+2u*ar+0u] = sg_p((lo&255u)|((hi&1u)<<8), sg_);
                buf_au[row*8u+2u*ar+1u] = sg_p(((lo>>8)&255u)|((hi&2u)<<7), sg_>>4);
                if (ar == 0u) buf_dau[row] = d[j] * float(1u + 2u * ((pau.sc >> (4u*j)) & 15u));
            }
        }
        if (is_b) { buf_b[bi] = pb; if (bhk == 0u) buf_db[bi >> 1u] = pbd; }
        barrier();
        if (kblk + 1u < nb) {
            if (is_g) pag = fetch_ag(kblk + 1u, tile, am, ar, nb_k);
            if (is_u) pau = fetch_au(kblk + 1u, tile, am, ar, nb_k);
            if (is_b) { pb = bq8.b128[bc * k_u16 + (kblk + 1u) * 2u + bhk]; if (bhk == 0u) pbd = bscale.bs[p.boff + bc * nb + kblk + 1u]; }
        }
        coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> cg[2], cu[2];
        coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[2];
        float sb[2];
        [[unroll]] for (uint r = 0u; r < 2u; ++r) {
            coopMatLoad(cg[r], buf_ag, (wr*WM+r*TM)*8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(cu[r], buf_au, (wr*WM+r*TM)*8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
        }
        [[unroll]] for (uint c = 0u; c < 2u; ++c) {
            coopMatLoad(cb[c], buf_b, (wc*WN+c*TN)*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
            sb[c] = buf_db[wc*WN+c*TN+lane];
        }
        [[unroll]] for (uint r = 0u; r < 2u; ++r) {
            float sag[8], sau[8];
            [[unroll]] for (uint e = 0u; e < 8u; ++e) { sag[e] = buf_dag[wr*WM+r*TM+e]; sau[e] = buf_dau[wr*WM+r*TM+e]; }
            [[unroll]] for (uint c = 0u; c < 2u; ++c) {
                uint ti = r * 2u + c;
                coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> ag = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
                ag = coopMatMulAdd(cg[r], cb[c], ag);
                [[unroll]] for (uint e = 0u; e < 8u; ++e) sg_acc[ti*8u+e] = fma(float(ag[e])*sag[e], sb[c], sg_acc[ti*8u+e]);
                coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> au = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
                au = coopMatMulAdd(cu[r], cb[c], au);
                [[unroll]] for (uint e = 0u; e < 8u; ++e) su_acc[ti*8u+e] = fma(float(au[e])*sau[e], sb[c], su_acc[ti*8u+e]);
            }
        }
        barrier();
    }
    uint dr = tile * BM + wr * WM, dc = col_base + wc * WN;
    [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
        uint col = dc + c * TN + lane;
        if (col < p.N) {
            uint ti = r * 2u + c, base_o = col * p.M + dr + r * TM;
            float v[8];
            [[unroll]] for (uint e = 0u; e < 8u; ++e) { float g = sg_acc[ti*8u+e]; v[e] = (g / (1.0 + exp(-g))) * su_acc[ti*8u+e]; }
            du2.outu[base_o/4u + 0u] = uvec2(packHalf2x16(vec2(v[0],v[1])), packHalf2x16(vec2(v[2],v[3])));
            du2.outu[base_o/4u + 1u] = uvec2(packHalf2x16(vec2(v[4],v[5])), packHalf2x16(vec2(v[6],v[7])));
        }
    }
}
)";
    emit(out, "spv_iq3s_fused_i8_128x256", comp(iq3s_fused, "iq3s_fused_i8_128x256", {}));

    // 2. fp16 -> q8_256 (0.179 ms for 19968x256!)
    const std::string f16_to_q8_256 = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=64, local_size_y=1, local_size_z=1) in;
layout(binding=0) readonly buffer Src { uvec2 x[]; } src;
layout(binding=1) writeonly buffer DstU { uint q[]; } dst_u;
layout(binding=1) writeonly buffer DstF { float d[]; } dst_f;
layout(push_constant) uniform PC { uint K; uint N; uint boff; uint pad; } p;
shared float smax[4];
void main() {
    uint blk = gl_WorkGroupID.x, col = gl_WorkGroupID.y, tid = gl_LocalInvocationID.x, sg = gl_SubgroupID;
    uint nb_k = p.K >> 8, idx4 = (col * p.K) / 4u + blk * 64u + tid;
    uvec2 raw = src.x[idx4];
    vec4 v = vec4(unpackHalf2x16(raw.x), unpackHalf2x16(raw.y));
    vec4 av = abs(v);
    float m = subgroupMax(max(max(av.x, av.y), max(av.z, av.w)));
    if (gl_SubgroupInvocationID == 0u) smax[sg] = m;
    barrier();
    float d = max(max(smax[0], smax[1]), max(smax[2], smax[3])) / 127.0;
    float id = d > 0.0 ? (1.0 / d) : 0.0;
    ivec4 qv = clamp(ivec4(roundEven(v * id)), ivec4(-127), ivec4(127));
    dst_u.q[idx4] = (uint(qv.x)&255u)|((uint(qv.y)&255u)<<8)|((uint(qv.z)&255u)<<16)|((uint(qv.w)&255u)<<24);
    if (tid == 0u) dst_f.d[p.boff + col * nb_k + blk] = d;
}
)";
    emit(out, "spv_fp16_to_q8_256", comp(f16_to_q8_256, "fp16_to_q8_256", {}));

    // 3 & 4. Q4_K / Q5_K attn_q + attn_gate + SIGMOID (two separate output buffers: 3=Q, 4=SIG!)
    const std::string q45_qg = R"(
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
layout(local_size_x = 512, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A32  { uint w32[]; } a32;
layout(binding=1) readonly buffer AU32 { uint w32[]; } au32;
layout(binding=2) readonly buffer B16_8 { f16mat2x4 v[]; } bf16_8;
layout(binding=3) writeonly buffer DQ_F32 { float y[]; } dq32;
layout(binding=4) writeonly buffer DS_F32 { float y[]; } ds32;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint pad; } p;
const uint BM = 128u, BN = 256u, WM = 32u, WN = 32u, TM = 8u, TN = 16u, TK = 16u;
const uint AP = 16u, BP = 16u;
shared f16vec2 buf_a[BM * AP];
shared f16vec2 buf_ag[BM * AP];
shared f16vec2 buf_b[BN * BP];
void deq_row(uint which, uint row, uint gm_base, uint ib_k, uint sub, uint n4, uint b_nib, uint sc_sh, uint r, uint ao) {
    const uint BSZ = IS_Q5 == 1 ? 44u : 36u;
    const uint QO_BASE = IS_Q5 == 1 ? 12u : 4u;
    uint base = ((gm_base + row) * (p.K >> 8) + ib_k) * BSZ;
    uint w0  = (which == 0u) ? a32.w32[base]    : au32.w32[base];
    uint sc0 = (which == 0u) ? a32.w32[base+1u] : au32.w32[base+1u];
    uint sc1 = (which == 0u) ? a32.w32[base+2u] : au32.w32[base+2u];
    uint sc2 = (which == 0u) ? a32.w32[base+3u] : au32.w32[base+3u];
    vec2 dm = unpackHalf2x16(w0);
    uint sc = (sub < 4u) ? ((sc0 >> sc_sh) & 63u) : (((sc2 >> sc_sh) & 15u) | (((sc0 >> (sc_sh + 6u)) & 3u) << 4));
    uint mb = (sub < 4u) ? ((sc1 >> sc_sh) & 63u) : (((sc2 >> (sc_sh + 4u)) & 15u) | (((sc1 >> (sc_sh + 6u)) & 3u) << 4));
    float d = dm.x * float(sc), m = -dm.y * float(mb);
    uint qo = base + QO_BASE + n4 * 8u + r * 2u;
    uint q0 = (which == 0u) ? a32.w32[qo]    : au32.w32[qo];
    uint q1 = (which == 0u) ? a32.w32[qo+1u] : au32.w32[qo+1u];
    uvec4 u0 = unpack8((q0 >> (b_nib * 4u)) & 0x0F0F0F0Fu);
    uvec4 u1 = unpack8((q1 >> (b_nib * 4u)) & 0x0F0F0F0Fu);
#if IS_Q5 == 1
    uint ho = base + 4u + r * 2u;
    uint h0 = (which == 0u) ? a32.w32[ho]    : au32.w32[ho];
    uint h1 = (which == 0u) ? a32.w32[ho+1u] : au32.w32[ho+1u];
    u0 += (unpack8((h0 >> sub) & 0x01010101u) << 4);
    u1 += (unpack8((h1 >> sub) & 0x01010101u) << 4);
#endif
    vec4 v0 = fma(vec4(u0), vec4(d), vec4(m)), v1 = fma(vec4(u1), vec4(d), vec4(m));
    if (which == 0u) {
        buf_a[ao+0u]=f16vec2(v0.xy); buf_a[ao+1u]=f16vec2(v0.zw); buf_a[ao+2u]=f16vec2(v1.xy); buf_a[ao+3u]=f16vec2(v1.zw);
    } else {
        buf_ag[ao+0u]=f16vec2(v0.xy); buf_ag[ao+1u]=f16vec2(v0.zw); buf_ag[ao+2u]=f16vec2(v1.xy); buf_ag[ao+3u]=f16vec2(v1.zw);
    }
}
void main() {
    uint tid = gl_LocalInvocationID.x;
    uint tile = gl_WorkGroupID.y, col_base = gl_WorkGroupID.x * BN;
    uint sg = gl_SubgroupID, wr = sg & 3u, wc = sg >> 2u;
    uint nb = p.K >> 5, k_v8 = p.K >> 3, gm_base = tile * BM;
    coopmat<float16_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> acc[8], accg[8];
    [[unroll]] for (uint i = 0u; i < 8u; ++i) {
        acc[i]  = coopmat<float16_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(float16_t(0.0));
        accg[i] = coopmat<float16_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(float16_t(0.0));
    }
    for (uint kblk = 0u; kblk < nb; ++kblk) {
        uint ib_k = kblk >> 3u, sub = kblk & 7u, n4 = sub >> 1u, b_nib = sub & 1u, sc_sh = (sub & 3u) * 8u;
        uint row = tid >> 2u, r = tid & 3u, ao = row * AP + r * 4u;
        deq_row(0u, row, gm_base, ib_k, sub, n4, b_nib, sc_sh, r, ao);
        deq_row(1u, row, gm_base, ib_k, sub, n4, b_nib, sc_sh, r, ao);
        [[unroll]] for (uint bi_i = 0u; bi_i < 2u; ++bi_i) {
            uint bi = tid + bi_i * 512u, c = bi >> 2u, e = bi & 3u, fc = min(col_base + c, p.N - 1u);
            f16mat2x4 bb = bf16_8.v[fc * k_v8 + kblk * 4u + e];
            uint bo = c * BP + e * 4u;
            buf_b[bo+0u]=bb[0].xy; buf_b[bo+1u]=bb[0].zw; buf_b[bo+2u]=bb[1].xy; buf_b[bo+3u]=bb[1].zw;
        }
        barrier();
        [[unroll]] for (uint ks = 0u; ks < 2u; ++ks) {
            [[unroll]] for (uint rr = 0u; rr < 4u; ++rr) {
                coopmat<float16_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca, cag;
                coopMatLoad(ca,  buf_a,  (wr * WM + rr * TM) * AP + ks * 8u, AP, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(cag, buf_ag, (wr * WM + rr * TM) * AP + ks * 8u, AP, gl_CooperativeMatrixLayoutRowMajor);
                [[unroll]] for (uint c = 0u; c < 2u; ++c) {
                    coopmat<float16_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb;
                    coopMatLoad(cb, buf_b, (wc * WN + c * TN) * BP + ks * 8u, BP, gl_CooperativeMatrixLayoutColumnMajor);
                    acc[rr * 2u + c]  = coopMatMulAdd(ca,  cb, acc[rr * 2u + c]);
                    accg[rr * 2u + c] = coopMatMulAdd(cag, cb, accg[rr * 2u + c]);
                }
            }
        }
        barrier();
    }
    uint dr = gm_base + wr * WM, dc = col_base + wc * WN;
    [[unroll]] for (uint rr = 0u; rr < 4u; ++rr) for (uint c = 0u; c < 2u; ++c) {
        if (dc + c * TN + TN <= p.N) {
            coopmat<float, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> cf =
                coopmat<float, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(acc[rr * 2u + c]);
            coopMatStore(cf, dq32.y, (dc + c * TN) * p.M + dr + rr * TM, p.M, gl_CooperativeMatrixLayoutColumnMajor);
            coopmat<float, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> cg;
            [[unroll]] for (uint e = 0u; e < 8u; ++e) { float v = float(accg[rr*2u+c][e]); cg[e] = 1.0 / (1.0 + exp(-v)); }
            coopMatStore(cg, ds32.y, (dc + c * TN) * p.M + dr + rr * TM, p.M, gl_CooperativeMatrixLayoutColumnMajor);
        } else if (dc + c * TN < p.N) {
            uint lane = gl_SubgroupInvocationID;
            uint col = dc + c * TN + lane;
            if (col < p.N) {
                uint base_o = col * p.M + dr + rr * TM;
                [[unroll]] for (uint e = 0u; e < 8u; ++e) {
                    dq32.y[base_o + e] = float(acc[rr * 2u + c][e]);
                    float v = float(accg[rr * 2u + c][e]);
                    ds32.y[base_o + e] = 1.0 / (1.0 + exp(-v));
                }
            }
        }
    }
}
)";
    emit(out, "spv_q4k_qg_f16_128x256", comp(q45_qg, "q4k_qg_f16_128x256", {{"IS_Q5","0"}}));
    emit(out, "spv_q5k_qg_f16_128x256", comp(q45_qg, "q5k_qg_f16_128x256", {{"IS_Q5","1"}}));

    // 5 & 6. RMS_NORM_MUL_ADD + RMS_NORM_MUL -> res_out F32 + (q8_32 | FP16)
    //        (Single kernel replacing 3 kernels & eliminating 13.6 MB/layer F32 traffic! K=6656!)
    //        pc: { K, N, boff_u32, eps_post_bits, eps_pre_bits, pad }
    const std::string rms_add_rms = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_clustered : require
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly  buffer X    { vec4 v[]; } xbuf;
layout(binding=1) readonly  buffer WP   { vec4 v[]; } wpbuf;
layout(binding=2) readonly  buffer RIN  { vec4 v[]; } rbuf;
layout(binding=3) readonly  buffer WPRE { vec4 v[]; } wpre;
layout(binding=4) writeonly buffer ROUT { vec4 v[]; } rout;
#if OUT_Q8 == 1
layout(binding=5) writeonly buffer QU   { uint q[]; } qout;
layout(binding=5) writeonly buffer QF   { float d[]; } dout;
#else
layout(binding=5) writeonly buffer DH   { uvec2 v[]; } df16;
#endif
layout(push_constant) uniform PC { uint K; uint N; uint boff; float eps_post; float eps_pre; uint pad; } p;
shared vec4  s_x[1664]; // 6656 floats = 26.6 KB SLM (zero 2nd global read!)
shared float sh[16];
void main() {
    uint row = gl_WorkGroupID.x, tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint k4 = p.K >> 2u, base = row * k4;
    float s1 = 0.0;
    for (uint i = tid; i < k4; i += 256u) {
        vec4 xv = xbuf.v[base + i];
        s_x[i] = xv;
        s1 += dot(xv, xv);
    }
    s1 = subgroupAdd(s1);
    if (tid < 16u) sh[tid] = 0.0;
    barrier();
    if (lane == 0u) sh[sg] = s1;
    barrier();
    float tot1 = 0.0; for (uint i = 0u; i < gl_NumSubgroups; ++i) tot1 += sh[i];
    float inv_post = inversesqrt(tot1 / float(p.K) + p.eps_post);
    barrier();
    float s2 = 0.0;
    for (uint i = tid; i < k4; i += 256u) {
        vec4 yv = s_x[i] * inv_post * wpbuf.v[i] + rbuf.v[base + i];
        rout.v[base + i] = yv;
        s_x[i] = yv;
        s2 += dot(yv, yv);
    }
    s2 = subgroupAdd(s2);
    if (lane == 0u) sh[sg] = s2;
    barrier();
    float tot2 = 0.0; for (uint i = 0u; i < gl_NumSubgroups; ++i) tot2 += sh[i];
    float inv_pre = inversesqrt(tot2 / float(p.K) + p.eps_pre);
#if OUT_Q8 == 1
    uint nb = p.K >> 5u;
    for (uint i = tid; i < k4; i += 256u) {
        vec4 zv = s_x[i] * inv_pre * wpre.v[i];
        vec4 av = abs(zv);
        float am = max(max(av.x, av.y), max(av.z, av.w));
        float m = subgroupClusteredMax(am, 8u);
        float d = m / 127.0, id = d > 0.0 ? (1.0 / d) : 0.0;
        ivec4 qv = clamp(ivec4(roundEven(zv * id)), ivec4(-127), ivec4(127));
        qout.q[base + i] = (uint(qv.x)&255u)|((uint(qv.y)&255u)<<8)|((uint(qv.z)&255u)<<16)|((uint(qv.w)&255u)<<24);
        if ((lane & 7u) == 0u) dout.d[p.boff + row * nb + (i >> 3u)] = d;
    }
#else
    for (uint i = tid; i < k4; i += 256u) {
        vec4 zv = s_x[i] * inv_pre * wpre.v[i];
        df16.v[base + i] = uvec2(packHalf2x16(zv.xy), packHalf2x16(zv.zw));
    }
#endif
}
)";
    emit(out, "spv_rms_add_rms_q8",  comp(rms_add_rms, "rms_add_rms_q8",  {{"OUT_Q8","1"}}));
    emit(out, "spv_rms_add_rms_f16", comp(rms_add_rms, "rms_add_rms_f16", {{"OUT_Q8","0"}}));

    // 7 & 8. Standalone RMS_NORM_MUL -> q8_32 | FP16 (e.g. blk.0!)
    const std::string rms_mul = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_clustered : require
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly  buffer X    { vec4 v[]; } xbuf;
layout(binding=1) readonly  buffer WPRE { vec4 v[]; } wpre;
#if OUT_Q8 == 1
layout(binding=2) writeonly buffer QU   { uint q[]; } qout;
layout(binding=2) writeonly buffer QF   { float d[]; } dout;
#else
layout(binding=2) writeonly buffer DH   { uvec2 v[]; } df16;
#endif
layout(push_constant) uniform PC { uint K; uint N; uint boff; float eps_post; float eps_pre; uint pad; } p;
shared vec4  s_x[1664];
shared float sh[16];
void main() {
    uint row = gl_WorkGroupID.x, tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint k4 = p.K >> 2u, base = row * k4;
    float s = 0.0;
    for (uint i = tid; i < k4; i += 256u) {
        vec4 xv = xbuf.v[base + i]; s_x[i] = xv; s += dot(xv, xv);
    }
    s = subgroupAdd(s);
    if (tid < 16u) sh[tid] = 0.0;
    barrier();
    if (lane == 0u) sh[sg] = s;
    barrier();
    float tot = 0.0; for (uint i = 0u; i < gl_NumSubgroups; ++i) tot += sh[i];
    float inv_pre = inversesqrt(tot / float(p.K) + p.eps_pre);
#if OUT_Q8 == 1
    uint nb = p.K >> 5u;
    for (uint i = tid; i < k4; i += 256u) {
        vec4 zv = s_x[i] * inv_pre * wpre.v[i];
        vec4 av = abs(zv); float am = max(max(av.x, av.y), max(av.z, av.w));
        float m = subgroupClusteredMax(am, 8u);
        float d = m / 127.0, id = d > 0.0 ? (1.0 / d) : 0.0;
        ivec4 qv = clamp(ivec4(roundEven(zv * id)), ivec4(-127), ivec4(127));
        qout.q[base + i] = (uint(qv.x)&255u)|((uint(qv.y)&255u)<<8)|((uint(qv.z)&255u)<<16)|((uint(qv.w)&255u)<<24);
        if ((lane & 7u) == 0u) dout.d[p.boff + row * nb + (i >> 3u)] = d;
    }
#else
    for (uint i = tid; i < k4; i += 256u) {
        vec4 zv = s_x[i] * inv_pre * wpre.v[i];
        df16.v[base + i] = uvec2(packHalf2x16(zv.xy), packHalf2x16(zv.zw));
    }
#endif
}
)";
    emit(out, "spv_rms_mul_q8",  comp(rms_mul, "rms_mul_q8",  {{"OUT_Q8","1"}}));
    emit(out, "spv_rms_mul_f16", comp(rms_mul, "rms_mul_f16", {{"OUT_Q8","0"}}));

    // 9. Q3_K RAW K256 ping-pong SLM 64x256 w512 with gx=N, gy=M (2.52x faster at N=512!)
    const std::string q3k_gxn = R"(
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
layout(local_size_x = 512, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A16 { uint16_t w16[]; } a16;
layout(binding=1) readonly buffer BQ8 { uvec4 b128[]; } bq8;
layout(binding=1) readonly buffer BS  { float bs[]; } bscale_raw;
layout(binding=2) writeonly buffer D { float outd[]; } dst;
layout(binding=3) readonly buffer G  { uint g[]; } grid_s;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint bscale_off; } p;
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
    uint col_base = gl_WorkGroupID.x * BN, tile = gl_WorkGroupID.y;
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
    emit(out, "spv_q3k_pp2_gxn", comp(q3k_gxn, "q3k_pp2_gxn", {}));

    // 10 & 11. MUL(attn_out, sig_tmp) -> FP16 (prealloc_y for attn_o) or F32 fallback
    const std::string mul_sig = R"(
#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A { vec4 v[]; } abuf;
layout(binding=1) readonly buffer B { vec4 v[]; } bbuf;
#if OUT_F16 == 1
layout(binding=2) writeonly buffer D { uvec2 v[]; } dbuf;
#else
layout(binding=2) writeonly buffer D { vec4 v[]; } dbuf;
#endif
layout(push_constant) uniform PC { uint n4; uint p1; uint p2; uint p3; } p;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < p.n4) {
        vec4 r = abuf.v[i] * bbuf.v[i];
#if OUT_F16 == 1
        dbuf.v[i] = uvec2(packHalf2x16(r.xy), packHalf2x16(r.zw));
#else
        dbuf.v[i] = r;
#endif
    }
}
)";
    emit(out, "spv_mul_sig_f16", comp(mul_sig, "mul_sig_f16", {{"OUT_F16","1"}}));
    emit(out, "spv_mul_sig_f32", comp(mul_sig, "mul_sig_f32", {{"OUT_F16","0"}}));

    // 12. Q3_K 64x256 w512 DIR_B SWZ=2 (4 KB SLM, 4.043 ms / 33.7 TOPS, rel=7.27e-03, requires (N&15)==0!)
    const std::string q3k_dirb = R"(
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
layout(local_size_x = 512, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A16 { uint16_t w16[]; } a16;
layout(binding=1) readonly buffer BQ8 { uvec4 b128[]; } bq8;
layout(binding=1) readonly buffer BS  { float bs[]; } bscale_raw;
layout(binding=2) writeonly buffer D { float outd[]; } dst;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint bscale_off; } p;
const uint BM = 64u, BN = 256u, WM = 16u, WN = 32u, TM = 8u, TN = 16u, TK = 32u;
shared uint  buf_a_q[2][BM * 8u];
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
    uint wg = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint col_tiles = (p.N + BN - 1u) / BN;
    uint col_base, gm_base;
    if (col_tiles == 2u) {
        uint grp = wg >> 4u, loc = wg & 15u;
        col_base = (loc >> 3u) * BN; gm_base = (grp * 8u + (loc & 7u)) * BM;
    } else if (col_tiles == 4u) {
        uint grp = wg >> 4u, loc = wg & 15u;
        col_base = (loc >> 2u) * BN; gm_base = (grp * 4u + (loc & 3u)) * BM;
    } else {
        col_base = gl_WorkGroupID.x * BN; gm_base = gl_WorkGroupID.y * BM;
    }
    if (gm_base >= p.M || col_base >= p.N) return;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint wr = sg & 3u, wc = sg >> 2u;
    uint nb_k = p.K >> 8, k_u16 = p.K >> 4;
    float sums[32]; [[unroll]] for (uint i = 0u; i < 32u; ++i) sums[i] = 0.0;
    for (uint ib_k = 0u; ib_k < nb_k; ++ib_k) {
        coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> i_cm[4];
        [[unroll]] for (uint i = 0u; i < 4u; ++i) i_cm[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
        if (tid < BN) buf_b_d[tid] = bscale_raw.bs[p.bscale_off + min(col_base + tid, p.N - 1u) * nb_k + ib_k];
        if (tid < BM) buf_a_d[tid] = unpackHalf2x16(uint(a16.w16[((gm_base + tid) * nb_k + ib_k) * 55u + 54u])).x;
        load_a_q3(0u, gm_base, ib_k, 0u, tid, nb_k);
        barrier();
        for (uint sub = 0u; sub < 8u; ++sub) {
            uint cur = sub & 1u, nxt = cur ^ 1u;
            if (sub + 1u < 8u) load_a_q3(nxt, gm_base, ib_k, sub + 1u, tid, nb_k);
            [[unroll]] for (uint r = 0u; r < 2u; ++r) {
                coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca;
                coopMatLoad(ca, buf_a_q[cur], (wr*WM+r*TM)*8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
                [[unroll]] for (uint c = 0u; c < 2u; ++c) {
                    uint bc = col_base + wc * WN + c * TN;
                    coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb;
                    coopMatLoad(cb, bq8.b128, bc * k_u16 + (ib_k * 8u + sub) * 2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
                    i_cm[r*2u+c] = coopMatMulAdd(ca, cb, i_cm[r*2u+c]);
                }
            }
            if (sub < 7u) barrier();
        }
        [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
            float db = buf_b_d[wc*WN+c*TN+lane]; uint ti = r*2u+c;
            [[unroll]] for (uint e = 0u; e < 8u; ++e) sums[ti*8u+e] = fma(float(i_cm[ti][e])*buf_a_d[wr*WM+r*TM+e], db, sums[ti*8u+e]);
        }
        barrier();
    }
    [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
        uint col = col_base + wc*WN + c*TN + lane;
        if (col < p.N) { uint ti = r*2u+c; [[unroll]] for (uint e = 0u; e < 8u; ++e) dst.outd[col*p.M+gm_base+wr*WM+r*TM+e] = sums[ti*8u+e]; }
    }
}
)";
    emit(out, "spv_q3k_dirb_swz2", comp(q3k_dirb, "q3k_dirb_swz2", {}));

    // 13 & 14. Q4_K / Q5_K per-256 max_abs INT8 64x256 w512 DIR_B SWZ=2 (31.1-38.6 TOPS! requires (N&15)==0!)
    const std::string q45k_dirb = R"(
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
layout(local_size_x = 512, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=1) readonly buffer BQ8 { uvec4 b128[]; } bq8;
layout(binding=1) readonly buffer BS  { float bs[]; } bscale;
layout(binding=2) writeonly buffer D { float outd[]; } dst;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
const uint BM = 64u, BN = 256u, WM = 16u, WN = 32u, TM = 8u, TN = 16u, TK = 32u;
const uint BSZ = IS_Q5 == 1 ? 44u : 36u;
const uint QO_BASE = IS_Q5 == 1 ? 12u : 4u;
const float QMAX = IS_Q5 == 1 ? 31.0 : 15.0;
shared uint  buf_a_q[2][BM * 8u];
shared float buf_a_d[BM];
shared float buf_a_inv[BM];
shared float buf_a_dm[BM];
shared float buf_a_mm[BM];
shared uint  buf_sc0[BM];
shared uint  buf_sc1[BM];
shared uint  buf_sc2[BM];
shared float buf_b_d[BN];
void load_a(uint st, uint gm_base, uint ib_k, uint sub, uint tid, uint nb_k) {
    if (tid < 256u) {
        uint row = tid >> 2u, r = tid & 3u, n4 = sub >> 1u, b_nib = sub & 1u, sc_sh = (sub & 3u) * 8u;
        uint base = ((gm_base + row) * nb_k + ib_k) * BSZ;
        uint sc0 = buf_sc0[row], sc1 = buf_sc1[row], sc2 = buf_sc2[row];
        uint sc = (sub < 4u) ? ((sc0 >> sc_sh) & 63u) : (((sc2 >> sc_sh) & 15u) | (((sc0 >> (sc_sh + 6u)) & 3u) << 4));
        uint mb = (sub < 4u) ? ((sc1 >> sc_sh) & 63u) : (((sc2 >> (sc_sh + 4u)) & 15u) | (((sc1 >> (sc_sh + 6u)) & 3u) << 4));
        float inv_s = buf_a_inv[row];
        float d_s = (buf_a_dm[row] * float(sc)) * inv_s;
        float m_s = (-buf_a_mm[row] * float(mb)) * inv_s;
        uint qo = base + QO_BASE + n4 * 8u + r * 2u;
        uint q0 = (a32.w32[qo] >> (b_nib * 4u)) & 0x0F0F0F0Fu;
        uint q1 = (a32.w32[qo+1u] >> (b_nib * 4u)) & 0x0F0F0F0Fu;
#if IS_Q5 == 1
        uint ho = base + 4u + r * 2u;
        q0 |= ((a32.w32[ho] >> sub) & 0x01010101u) << 4;
        q1 |= ((a32.w32[ho+1u] >> sub) & 0x01010101u) << 4;
#endif
        vec4 v0 = fma(vec4(unpack8(q0)), vec4(d_s), vec4(m_s));
        vec4 v1 = fma(vec4(unpack8(q1)), vec4(d_s), vec4(m_s));
        ivec4 i0 = clamp(ivec4(roundEven(v0)), ivec4(-127), ivec4(127));
        ivec4 i1 = clamp(ivec4(roundEven(v1)), ivec4(-127), ivec4(127));
        buf_a_q[st][row*8u+r*2u+0u] = (uint(i0.x)&255u)|((uint(i0.y)&255u)<<8)|((uint(i0.z)&255u)<<16)|((uint(i0.w)&255u)<<24);
        buf_a_q[st][row*8u+r*2u+1u] = (uint(i1.x)&255u)|((uint(i1.y)&255u)<<8)|((uint(i1.z)&255u)<<16)|((uint(i1.w)&255u)<<24);
    }
}
void main() {
    uint tid = gl_LocalInvocationID.x;
    uint wg = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint col_tiles = (p.N + BN - 1u) / BN;
    uint col_base, gm_base;
    if (col_tiles == 2u) {
        uint grp = wg >> 4u, loc = wg & 15u;
        col_base = (loc >> 3u) * BN; gm_base = (grp * 8u + (loc & 7u)) * BM;
    } else if (col_tiles == 4u) {
        uint grp = wg >> 4u, loc = wg & 15u;
        col_base = (loc >> 2u) * BN; gm_base = (grp * 4u + (loc & 3u)) * BM;
    } else {
        col_base = gl_WorkGroupID.x * BN; gm_base = gl_WorkGroupID.y * BM;
    }
    if (gm_base >= p.M || col_base >= p.N) return;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint wr = sg & 3u, wc = sg >> 2u;
    uint nb_k = p.K >> 8, k_u16 = p.K >> 4;
    float sums[32]; [[unroll]] for (uint i = 0u; i < 32u; ++i) sums[i] = 0.0;
    for (uint ib_k = 0u; ib_k < nb_k; ++ib_k) {
        coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> i_cm[4];
        [[unroll]] for (uint i = 0u; i < 4u; ++i) i_cm[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
        if (tid < BM) {
            uint base = ((gm_base + tid) * nb_k + ib_k) * BSZ;
            vec2 dm = unpackHalf2x16(a32.w32[base]);
            uint sc0 = a32.w32[base+1u], sc1 = a32.w32[base+2u], sc2 = a32.w32[base+3u];
            buf_a_dm[tid] = dm.x; buf_a_mm[tid] = dm.y;
            buf_sc0[tid] = sc0; buf_sc1[tid] = sc1; buf_sc2[tid] = sc2;
            float am = 0.0;
            [[unroll]] for (uint s = 0u; s < 8u; ++s) {
                uint sh = (s & 3u) * 8u;
                uint sc = (s < 4u) ? ((sc0 >> sh) & 63u) : (((sc2 >> sh) & 15u) | (((sc0 >> (sh + 6u)) & 3u) << 4));
                uint mb = (s < 4u) ? ((sc1 >> sh) & 63u) : (((sc2 >> (sh + 4u)) & 15u) | (((sc1 >> (sh + 6u)) & 3u) << 4));
                float lo = -dm.y * float(mb);
                float hi = dm.x * float(sc) * QMAX + lo;
                am = max(am, max(abs(lo), abs(hi)));
            }
            float da = am / 127.0;
            buf_a_d[tid] = da; buf_a_inv[tid] = da > 0.0 ? (1.0 / da) : 0.0;
        }
        if (tid < BN) buf_b_d[tid] = bscale.bs[p.boff + min(col_base + tid, p.N - 1u) * nb_k + ib_k];
        barrier();
        load_a(0u, gm_base, ib_k, 0u, tid, nb_k);
        barrier();
        for (uint sub = 0u; sub < 8u; ++sub) {
            uint cur = sub & 1u, nxt = cur ^ 1u;
            if (sub + 1u < 8u) load_a(nxt, gm_base, ib_k, sub + 1u, tid, nb_k);
            [[unroll]] for (uint r = 0u; r < 2u; ++r) {
                coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca;
                coopMatLoad(ca, buf_a_q[cur], (wr*WM+r*TM)*8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
                [[unroll]] for (uint c = 0u; c < 2u; ++c) {
                    uint bc = col_base + wc * WN + c * TN;
                    coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb;
                    coopMatLoad(cb, bq8.b128, bc * k_u16 + (ib_k * 8u + sub) * 2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
                    i_cm[r*2u+c] = coopMatMulAdd(ca, cb, i_cm[r*2u+c]);
                }
            }
            if (sub < 7u) barrier();
        }
        [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
            float db = buf_b_d[wc*WN+c*TN+lane]; uint ti = r*2u+c;
            [[unroll]] for (uint e = 0u; e < 8u; ++e) sums[ti*8u+e] = fma(float(i_cm[ti][e])*buf_a_d[wr*WM+r*TM+e], db, sums[ti*8u+e]);
        }
        barrier();
    }
    [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
        uint col = col_base + wc*WN + c*TN + lane;
        if (col < p.N) { uint ti = r*2u+c; [[unroll]] for (uint e = 0u; e < 8u; ++e) dst.outd[col*p.M+gm_base+wr*WM+r*TM+e] = sums[ti*8u+e]; }
    }
}
)";
    emit(out, "spv_q4k_i8_dirb", comp(q45k_dirb, "q4k_i8_dirb", {{"IS_Q5","0"}}));
    emit(out, "spv_q5k_i8_dirb", comp(q45k_dirb, "q5k_i8_dirb", {{"IS_Q5","1"}}));

    // 15. MUL(attn_out, sig_tmp) -> q8_256 (for Q4_K / Q5_K attn_o INT8!)
    const std::string mul_sig_q8 = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=64, local_size_y=1, local_size_z=1) in;
layout(binding=0) readonly buffer A { vec4 x[]; } ab;
layout(binding=1) readonly buffer B { vec4 x[]; } bb;
layout(binding=2) writeonly buffer DstU { uint q[]; } dst_u;
layout(binding=2) writeonly buffer DstF { float d[]; } dst_f;
layout(push_constant) uniform PC { uint K; uint N; uint boff; uint pad; } p;
shared float smax[4];
void main() {
    uint blk = gl_WorkGroupID.x, col = gl_WorkGroupID.y, tid = gl_LocalInvocationID.x, sg = gl_SubgroupID;
    uint nb_k = p.K >> 8, idx4 = (col * p.K) / 4u + blk * 64u + tid;
    vec4 v = ab.x[idx4] * bb.x[idx4];
    vec4 av = abs(v);
    float m = subgroupMax(max(max(av.x, av.y), max(av.z, av.w)));
    if (gl_SubgroupInvocationID == 0u) smax[sg] = m;
    barrier();
    float d = max(max(smax[0], smax[1]), max(smax[2], smax[3])) / 127.0;
    float id = d > 0.0 ? (1.0 / d) : 0.0;
    ivec4 qv = clamp(ivec4(roundEven(v * id)), ivec4(-127), ivec4(127));
    dst_u.q[idx4] = (uint(qv.x)&255u)|((uint(qv.y)&255u)<<8)|((uint(qv.z)&255u)<<16)|((uint(qv.w)&255u)<<24);
    if (tid == 0u) dst_f.d[p.boff + col * nb_k + blk] = d;
}
)";
    emit(out, "spv_mul_sig_q8_256", comp(mul_sig_q8, "mul_sig_q8_256", {}));

    // 16 & 17 & 18. IQ3_S 64x256 w512 DIR_B SWZ=2 256t (>>2 per-256 int32 XMX! 4.274 ms / 31.8 TOPS COLD L3!)
    //   VARIANT 0: gate -> FP16 (binding 2 writeonly)
    //   VARIANT 1: up + SwiGLU(gate_fp16) -> in-place FP16 (binding 2 read+write)
    //   VARIANT 2: up + SwiGLU(gate_fp16) -> separate FP16 (binding 2 readonly gate, binding 4 writeonly dst)
    const std::string iq3s_256t = R"(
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
layout(local_size_x = 512, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A32 { uint w32[]; } ag32;
layout(binding=0) readonly buffer A16 { uint16_t w16[]; } ag16;
layout(binding=0) readonly buffer A8  { uint8_t w8[]; } ag8;
layout(binding=1) readonly buffer BQ8 { uvec4 b128[]; } bq8;
layout(binding=1) readonly buffer BS  { float bs[]; } bscale;
#if MODE == 1
layout(binding=2) buffer D_U32 { uvec2 outu[]; } du2;
#elif MODE == 2
layout(binding=2) readonly buffer G_U32 { uvec2 outu[]; } gu2;
layout(binding=4) writeonly buffer D_U32 { uvec2 outu[]; } du2;
#else
layout(binding=2) writeonly buffer D_U32 { uvec2 outu[]; } du2;
#endif
layout(binding=3) readonly buffer G { uint g[]; } grid_s;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
const uint BM = 64u, BN = 256u, WM = 16u, WN = 32u, TM = 8u, TN = 16u, TK = 32u;
shared uint  s_grid[512];
shared uint  buf_a[2][BM * 8u];
shared float buf_da[BM];
shared float buf_db[BN];
uint sg_sc4(uint idx, uint nib, int sc) {
    uint b = ((nib & 15u) * 0x00204081u) & 0x01010101u;
    uint gv = (s_grid[idx] ^ (b * 255u)) + b;
    ivec4 q = (ivec4(unpack8(int(gv))) * sc + 2) >> 2;
    return (uint(q.x)&255u)|((uint(q.y)&255u)<<8)|((uint(q.z)&255u)<<16)|((uint(q.w)&255u)<<24);
}
void load_a(uint st, uint gm_base, uint ib_k, uint sub, uint tid, uint nb_k) {
    if (tid < 256u) {
        uint row = tid >> 2u, r = tid & 3u, gm = gm_base + row;
        uint pair_j = row & 1u, m_pair = (gm & 127u) >> 1u;
        uint base = ((gm >> 7) * nb_k + ib_k) * 14080u + (m_pair / 4u) * 880u;
        uint ml = m_pair & 3u, stripe = sub * 4u + ml, ln = stripe * 4u + r;
        uint q = ag32.w32[base/4u+ln] >> (16u * pair_j);
        uint signs = uint(ag16.w16[base/2u+256u+ln]) >> (8u * pair_j);
        uint high = uint(ag16.w16[base/2u+384u+stripe]) >> (2u * r + 8u * pair_j);
        uint sc = uint(ag8.w8[base+832u+stripe]) >> (4u * pair_j);
        int sci = int(1u + 2u * (sc & 15u));
        buf_a[st][row*8u+2u*r+0u] = sg_sc4((q&255u)|((high&1u)<<8), signs, sci);
        buf_a[st][row*8u+2u*r+1u] = sg_sc4(((q>>8)&255u)|((high&2u)<<7), signs>>4, sci);
    }
}
void main() {
    uint tid = gl_LocalInvocationID.x;
    s_grid[tid] = grid_s.g[tid]; barrier();
    uint wg = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint col_tiles = (p.N + BN - 1u) / BN;
    uint col_base, gm_base;
    if (col_tiles == 2u) {
        uint grp = wg >> 4u, loc = wg & 15u;
        col_base = (loc >> 3u) * BN; gm_base = (grp * 8u + (loc & 7u)) * BM;
    } else if (col_tiles == 4u) {
        uint grp = wg >> 4u, loc = wg & 15u;
        col_base = (loc >> 2u) * BN; gm_base = (grp * 4u + (loc & 3u)) * BM;
    } else {
        col_base = gl_WorkGroupID.x * BN; gm_base = gl_WorkGroupID.y * BM;
    }
    if (gm_base >= p.M || col_base >= p.N) return;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint wr = sg & 3u, wc = sg >> 2u;
    uint nb_k = p.K >> 8, k_u16 = p.K >> 4;
    float sums[32]; [[unroll]] for (uint i = 0u; i < 32u; ++i) sums[i] = 0.0;
    for (uint ib_k = 0u; ib_k < nb_k; ++ib_k) {
        coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> i_cm[4];
        [[unroll]] for (uint i = 0u; i < 4u; ++i) i_cm[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
        if (tid < 32u) {
            uint gm = gm_base + 2u * tid;
            uint base = ((gm >> 7) * nb_k + ib_k) * 14080u + (((gm & 127u) >> 1) / 4u) * 880u;
            uint ml = ((gm & 127u) >> 1) & 3u; vec2 dg = unpackHalf2x16(ag32.w32[base/4u+216u+ml]);
            buf_da[2u*tid+0u] = dg.x * 4.0; buf_da[2u*tid+1u] = dg.y * 4.0;
        }
        if (tid < BN) buf_db[tid] = bscale.bs[p.boff + min(col_base + tid, p.N - 1u) * nb_k + ib_k];
        load_a(0u, gm_base, ib_k, 0u, tid, nb_k);
        barrier();
        for (uint sub = 0u; sub < 8u; ++sub) {
            uint cur = sub & 1u, nxt = cur ^ 1u;
            if (sub + 1u < 8u) load_a(nxt, gm_base, ib_k, sub + 1u, tid, nb_k);
            [[unroll]] for (uint r = 0u; r < 2u; ++r) {
                coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca;
                coopMatLoad(ca, buf_a[cur], (wr*WM+r*TM)*8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
                [[unroll]] for (uint c = 0u; c < 2u; ++c) {
                    uint bc = col_base + wc*WN + c*TN;
                    coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb;
                    coopMatLoad(cb, bq8.b128, bc * k_u16 + (ib_k*8u+sub)*2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
                    i_cm[r*2u+c] = coopMatMulAdd(ca, cb, i_cm[r*2u+c]);
                }
            }
            if (sub < 7u) barrier();
        }
        [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
            float db = buf_db[wc*WN+c*TN+lane]; uint ti = r*2u+c;
            [[unroll]] for (uint e = 0u; e < 8u; ++e) sums[ti*8u+e] = fma(float(i_cm[ti][e])*buf_da[wr*WM+r*TM+e], db, sums[ti*8u+e]);
        }
        barrier();
    }
    [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
        uint col = col_base + wc*WN + c*TN + lane;
        if (col < p.N) {
            uint ti = r*2u+c, base_o = col * p.M + gm_base + wr*WM + r*TM;
            float v[8];
#if MODE == 1
            uvec2 g0 = du2.outu[base_o/4u + 0u]; uvec2 g1 = du2.outu[base_o/4u + 1u];
            vec4 gv0 = vec4(unpackHalf2x16(g0.x), unpackHalf2x16(g0.y));
            vec4 gv1 = vec4(unpackHalf2x16(g1.x), unpackHalf2x16(g1.y));
            [[unroll]] for (uint e = 0u; e < 4u; ++e) { float g = gv0[e]; v[e] = (g / (1.0 + exp(-g))) * sums[ti*8u+e]; }
            [[unroll]] for (uint e = 0u; e < 4u; ++e) { float g = gv1[e]; v[e+4u] = (g / (1.0 + exp(-g))) * sums[ti*8u+e+4u]; }
#elif MODE == 2
            uvec2 g0 = gu2.outu[base_o/4u + 0u]; uvec2 g1 = gu2.outu[base_o/4u + 1u];
            vec4 gv0 = vec4(unpackHalf2x16(g0.x), unpackHalf2x16(g0.y));
            vec4 gv1 = vec4(unpackHalf2x16(g1.x), unpackHalf2x16(g1.y));
            [[unroll]] for (uint e = 0u; e < 4u; ++e) { float g = gv0[e]; v[e] = (g / (1.0 + exp(-g))) * sums[ti*8u+e]; }
            [[unroll]] for (uint e = 0u; e < 4u; ++e) { float g = gv1[e]; v[e+4u] = (g / (1.0 + exp(-g))) * sums[ti*8u+e+4u]; }
#else
            [[unroll]] for (uint e = 0u; e < 8u; ++e) v[e] = sums[ti*8u+e];
#endif
            du2.outu[base_o/4u + 0u] = uvec2(packHalf2x16(vec2(v[0],v[1])), packHalf2x16(vec2(v[2],v[3])));
            du2.outu[base_o/4u + 1u] = uvec2(packHalf2x16(vec2(v[4],v[5])), packHalf2x16(vec2(v[6],v[7])));
        }
    }
}
)";
    emit(out, "spv_iq3s_s_dirb_swz2",       comp(iq3s_256t, "iq3s_s_dirb_swz2",       {{"MODE","0"}}));
    emit(out, "spv_iq3s_up_swiglu_ip",      comp(iq3s_256t, "iq3s_up_swiglu_ip",      {{"MODE","1"}}));
    emit(out, "spv_iq3s_up_swiglu_sep",     comp(iq3s_256t, "iq3s_up_swiglu_sep",     {{"MODE","2"}}));

    // 19 & 20. RMS_NORM_MUL_ADD + RMS_NORM_MUL -> q8_256 (and standalone RMS_NORM_MUL -> q8_256) for IQ3_S >>2!
    const std::string rms_q8_256 = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
#if POST_ADD == 1
layout(binding=0) readonly  buffer X    { vec4 v[]; } xbuf;
layout(binding=1) readonly  buffer WP   { vec4 v[]; } wpbuf;
layout(binding=2) readonly  buffer RIN  { vec4 v[]; } rbuf;
layout(binding=3) readonly  buffer WPRE { vec4 v[]; } wpre;
layout(binding=4) writeonly buffer ROUT { vec4 v[]; } rout;
layout(binding=5) writeonly buffer QU   { uint q[]; } qout;
layout(binding=5) writeonly buffer QF   { float d[]; } dout;
#else
layout(binding=0) readonly  buffer X    { vec4 v[]; } xbuf;
layout(binding=1) readonly  buffer WPRE { vec4 v[]; } wpre;
layout(binding=2) writeonly buffer QU   { uint q[]; } qout;
layout(binding=2) writeonly buffer QF   { float d[]; } dout;
#endif
layout(push_constant) uniform PC { uint K; uint N; uint boff; float eps_post; float eps_pre; uint pad; } p;
shared vec4  s_x[1664];
shared float sh[16];
void main() {
    uint row = gl_WorkGroupID.x, tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint k4 = p.K >> 2u, base = row * k4, nb = p.K >> 8u;
    float s1 = 0.0;
    for (uint i = tid; i < k4; i += 256u) {
        vec4 xv = xbuf.v[base + i]; s_x[i] = xv; s1 += dot(xv, xv);
    }
    s1 = subgroupAdd(s1);
    if (tid < 16u) sh[tid] = 0.0;
    barrier();
    if (lane == 0u) sh[sg] = s1;
    barrier();
    float tot1 = 0.0; for (uint i = 0u; i < gl_NumSubgroups; ++i) tot1 += sh[i];
    float inv_pre;
#if POST_ADD == 1
    float inv_post = inversesqrt(tot1 / float(p.K) + p.eps_post);
    barrier();
    float s2 = 0.0;
    for (uint i = tid; i < k4; i += 256u) {
        vec4 yv = s_x[i] * inv_post * wpbuf.v[i] + rbuf.v[base + i];
        rout.v[base + i] = yv; s_x[i] = yv; s2 += dot(yv, yv);
    }
    s2 = subgroupAdd(s2);
    if (lane == 0u) sh[sg] = s2;
    barrier();
    float tot2 = 0.0; for (uint i = 0u; i < gl_NumSubgroups; ++i) tot2 += sh[i];
    inv_pre = inversesqrt(tot2 / float(p.K) + p.eps_pre);
#else
    inv_pre = inversesqrt(tot1 / float(p.K) + p.eps_pre);
#endif
    barrier();
    // Quantize 4 blocks of 256 elements per step (64 threads/block = 4 subgroups of 16!)
    uint b_off = tid >> 6u, l64 = tid & 63u, sg0 = sg & ~3u;
    for (uint b0 = 0u; b0 < nb; b0 += 4u) {
        uint b = b0 + b_off;
        bool valid = (b < nb);
        uint i = b * 64u + l64;
        vec4 zv = valid ? (s_x[i] * inv_pre * wpre.v[i]) : vec4(0.0);
        vec4 av = abs(zv);
        float m = subgroupMax(max(max(av.x, av.y), max(av.z, av.w)));
        if (lane == 0u) sh[sg] = m;
        barrier();
        if (valid) {
            float d = max(max(sh[sg0], sh[sg0+1u]), max(sh[sg0+2u], sh[sg0+3u])) / 127.0;
            float id = d > 0.0 ? (1.0 / d) : 0.0;
            ivec4 qv = clamp(ivec4(roundEven(zv * id)), ivec4(-127), ivec4(127));
            qout.q[base + i] = (uint(qv.x)&255u)|((uint(qv.y)&255u)<<8)|((uint(qv.z)&255u)<<16)|((uint(qv.w)&255u)<<24);
            if (l64 == 0u) dout.d[p.boff + row * nb + b] = d;
        }
        barrier();
    }
}
)";
    emit(out, "spv_rms_add_rms_q8_256", comp(rms_q8_256, "rms_add_rms_q8_256", {{"POST_ADD","1"}}));
    emit(out, "spv_rms_mul_q8_256",     comp(rms_q8_256, "rms_mul_q8_256",     {{"POST_ADD","0"}}));

    // 21 & 22. Q4_K / Q5_K attn_q + attn_gate + SIGMOID 128x256 w512 DIR_B (float16_t buf! 1.821 ms / 30.7 TOPS! lossless FP16!)
    const std::string q45_qg_dirb = R"(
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
layout(local_size_x = 512, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A32  { uint w32[]; } a32;
layout(binding=1) readonly buffer AU32 { uint w32[]; } au32;
layout(binding=2) readonly buffer B16  { float16_t v[]; } bf16;
layout(binding=3) writeonly buffer DQ  { float y[]; } dq32;
layout(binding=4) writeonly buffer DS  { float y[]; } ds32;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint pad; } p;
const uint BM = 128u, BN = 256u, WM = 32u, WN = 32u, TM = 8u, TN = 16u, TK = 16u, AP = 16u;
shared f16vec2 buf_a[BM * AP];
shared f16vec2 buf_ag[BM * AP];
void deq_row(uint which, uint row, uint gm_base, uint ib_k, uint sub, uint n4, uint b_nib, uint sc_sh, uint r, uint ao) {
    const uint BSZ = IS_Q5 == 1 ? 44u : 36u;
    const uint QO_BASE = IS_Q5 == 1 ? 12u : 4u;
    uint base = ((gm_base + row) * (p.K >> 8) + ib_k) * BSZ;
    uint w0  = (which == 0u) ? a32.w32[base]    : au32.w32[base];
    uint sc0 = (which == 0u) ? a32.w32[base+1u] : au32.w32[base+1u];
    uint sc1 = (which == 0u) ? a32.w32[base+2u] : au32.w32[base+2u];
    uint sc2 = (which == 0u) ? a32.w32[base+3u] : au32.w32[base+3u];
    vec2 dm = unpackHalf2x16(w0);
    uint sc = (sub < 4u) ? ((sc0 >> sc_sh) & 63u) : (((sc2 >> sc_sh) & 15u) | (((sc0 >> (sc_sh + 6u)) & 3u) << 4));
    uint mb = (sub < 4u) ? ((sc1 >> sc_sh) & 63u) : (((sc2 >> (sc_sh + 4u)) & 15u) | (((sc1 >> (sc_sh + 6u)) & 3u) << 4));
    float d = dm.x * float(sc), m = -dm.y * float(mb);
    uint qo = base + QO_BASE + n4 * 8u + r * 2u;
    uint q0 = (which == 0u) ? a32.w32[qo]    : au32.w32[qo];
    uint q1 = (which == 0u) ? a32.w32[qo+1u] : au32.w32[qo+1u];
    uvec4 u0 = unpack8((q0 >> (b_nib * 4u)) & 0x0F0F0F0Fu);
    uvec4 u1 = unpack8((q1 >> (b_nib * 4u)) & 0x0F0F0F0Fu);
#if IS_Q5 == 1
    uint ho = base + 4u + r * 2u;
    uint h0 = (which == 0u) ? a32.w32[ho]    : au32.w32[ho];
    uint h1 = (which == 0u) ? a32.w32[ho+1u] : au32.w32[ho+1u];
    u0 += (unpack8((h0 >> sub) & 0x01010101u) << 4);
    u1 += (unpack8((h1 >> sub) & 0x01010101u) << 4);
#endif
    vec4 v0 = fma(vec4(u0), vec4(d), vec4(m)), v1 = fma(vec4(u1), vec4(d), vec4(m));
    if (which == 0u) { buf_a[ao]=f16vec2(v0.xy); buf_a[ao+1u]=f16vec2(v0.zw); buf_a[ao+2u]=f16vec2(v1.xy); buf_a[ao+3u]=f16vec2(v1.zw); }
    else             { buf_ag[ao]=f16vec2(v0.xy); buf_ag[ao+1u]=f16vec2(v0.zw); buf_ag[ao+2u]=f16vec2(v1.xy); buf_ag[ao+3u]=f16vec2(v1.zw); }
}
void main() {
    uint tid = gl_LocalInvocationID.x, col_base = gl_WorkGroupID.x * BN, gm_base = gl_WorkGroupID.y * BM;
    uint sg = gl_SubgroupID, wr = sg & 3u, wc = sg >> 2u, nb = p.K >> 5;
    coopmat<float16_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> acc[8], accg[8];
    [[unroll]] for (uint i = 0u; i < 8u; ++i) {
        acc[i] = coopmat<float16_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(float16_t(0.0));
        accg[i] = coopmat<float16_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(float16_t(0.0));
    }
    for (uint kblk = 0u; kblk < nb; ++kblk) {
        uint ib_k = kblk >> 3u, sub = kblk & 7u, n4 = sub >> 1u, b_nib = sub & 1u, sc_sh = (sub & 3u) * 8u;
        uint row = tid >> 2u, r = tid & 3u, ao = row * AP + r * 4u;
        deq_row(0u, row, gm_base, ib_k, sub, n4, b_nib, sc_sh, r, ao);
        deq_row(1u, row, gm_base, ib_k, sub, n4, b_nib, sc_sh, r, ao);
        barrier();
        [[unroll]] for (uint ks = 0u; ks < 2u; ++ks) {
            coopmat<float16_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[2];
            [[unroll]] for (uint c = 0u; c < 2u; ++c)
                coopMatLoad(cb[c], bf16.v, (col_base + wc*WN + c*TN) * p.K + kblk * 32u + ks * 16u, p.K, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint rr = 0u; rr < 4u; ++rr) {
                coopmat<float16_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca, cag;
                coopMatLoad(ca,  buf_a,  (wr*WM+rr*TM)*AP + ks*8u, AP, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(cag, buf_ag, (wr*WM+rr*TM)*AP + ks*8u, AP, gl_CooperativeMatrixLayoutRowMajor);
                [[unroll]] for (uint c = 0u; c < 2u; ++c) {
                    acc[rr*2u+c]  = coopMatMulAdd(ca,  cb[c], acc[rr*2u+c]);
                    accg[rr*2u+c] = coopMatMulAdd(cag, cb[c], accg[rr*2u+c]);
                }
            }
        }
        barrier();
    }
    uint dr = gm_base + wr*WM, dc = col_base + wc*WN;
    [[unroll]] for (uint rr = 0u; rr < 4u; ++rr) for (uint c = 0u; c < 2u; ++c) {
        if (dc + c*TN + TN <= p.N) {
            coopmat<float, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> cf = coopmat<float, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(acc[rr*2u+c]);
            coopMatStore(cf, dq32.y, (dc+c*TN)*p.M+dr+rr*TM, p.M, gl_CooperativeMatrixLayoutColumnMajor);
            coopmat<float, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> cg;
            [[unroll]] for (uint e = 0u; e < 8u; ++e) { float v = float(accg[rr*2u+c][e]); cg[e] = 1.0 / (1.0 + exp(-v)); }
            coopMatStore(cg, ds32.y, (dc+c*TN)*p.M+dr+rr*TM, p.M, gl_CooperativeMatrixLayoutColumnMajor);
        } else if (dc + c*TN < p.N) {
            uint lane = gl_SubgroupInvocationID;
            uint col = dc + c*TN + lane;
            if (col < p.N) {
                uint base_o = col * p.M + dr + rr*TM;
                [[unroll]] for (uint e = 0u; e < 8u; ++e) {
                    dq32.y[base_o+e] = float(acc[rr*2u+c][e]);
                    float v = float(accg[rr*2u+c][e]);
                    ds32.y[base_o+e] = 1.0 / (1.0 + exp(-v));
                }
            }
        }
    }
}
)";
    emit(out, "spv_q4k_qg_dirb", comp(q45_qg_dirb, "q4k_qg_dirb", {{"IS_Q5","0"}}));
    emit(out, "spv_q5k_qg_dirb", comp(q45_qg_dirb, "q5k_qg_dirb", {{"IS_Q5","1"}}));

    // 23. Q3_K 64x256 w512 DIR_B SWZ=2 + pf=1 hoist (4.190 ms / 32.5 TOPS COLD L3!)
    const std::string q3k_dirb_pf1 = R"(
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
layout(local_size_x = 512, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A16 { uint16_t w16[]; } a16;
layout(binding=1) readonly buffer BQ8 { uvec4 b128[]; } bq8;
layout(binding=1) readonly buffer BS  { float bs[]; } bscale_raw;
layout(binding=2) writeonly buffer D { float outd[]; } dst;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint bscale_off; } p;
const uint BM = 64u, BN = 256u, WM = 16u, WN = 32u, TM = 8u, TN = 16u, TK = 32u;
shared uint  buf_a_q[2][BM * 8u];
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
    uint wg = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint col_tiles = (p.N + BN - 1u) / BN;
    uint col_base, gm_base;
    if (col_tiles == 2u) {
        uint grp = wg >> 4u, loc = wg & 15u;
        col_base = (loc >> 3u) * BN; gm_base = (grp * 8u + (loc & 7u)) * BM;
    } else if (col_tiles == 4u) {
        uint grp = wg >> 4u, loc = wg & 15u;
        col_base = (loc >> 2u) * BN; gm_base = (grp * 4u + (loc & 3u)) * BM;
    } else {
        col_base = gl_WorkGroupID.x * BN; gm_base = gl_WorkGroupID.y * BM;
    }
    if (gm_base >= p.M || col_base >= p.N) return;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint wr = sg & 3u, wc = sg >> 2u;
    uint nb_k = p.K >> 8, k_u16 = p.K >> 4;
    float sums[32]; [[unroll]] for (uint i = 0u; i < 32u; ++i) sums[i] = 0.0;
    for (uint ib_k = 0u; ib_k < nb_k; ++ib_k) {
        coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> i_cm[4];
        [[unroll]] for (uint i = 0u; i < 4u; ++i) i_cm[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
        if (tid < BN) buf_b_d[tid] = bscale_raw.bs[p.bscale_off + min(col_base + tid, p.N - 1u) * nb_k + ib_k];
        if (tid < BM) buf_a_d[tid] = unpackHalf2x16(uint(a16.w16[((gm_base + tid) * nb_k + ib_k) * 55u + 54u])).x;
        load_a_q3(0u, gm_base, ib_k, 0u, tid, nb_k);
        barrier();
        for (uint sub = 0u; sub < 8u; ++sub) {
            uint cur = sub & 1u, nxt = cur ^ 1u;
            if (sub + 1u < 8u) load_a_q3(nxt, gm_base, ib_k, sub + 1u, tid, nb_k);
            coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[2];
            [[unroll]] for (uint c = 0u; c < 2u; ++c)
                coopMatLoad(cb[c], bq8.b128, (col_base + wc * WN + c * TN) * k_u16 + (ib_k * 8u + sub) * 2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[2];
            [[unroll]] for (uint r = 0u; r < 2u; ++r)
                coopMatLoad(ca[r], buf_a_q[cur], (wr*WM+r*TM)*8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            [[unroll]] for (uint r = 0u; r < 2u; ++r) [[unroll]] for (uint c = 0u; c < 2u; ++c)
                i_cm[r*2u+c] = coopMatMulAdd(ca[r], cb[c], i_cm[r*2u+c]);
            if (sub < 7u) barrier();
        }
        [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
            float db = buf_b_d[wc*WN+c*TN+lane]; uint ti = r*2u+c;
            [[unroll]] for (uint e = 0u; e < 8u; ++e) sums[ti*8u+e] = fma(float(i_cm[ti][e])*buf_a_d[wr*WM+r*TM+e], db, sums[ti*8u+e]);
        }
        barrier();
    }
    [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
        uint col = col_base + wc*WN + c*TN + lane;
        if (col < p.N) { uint ti = r*2u+c; [[unroll]] for (uint e = 0u; e < 8u; ++e) dst.outd[col*p.M+gm_base+wr*WM+r*TM+e] = sums[ti*8u+e]; }
    }
}
)";
    emit(out, "spv_q3k_dirb_pf1", comp(q3k_dirb_pf1, "q3k_dirb_pf1", {}));

    // 24, 25, 26. IQ3_S >>2 BK=128 PP=1 (3.404 ms / 40.0 TOPS COLD L3!! -18.8% vs BK=32 4.190 ms!!)
    const std::string iq3s_bk128 = R"(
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
layout(local_size_x = 512, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A32 { uint w32[]; } ag32;
layout(binding=0) readonly buffer A16 { uint16_t w16[]; } ag16;
layout(binding=0) readonly buffer A8  { uint8_t w8[]; } ag8;
layout(binding=1) readonly buffer BQ8 { uvec4 b128[]; } bq8;
layout(binding=1) readonly buffer BS  { float bs[]; } bscale;
#if MODE == 1
layout(binding=2) buffer D_U32 { uvec2 outu[]; } du2;
#elif MODE == 2
layout(binding=2) readonly buffer G_U32 { uvec2 outu[]; } gu2;
layout(binding=4) writeonly buffer D_U32 { uvec2 outu[]; } du2;
#else
layout(binding=2) writeonly buffer D_U32 { uvec2 outu[]; } du2;
#endif
layout(binding=3) readonly buffer G { uint g[]; } grid_s;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
const uint BM = 64u, BN = 256u, WM = 16u, WN = 32u, TM = 8u, TN = 16u, TK = 32u;
shared uint  s_grid[512];
shared uint  buf_a[2][BM * 8u * 4u];
shared float buf_da[BM];
shared float buf_db[BN];
uint sg_sc4(uint idx, uint nib, int sc) {
    uint b = ((nib & 15u) * 0x00204081u) & 0x01010101u;
    uint gv = (s_grid[idx] ^ (b * 255u)) + b;
    ivec4 q = (ivec4(unpack8(int(gv))) * sc + 2) >> 2;
    return (uint(q.x)&255u)|((uint(q.y)&255u)<<8)|((uint(q.z)&255u)<<16)|((uint(q.w)&255u)<<24);
}
void load_sub_iq(uint st, uint gm_base, uint ib_k, uint s0, uint tid, uint nb_k) {
    for (uint off = tid; off < 1024u; off += 512u) {
        uint ss = off >> 8u, t = off & 255u, sub = s0 + ss;
        uint row = t >> 2u, r = t & 3u, gm = gm_base + row;
        uint pair_j = row & 1u, m_pair = (gm & 127u) >> 1u;
        uint base = ((gm >> 7) * nb_k + ib_k) * 14080u + (m_pair / 4u) * 880u;
        uint ml = m_pair & 3u, stripe = sub * 4u + ml, ln = stripe * 4u + r;
        uint q = ag32.w32[base/4u+ln] >> (16u * pair_j);
        uint signs = uint(ag16.w16[base/2u+256u+ln]) >> (8u * pair_j);
        uint high = uint(ag16.w16[base/2u+384u+stripe]) >> (2u * r + 8u * pair_j);
        uint sc = uint(ag8.w8[base+832u+stripe]) >> (4u * pair_j);
        int sci = int(1u + 2u * (sc & 15u));
        uint ao = (ss * BM + row) * 8u + 2u * r;
        buf_a[st][ao + 0u] = sg_sc4((q&255u)|((high&1u)<<8), signs, sci);
        buf_a[st][ao + 1u] = sg_sc4(((q>>8)&255u)|((high&2u)<<7), signs>>4, sci);
    }
}
void main() {
    uint tid = gl_LocalInvocationID.x;
    s_grid[tid] = grid_s.g[tid]; barrier();
    uint wg = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint col_tiles = (p.N + BN - 1u) / BN;
    uint col_base, gm_base;
    if (col_tiles == 2u) {
        uint grp = wg >> 4u, loc = wg & 15u;
        col_base = (loc >> 3u) * BN; gm_base = (grp * 8u + (loc & 7u)) * BM;
    } else if (col_tiles == 4u) {
        uint grp = wg >> 4u, loc = wg & 15u;
        col_base = (loc >> 2u) * BN; gm_base = (grp * 4u + (loc & 3u)) * BM;
    } else {
        col_base = gl_WorkGroupID.x * BN; gm_base = gl_WorkGroupID.y * BM;
    }
    if (gm_base >= p.M || col_base >= p.N) return;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint wr = sg & 3u, wc = sg >> 2u;
    uint nb_k = p.K >> 8, k_u16 = p.K >> 4;
    float sums[32]; [[unroll]] for (uint i = 0u; i < 32u; ++i) sums[i] = 0.0;
    for (uint ib_k = 0u; ib_k < nb_k; ++ib_k) {
        coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> i_cm[4];
        [[unroll]] for (uint i = 0u; i < 4u; ++i) i_cm[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
        if (tid < 32u) {
            uint gm = gm_base + 2u * tid;
            uint base = ((gm >> 7) * nb_k + ib_k) * 14080u + (((gm & 127u) >> 1) / 4u) * 880u;
            uint ml = ((gm & 127u) >> 1) & 3u; vec2 dg = unpackHalf2x16(ag32.w32[base/4u+216u+ml]);
            buf_da[2u*tid+0u] = dg.x * 4.0; buf_da[2u*tid+1u] = dg.y * 4.0;
        }
        if (tid < BN) buf_db[tid] = bscale.bs[p.boff + min(col_base + tid, p.N - 1u) * nb_k + ib_k];
        load_sub_iq(0u, gm_base, ib_k, 0u, tid, nb_k);
        barrier();
        for (uint g = 0u; g < 2u; ++g) {
            uint cur = g, nxt = g ^ 1u, s0 = g * 4u;
            if (g == 0u) load_sub_iq(nxt, gm_base, ib_k, 4u, tid, nb_k);
            [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
                [[unroll]] for (uint r = 0u; r < 2u; ++r) {
                    coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca;
                    coopMatLoad(ca, buf_a[cur], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
                    [[unroll]] for (uint c = 0u; c < 2u; ++c) {
                        uint bc = col_base + wc*WN + c*TN;
                        coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb;
                        coopMatLoad(cb, bq8.b128, bc * k_u16 + (ib_k*8u+s0+ss)*2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
                        i_cm[r*2u+c] = coopMatMulAdd(ca, cb, i_cm[r*2u+c]);
                    }
                }
            }
            if (g == 0u) barrier();
        }
        [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
            float db = buf_db[wc*WN+c*TN+lane]; uint ti = r*2u+c;
            [[unroll]] for (uint e = 0u; e < 8u; ++e) sums[ti*8u+e] = fma(float(i_cm[ti][e])*buf_da[wr*WM+r*TM+e], db, sums[ti*8u+e]);
        }
        barrier();
    }
    [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
        uint col = col_base + wc*WN + c*TN + lane;
        if (col < p.N) {
            uint ti = r*2u+c, base_o = col * p.M + gm_base + wr*WM + r*TM;
            float v[8];
#if MODE == 1
            uvec2 g0 = du2.outu[base_o/4u + 0u]; uvec2 g1 = du2.outu[base_o/4u + 1u];
            vec4 gv0 = vec4(unpackHalf2x16(g0.x), unpackHalf2x16(g0.y));
            vec4 gv1 = vec4(unpackHalf2x16(g1.x), unpackHalf2x16(g1.y));
            [[unroll]] for (uint e = 0u; e < 4u; ++e) { float g = gv0[e]; v[e] = (g / (1.0 + exp(-g))) * sums[ti*8u+e]; }
            [[unroll]] for (uint e = 0u; e < 4u; ++e) { float g = gv1[e]; v[e+4u] = (g / (1.0 + exp(-g))) * sums[ti*8u+e+4u]; }
#elif MODE == 2
            uvec2 g0 = gu2.outu[base_o/4u + 0u]; uvec2 g1 = gu2.outu[base_o/4u + 1u];
            vec4 gv0 = vec4(unpackHalf2x16(g0.x), unpackHalf2x16(g0.y));
            vec4 gv1 = vec4(unpackHalf2x16(g1.x), unpackHalf2x16(g1.y));
            [[unroll]] for (uint e = 0u; e < 4u; ++e) { float g = gv0[e]; v[e] = (g / (1.0 + exp(-g))) * sums[ti*8u+e]; }
            [[unroll]] for (uint e = 0u; e < 4u; ++e) { float g = gv1[e]; v[e+4u] = (g / (1.0 + exp(-g))) * sums[ti*8u+e+4u]; }
#else
            [[unroll]] for (uint e = 0u; e < 8u; ++e) v[e] = sums[ti*8u+e];
#endif
            du2.outu[base_o/4u + 0u] = uvec2(packHalf2x16(vec2(v[0],v[1])), packHalf2x16(vec2(v[2],v[3])));
            du2.outu[base_o/4u + 1u] = uvec2(packHalf2x16(vec2(v[4],v[5])), packHalf2x16(vec2(v[6],v[7])));
        }
    }
}
)";
    emit(out, "spv_iq3s_bk128_gate",       comp(iq3s_bk128, "iq3s_bk128_gate",       {{"MODE","0"}}));
    emit(out, "spv_iq3s_bk128_up_ip",      comp(iq3s_bk128, "iq3s_bk128_up_ip",      {{"MODE","1"}}));
    emit(out, "spv_iq3s_bk128_up_sep",     comp(iq3s_bk128, "iq3s_bk128_up_sep",     {{"MODE","2"}}));

    // 27 & 28. Q4_K / Q5_K per-256 INT8 BK=128 PP=1 (4.350 ms / 31.3 TOPS COLD L3! 2 barriers/ib_k!)
    const std::string q45k_bk128 = R"(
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
layout(local_size_x = 512, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=1) readonly buffer BQ8 { uvec4 b128[]; } bq8;
layout(binding=1) readonly buffer BS  { float bs[]; } bscale;
layout(binding=2) writeonly buffer D { float outd[]; } dst;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
const uint BM = 64u, BN = 256u, WM = 16u, WN = 32u, TM = 8u, TN = 16u, TK = 32u;
const uint BSZ = IS_Q5 == 1 ? 44u : 36u;
const uint QO_BASE = IS_Q5 == 1 ? 12u : 4u;
const float QMAX = IS_Q5 == 1 ? 31.0 : 15.0;
shared uint  buf_a_q[2][BM * 8u * 4u];
shared float buf_a_d[BM], buf_a_inv[BM], buf_a_dm[BM], buf_a_mm[BM];
shared uint  buf_sc0[BM], buf_sc1[BM], buf_sc2[BM];
shared float buf_b_d[BN];
void load_half(uint st, uint gm_base, uint ib_k, uint s0, uint tid, uint nb_k) {
    for (uint off = tid; off < 1024u; off += 512u) {
        uint ss = off >> 8u, t = off & 255u, sub = s0 + ss;
        uint row = t >> 2u, r = t & 3u, n4 = sub >> 1u, b_nib = sub & 1u, sc_sh = (sub & 3u) * 8u;
        uint base = ((gm_base + row) * nb_k + ib_k) * BSZ;
        uint sc0 = buf_sc0[row], sc1 = buf_sc1[row], sc2 = buf_sc2[row];
        uint sc = (sub < 4u) ? ((sc0 >> sc_sh) & 63u) : (((sc2 >> sc_sh) & 15u) | (((sc0 >> (sc_sh + 6u)) & 3u) << 4));
        uint mb = (sub < 4u) ? ((sc1 >> sc_sh) & 63u) : (((sc2 >> (sc_sh + 4u)) & 15u) | (((sc1 >> (sc_sh + 6u)) & 3u) << 4));
        float inv_s = buf_a_inv[row], d_s = (buf_a_dm[row]*float(sc))*inv_s, m_s = (-buf_a_mm[row]*float(mb))*inv_s;
        uint qo = base + QO_BASE + n4 * 8u + r * 2u;
        uint q0 = (a32.w32[qo] >> (b_nib * 4u)) & 0x0F0F0F0Fu;
        uint q1 = (a32.w32[qo+1u] >> (b_nib * 4u)) & 0x0F0F0F0Fu;
#if IS_Q5 == 1
        uint ho = base + 4u + r * 2u;
        q0 |= ((a32.w32[ho] >> sub) & 0x01010101u) << 4;
        q1 |= ((a32.w32[ho+1u] >> sub) & 0x01010101u) << 4;
#endif
        ivec4 i0 = clamp(ivec4(roundEven(fma(vec4(unpack8(q0)), vec4(d_s), vec4(m_s)))), ivec4(-127), ivec4(127));
        ivec4 i1 = clamp(ivec4(roundEven(fma(vec4(unpack8(q1)), vec4(d_s), vec4(m_s)))), ivec4(-127), ivec4(127));
        uint ao = (ss * BM + row) * 8u + r * 2u;
        buf_a_q[st][ao+0u] = (uint(i0.x)&255u)|((uint(i0.y)&255u)<<8)|((uint(i0.z)&255u)<<16)|((uint(i0.w)&255u)<<24);
        buf_a_q[st][ao+1u] = (uint(i1.x)&255u)|((uint(i1.y)&255u)<<8)|((uint(i1.z)&255u)<<16)|((uint(i1.w)&255u)<<24);
    }
}
void main() {
    uint tid = gl_LocalInvocationID.x;
    uint wg = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint col_tiles = (p.N + BN - 1u) / BN;
    uint col_base, gm_base;
    if (col_tiles == 2u) {
        uint grp = wg >> 4u, loc = wg & 15u;
        col_base = (loc >> 3u) * BN; gm_base = (grp * 8u + (loc & 7u)) * BM;
    } else if (col_tiles == 4u) {
        uint grp = wg >> 4u, loc = wg & 15u;
        col_base = (loc >> 2u) * BN; gm_base = (grp * 4u + (loc & 3u)) * BM;
    } else {
        col_base = gl_WorkGroupID.x * BN; gm_base = gl_WorkGroupID.y * BM;
    }
    if (gm_base >= p.M || col_base >= p.N) return;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint wr = sg & 3u, wc = sg >> 2u;
    uint nb_k = p.K >> 8, k_u16 = p.K >> 4;
    float sums[32]; [[unroll]] for (uint i = 0u; i < 32u; ++i) sums[i] = 0.0;
    for (uint ib_k = 0u; ib_k < nb_k; ++ib_k) {
        if (tid < BM) {
            uint base = ((gm_base + tid) * nb_k + ib_k) * BSZ;
            vec2 dm = unpackHalf2x16(a32.w32[base]);
            uint sc0 = a32.w32[base+1u], sc1 = a32.w32[base+2u], sc2 = a32.w32[base+3u];
            buf_a_dm[tid] = dm.x; buf_a_mm[tid] = dm.y; buf_sc0[tid] = sc0; buf_sc1[tid] = sc1; buf_sc2[tid] = sc2;
            float am = 0.0;
            [[unroll]] for (uint s = 0u; s < 8u; ++s) {
                uint sh = (s & 3u) * 8u;
                uint sc = (s < 4u) ? ((sc0 >> sh) & 63u) : (((sc2 >> sh) & 15u) | (((sc0 >> (sh + 6u)) & 3u) << 4));
                uint mb = (s < 4u) ? ((sc1 >> sh) & 63u) : (((sc2 >> (sh + 4u)) & 15u) | (((sc1 >> (sh + 6u)) & 3u) << 4));
                float lo = -dm.y * float(mb); am = max(am, max(abs(lo), abs(dm.x * float(sc) * QMAX + lo)));
            }
            float da = am / 127.0; buf_a_d[tid] = da; buf_a_inv[tid] = da > 0.0 ? (1.0 / da) : 0.0;
        }
        if (tid < BN) buf_b_d[tid] = bscale.bs[p.boff + min(col_base + tid, p.N - 1u) * nb_k + ib_k];
        barrier();
        load_half(0u, gm_base, ib_k, 0u, tid, nb_k);
        barrier();
        coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> i_cm[4];
        [[unroll]] for (uint i = 0u; i < 4u; ++i) i_cm[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
        load_half(1u, gm_base, ib_k, 4u, tid, nb_k);
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            [[unroll]] for (uint r = 0u; r < 2u; ++r) {
                coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca;
                coopMatLoad(ca, buf_a_q[0], (ss*BM+wr*WM+r*TM)*8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
                [[unroll]] for (uint c = 0u; c < 2u; ++c) {
                    coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb;
                    coopMatLoad(cb, bq8.b128, (col_base+wc*WN+c*TN)*k_u16+(ib_k*8u+ss)*2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
                    i_cm[r*2u+c] = coopMatMulAdd(ca, cb, i_cm[r*2u+c]);
                }
            }
        }
        barrier();
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            [[unroll]] for (uint r = 0u; r < 2u; ++r) {
                coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca;
                coopMatLoad(ca, buf_a_q[1], (ss*BM+wr*WM+r*TM)*8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
                [[unroll]] for (uint c = 0u; c < 2u; ++c) {
                    coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb;
                    coopMatLoad(cb, bq8.b128, (col_base+wc*WN+c*TN)*k_u16+(ib_k*8u+4u+ss)*2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
                    i_cm[r*2u+c] = coopMatMulAdd(ca, cb, i_cm[r*2u+c]);
                }
            }
        }
        [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
            float db = buf_b_d[wc*WN+c*TN+lane]; uint ti = r*2u+c;
            [[unroll]] for (uint e = 0u; e < 8u; ++e) sums[ti*8u+e] = fma(float(i_cm[ti][e])*buf_a_d[wr*WM+r*TM+e], db, sums[ti*8u+e]);
        }
        barrier();
    }
    [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
        uint col = col_base + wc*WN + c*TN + lane;
        if (col < p.N) { uint ti = r*2u+c; [[unroll]] for (uint e = 0u; e < 8u; ++e) dst.outd[col*p.M+gm_base+wr*WM+r*TM+e] = sums[ti*8u+e]; }
    }
}
)";
    emit(out, "spv_q4k_bk128", comp(q45k_bk128, "q4k_bk128", {{"IS_Q5","0"}}));
    emit(out, "spv_q5k_bk128", comp(q45k_bk128, "q5k_bk128", {{"IS_Q5","1"}}));

    // 29. Q3_K BK=128 PP=1 (2 barriers/ib_k, 16KB SLM)
    const std::string q3k_bk128 = R"(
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
layout(local_size_x = 512, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A16 { uint16_t w16[]; } a16;
layout(binding=1) readonly buffer BQ8 { uvec4 b128[]; } bq8;
layout(binding=1) readonly buffer BS  { float bs[]; } bscale_raw;
layout(binding=2) writeonly buffer D { float outd[]; } dst;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint bscale_off; } p;
const uint BM = 64u, BN = 256u, WM = 16u, WN = 32u, TM = 8u, TN = 16u, TK = 32u;
shared uint  buf_a_q[2][BM * 8u * 4u];
shared float buf_a_d[BM];
shared float buf_b_d[BN];
void load_sub_q3(uint st, uint gm_base, uint ib_k, uint s0, uint tid, uint nb_k) {
    for (uint off = tid; off < 1024u; off += 512u) {
        uint ss = off >> 8u, t = off & 255u, sub = s0 + ss;
        uint row = t >> 2u, r = t & 3u, g = sub >> 2, j = sub & 3u;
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
        ivec4 sv0 = clamp(ivec4(unpack8(int(v0))) * sc, ivec4(-127), ivec4(127));
        ivec4 sv1 = clamp(ivec4(unpack8(int(v1))) * sc, ivec4(-127), ivec4(127));
        uint ao = (ss * BM + row) * 8u + r * 2u;
        buf_a_q[st][ao + 0u] = (uint(sv0.x)&255u)|((uint(sv0.y)&255u)<<8)|((uint(sv0.z)&255u)<<16)|((uint(sv0.w)&255u)<<24);
        buf_a_q[st][ao + 1u] = (uint(sv1.x)&255u)|((uint(sv1.y)&255u)<<8)|((uint(sv1.z)&255u)<<16)|((uint(sv1.w)&255u)<<24);
    }
}
void main() {
    uint tid = gl_LocalInvocationID.x;
    uint wg = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint col_tiles = (p.N + BN - 1u) / BN;
    uint col_base, gm_base;
    if (col_tiles == 2u) {
        uint grp = wg >> 4u, loc = wg & 15u;
        col_base = (loc >> 3u) * BN; gm_base = (grp * 8u + (loc & 7u)) * BM;
    } else if (col_tiles == 4u) {
        uint grp = wg >> 4u, loc = wg & 15u;
        col_base = (loc >> 2u) * BN; gm_base = (grp * 4u + (loc & 3u)) * BM;
    } else {
        col_base = gl_WorkGroupID.x * BN; gm_base = gl_WorkGroupID.y * BM;
    }
    if (gm_base >= p.M || col_base >= p.N) return;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint wr = sg & 3u, wc = sg >> 2u;
    uint nb_k = p.K >> 8, k_u16 = p.K >> 4;
    float sums[32]; [[unroll]] for (uint i = 0u; i < 32u; ++i) sums[i] = 0.0;
    for (uint ib_k = 0u; ib_k < nb_k; ++ib_k) {
        coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> i_cm[4];
        [[unroll]] for (uint i = 0u; i < 4u; ++i) i_cm[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
        if (tid < BN) buf_b_d[tid] = bscale_raw.bs[p.bscale_off + min(col_base + tid, p.N - 1u) * nb_k + ib_k];
        if (tid < BM) buf_a_d[tid] = unpackHalf2x16(uint(a16.w16[((gm_base + tid) * nb_k + ib_k) * 55u + 54u])).x;
        load_sub_q3(0u, gm_base, ib_k, 0u, tid, nb_k);
        barrier();
        for (uint g = 0u; g < 2u; ++g) {
            uint cur = g, nxt = g ^ 1u, s0 = g * 4u;
            if (g == 0u) load_sub_q3(nxt, gm_base, ib_k, 4u, tid, nb_k);
            [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
                [[unroll]] for (uint r = 0u; r < 2u; ++r) {
                    coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca;
                    coopMatLoad(ca, buf_a_q[cur], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
                    [[unroll]] for (uint c = 0u; c < 2u; ++c) {
                        coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb;
                        coopMatLoad(cb, bq8.b128, (col_base + wc * WN + c * TN) * k_u16 + (ib_k * 8u + s0 + ss) * 2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
                        i_cm[r*2u+c] = coopMatMulAdd(ca, cb, i_cm[r*2u+c]);
                    }
                }
            }
            if (g == 0u) barrier();
        }
        [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
            float db = buf_b_d[wc*WN+c*TN+lane]; uint ti = r*2u+c;
            [[unroll]] for (uint e = 0u; e < 8u; ++e) sums[ti*8u+e] = fma(float(i_cm[ti][e])*buf_a_d[wr*WM+r*TM+e], db, sums[ti*8u+e]);
        }
        barrier();
    }
    [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
        uint col = col_base + wc*WN + c*TN + lane;
        if (col < p.N) { uint ti = r*2u+c; [[unroll]] for (uint e = 0u; e < 8u; ++e) dst.outd[col*p.M+gm_base+wr*WM+r*TM+e] = sums[ti*8u+e]; }
    }
}
)";
    emit(out, "spv_q3k_bk128", comp(q3k_bk128, "q3k_bk128", {}));

    // 30, 31, 32. V3.9.8 IQ3_S >>2 pair_j-fused BK=128 PP=1 2-bar ovlp + pf1 (3.167 ms / 43.0 TOPS COLD L3, diff=0!)
    const std::string iq3s_pair_bk128 = R"(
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
layout(local_size_x = 512, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A32 { uint w32[]; } ag32;
layout(binding=0) readonly buffer A16 { uint16_t w16[]; } ag16;
layout(binding=0) readonly buffer A8  { uint8_t w8[]; } ag8;
layout(binding=1) readonly buffer BQ8 { uvec4 b128[]; } bq8;
layout(binding=1) readonly buffer BS  { float bs[]; } bscale;
#if MODE == 1
layout(binding=2) buffer D_U32 { uvec2 outu[]; } du2;
#elif MODE == 2
layout(binding=2) readonly buffer G_U32 { uvec2 outu[]; } gu2;
layout(binding=4) writeonly buffer D_U32 { uvec2 outu[]; } du2;
#else
layout(binding=2) writeonly buffer D_U32 { uvec2 outu[]; } du2;
#endif
layout(binding=3) readonly buffer G { uint g[]; } grid_s;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
const uint BM = 64u, BN = 256u, WM = 16u, WN = 32u, TM = 8u, TN = 16u, TK = 32u;
shared uint  s_grid[512];
shared uint  buf_a[2][BM * 8u * 4u];
shared float buf_da[2][BM];
shared float buf_db[2][BN];
uint sg_sc4(uint idx, uint nib, int sc) {
    uint b = ((nib & 15u) * 0x00204081u) & 0x01010101u;
    uint gv = (s_grid[idx] ^ (b * 255u)) + b;
    ivec4 q = (ivec4(unpack8(int(gv))) * sc + 2) >> 2;
    return (uint(q.x)&255u)|((uint(q.y)&255u)<<8)|((uint(q.z)&255u)<<16)|((uint(q.w)&255u)<<24);
}
void load_pair4(uint st, uint gm_base, uint ib_k, uint s0, uint tid, uint nb_k) {
    uint ss = tid >> 7u, t = tid & 127u, sub = s0 + ss;
    uint mp_loc = t >> 2u, r = t & 3u, row0 = mp_loc * 2u, gm = gm_base + row0;
    uint m_pair = (gm & 127u) >> 1u;
    uint base = ((gm >> 7) * nb_k + ib_k) * 14080u + (m_pair / 4u) * 880u;
    uint ml = m_pair & 3u, stripe = sub * 4u + ml, ln = stripe * 4u + r;
    uint q32 = ag32.w32[base/4u+ln];
    uint sg16 = uint(ag16.w16[base/2u+256u+ln]);
    uint hi16 = uint(ag16.w16[base/2u+384u+stripe]) >> (2u * r);
    uint sc8 = uint(ag8.w8[base+832u+stripe]);
    int sci0 = int(1u + 2u * (sc8 & 15u)), sci1 = int(1u + 2u * ((sc8 >> 4u) & 15u));
    uint ao0 = (ss * BM + row0) * 8u + 2u * r, ao1 = ao0 + 8u;
    buf_a[st][ao0 + 0u] = sg_sc4((q32&255u)|((hi16&1u)<<8), sg16, sci0);
    buf_a[st][ao0 + 1u] = sg_sc4(((q32>>8)&255u)|((hi16&2u)<<7), sg16>>4, sci0);
    uint q1 = q32 >> 16u, sg1 = sg16 >> 8u, hi1 = hi16 >> 8u;
    buf_a[st][ao1 + 0u] = sg_sc4((q1&255u)|((hi1&1u)<<8), sg1, sci1);
    buf_a[st][ao1 + 1u] = sg_sc4(((q1>>8)&255u)|((hi1&2u)<<7), sg1>>4, sci1);
}
void load_d(uint st, uint gm_base, uint ib_k, uint col_base, uint tid, uint nb_k) {
    if (tid < 32u) {
        uint gm = gm_base + 2u * tid;
        uint base = ((gm >> 7) * nb_k + ib_k) * 14080u + (((gm & 127u) >> 1) / 4u) * 880u;
        uint ml = ((gm & 127u) >> 1) & 3u; vec2 dg = unpackHalf2x16(ag32.w32[base/4u+216u+ml]);
        buf_da[st][2u*tid+0u] = dg.x * 4.0; buf_da[st][2u*tid+1u] = dg.y * 4.0;
    }
    if (tid < BN) buf_db[st][tid] = bscale.bs[p.boff + min(col_base + tid, p.N - 1u) * nb_k + ib_k];
}
void main() {
    uint tid = gl_LocalInvocationID.x;
    s_grid[tid] = grid_s.g[tid]; barrier();
    uint wg = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint col_tiles = (p.N + BN - 1u) / BN;
    uint col_base, gm_base;
    if (col_tiles == 2u) {
        uint grp = wg >> 4u, loc = wg & 15u;
        col_base = (loc >> 3u) * BN; gm_base = (grp * 8u + (loc & 7u)) * BM;
    } else if (col_tiles == 4u) {
        uint grp = wg >> 4u, loc = wg & 15u;
        col_base = (loc >> 2u) * BN; gm_base = (grp * 4u + (loc & 3u)) * BM;
    } else {
        col_base = gl_WorkGroupID.x * BN; gm_base = gl_WorkGroupID.y * BM;
    }
    if (gm_base >= p.M || col_base >= p.N) return;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint wr = sg & 3u, wc = sg >> 2u;
    uint nb_k = p.K >> 8, k_u16 = p.K >> 4;
    float sums[32]; [[unroll]] for (uint i = 0u; i < 32u; ++i) sums[i] = 0.0;
    load_d(0u, gm_base, 0u, col_base, tid, nb_k);
    load_pair4(0u, gm_base, 0u, 0u, tid, nb_k);
    barrier();
    for (uint ib_k = 0u; ib_k < nb_k; ++ib_k) {
        uint dc = ib_k & 1u, dn = dc ^ 1u;
        coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> i_cm[4];
        [[unroll]] for (uint i = 0u; i < 4u; ++i) i_cm[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
        load_pair4(1u, gm_base, ib_k, 4u, tid, nb_k);
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[2];
            [[unroll]] for (uint c = 0u; c < 2u; ++c)
                coopMatLoad(cb[c], bq8.b128, (col_base + wc*WN + c*TN) * k_u16 + (ib_k*8u+ss)*2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[2];
            [[unroll]] for (uint r = 0u; r < 2u; ++r)
                coopMatLoad(ca[r], buf_a[0], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            [[unroll]] for (uint r = 0u; r < 2u; ++r) [[unroll]] for (uint c = 0u; c < 2u; ++c)
                i_cm[r*2u+c] = coopMatMulAdd(ca[r], cb[c], i_cm[r*2u+c]);
        }
        barrier();
        if (ib_k + 1u < nb_k) {
            load_d(dn, gm_base, ib_k + 1u, col_base, tid, nb_k);
            load_pair4(0u, gm_base, ib_k + 1u, 0u, tid, nb_k);
        }
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[2];
            [[unroll]] for (uint c = 0u; c < 2u; ++c)
                coopMatLoad(cb[c], bq8.b128, (col_base + wc*WN + c*TN) * k_u16 + (ib_k*8u+4u+ss)*2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[2];
            [[unroll]] for (uint r = 0u; r < 2u; ++r)
                coopMatLoad(ca[r], buf_a[1], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            [[unroll]] for (uint r = 0u; r < 2u; ++r) [[unroll]] for (uint c = 0u; c < 2u; ++c)
                i_cm[r*2u+c] = coopMatMulAdd(ca[r], cb[c], i_cm[r*2u+c]);
        }
        [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
            float db = buf_db[dc][wc*WN+c*TN+lane]; uint ti = r*2u+c;
            [[unroll]] for (uint e = 0u; e < 8u; ++e) sums[ti*8u+e] = fma(float(i_cm[ti][e])*buf_da[dc][wr*WM+r*TM+e], db, sums[ti*8u+e]);
        }
        if (ib_k + 1u < nb_k) barrier();
    }
    [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
        uint col = col_base + wc*WN + c*TN + lane;
        if (col < p.N) {
            uint ti = r*2u+c, base_o = col * p.M + gm_base + wr*WM + r*TM;
            float v[8];
#if MODE == 1
            uvec2 g0 = du2.outu[base_o/4u + 0u]; uvec2 g1 = du2.outu[base_o/4u + 1u];
            vec4 gv0 = vec4(unpackHalf2x16(g0.x), unpackHalf2x16(g0.y));
            vec4 gv1 = vec4(unpackHalf2x16(g1.x), unpackHalf2x16(g1.y));
            [[unroll]] for (uint e = 0u; e < 4u; ++e) { float g = gv0[e]; v[e] = (g / (1.0 + exp(-g))) * sums[ti*8u+e]; }
            [[unroll]] for (uint e = 0u; e < 4u; ++e) { float g = gv1[e]; v[e+4u] = (g / (1.0 + exp(-g))) * sums[ti*8u+e+4u]; }
#elif MODE == 2
            uvec2 g0 = gu2.outu[base_o/4u + 0u]; uvec2 g1 = gu2.outu[base_o/4u + 1u];
            vec4 gv0 = vec4(unpackHalf2x16(g0.x), unpackHalf2x16(g0.y));
            vec4 gv1 = vec4(unpackHalf2x16(g1.x), unpackHalf2x16(g1.y));
            [[unroll]] for (uint e = 0u; e < 4u; ++e) { float g = gv0[e]; v[e] = (g / (1.0 + exp(-g))) * sums[ti*8u+e]; }
            [[unroll]] for (uint e = 0u; e < 4u; ++e) { float g = gv1[e]; v[e+4u] = (g / (1.0 + exp(-g))) * sums[ti*8u+e+4u]; }
#else
            [[unroll]] for (uint e = 0u; e < 8u; ++e) v[e] = sums[ti*8u+e];
#endif
            du2.outu[base_o/4u + 0u] = uvec2(packHalf2x16(vec2(v[0],v[1])), packHalf2x16(vec2(v[2],v[3])));
            du2.outu[base_o/4u + 1u] = uvec2(packHalf2x16(vec2(v[4],v[5])), packHalf2x16(vec2(v[6],v[7])));
        }
    }
}
)";
    emit(out, "spv_iq3s_pair_bk128_gate",   comp(iq3s_pair_bk128, "iq3s_pair_bk128_gate",   {{"MODE","0"}}));
    emit(out, "spv_iq3s_pair_bk128_up_ip",  comp(iq3s_pair_bk128, "iq3s_pair_bk128_up_ip",  {{"MODE","1"}}));
    emit(out, "spv_iq3s_pair_bk128_up_sep", comp(iq3s_pair_bk128, "iq3s_pair_bk128_up_sep", {{"MODE","2"}}));

    // 33. V3.9.8 Q3_K j2-fused BK=128 PP=1 (3.759 ms / 36.2 TOPS COLD L3, diff=0!)
    const std::string q3k_j2_bk128 = R"(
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
layout(local_size_x = 512, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A16 { uint16_t w16[]; } a16;
layout(binding=1) readonly buffer BQ8 { uvec4 b128[]; } bq8;
layout(binding=1) readonly buffer BS  { float bs[]; } bscale_raw;
layout(binding=2) writeonly buffer D { float outd[]; } dst;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint bscale_off; } p;
const uint BM = 64u, BN = 256u, WM = 16u, WN = 32u, TM = 8u, TN = 16u, TK = 32u;
shared uint  buf_a_q[2][BM * 8u * 4u];
shared float buf_a_d[BM];
shared float buf_b_d[BN];
void store_q3(uint st, uint ss, uint row, uint r, uint q0, uint q1, uint h0, uint h1, uint g, uint j, uint b16) {
    uint sub = g * 4u + j, qs_sh = j * 2u, hm_b = j + g * 4u;
    uint v0 = ((q0 >> qs_sh) & 0x03030303u) | (((h0 >> hm_b) & 0x01010101u) << 2);
    uint v1 = ((q1 >> qs_sh) & 0x03030303u) | (((h1 >> hm_b) & 0x01010101u) << 2);
    v0 = ((v0 | 0x80808080u) - 0x04040404u) ^ 0x80808080u;
    v1 = ((v1 | 0x80808080u) - 0x04040404u) ^ 0x80808080u;
    uint is = sub * 2u + (r >> 1);
    uint lo = (uint(a16.w16[b16 + 48u + ((is & 7u) >> 1)]) >> (4u * (is >> 3) + 8u * (is & 1u))) & 15u;
    uint hi = (uint(a16.w16[b16 + 48u + ((8u + (is & 3u)) >> 1)]) >> (2u * (is >> 2) + 8u * (is & 1u))) & 3u;
    int sc = int(lo | (hi << 4)) - 32;
    ivec4 sv0 = clamp(ivec4(unpack8(int(v0))) * sc, ivec4(-127), ivec4(127));
    ivec4 sv1 = clamp(ivec4(unpack8(int(v1))) * sc, ivec4(-127), ivec4(127));
    uint ao = (ss * BM + row) * 8u + r * 2u;
    buf_a_q[st][ao + 0u] = (uint(sv0.x)&255u)|((uint(sv0.y)&255u)<<8)|((uint(sv0.z)&255u)<<16)|((uint(sv0.w)&255u)<<24);
    buf_a_q[st][ao + 1u] = (uint(sv1.x)&255u)|((uint(sv1.y)&255u)<<8)|((uint(sv1.z)&255u)<<16)|((uint(sv1.w)&255u)<<24);
}
void load_j2(uint st, uint gm_base, uint ib_k, uint g, uint tid, uint nb_k) {
    uint jpair = tid >> 8u, t = tid & 255u, row = t >> 2u, r = t & 3u, j0 = jpair * 2u;
    uint b16 = ((gm_base + row) * nb_k + ib_k) * 55u;
    uint qo = b16 + 16u + g * 16u + r * 4u, ho = b16 + r * 4u;
    uint q0 = uint(a16.w16[qo]) | (uint(a16.w16[qo+1u]) << 16);
    uint q1 = uint(a16.w16[qo+2u]) | (uint(a16.w16[qo+3u]) << 16);
    uint h0 = uint(a16.w16[ho]) | (uint(a16.w16[ho+1u]) << 16);
    uint h1 = uint(a16.w16[ho+2u]) | (uint(a16.w16[ho+3u]) << 16);
    store_q3(st, j0 + 0u, row, r, q0, q1, h0, h1, g, j0 + 0u, b16);
    store_q3(st, j0 + 1u, row, r, q0, q1, h0, h1, g, j0 + 1u, b16);
}
void main() {
    uint tid = gl_LocalInvocationID.x;
    uint wg = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint col_tiles = (p.N + BN - 1u) / BN;
    uint col_base, gm_base;
    if (col_tiles == 2u) {
        uint grp = wg >> 4u, loc = wg & 15u;
        col_base = (loc >> 3u) * BN; gm_base = (grp * 8u + (loc & 7u)) * BM;
    } else if (col_tiles == 4u) {
        uint grp = wg >> 4u, loc = wg & 15u;
        col_base = (loc >> 2u) * BN; gm_base = (grp * 4u + (loc & 3u)) * BM;
    } else {
        col_base = gl_WorkGroupID.x * BN; gm_base = gl_WorkGroupID.y * BM;
    }
    if (gm_base >= p.M || col_base >= p.N) return;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint wr = sg & 3u, wc = sg >> 2u;
    uint nb_k = p.K >> 8, k_u16 = p.K >> 4;
    float sums[32]; [[unroll]] for (uint i = 0u; i < 32u; ++i) sums[i] = 0.0;
    for (uint ib_k = 0u; ib_k < nb_k; ++ib_k) {
        coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> i_cm[4];
        [[unroll]] for (uint i = 0u; i < 4u; ++i) i_cm[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
        if (tid < BN) buf_b_d[tid] = bscale_raw.bs[p.bscale_off + min(col_base + tid, p.N - 1u) * nb_k + ib_k];
        if (tid < BM) buf_a_d[tid] = unpackHalf2x16(uint(a16.w16[((gm_base + tid) * nb_k + ib_k) * 55u + 54u])).x;
        load_j2(0u, gm_base, ib_k, 0u, tid, nb_k);
        barrier();
        for (uint g = 0u; g < 2u; ++g) {
            uint cur = g, nxt = g ^ 1u, s0 = g * 4u;
            if (g == 0u) load_j2(nxt, gm_base, ib_k, 1u, tid, nb_k);
            [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
                [[unroll]] for (uint r = 0u; r < 2u; ++r) {
                    coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca;
                    coopMatLoad(ca, buf_a_q[cur], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
                    [[unroll]] for (uint c = 0u; c < 2u; ++c) {
                        coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb;
                        coopMatLoad(cb, bq8.b128, (col_base + wc * WN + c * TN) * k_u16 + (ib_k * 8u + s0 + ss) * 2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
                        i_cm[r*2u+c] = coopMatMulAdd(ca, cb, i_cm[r*2u+c]);
                    }
                }
            }
            if (g == 0u) barrier();
        }
        [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
            float db = buf_b_d[wc*WN+c*TN+lane]; uint ti = r*2u+c;
            [[unroll]] for (uint e = 0u; e < 8u; ++e) sums[ti*8u+e] = fma(float(i_cm[ti][e])*buf_a_d[wr*WM+r*TM+e], db, sums[ti*8u+e]);
        }
        barrier();
    }
    [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
        uint col = col_base + wc*WN + c*TN + lane;
        if (col < p.N) { uint ti = r*2u+c; [[unroll]] for (uint e = 0u; e < 8u; ++e) dst.outd[col*p.M+gm_base+wr*WM+r*TM+e] = sums[ti*8u+e]; }
    }
}
)";
    emit(out, "spv_q3k_j2_bk128", comp(q3k_j2_bk128, "q3k_j2_bk128", {}));

    // 34 & 35. V3.9.8 Q4_K / Q5_K b_nib-fused BK=128 PP=1 2-bar ovlp + pf1 (3.650 ms / 37.3 TOPS COLD L3, diff=0!)
    const std::string q45k_nib_bk128 = R"(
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
layout(local_size_x = 512, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=1) readonly buffer BQ8 { uvec4 b128[]; } bq8;
layout(binding=1) readonly buffer BS  { float bs[]; } bscale;
layout(binding=2) writeonly buffer D { float outd[]; } dst;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
const uint BM = 64u, BN = 256u, WM = 16u, WN = 32u, TM = 8u, TN = 16u, TK = 32u;
const uint BSZ = IS_Q5 == 1 ? 44u : 36u;
const uint QO_BASE = IS_Q5 == 1 ? 12u : 4u;
const float QMAX = IS_Q5 == 1 ? 31.0 : 15.0;
shared uint  buf_a_q[2][BM * 8u * 4u];
shared float buf_a_d[2][BM];
shared float buf_b_d[2][BN];
float calc_da(vec2 dm, uint sc0, uint sc1, uint sc2) {
    float am = 0.0;
    [[unroll]] for (uint s = 0u; s < 8u; ++s) {
        uint sh = (s & 3u) * 8u;
        uint sc = (s < 4u) ? ((sc0 >> sh) & 63u) : (((sc2 >> sh) & 15u) | (((sc0 >> (sh + 6u)) & 3u) << 4));
        uint mb = (s < 4u) ? ((sc1 >> sh) & 63u) : (((sc2 >> (sh + 4u)) & 15u) | (((sc1 >> (sh + 6u)) & 3u) << 4));
        float lo = -dm.y * float(mb); am = max(am, max(abs(lo), abs(dm.x * float(sc) * QMAX + lo)));
    }
    return am / 127.0;
}
void load_half_fused(uint st, uint gm_base, uint ib_k, uint n4_0, uint tid, uint nb_k, uint st_d) {
    uint n4_loc = tid >> 8u, t = tid & 255u, row = t >> 2u, r = t & 3u, n4 = n4_0 + n4_loc;
    uint base = ((gm_base + row) * nb_k + ib_k) * BSZ;
    vec2 dm = unpackHalf2x16(a32.w32[base]);
    uint sc0 = a32.w32[base+1u], sc1 = a32.w32[base+2u], sc2 = a32.w32[base+3u];
    float da = calc_da(dm, sc0, sc1, sc2), inv_s = da > 0.0 ? (1.0 / da) : 0.0;
    if (n4_0 == 0u && n4_loc == 0u && r == 0u) buf_a_d[st_d][row] = da;
    uint q0_raw = a32.w32[base + QO_BASE + n4 * 8u + r * 2u];
    uint q1_raw = a32.w32[base + QO_BASE + n4 * 8u + r * 2u + 1u];
#if IS_Q5 == 1
    uint h0_raw = a32.w32[base + 4u + r * 2u];
    uint h1_raw = a32.w32[base + 4u + r * 2u + 1u];
#endif
    [[unroll]] for (uint b_nib = 0u; b_nib < 2u; ++b_nib) {
        uint sub = n4 * 2u + b_nib, sh = (sub & 3u) * 8u;
        uint sc = (sub < 4u) ? ((sc0 >> sh) & 63u) : (((sc2 >> sh) & 15u) | (((sc0 >> (sh + 6u)) & 3u) << 4));
        uint mb = (sub < 4u) ? ((sc1 >> sh) & 63u) : (((sc2 >> (sh + 4u)) & 15u) | (((sc1 >> (sh + 6u)) & 3u) << 4));
        float d_s = (dm.x * float(sc)) * inv_s, m_s = (-dm.y * float(mb)) * inv_s;
        uint q0 = (q0_raw >> (b_nib * 4u)) & 0x0F0F0F0Fu, q1 = (q1_raw >> (b_nib * 4u)) & 0x0F0F0F0Fu;
#if IS_Q5 == 1
        q0 |= ((h0_raw >> sub) & 0x01010101u) << 4;
        q1 |= ((h1_raw >> sub) & 0x01010101u) << 4;
#endif
        ivec4 i0 = clamp(ivec4(roundEven(fma(vec4(unpack8(q0)), vec4(d_s), vec4(m_s)))), ivec4(-127), ivec4(127));
        ivec4 i1 = clamp(ivec4(roundEven(fma(vec4(unpack8(q1)), vec4(d_s), vec4(m_s)))), ivec4(-127), ivec4(127));
        uint ao = ((n4_loc * 2u + b_nib) * BM + row) * 8u + r * 2u;
        buf_a_q[st][ao+0u] = (uint(i0.x)&255u)|((uint(i0.y)&255u)<<8)|((uint(i0.z)&255u)<<16)|((uint(i0.w)&255u)<<24);
        buf_a_q[st][ao+1u] = (uint(i1.x)&255u)|((uint(i1.y)&255u)<<8)|((uint(i1.z)&255u)<<16)|((uint(i1.w)&255u)<<24);
    }
}
void main() {
    uint tid = gl_LocalInvocationID.x;
    uint wg = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint col_tiles = (p.N + BN - 1u) / BN;
    uint col_base, gm_base;
    if (col_tiles == 2u) {
        uint grp = wg >> 4u, loc = wg & 15u;
        col_base = (loc >> 3u) * BN; gm_base = (grp * 8u + (loc & 7u)) * BM;
    } else if (col_tiles == 4u) {
        uint grp = wg >> 4u, loc = wg & 15u;
        col_base = (loc >> 2u) * BN; gm_base = (grp * 4u + (loc & 3u)) * BM;
    } else {
        col_base = gl_WorkGroupID.x * BN; gm_base = gl_WorkGroupID.y * BM;
    }
    if (gm_base >= p.M || col_base >= p.N) return;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint wr = sg & 3u, wc = sg >> 2u;
    uint nb_k = p.K >> 8, k_u16 = p.K >> 4;
    float sums[32]; [[unroll]] for (uint i = 0u; i < 32u; ++i) sums[i] = 0.0;
    if (tid < BN) buf_b_d[0][tid] = bscale.bs[p.boff + min(col_base+tid, p.N-1u)*nb_k];
    load_half_fused(0u, gm_base, 0u, 0u, tid, nb_k, 0u);
    barrier();
    for (uint ib_k = 0u; ib_k < nb_k; ++ib_k) {
        uint dc = ib_k & 1u, dn = dc ^ 1u;
        coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> i_cm[4];
        [[unroll]] for (uint i = 0u; i < 4u; ++i) i_cm[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
        load_half_fused(1u, gm_base, ib_k, 2u, tid, nb_k, dc);
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[2];
            [[unroll]] for (uint c = 0u; c < 2u; ++c)
                coopMatLoad(cb[c], bq8.b128, (col_base+wc*WN+c*TN)*k_u16+(ib_k*8u+ss)*2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[2];
            [[unroll]] for (uint r = 0u; r < 2u; ++r)
                coopMatLoad(ca[r], buf_a_q[0], (ss*BM+wr*WM+r*TM)*8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            [[unroll]] for (uint r = 0u; r < 2u; ++r) [[unroll]] for (uint c = 0u; c < 2u; ++c)
                i_cm[r*2u+c] = coopMatMulAdd(ca[r], cb[c], i_cm[r*2u+c]);
        }
        barrier();
        if (ib_k + 1u < nb_k) {
            if (tid < BN) buf_b_d[dn][tid] = bscale.bs[p.boff + min(col_base+tid, p.N-1u)*nb_k + ib_k + 1u];
            load_half_fused(0u, gm_base, ib_k + 1u, 0u, tid, nb_k, dn);
        }
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[2];
            [[unroll]] for (uint c = 0u; c < 2u; ++c)
                coopMatLoad(cb[c], bq8.b128, (col_base+wc*WN+c*TN)*k_u16+(ib_k*8u+4u+ss)*2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[2];
            [[unroll]] for (uint r = 0u; r < 2u; ++r)
                coopMatLoad(ca[r], buf_a_q[1], (ss*BM+wr*WM+r*TM)*8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            [[unroll]] for (uint r = 0u; r < 2u; ++r) [[unroll]] for (uint c = 0u; c < 2u; ++c)
                i_cm[r*2u+c] = coopMatMulAdd(ca[r], cb[c], i_cm[r*2u+c]);
        }
        [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
            float db = buf_b_d[dc][wc*WN+c*TN+lane]; uint ti = r*2u+c;
            [[unroll]] for (uint e = 0u; e < 8u; ++e) sums[ti*8u+e] = fma(float(i_cm[ti][e])*buf_a_d[dc][wr*WM+r*TM+e], db, sums[ti*8u+e]);
        }
        if (ib_k + 1u < nb_k) barrier();
    }
    [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
        uint col = col_base + wc*WN + c*TN + lane;
        if (col < p.N) { uint ti = r*2u+c; [[unroll]] for (uint e = 0u; e < 8u; ++e) dst.outd[col*p.M+gm_base+wr*WM+r*TM+e] = sums[ti*8u+e]; }
    }
}
)";
    emit(out, "spv_q4k_nib_bk128", comp(q45k_nib_bk128, "q4k_nib_bk128", {{"IS_Q5","0"}}));
    emit(out, "spv_q5k_nib_bk128", comp(q45k_nib_bk128, "q5k_nib_bk128", {{"IS_Q5","1"}}));

    // 36 & 37. V3.9.8 Q4_K / Q5_K attn_q+g+SIG 64x256 w512 FP16 BK=64 DIR_B PP=1 (1.852 ms / 30.1 TFLOPS, lossless!)
    const std::string q45_qg_64_dirb_pp1 = R"(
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
layout(local_size_x = 512, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A32  { uint w32[]; } a32;
layout(binding=1) readonly buffer AU32 { uint w32[]; } au32;
layout(binding=2) readonly buffer B16  { float16_t v[]; } bf16;
layout(binding=3) writeonly buffer DQ  { float y[]; } dq32;
layout(binding=4) writeonly buffer DS  { float y[]; } ds32;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint pad; } p;
const uint BM = 64u, BN = 256u, WM = 16u, WN = 32u, TM = 8u, TN = 16u, TK = 16u, AP = 32u;
const uint BSZ = IS_Q5 == 1 ? 44u : 36u;
const uint QO_BASE = IS_Q5 == 1 ? 12u : 4u;
shared f16vec2 buf_a[2][BM * AP];
shared f16vec2 buf_ag[2][BM * AP];
void load_pair_b(uint st, uint gm_base, uint kb, uint tid, uint nb_k) {
    uint which = tid >> 8u, t = tid & 255u, row = t >> 2u, r = t & 3u;
    uint ib_k = kb >> 2u, n4 = kb & 3u;
    uint base = ((gm_base + row) * nb_k + ib_k) * BSZ;
    uint w0  = (which == 0u) ? a32.w32[base]    : au32.w32[base];
    uint sc0 = (which == 0u) ? a32.w32[base+1u] : au32.w32[base+1u];
    uint sc1 = (which == 0u) ? a32.w32[base+2u] : au32.w32[base+2u];
    uint sc2 = (which == 0u) ? a32.w32[base+3u] : au32.w32[base+3u];
    vec2 dm = unpackHalf2x16(w0);
    uint qo = base + QO_BASE + n4 * 8u + r * 2u;
    uint q0_raw = (which == 0u) ? a32.w32[qo]    : au32.w32[qo];
    uint q1_raw = (which == 0u) ? a32.w32[qo+1u] : au32.w32[qo+1u];
#if IS_Q5 == 1
    uint ho = base + 4u + r * 2u;
    uint h0_raw = (which == 0u) ? a32.w32[ho]    : au32.w32[ho];
    uint h1_raw = (which == 0u) ? a32.w32[ho+1u] : au32.w32[ho+1u];
#endif
    [[unroll]] for (uint b_nib = 0u; b_nib < 2u; ++b_nib) {
        uint sub = n4 * 2u + b_nib, sh = (sub & 3u) * 8u;
        uint sc = (sub < 4u) ? ((sc0 >> sh) & 63u) : (((sc2 >> sh) & 15u) | (((sc0 >> (sh + 6u)) & 3u) << 4));
        uint mb = (sub < 4u) ? ((sc1 >> sh) & 63u) : (((sc2 >> (sh + 4u)) & 15u) | (((sc1 >> (sh + 6u)) & 3u) << 4));
        float d = dm.x * float(sc), m = -dm.y * float(mb);
        uvec4 u0 = unpack8((q0_raw >> (b_nib * 4u)) & 0x0F0F0F0Fu);
        uvec4 u1 = unpack8((q1_raw >> (b_nib * 4u)) & 0x0F0F0F0Fu);
#if IS_Q5 == 1
        u0 += (unpack8((h0_raw >> sub) & 0x01010101u) << 4);
        u1 += (unpack8((h1_raw >> sub) & 0x01010101u) << 4);
#endif
        vec4 v0 = fma(vec4(u0), vec4(d), vec4(m)), v1 = fma(vec4(u1), vec4(d), vec4(m));
        uint ao = row * AP + r * 4u + b_nib * 16u;
        if (which == 0u) {
            buf_a[st][ao+0u]=f16vec2(v0.xy); buf_a[st][ao+1u]=f16vec2(v0.zw); buf_a[st][ao+2u]=f16vec2(v1.xy); buf_a[st][ao+3u]=f16vec2(v1.zw);
        } else {
            buf_ag[st][ao+0u]=f16vec2(v0.xy); buf_ag[st][ao+1u]=f16vec2(v0.zw); buf_ag[st][ao+2u]=f16vec2(v1.xy); buf_ag[st][ao+3u]=f16vec2(v1.zw);
        }
    }
}
void main() {
    uint tid = gl_LocalInvocationID.x, col_base = gl_WorkGroupID.x * BN, gm_base = gl_WorkGroupID.y * BM;
    uint sg = gl_SubgroupID, wr = sg & 3u, wc = sg >> 2u, nb4 = p.K >> 6, nb_k = p.K >> 8;
    coopmat<float16_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> acc[4], accg[4];
    [[unroll]] for (uint i = 0u; i < 4u; ++i) {
        acc[i] = coopmat<float16_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(float16_t(0.0));
        accg[i] = coopmat<float16_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(float16_t(0.0));
    }
    load_pair_b(0u, gm_base, 0u, tid, nb_k); barrier();
    for (uint kb = 0u; kb < nb4; ++kb) {
        uint cur = kb & 1u, nxt = cur ^ 1u;
        if (kb + 1u < nb4) load_pair_b(nxt, gm_base, kb + 1u, tid, nb_k);
        [[unroll]] for (uint ks = 0u; ks < 4u; ++ks) {
            coopmat<float16_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[2];
            [[unroll]] for (uint c = 0u; c < 2u; ++c)
                coopMatLoad(cb[c], bf16.v, (col_base + wc*WN + c*TN) * p.K + kb * 64u + ks * 16u, p.K, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint rr = 0u; rr < 2u; ++rr) {
                coopmat<float16_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca, cag;
                coopMatLoad(ca,  buf_a[cur],  (wr*WM+rr*TM)*AP + ks*8u, AP, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(cag, buf_ag[cur], (wr*WM+rr*TM)*AP + ks*8u, AP, gl_CooperativeMatrixLayoutRowMajor);
                [[unroll]] for (uint c = 0u; c < 2u; ++c) {
                    acc[rr*2u+c]  = coopMatMulAdd(ca,  cb[c], acc[rr*2u+c]);
                    accg[rr*2u+c] = coopMatMulAdd(cag, cb[c], accg[rr*2u+c]);
                }
            }
        }
        if (kb + 1u < nb4) barrier();
    }
    uint dr = gm_base + wr*WM, dc = col_base + wc*WN;
    [[unroll]] for (uint rr = 0u; rr < 2u; ++rr) for (uint c = 0u; c < 2u; ++c) {
        if (dc + c*TN + TN <= p.N) {
            coopmat<float, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> cf = coopmat<float, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(acc[rr*2u+c]);
            coopMatStore(cf, dq32.y, (dc+c*TN)*p.M+dr+rr*TM, p.M, gl_CooperativeMatrixLayoutColumnMajor);
            coopmat<float, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> cg;
            [[unroll]] for (uint e = 0u; e < 8u; ++e) { float v = float(accg[rr*2u+c][e]); cg[e] = 1.0 / (1.0 + exp(-v)); }
            coopMatStore(cg, ds32.y, (dc+c*TN)*p.M+dr+rr*TM, p.M, gl_CooperativeMatrixLayoutColumnMajor);
        } else if (dc + c*TN < p.N) {
            uint lane = gl_SubgroupInvocationID, col = dc + c*TN + lane;
            if (col < p.N) {
                uint base_o = col * p.M + dr + rr*TM;
                [[unroll]] for (uint e = 0u; e < 8u; ++e) {
                    dq32.y[base_o+e] = float(acc[rr*2u+c][e]);
                    float v = float(accg[rr*2u+c][e]);
                    ds32.y[base_o+e] = 1.0 / (1.0 + exp(-v));
                }
            }
        }
    }
}
)";
    emit(out, "spv_q4k_qg_64_dirb_pp1", comp(q45_qg_64_dirb_pp1, "q4k_qg_64_dirb_pp1", {{"IS_Q5","0"}}));
    emit(out, "spv_q5k_qg_64_dirb_pp1", comp(q45_qg_64_dirb_pp1, "q5k_qg_64_dirb_pp1", {{"IS_Q5","1"}}));

    std::fclose(out);
    std::printf("Wrote v39_spv.h\n");
    return 0;
}
