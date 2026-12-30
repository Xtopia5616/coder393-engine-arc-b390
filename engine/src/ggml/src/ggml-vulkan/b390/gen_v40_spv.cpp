// Generate v40_spv.h containing ALL verified B390 V4.0 shaders:
//   Prefill 64x512 w1024 single-dequant (all diff=0.000e+00 in xmx_lab_v40 / v40b!):
//     - spv_iq3s_64x512_gate / _up_ip / _up_sep  (pf1, 48.0-48.2 TOPS cold L3!)
//     - spv_q3k_64x512_a32                       (aligned u32, 39.2-39.5 TOPS cold L3!)
//     - spv_q4k_64x512 / spv_q5k_64x512          (42.6 TOPS ffn_dn, 45.6 TOPS attn_o, 39.1 TOPS attn_q!)
//     - spv_q4k_g_sig_64x512 / spv_q5k_g_sig_64x512 (INT8 gate + SIG -> FP16 sig_tmp!)
//     - spv_q4k_qg_64_dirb_pp1_s16 / spv_q5k_qg_64_dirb_pp1_s16 (lossless FP16 Q+G -> FP16 sig_tmp!)
//     - spv_q8_kv_i8_32x512                      (fused Q8_0 K+V INT8, 0.180 ms vs 0.272 ms!)
//     - spv_mul_sig16_q8_256 / spv_mul_sig16_f16 (FP16 sig_tmp consumers!)
//     - spv_rms_add_rms_f16_q8_256 / spv_rms_mul_f16_q8_256 (dual FP16 + q8_256 for lossless QG + INT8 K+V!)
//   Flash Attention FA_I8 two-stage Q4_0 (1.312-1.350 ms @ SWA 2560 vs 1.875 ms, 4.035 ms @ 6.6K vs 4.578 ms!):
//     - spv_kv_q4_to_i8_bc64 / spv_fa_i8_d1_bc64_w256_clor
//     - spv_kv_q4_to_i8_bc32 / spv_fa_i8_d1_bc32_w128_sp8
//   Decode & Draft N=7 near-100%-DRAM-peak (all rel <= 2.23e-07!):
//     - spv_q2k_u32_n7_w32_r4 (84.6 GB/s gu) / spv_q2k_u32_n7_w64_r4 (84.4 GB/s dn)
//     - spv_q4k_n7_w64_r2 (100.3 GB/s attn_q) / spv_q4k_n7_w64_r4 (106.7 GB/s ffn_dn)
//     - spv_q5k_n7_w64_r2 (100.3 GB/s attn_q)
//     - spv_q6k_n7_w32_r4 (107.5 GB/s output.weight!)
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

static const char *HDR = R"(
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
)";

static const char *DHDR = R"(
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
)";

int main() {
    FILE *out = std::fopen("v40_spv.h", "w");
    if (!out) return 2;
    std::fprintf(out, "#pragma once\n#include <cstdint>\n");

    // 1-3. IQ3_S >>2 64x512 BK=128 PP=1 w1024 pf1 (gate, up_ip, up_sep) -> 48.2 TOPS!
    const std::string iq3s_64x512 = std::string(HDR) + R"(
layout(local_size_x = 1024, local_size_y = 1, local_size_z = 1) in;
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
const uint BM = 64u, BN = 512u, WM = 16u, WN = 32u, TM = 8u, TN = 16u, TK = 32u;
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
void load_iq_half(uint st, uint gm_base, uint ib_k, uint s0, uint tid, uint nb_k) {
    if (tid < 512u) {
        uint ss = tid >> 7u, t = tid & 127u;
        uint sub = s0 + ss, row0 = (t >> 2u) * 2u, r = t & 3u, gm = gm_base + row0;
        uint m_pair = (gm & 127u) >> 1u;
        uint base = ((gm >> 7) * nb_k + ib_k) * 14080u + (m_pair / 4u) * 880u;
        uint ml = m_pair & 3u, stripe = sub * 4u + ml, ln = stripe * 4u + r;
        uint q32 = ag32.w32[base/4u+ln];
        uint sg16 = uint(ag16.w16[base/2u+256u+ln]);
        uint hi16 = uint(ag16.w16[base/2u+384u+stripe]) >> (2u * r);
        uint sc8 = uint(ag8.w8[base+832u+stripe]);
        int sci0 = int(1u + 2u * (sc8 & 15u)), sci1 = int(1u + 2u * ((sc8 >> 4u) & 15u));
        uint ao0 = (ss * BM + row0) * 8u + 2u * r, ao1 = ao0 + 8u;
        buf_a[st][ao0+0u] = sg_sc4((q32&255u)|((hi16&1u)<<8), sg16, sci0);
        buf_a[st][ao0+1u] = sg_sc4(((q32>>8)&255u)|((hi16&2u)<<7), sg16>>4, sci0);
        uint q1 = q32 >> 16u, sg1 = sg16 >> 8u, hi1 = hi16 >> 8u;
        buf_a[st][ao1+0u] = sg_sc4((q1&255u)|((hi1&1u)<<8), sg1, sci1);
        buf_a[st][ao1+1u] = sg_sc4(((q1>>8)&255u)|((hi1&2u)<<7), sg1>>4, sci1);
    }
}
void load_d(uint st, uint gm_base, uint ib_k, uint col_base, uint tid, uint nb_k) {
    if (tid < 32u) {
        uint gm = gm_base + 2u * tid;
        uint base = ((gm >> 7) * nb_k + ib_k) * 14080u + (((gm & 127u) >> 1) / 4u) * 880u;
        uint ml = ((gm & 127u) >> 1) & 3u;
        vec2 dg = unpackHalf2x16(ag32.w32[base/4u+216u+ml]);
        buf_da[st][2u*tid+0u] = dg.x * 4.0; buf_da[st][2u*tid+1u] = dg.y * 4.0;
    }
    if (tid < BN) buf_db[st][tid] = bscale.bs[p.boff + min(col_base + tid, p.N - 1u) * nb_k + ib_k];
}
void main() {
    uint tid = gl_LocalInvocationID.x;
    if (tid < 512u) s_grid[tid] = grid_s.g[tid];
    barrier();
    uint col_base = gl_WorkGroupID.x * BN, gm_base = gl_WorkGroupID.y * BM;
    if (gm_base >= p.M || col_base >= p.N) return;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint wr = sg & 3u, wc = sg >> 2u;
    uint nb_k = p.K >> 8, k_u16 = p.K >> 4, cbase = col_base + wc * WN;
    float sums[32]; [[unroll]] for (uint i = 0u; i < 32u; ++i) sums[i] = 0.0;
    load_d(0u, gm_base, 0u, col_base, tid, nb_k);
    load_iq_half(0u, gm_base, 0u, 0u, tid, nb_k);
    barrier();
    for (uint ib_k = 0u; ib_k < nb_k; ++ib_k) {
        uint cur = ib_k & 1u, nxt = cur ^ 1u;
        coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> i_cm[4];
        [[unroll]] for (uint i = 0u; i < 4u; ++i) i_cm[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
        coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb_pf[2];
        [[unroll]] for (uint c = 0u; c < 2u; ++c)
            coopMatLoad(cb_pf[c], bq8.b128, (cbase + c*TN) * k_u16 + (ib_k*8u)*2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
        load_iq_half(1u, gm_base, ib_k, 4u, tid, nb_k);
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[2];
            [[unroll]] for (uint r = 0u; r < 2u; ++r)
                coopMatLoad(ca[r], buf_a[0], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[2];
            if (ss == 0u) { cb[0] = cb_pf[0]; cb[1] = cb_pf[1]; }
            else {
                [[unroll]] for (uint c = 0u; c < 2u; ++c)
                    coopMatLoad(cb[c], bq8.b128, (cbase + c*TN) * k_u16 + (ib_k*8u+ss)*2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
            }
            [[unroll]] for (uint r = 0u; r < 2u; ++r) [[unroll]] for (uint c = 0u; c < 2u; ++c)
                i_cm[r*2u+c] = coopMatMulAdd(ca[r], cb[c], i_cm[r*2u+c]);
        }
        barrier();
        if (ib_k + 1u < nb_k) {
            load_d(nxt, gm_base, ib_k + 1u, col_base, tid, nb_k);
            load_iq_half(0u, gm_base, ib_k + 1u, 0u, tid, nb_k);
        }
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[2];
            [[unroll]] for (uint r = 0u; r < 2u; ++r)
                coopMatLoad(ca[r], buf_a[1], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[2];
            [[unroll]] for (uint c = 0u; c < 2u; ++c)
                coopMatLoad(cb[c], bq8.b128, (cbase + c*TN) * k_u16 + (ib_k*8u+4u+ss)*2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint r = 0u; r < 2u; ++r) [[unroll]] for (uint c = 0u; c < 2u; ++c)
                i_cm[r*2u+c] = coopMatMulAdd(ca[r], cb[c], i_cm[r*2u+c]);
        }
        [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
            float db = buf_db[cur][wc*WN + c*TN + lane]; uint ti = r*2u+c;
            [[unroll]] for (uint e = 0u; e < 8u; ++e) sums[ti*8u+e] = fma(float(i_cm[ti][e])*buf_da[cur][wr*WM+r*TM+e], db, sums[ti*8u+e]);
        }
        if (ib_k + 1u < nb_k) barrier();
    }
    [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
        uint col = cbase + c*TN + lane;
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
    emit(out, "spv_iq3s_64x512_gate",   comp(iq3s_64x512, "iq3s_64x512_gate",   {{"MODE","0"}}));
    emit(out, "spv_iq3s_64x512_up_ip",  comp(iq3s_64x512, "iq3s_64x512_up_ip",  {{"MODE","1"}}));
    emit(out, "spv_iq3s_64x512_up_sep", comp(iq3s_64x512, "iq3s_64x512_up_sep", {{"MODE","2"}}));

    // 4. Q3_K 64x512 w1024 a32 (39.2-39.5 TOPS cold L3!)
    const std::string q3k_64x512 = std::string(HDR) + R"(
layout(local_size_x = 1024, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A16 { uint16_t w16[]; } a16;
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=1) readonly buffer BQ8 { uvec4 b128[]; } bq8;
layout(binding=1) readonly buffer BS  { float bs[]; } bscale;
layout(binding=2) writeonly buffer D { float outd[]; } dst;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
const uint BM = 64u, BN = 512u, WM = 16u, WN = 32u, TM = 8u, TN = 16u, TK = 32u;
shared uint  buf_a[2][BM * 8u * 4u];
shared float buf_da[2][BM];
shared float buf_db[2][BN];
uint rd_u32(uint b16, uint off16) {
    uint idx = b16 + off16;
    if ((idx & 1u) == 0u) return a32.w32[idx >> 1u];
    return uint(a16.w16[idx]) | (uint(a16.w16[idx + 1u]) << 16u);
}
void load_q3_half(uint st, uint gm_base, uint ib_k, uint g, uint tid, uint nb_k) {
    uint jp = tid >> 9u, t2 = tid & 511u, row = t2 >> 3u, hr = t2 & 7u, is_h = hr >> 2u, r = hr & 3u;
    uint b16 = ((gm_base + row) * nb_k + ib_k) * 55u;
    uint qs = rd_u32(b16, 16u + g * 16u + is_h * 8u + r * 2u);
    uint hm = rd_u32(b16, is_h * 8u + r * 2u);
    uint lo_all = rd_u32(b16, (jp == 0u) ? 48u : 50u);
    uint hi_all = rd_u32(b16, 52u);
    uint sc4 = ((g == 0u ? lo_all : (lo_all >> 4u)) & 0x0F0F0F0Fu) | (((hi_all >> (g * 4u + jp * 2u)) & 0x03030303u) << 4u);
    [[unroll]] for (uint jj = 0u; jj < 2u; ++jj) {
        uint j = jp * 2u + jj;
        uint v = ((qs >> (j * 2u)) & 0x03030303u) | (((hm >> (j + g * 4u)) & 0x01010101u) << 2u);
        int sc = int((sc4 >> ((jj * 2u + is_h) * 8u)) & 255u) - 32;
        ivec4 qi = (ivec4(unpack8(int(v))) - 4) * sc;
        buf_a[st][(j * BM + row) * 8u + hr] = (uint(qi.x)&255u)|((uint(qi.y)&255u)<<8)|((uint(qi.z)&255u)<<16)|((uint(qi.w)&255u)<<24);
    }
}
void load_d(uint st, uint gm_base, uint col_base, uint ib_k, uint tid, uint nb_k) {
    if (tid < BM) buf_da[st][tid] = unpackHalf2x16(uint(a16.w16[((gm_base + tid) * nb_k + ib_k) * 55u + 54u])).x;
    if (tid < BN) buf_db[st][tid] = bscale.bs[p.boff + min(col_base + tid, p.N - 1u) * nb_k + ib_k];
}
void main() {
    uint tid = gl_LocalInvocationID.x, col_base = gl_WorkGroupID.x * BN, gm_base = gl_WorkGroupID.y * BM;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID, wr = sg & 3u, wc = sg >> 2u;
    uint nb_k = p.K >> 8, k_u16 = p.K >> 4, cbase = col_base + wc * WN;
    float sums[32]; [[unroll]] for (uint i = 0u; i < 32u; ++i) sums[i] = 0.0;
    load_d(0u, gm_base, col_base, 0u, tid, nb_k);
    load_q3_half(0u, gm_base, 0u, 0u, tid, nb_k);
    barrier();
    for (uint ib_k = 0u; ib_k < nb_k; ++ib_k) {
        uint cur = ib_k & 1u, nxt = cur ^ 1u;
        coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> i_cm[4];
        [[unroll]] for (uint i = 0u; i < 4u; ++i) i_cm[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
        load_q3_half(1u, gm_base, ib_k, 1u, tid, nb_k);
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[2];
            [[unroll]] for (uint r = 0u; r < 2u; ++r) coopMatLoad(ca[r], buf_a[0], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[2];
            [[unroll]] for (uint c = 0u; c < 2u; ++c) coopMatLoad(cb[c], bq8.b128, (cbase + c*TN) * k_u16 + (ib_k*8u+ss)*2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint r = 0u; r < 2u; ++r) [[unroll]] for (uint c = 0u; c < 2u; ++c) i_cm[r*2u+c] = coopMatMulAdd(ca[r], cb[c], i_cm[r*2u+c]);
        }
        barrier();
        if (ib_k + 1u < nb_k) { load_d(nxt, gm_base, col_base, ib_k + 1u, tid, nb_k); load_q3_half(0u, gm_base, ib_k + 1u, 0u, tid, nb_k); }
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[2];
            [[unroll]] for (uint r = 0u; r < 2u; ++r) coopMatLoad(ca[r], buf_a[1], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[2];
            [[unroll]] for (uint c = 0u; c < 2u; ++c) coopMatLoad(cb[c], bq8.b128, (cbase + c*TN) * k_u16 + (ib_k*8u+4u+ss)*2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint r = 0u; r < 2u; ++r) [[unroll]] for (uint c = 0u; c < 2u; ++c) i_cm[r*2u+c] = coopMatMulAdd(ca[r], cb[c], i_cm[r*2u+c]);
        }
        [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
            float db = buf_db[cur][wc*WN + c*TN + lane]; uint ti = r*2u+c;
            [[unroll]] for (uint e = 0u; e < 8u; ++e) sums[ti*8u+e] = fma(float(i_cm[ti][e])*buf_da[cur][wr*WM+r*TM+e], db, sums[ti*8u+e]);
        }
        if (ib_k + 1u < nb_k) barrier();
    }
    [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
        uint col = cbase + c*TN + lane;
        if (col < p.N) { uint ti = r*2u+c; [[unroll]] for (uint e = 0u; e < 8u; ++e) dst.outd[col*p.M+gm_base+wr*WM+r*TM+e] = sums[ti*8u+e]; }
    }
}
)";
    emit(out, "spv_q3k_64x512_a32", comp(q3k_64x512, "q3k_64x512_a32", {}));

    // 5-8. Q4_K / Q5_K 64x512 w1024 (SIG_F16=0 normal F32 out, SIG_F16=1 sigmoid -> FP16 sig_tmp!)
    const std::string q45k_64x512 = std::string(HDR) + R"(
layout(local_size_x = 1024, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=1) readonly buffer BQ8 { uvec4 b128[]; } bq8;
layout(binding=1) readonly buffer BS  { float bs[]; } bscale;
#if SIG_F16 == 1
layout(binding=2) writeonly buffer D16 { uint outu[]; } dst16;
#else
layout(binding=2) writeonly buffer D { float outd[]; } dst;
#endif
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
const uint BM = 64u, BN = 512u, WM = 16u, WN = 32u, TM = 8u, TN = 16u, TK = 32u;
const uint BSZ = IS_Q5 == 1 ? 44u : 36u;
const uint QO_BASE = IS_Q5 == 1 ? 12u : 4u;
const float QMAX = IS_Q5 == 1 ? 31.0 : 15.0;
shared uint  buf_a[2][BM * 8u * 4u];
shared float buf_da[2][BM];
shared float buf_db[2][BN];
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
void load_q45_half(uint st, uint gm_base, uint ib_k, uint n4_0, uint tid, uint nb_k) {
    if (tid < 512u) {
        uint n4_loc = tid >> 8u, t = tid & 255u, row = t >> 2u, r = t & 3u, n4 = n4_0 + n4_loc;
        uint base = ((gm_base + row) * nb_k + ib_k) * BSZ;
        vec2 dm = unpackHalf2x16(a32.w32[base]);
        uint sc0 = a32.w32[base+1u], sc1 = a32.w32[base+2u], sc2 = a32.w32[base+3u];
        float da = calc_da(dm, sc0, sc1, sc2), inv_s = da > 0.0 ? (1.0 / da) : 0.0;
        if (n4_0 == 0u && n4_loc == 0u && r == 0u) buf_da[ib_k & 1u][row] = da;
        uint q0_raw = a32.w32[base + QO_BASE + n4 * 8u + r * 2u];
        uint q1_raw = a32.w32[base + QO_BASE + n4 * 8u + r * 2u + 1u];
#if IS_Q5 == 1
        uint h0_raw = a32.w32[base + 4u + r * 2u];
        uint h1_raw = a32.w32[base + 4u + r * 2u + 1u];
#endif
        [[unroll]] for (uint bn = 0u; bn < 2u; ++bn) {
            uint sub = n4 * 2u + bn, sh = (sub & 3u) * 8u;
            uint sc = (sub < 4u) ? ((sc0 >> sh) & 63u) : (((sc2 >> sh) & 15u) | (((sc0 >> (sh + 6u)) & 3u) << 4));
            uint mb = (sub < 4u) ? ((sc1 >> sh) & 63u) : (((sc2 >> (sh + 4u)) & 15u) | (((sc1 >> (sh + 6u)) & 3u) << 4));
            float d_s = (dm.x * float(sc)) * inv_s, m_s = (-dm.y * float(mb)) * inv_s;
            uint q0 = (q0_raw>>(bn*4u))&0x0F0F0F0Fu, q1 = (q1_raw>>(bn*4u))&0x0F0F0F0Fu;
#if IS_Q5 == 1
            q0 |= ((h0_raw >> sub) & 0x01010101u) << 4;
            q1 |= ((h1_raw >> sub) & 0x01010101u) << 4;
#endif
            ivec4 i0 = clamp(ivec4(roundEven(fma(vec4(unpack8(q0)), vec4(d_s), vec4(m_s)))), ivec4(-127), ivec4(127));
            ivec4 i1 = clamp(ivec4(roundEven(fma(vec4(unpack8(q1)), vec4(d_s), vec4(m_s)))), ivec4(-127), ivec4(127));
            uint ao = ((n4_loc * 2u + bn) * BM + row) * 8u + r * 2u;
            buf_a[st][ao+0u] = (uint(i0.x)&255u)|((uint(i0.y)&255u)<<8)|((uint(i0.z)&255u)<<16)|((uint(i0.w)&255u)<<24);
            buf_a[st][ao+1u] = (uint(i1.x)&255u)|((uint(i1.y)&255u)<<8)|((uint(i1.z)&255u)<<16)|((uint(i1.w)&255u)<<24);
        }
    }
}
void main() {
    uint tid = gl_LocalInvocationID.x, col_base = gl_WorkGroupID.x * BN, gm_base = gl_WorkGroupID.y * BM;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID, wr = sg & 3u, wc = sg >> 2u;
    uint nb_k = p.K >> 8, k_u16 = p.K >> 4, cbase = col_base + wc * WN;
    float sums[32]; [[unroll]] for (uint i = 0u; i < 32u; ++i) sums[i] = 0.0;
    if (tid < BN) buf_db[0][tid] = bscale.bs[p.boff + min(col_base + tid, p.N - 1u) * nb_k];
    load_q45_half(0u, gm_base, 0u, 0u, tid, nb_k);
    barrier();
    for (uint ib_k = 0u; ib_k < nb_k; ++ib_k) {
        uint cur = ib_k & 1u, nxt = cur ^ 1u;
        coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> i_cm[4];
        [[unroll]] for (uint i = 0u; i < 4u; ++i) i_cm[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
        load_q45_half(1u, gm_base, ib_k, 2u, tid, nb_k);
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[2];
            [[unroll]] for (uint r = 0u; r < 2u; ++r) coopMatLoad(ca[r], buf_a[0], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[2];
            [[unroll]] for (uint c = 0u; c < 2u; ++c) coopMatLoad(cb[c], bq8.b128, (cbase + c*TN) * k_u16 + (ib_k*8u+ss)*2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint r = 0u; r < 2u; ++r) [[unroll]] for (uint c = 0u; c < 2u; ++c) i_cm[r*2u+c] = coopMatMulAdd(ca[r], cb[c], i_cm[r*2u+c]);
        }
        barrier();
        if (ib_k + 1u < nb_k) {
            if (tid < BN) buf_db[nxt][tid] = bscale.bs[p.boff + min(col_base + tid, p.N - 1u) * nb_k + ib_k + 1u];
            load_q45_half(0u, gm_base, ib_k + 1u, 0u, tid, nb_k);
        }
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[2];
            [[unroll]] for (uint r = 0u; r < 2u; ++r) coopMatLoad(ca[r], buf_a[1], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[2];
            [[unroll]] for (uint c = 0u; c < 2u; ++c) coopMatLoad(cb[c], bq8.b128, (cbase + c*TN) * k_u16 + (ib_k*8u+4u+ss)*2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint r = 0u; r < 2u; ++r) [[unroll]] for (uint c = 0u; c < 2u; ++c) i_cm[r*2u+c] = coopMatMulAdd(ca[r], cb[c], i_cm[r*2u+c]);
        }
        [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
            float db = buf_db[cur][wc*WN + c*TN + lane]; uint ti = r*2u+c;
            [[unroll]] for (uint e = 0u; e < 8u; ++e) sums[ti*8u+e] = fma(float(i_cm[ti][e])*buf_da[cur][wr*WM+r*TM+e], db, sums[ti*8u+e]);
        }
        if (ib_k + 1u < nb_k) barrier();
    }
    [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
        uint col = cbase + c*TN + lane;
        if (col < p.N) {
            uint ti = r*2u+c, bo = col * p.M + gm_base + wr*WM + r*TM;
#if SIG_F16 == 1
            float s0 = 1.0/(1.0+exp(-sums[ti*8u+0])), s1 = 1.0/(1.0+exp(-sums[ti*8u+1]));
            float s2 = 1.0/(1.0+exp(-sums[ti*8u+2])), s3 = 1.0/(1.0+exp(-sums[ti*8u+3]));
            float s4 = 1.0/(1.0+exp(-sums[ti*8u+4])), s5 = 1.0/(1.0+exp(-sums[ti*8u+5]));
            float s6 = 1.0/(1.0+exp(-sums[ti*8u+6])), s7 = 1.0/(1.0+exp(-sums[ti*8u+7]));
            dst16.outu[bo/2u + 0u] = packHalf2x16(vec2(s0, s1));
            dst16.outu[bo/2u + 1u] = packHalf2x16(vec2(s2, s3));
            dst16.outu[bo/2u + 2u] = packHalf2x16(vec2(s4, s5));
            dst16.outu[bo/2u + 3u] = packHalf2x16(vec2(s6, s7));
#else
            [[unroll]] for (uint e = 0u; e < 8u; ++e) dst.outd[bo + e] = sums[ti*8u+e];
#endif
        }
    }
}
)";
    emit(out, "spv_q4k_64x512",       comp(q45k_64x512, "q4k_64x512",       {{"IS_Q5","0"},{"SIG_F16","0"}}));
    emit(out, "spv_q5k_64x512",       comp(q45k_64x512, "q5k_64x512",       {{"IS_Q5","1"},{"SIG_F16","0"}}));
    emit(out, "spv_q4k_g_sig_64x512", comp(q45k_64x512, "q4k_g_sig_64x512", {{"IS_Q5","0"},{"SIG_F16","1"}}));
    emit(out, "spv_q5k_g_sig_64x512", comp(q45k_64x512, "q5k_g_sig_64x512", {{"IS_Q5","1"},{"SIG_F16","1"}}));

    // 9-10. Lossless FP16 Q+G 64x256 BK64 PP1 w512 writing FP16 sig_tmp (halves sig_tmp DRAM!)
    const std::string q45_qg_s16 = std::string(HDR) + R"(
layout(local_size_x = 512, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A32  { uint w32[]; } a32;
layout(binding=1) readonly buffer AU32 { uint w32[]; } au32;
layout(binding=2) readonly buffer B16  { float16_t v[]; } bf16;
layout(binding=3) writeonly buffer DQ  { float y[]; } dq32;
layout(binding=4) writeonly buffer DS16 { uint y[]; } ds16;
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
        if (which == 0u) { buf_a[st][ao]=f16vec2(v0.xy); buf_a[st][ao+1u]=f16vec2(v0.zw); buf_a[st][ao+2u]=f16vec2(v1.xy); buf_a[st][ao+3u]=f16vec2(v1.zw); }
        else             { buf_ag[st][ao]=f16vec2(v0.xy); buf_ag[st][ao+1u]=f16vec2(v0.zw); buf_ag[st][ao+2u]=f16vec2(v1.xy); buf_ag[st][ao+3u]=f16vec2(v1.zw); }
    }
}
void main() {
    uint tid = gl_LocalInvocationID.x, col_base = gl_WorkGroupID.x * BN, gm_base = gl_WorkGroupID.y * BM;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID, wr = sg & 3u, wc = sg >> 2u, nb4 = p.K >> 6, nb_k = p.K >> 8;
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
        } else if (dc + c*TN + lane < p.N) {
            uint bo = (dc+c*TN+lane)*p.M + dr + rr*TM;
            [[unroll]] for (uint e = 0u; e < 8u; ++e) dq32.y[bo+e] = float(acc[rr*2u+c][e]);
        }
        uint col = dc + c*TN + lane;
        if (col < p.N) {
            uint bo = col * p.M + dr + rr*TM;
            float s0 = 1.0/(1.0+exp(-float(accg[rr*2u+c][0]))), s1 = 1.0/(1.0+exp(-float(accg[rr*2u+c][1])));
            float s2 = 1.0/(1.0+exp(-float(accg[rr*2u+c][2]))), s3 = 1.0/(1.0+exp(-float(accg[rr*2u+c][3])));
            float s4 = 1.0/(1.0+exp(-float(accg[rr*2u+c][4]))), s5 = 1.0/(1.0+exp(-float(accg[rr*2u+c][5])));
            float s6 = 1.0/(1.0+exp(-float(accg[rr*2u+c][6]))), s7 = 1.0/(1.0+exp(-float(accg[rr*2u+c][7])));
            ds16.y[bo/2u + 0u] = packHalf2x16(vec2(s0, s1));
            ds16.y[bo/2u + 1u] = packHalf2x16(vec2(s2, s3));
            ds16.y[bo/2u + 2u] = packHalf2x16(vec2(s4, s5));
            ds16.y[bo/2u + 3u] = packHalf2x16(vec2(s6, s7));
        }
    }
}
)";
    emit(out, "spv_q4k_qg_64_dirb_pp1_s16", comp(q45_qg_s16, "q4k_qg_64_dirb_pp1_s16", {{"IS_Q5","0"}}));
    emit(out, "spv_q5k_qg_64_dirb_pp1_s16", comp(q45_qg_s16, "q5k_qg_64_dirb_pp1_s16", {{"IS_Q5","1"}}));

    // 11. Q8_0 K+V fused INT8 32x512 w512 (0.180 ms vs 0.272 ms! Double-buffered buf_da!)
    const std::string q8_kv_i8 = std::string(HDR) + R"(
layout(local_size_x = 512, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer AK16 { uint16_t w16[]; } ak16;
layout(binding=1) readonly buffer AV16 { uint16_t w16[]; } av16;
layout(binding=2) readonly buffer BQ8  { uvec4 b128[]; } bq8;
layout(binding=2) readonly buffer BS   { float bs[]; } bscale;
layout(binding=3) writeonly buffer DK  { float y[]; } dk;
layout(binding=4) writeonly buffer DV  { float y[]; } dv;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
const uint BM = 32u, BN = 512u, WM = 16u, WN = 32u, TM = 8u, TN = 16u, TK = 32u;
shared uint  buf_a[2][BM * 8u * 4u];
shared float buf_da[2][BM * 4u];
shared float buf_db[2][BN];
void load_q8_4(uint st, uint is_v, uint gm_base, uint ib_k, uint s0, uint tid, uint nb_k) {
    [[unroll]] for (uint off = tid; off < 1024u; off += 512u) {
        uint ss = off >> 8u, t = off & 255u, row = t >> 3u, r = t & 7u;
        uint b16 = ((gm_base + row) * nb_k + ib_k) * 136u + (s0 + ss) * 17u;
        if (r == 0u) {
            uint du = (is_v == 0u) ? uint(ak16.w16[b16]) : uint(av16.w16[b16]);
            buf_da[st][ss * BM + row] = unpackHalf2x16(du).x;
        }
        uint w0 = (is_v == 0u) ? uint(ak16.w16[b16 + 1u + r * 2u]) : uint(av16.w16[b16 + 1u + r * 2u]);
        uint w1 = (is_v == 0u) ? uint(ak16.w16[b16 + 2u + r * 2u]) : uint(av16.w16[b16 + 2u + r * 2u]);
        buf_a[st][(ss * BM + row) * 8u + r] = w0 | (w1 << 16u);
    }
}
void main() {
    uint tid = gl_LocalInvocationID.x, col_base = gl_WorkGroupID.x * BN, wg = gl_WorkGroupID.y;
    uint is_v = (wg >= 8u) ? 1u : 0u, gm_base = (wg & 7u) * BM;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID, wr = sg & 1u, wc = sg >> 1u;
    uint nb_k = p.K >> 8, k_u16 = p.K >> 4;
    float sums[32]; [[unroll]] for (uint i = 0u; i < 32u; ++i) sums[i] = 0.0;
    for (uint ib_k = 0u; ib_k < nb_k; ++ib_k) {
        if (tid < BN) buf_db[0][tid] = bscale.bs[p.boff + min(col_base + tid, p.N - 1u) * nb_k + ib_k];
        load_q8_4(0u, is_v, gm_base, ib_k, 0u, tid, nb_k);
        barrier();
        [[unroll]] for (uint g = 0u; g < 2u; ++g) {
            uint s0 = g * 4u;
            [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
                coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> i_cm[4];
                [[unroll]] for (uint i = 0u; i < 4u; ++i) i_cm[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
                coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[2];
                [[unroll]] for (uint c = 0u; c < 2u; ++c)
                    coopMatLoad(cb[c], bq8.b128, (col_base + wc*WN + c*TN) * k_u16 + (ib_k*8u+s0+ss)*2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
                coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[2];
                [[unroll]] for (uint r = 0u; r < 2u; ++r)
                    coopMatLoad(ca[r], buf_a[g], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
                [[unroll]] for (uint r = 0u; r < 2u; ++r) [[unroll]] for (uint c = 0u; c < 2u; ++c)
                    i_cm[r*2u+c] = coopMatMulAdd(ca[r], cb[c], i_cm[r*2u+c]);
                [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
                    float db = buf_db[0][wc*WN + c*TN + lane]; uint ti = r*2u+c;
                    [[unroll]] for (uint e = 0u; e < 8u; ++e)
                        sums[ti*8u+e] = fma(float(i_cm[ti][e]) * buf_da[g][ss*BM + wr*WM + r*TM + e], db, sums[ti*8u+e]);
                }
            }
            if (g == 0u) { load_q8_4(1u, is_v, gm_base, ib_k, 4u, tid, nb_k); barrier(); }
        }
        if (ib_k + 1u < nb_k) barrier();
    }
    [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
        uint col = col_base + wc*WN + c*TN + lane;
        if (col < p.N) {
            uint ti = r*2u+c;
            [[unroll]] for (uint e = 0u; e < 8u; ++e) {
                if (is_v == 0u) dk.y[col*p.M+gm_base+wr*WM+r*TM+e] = sums[ti*8u+e];
                else            dv.y[col*p.M+gm_base+wr*WM+r*TM+e] = sums[ti*8u+e];
            }
        }
    }
}
)";
    emit(out, "spv_q8_kv_i8_32x512", comp(q8_kv_i8, "q8_kv_i8_32x512", {}));

    // 12-14. FP16 sig_tmp consumers (mul_sig16_q8_256, mul_sig16_f16, mul_sig16_f32!)
    const std::string mul_sig16_q8 = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=64, local_size_y=1, local_size_z=1) in;
layout(binding=0) readonly buffer A { vec4 x[]; } ab;
layout(binding=1) readonly buffer B16 { uvec2 x[]; } bb16;
layout(binding=2) writeonly buffer DstU { uint q[]; } dst_u;
layout(binding=2) writeonly buffer DstF { float d[]; } dst_f;
layout(push_constant) uniform PC { uint K; uint N; uint boff; uint pad; } p;
shared float smax[4];
void main() {
    uint blk = gl_WorkGroupID.x, col = gl_WorkGroupID.y, tid = gl_LocalInvocationID.x, sg = gl_SubgroupID;
    uint nb_k = p.K >> 8, idx4 = (col * p.K) / 4u + blk * 64u + tid;
    uvec2 s2 = bb16.x[idx4];
    vec4 sv = vec4(unpackHalf2x16(s2.x), unpackHalf2x16(s2.y));
    vec4 v = ab.x[idx4] * sv;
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
    emit(out, "spv_mul_sig16_q8_256", comp(mul_sig16_q8, "mul_sig16_q8_256", {}));

    const std::string mul_sig16_f16 = R"(
#version 450
layout(local_size_x=256) in;
layout(binding=0) readonly buffer A { vec4 x[]; } ab;
layout(binding=1) readonly buffer B16 { uvec2 x[]; } bb16;
layout(binding=2) writeonly buffer D { uvec2 y[]; } dst;
layout(push_constant) uniform PC { uint n4; uint a; uint b; uint c; } p;
void main() {
    uint i = gl_GlobalInvocationID.x; if (i >= p.n4) return;
    uvec2 s2 = bb16.x[i];
    vec4 v = ab.x[i] * vec4(unpackHalf2x16(s2.x), unpackHalf2x16(s2.y));
    dst.y[i] = uvec2(packHalf2x16(v.xy), packHalf2x16(v.zw));
}
)";
    emit(out, "spv_mul_sig16_f16", comp(mul_sig16_f16, "mul_sig16_f16", {}));

    const std::string mul_sig16_f32 = R"(
#version 450
layout(local_size_x=256) in;
layout(binding=0) readonly buffer A { vec4 x[]; } ab;
layout(binding=1) readonly buffer B16 { uvec2 x[]; } bb16;
layout(binding=2) writeonly buffer D { vec4 y[]; } dst;
layout(push_constant) uniform PC { uint n4; uint a; uint b; uint c; } p;
void main() {
    uint i = gl_GlobalInvocationID.x; if (i >= p.n4) return;
    uvec2 s2 = bb16.x[i];
    dst.y[i] = ab.x[i] * vec4(unpackHalf2x16(s2.x), unpackHalf2x16(s2.y));
}
)";
    emit(out, "spv_mul_sig16_f32", comp(mul_sig16_f32, "mul_sig16_f32", {}));

    // 15-16. Flash Attention FA_I8 two-stage Q4_0 (BC=64 clOr & BC=32 s_p8, general mask/strides!)
    const std::string kv_to_i8_srv = R"(
#version 450
#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer KU16 { uint16_t u16[]; } kbuf;
layout(binding=1) readonly buffer VU16 { uint16_t u16[]; } vbuf;
layout(binding=2) readonly buffer M16  { uint16_t m[]; } mbuf;
layout(binding=3) writeonly buffer KI8 { uvec4 k[]; } ko;
layout(binding=4) writeonly buffer VI8T { uint v[]; } vo;
layout(binding=5) writeonly buffer SC { float s[]; } sco;
layout(push_constant) uniform PC {
    uint N_q, KV, H_q, H_kv;
    uint gqa, q_nb1, q_nb2, m_nb1;
    uint k_nb1_u16, k_nb2_u16, v_nb1_u16, v_nb2_u16;
    float scale; uint has_mask, pad0, pad1;
} p;
const uint VTSTR = BC / 4u;
shared float sdk[BC * 4u], sdv[BC * 4u], mk[4], mv[4];
shared uint tile_active;
void main() {
    uint tid = gl_LocalInvocationID.x, tile = gl_WorkGroupID.x, h_kv = gl_WorkGroupID.y;
    uint kv0 = tile * BC, n_tiles = (p.KV + BC - 1u) / BC;
    // Skip completely masked tiles (SWA at 128K skips ~98% of tiles!)
    if (p.has_mask != 0u) {
        if (tid == 0u) tile_active = 0u;
        barrier();
        uint active_loc = 0u;
        uint kv_end = min(kv0 + BC, p.KV);
        if (kv0 + (tid & (BC - 1u)) < kv_end) {
            uint c = kv0 + (tid & (BC - 1u));
            for (uint tq = 0u; tq < p.N_q; tq += 64u) {
                float mv_ = unpackHalf2x16(uint(mbuf.m[tq * p.m_nb1 + c])).x;
                if (mv_ > -1e4) { active_loc = 1u; break; }
            }
            if (active_loc == 0u && p.N_q > 1u) {
                float mv_ = unpackHalf2x16(uint(mbuf.m[(p.N_q - 1u) * p.m_nb1 + c])).x;
                if (mv_ > -1e4) active_loc = 1u;
            }
        }
        if (active_loc != 0u) atomicOr(tile_active, 1u);
        barrier();
        if (tile_active == 0u) return;
    }
    for (uint i = tid; i < BC * 4u; i += 128u) {
        uint c = i >> 2u, blk = i & 3u, pos = kv0 + c;
        sdk[i] = (pos < p.KV) ? unpackHalf2x16(uint(kbuf.u16[pos * p.k_nb1_u16 + h_kv * p.k_nb2_u16 + blk * 9u])).x : 0.0;
        sdv[i] = (pos < p.KV) ? unpackHalf2x16(uint(vbuf.u16[pos * p.v_nb1_u16 + h_kv * p.v_nb2_u16 + blk * 9u])).x : 0.0;
    }
    barrier();
    if (tid < 8u) {
        uint blk = tid & 3u; float mx = 0.0;
        if (tid < 4u) { for (uint c = 0u; c < BC; ++c) mx = max(mx, sdk[c * 4u + blk]); mk[blk] = mx; sco.s[(h_kv * n_tiles + tile) * 8u + blk] = mx / 15.0; }
        else          { for (uint c = 0u; c < BC; ++c) mx = max(mx, sdv[c * 4u + blk]); mv[blk] = mx; sco.s[(h_kv * n_tiles + tile) * 8u + 4u + blk] = mx / 15.0; }
    }
    barrier();
    uint k_tile_base = (h_kv * n_tiles + tile) * BC * 8u;
    for (uint i = tid; i < BC * 4u; i += 128u) {
        uint c = i >> 2u, blk = i & 3u, pos = kv0 + c;
        float md = mk[blk], f = (md > 0.0) ? (sdk[i] * (15.0 / md)) : 0.0;
        uint q_lo[4] = uint[4](0u,0u,0u,0u), q_hi[4] = uint[4](0u,0u,0u,0u);
        if (pos < p.KV) {
            uint kb = pos * p.k_nb1_u16 + h_kv * p.k_nb2_u16 + blk * 9u;
            [[unroll]] for (uint j = 0u; j < 4u; ++j) {
                uint raw = uint(kbuf.u16[kb+1u+j*2u]) | (uint(kbuf.u16[kb+2u+j*2u]) << 16u);
                uint lo = 0u, hi = 0u;
                [[unroll]] for (uint b = 0u; b < 4u; ++b) {
                    lo |= (uint(clamp(int(roundEven(float(int((raw>>(b*8u))&15u)-8)*f)), -127, 127)) & 255u) << (b*8u);
                    hi |= (uint(clamp(int(roundEven(float(int((raw>>(b*8u+4u))&15u)-8)*f)), -127, 127)) & 255u) << (b*8u);
                }
                q_lo[j] = lo; q_hi[j] = hi;
            }
        }
        ko.k[k_tile_base + c * 8u + blk * 2u + 0u] = uvec4(q_lo[0], q_lo[1], q_lo[2], q_lo[3]);
        ko.k[k_tile_base + c * 8u + blk * 2u + 1u] = uvec4(q_hi[0], q_hi[1], q_hi[2], q_hi[3]);
    }
    uint v_tile_base = (h_kv * n_tiles + tile) * 128u * VTSTR;
    for (uint i = tid; i < (BC / 4u) * 4u; i += 128u) {
        uint c4 = i >> 2u, blk = i & 3u, c0 = c4 * 4u;
        float md = mv[blk], inv_m = (md > 0.0) ? (15.0 / md) : 0.0;
        float f0=sdv[(c0+0u)*4u+blk]*inv_m, f1=sdv[(c0+1u)*4u+blk]*inv_m, f2=sdv[(c0+2u)*4u+blk]*inv_m, f3=sdv[(c0+3u)*4u+blk]*inv_m;
        uint b0 = (kv0+c0)*p.v_nb1_u16 + h_kv*p.v_nb2_u16 + blk*9u, st = p.v_nb1_u16;
        bool ok0=kv0+c0<p.KV, ok1=kv0+c0+1u<p.KV, ok2=kv0+c0+2u<p.KV, ok3=kv0+c0+3u<p.KV;
        [[unroll]] for (uint j = 0u; j < 8u; ++j) {
            uint r0=ok0?uint(vbuf.u16[b0+1u+j]):0u, r1=ok1?uint(vbuf.u16[b0+st+1u+j]):0u;
            uint r2=ok2?uint(vbuf.u16[b0+2u*st+1u+j]):0u, r3=ok3?uint(vbuf.u16[b0+3u*st+1u+j]):0u;
            uint shifts[4]=uint[4](0u,8u,4u,12u), doffs[4]=uint[4](j*2u,j*2u+1u,16u+j*2u,16u+j*2u+1u);
            [[unroll]] for (uint t = 0u; t < 4u; ++t) {
                uint sh = shifts[t];
                int q0=clamp(int(roundEven((float((r0>>sh)&15u)-8.0)*f0)), -127, 127);
                int q1=clamp(int(roundEven((float((r1>>sh)&15u)-8.0)*f1)), -127, 127);
                int q2=clamp(int(roundEven((float((r2>>sh)&15u)-8.0)*f2)), -127, 127);
                int q3=clamp(int(roundEven((float((r3>>sh)&15u)-8.0)*f3)), -127, 127);
                vo.v[v_tile_base + (blk*32u+doffs[t])*VTSTR + c4] = (uint(q0)&255u)|((uint(q1)&255u)<<8)|((uint(q2)&255u)<<16)|((uint(q3)&255u)<<24);
            }
        }
    }
}
)";
    emit(out, "spv_kv_q4_to_i8_bc64", comp(kv_to_i8_srv, "kv_q4_to_i8_bc64", {{"BC","64"}}));
    emit(out, "spv_kv_q4_to_i8_bc32", comp(kv_to_i8_srv, "kv_q4_to_i8_bc32", {{"BC","32"}}));

    const std::string fa_i8_srv = R"(
#version 450
#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_quad : require
#extension GL_KHR_shader_subgroup_clustered : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : enable
const uint NUM_SG = WG / 16u;
const uint TOKS_PER_WG = NUM_SG / 2u;
layout(local_size_x = WG, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer QF   { vec4 q4[]; } qbuf;
layout(binding=1) readonly buffer KI8  { uvec4 k[]; } kbuf;
layout(binding=2) readonly buffer VI8T { uvec4 v[]; } vbuf;
layout(binding=3) readonly buffer SC   { float s[]; } scbuf;
layout(binding=4) readonly buffer M16  { uint16_t m[]; } mbuf;
layout(binding=5) writeonly buffer OF  { vec4 o4[]; } obuf;
layout(push_constant) uniform PC {
    uint N_q, KV, H_q, H_kv;
    uint gqa, q_nb1, q_nb2, m_nb1;
    uint k_nb1_u16, k_nb2_u16, v_nb1_u16, v_nb2_u16;
    float scale; uint has_mask, pad0, pad1;
} p;
const uint TM = 8u, TN = 16u, TK = 32u, NT = BC / 16u, KSTEPS = BC / 32u;
const uint KSTR = 32u, VTSTR = BC / 4u, PSTR = BC / 4u;
const float LOG2E = 1.4426950408889634;
shared uint s_k[BC * KSTR];
shared uint s_vt[128u * VTSTR];
#if PACK == 0
shared uint8_t s_p8[NUM_SG * 8u * BC];
#else
shared uint s_p[NUM_SG * 8u * PSTR];
#endif
shared uint s_qtmp[NUM_SG * 8u * 8u];
shared uint s_any_active;
float s_max16(float v) {
    v = max(v, subgroupQuadSwapHorizontal(v));
    v = max(v, subgroupQuadSwapVertical(v));
    v = max(v, subgroupShuffleXor(v, 4u));
    return max(v, subgroupShuffleXor(v, 8u));
}
float s_sum16(float v) {
    v += subgroupQuadSwapHorizontal(v);
    v += subgroupQuadSwapVertical(v);
    v += subgroupShuffleXor(v, 4u);
    return v + subgroupShuffleXor(v, 8u);
}
void main() {
    uint tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint lin = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint h_kv = lin % p.H_kv, wg_tok = lin / p.H_kv;
    uint tok_base = wg_tok * TOKS_PER_WG;
    uint sg_tok = sg >> 1u, sg_h0 = (sg & 1u) * 8u;
    uint tok = tok_base + sg_tok;
    uint n_tiles = (p.KV + BC - 1u) / BC;
    float scale_log2 = p.scale * LOG2E;

    float qd[8];
    coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> cq[4];
    {
        float invq[8];
        [[unroll]] for (uint r = 0u; r < 8u; ++r) {
            uint h_q = h_kv * p.gqa + sg_h0 + r;
            float m_loc = 0.0;
            if (tok < p.N_q) {
                [[unroll]] for (uint j = 0u; j < 2u; ++j) {
                    vec4 v = qbuf.q4[h_q * p.q_nb2 + tok * p.q_nb1 + lane + j * 16u];
                    m_loc = max(m_loc, max(max(abs(v.x),abs(v.y)), max(abs(v.z),abs(v.w))));
                }
            }
            float dq = s_max16(m_loc) / 127.0;
            invq[r] = (dq > 0.0) ? (1.0 / dq) : 0.0;
            qd[r] = dq * scale_log2;
        }
        [[unroll]] for (uint b = 0u; b < 4u; ++b) {
            [[unroll]] for (uint r = 0u; r < 8u; ++r) {
                if (lane < 8u) {
                    uint h_q = h_kv * p.gqa + sg_h0 + r;
                    vec4 v = (tok < p.N_q) ? qbuf.q4[h_q * p.q_nb2 + tok * p.q_nb1 + b * 8u + lane] : vec4(0.0);
                    float iv = invq[r];
                    int i0=int(roundEven(v.x*iv)), i1=int(roundEven(v.y*iv)), i2=int(roundEven(v.z*iv)), i3=int(roundEven(v.w*iv));
                    s_qtmp[(sg * 8u + r) * 8u + lane] = (uint(i0)&255u)|((uint(i1)&255u)<<8)|((uint(i2)&255u)<<16)|((uint(i3)&255u)<<24);
                }
            }
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
            coopMatLoad(cq[b], s_qtmp, sg * 8u * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
        }
    }

    float o_acc[64]; [[unroll]] for (uint i = 0u; i < 64u; ++i) o_acc[i] = 0.0;
    float m_row[8], l_row[8];
    [[unroll]] for (uint r = 0u; r < 8u; ++r) { m_row[r] = -1e30; l_row[r] = 0.0; }
    uint bsh = (lane & 3u) * 8u;

    for (uint tile = 0u; tile < n_tiles; ++tile) {
        uint kv0 = tile * BC;
        bool full_unmasked = (kv0 + BC <= p.KV);
        if (p.has_mask != 0u) {
            uint tok_lo = min(tok_base, p.N_q - 1u);
            uint tok_hi = min(tok_base + TOKS_PER_WG - 1u, p.N_q - 1u);
            uint kv_last = min(kv0 + BC - 1u, p.KV - 1u);
            float m_lo0 = unpackHalf2x16(uint(mbuf.m[tok_lo * p.m_nb1 + kv0])).x;
            float m_hi0 = unpackHalf2x16(uint(mbuf.m[tok_hi * p.m_nb1 + kv0])).x;
            float m_lo1 = unpackHalf2x16(uint(mbuf.m[tok_lo * p.m_nb1 + kv_last])).x;
            float m_hi1 = unpackHalf2x16(uint(mbuf.m[tok_hi * p.m_nb1 + kv_last])).x;
            // For causal + SWA monotonic mask (with kv0 > 0 guard for very start of prompt):
            if (kv0 > 0u && m_lo0 < -1e4 && m_hi0 < -1e4 && m_lo1 < -1e4 && m_hi1 < -1e4) {
                continue;
            }
            full_unmasked = full_unmasked && (m_lo0 == 0.0 && m_hi0 == 0.0 && m_lo1 == 0.0 && m_hi1 == 0.0);
        }
        uint sc_base = (h_kv * n_tiles + tile) * 8u;
        uint kb4 = (h_kv * n_tiles + tile) * BC * 8u;
        uint vb4 = (h_kv * n_tiles + tile) * 128u * (VTSTR / 4u);
        [[unroll]] for (uint i = tid; i < BC * 8u; i += WG) {
            uvec4 q = kbuf.k[kb4 + i];
            s_k[i*4u+0u]=q.x; s_k[i*4u+1u]=q.y; s_k[i*4u+2u]=q.z; s_k[i*4u+3u]=q.w;
        }
        [[unroll]] for (uint i = tid; i < 128u * (VTSTR / 4u); i += WG) {
            uvec4 q = vbuf.v[vb4 + i];
            s_vt[i*4u+0u]=q.x; s_vt[i*4u+1u]=q.y; s_vt[i*4u+2u]=q.z; s_vt[i*4u+3u]=q.w;
        }
        barrier();

        float sv[NT * 8u];
        [[unroll]] for (uint i = 0u; i < NT * 8u; ++i) sv[i] = 0.0;
        [[unroll]] for (uint b = 0u; b < 4u; ++b) {
            float dk_m = scbuf.s[sc_base + b];
            [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
                coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> ck;
                coopMatLoad(ck, s_k, (nt * 16u) * KSTR + b * 8u, KSTR, gl_CooperativeMatrixLayoutColumnMajor);
                coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> ci = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
                ci = coopMatMulAdd(cq[b], ck, ci);
                [[unroll]] for (uint r = 0u; r < 8u; ++r)
                    sv[nt * 8u + r] = fma(float(ci[r]), qd[r] * dk_m, sv[nt * 8u + r]);
            }
        }
        if (!full_unmasked) {
            [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
                uint kpos = kv0 + nt * 16u + lane;
                float mv_ = -1e30;
                if (tok < p.N_q && kpos < p.KV) {
                    mv_ = (p.has_mask != 0u) ? (unpackHalf2x16(uint(mbuf.m[tok * p.m_nb1 + kpos])).x * LOG2E) : 0.0;
                }
                [[unroll]] for (uint r = 0u; r < 8u; ++r) sv[nt * 8u + r] = (mv_ > -1e4) ? (sv[nt * 8u + r] + mv_) : -1e30;
            }
        }
        float alpha_r[8];
        bool any_r = false;
        [[unroll]] for (uint r = 0u; r < 8u; ++r) {
            float m_loc = sv[r]; [[unroll]] for (uint nt = 1u; nt < NT; ++nt) m_loc = max(m_loc, sv[nt*8u+r]);
            float mx = s_max16(m_loc);
            float m_new = max(m_row[r], mx);
            float corr = (m_row[r] > -1e29) ? ((m_new > m_row[r]) ? exp2(m_row[r] - m_new) : 1.0) : 0.0;
            alpha_r[r] = corr; if (corr != 1.0) any_r = true;
            float l_loc = 0.0;
            [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
                float pv = (sv[nt*8u+r] > -1e29 && m_new > -1e29) ? exp2(max(sv[nt*8u+r] - m_new, -16.0)) : 0.0;
                l_loc += pv;
                uint pq = uint(int(pv * 127.0 + 0.5));
#if PACK == 0
                s_p8[(sg * 8u + r) * BC + nt * 16u + lane] = uint8_t(pq);
#else
                uint pk = subgroupClusteredOr(pq << bsh, 4u);
                if ((lane & 3u) == 0u) s_p[(sg * 8u + r) * PSTR + nt * 4u + (lane >> 2u)] = pk;
#endif
            }
            l_row[r] = l_row[r] * corr + s_sum16(l_loc);
            m_row[r] = m_new;
        }
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
        if (any_r) [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) [[unroll]] for (uint r = 0u; r < 8u; ++r) o_acc[dt*8u+r] *= alpha_r[r];
        coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> pa[KSTEPS];
        [[unroll]] for (uint ks = 0u; ks < KSTEPS; ++ks) {
#if PACK == 0
            coopMatLoad(pa[ks], s_p8, sg * 8u * BC + ks * 32u, BC, gl_CooperativeMatrixLayoutRowMajor);
#else
            coopMatLoad(pa[ks], s_p,  sg * 8u * PSTR + ks * 8u, PSTR, gl_CooperativeMatrixLayoutRowMajor);
#endif
        }
        [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) {
            float vsc = scbuf.s[sc_base + 4u + (dt >> 1u)] / 127.0;
            coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> co = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
            [[unroll]] for (uint ks = 0u; ks < KSTEPS; ++ks) {
                coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cv;
                coopMatLoad(cv, s_vt, (dt * 16u) * VTSTR + ks * 8u, VTSTR, gl_CooperativeMatrixLayoutColumnMajor);
                co = coopMatMulAdd(pa[ks], cv, co);
            }
            [[unroll]] for (uint r = 0u; r < 8u; ++r) o_acc[dt*8u+r] = fma(float(co[r]), vsc, o_acc[dt*8u+r]);
        }
        if (tile + 1u < n_tiles) barrier();
    }
    if (tok < p.N_q) {
        [[unroll]] for (uint r = 0u; r < 8u; ++r) {
            float invl = (l_row[r] > 0.0) ? (1.0 / l_row[r]) : 0.0;
            uint h_q = h_kv * p.gqa + sg_h0 + r;
            [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) {
                float v = o_acc[dt * 8u + r] * invl;
                float v1 = subgroupQuadSwapHorizontal(v), v2 = subgroupQuadSwapVertical(v), v3 = subgroupQuadSwapHorizontal(v2);
                if ((lane & 3u) == 0u) obuf.o4[(tok * p.H_q + h_q) * 32u + dt * 4u + (lane >> 2u)] = vec4(v, v1, v2, v3);
            }
        }
    }
}
)";
    emit(out, "spv_fa_i8_d1_bc64_w256_clor", comp(fa_i8_srv, "fa_i8_d1_bc64_w256_clor", {{"BC","64"},{"WG","256"},{"PACK","1"}}));
    emit(out, "spv_fa_i8_d1_bc32_w128_sp8",  comp(fa_i8_srv, "fa_i8_d1_bc32_w128_sp8",  {{"BC","32"},{"WG","128"},{"PACK","0"}}));

    // 17-22. Decode & Draft N=7 near-100%-DRAM-peak!
    const std::string q2k_u32 = std::string(DHDR) + R"(
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=1) readonly buffer BQ8 { uint q32[]; } bq8;
layout(binding=1) readonly buffer BS2 { vec2 bs[]; } bs2;
layout(binding=2) writeonly buffer D  { float outd[]; } dst;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
layout(local_size_x = WG, local_size_y = 1, local_size_z = 1) in;
const uint NSG = WG / 16u;
shared float sh[NSG > 1u ? (7u * NR * NSG) : 1u];
void main() {
    uint tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint first_row = gl_WorkGroupID.x * NR;
    uint nb_k = p.K >> 8u, nb32 = p.K >> 5u, k_u32 = p.K >> 2u;
    uint h = lane >> 3u, l = lane & 7u, is16 = l >> 2u, boff2 = p.boff >> 1u;
    float temp[7][NR];
    [[unroll]] for (uint j = 0u; j < 7u; ++j) [[unroll]] for (uint r = 0u; r < NR; ++r) temp[j][r] = 0.0;
    for (uint i = sg; i < nb_k; i += NSG) {
        uint sub_base = i * 8u + h * 4u;
        [[unroll]] for (uint g = 0u; g < 4u; ++g) {
            uint sub = sub_base + g;
            uint bq[7]; float bd[7]; float ms[7];
            [[unroll]] for (uint j = 0u; j < 7u; ++j) {
                uint q = bq8.q32[j * k_u32 + sub * 8u + l];
                float d = bs2.bs[boff2 + j * nb32 + sub].x;
                bq[j] = q; bd[j] = d;
                ms[j] = float(dotPacked4x8EXT(0x01010101, int(q))) * d;
            }
            [[unroll]] for (uint r = 0u; r < NR; ++r) {
                uint b32 = ((first_row + r) * nb_k + i) * 21u;
                vec2 dm = unpackHalf2x16(a32.w32[b32 + 20u]);
                uint sc_w = a32.w32[b32 + h * 2u + (g >> 1u)];
                uint sc_b = (sc_w >> (((g & 1u) * 2u + is16) * 8u)) & 255u;
                float d_eff = dm.x * float(sc_b & 15u), m_eff = -dm.y * float(sc_b >> 4u);
                int q4 = int((a32.w32[b32 + 4u + h * 8u + l] >> (g * 2u)) & 0x03030303u);
                [[unroll]] for (uint j = 0u; j < 7u; ++j)
                    temp[j][r] += fma(float(dotPacked4x8EXT(q4, int(bq[j]))) * bd[j], d_eff, ms[j] * m_eff);
            }
        }
    }
    [[unroll]] for (uint j = 0u; j < 7u; ++j) [[unroll]] for (uint r = 0u; r < NR; ++r) {
        float v = subgroupAdd(temp[j][r]);
        if (lane == 0u) sh[(j * NR + r) * NSG + sg] = v;
    }
    barrier();
    if (tid == 0u) {
        [[unroll]] for (uint j = 0u; j < 7u; ++j) [[unroll]] for (uint r = 0u; r < NR; ++r) {
            float s = 0.0; [[unroll]] for (uint k = 0u; k < NSG; ++k) s += sh[(j * NR + r) * NSG + k];
            dst.outd[j * p.M + first_row + r] = s;
        }
    }
}
)";
    emit(out, "spv_q2k_u32_n7_w32_r4", comp(q2k_u32, "q2k_u32_n7_w32_r4", {{"WG","32"},{"NR","4"}}));
    emit(out, "spv_q2k_u32_n7_w64_r4", comp(q2k_u32, "q2k_u32_n7_w64_r4", {{"WG","64"},{"NR","4"}}));

    const std::string q45k_n7 = std::string(DHDR) + R"(
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=1) readonly buffer BQ8 { uint q32[]; } bq8;
layout(binding=1) readonly buffer BS2 { vec2 bs[]; } bs2;
layout(binding=2) writeonly buffer D  { float outd[]; } dst;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
layout(local_size_x = WG, local_size_y = 1, local_size_z = 1) in;
const uint NSG = WG / 16u;
const uint BSZ = IS_Q5 == 1 ? 44u : 36u;
const uint QO_BASE = IS_Q5 == 1 ? 12u : 4u;
shared float sh[7u * NR * NSG];
void main() {
    uint tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint first_row = gl_WorkGroupID.x * NR;
    uint nb_k = p.K >> 8u, nb32 = p.K >> 5u, k_u32 = p.K >> 2u;
    uint h = lane >> 3u, l = lane & 7u, boff2 = p.boff >> 1u;
    float temp[7][NR];
    [[unroll]] for (uint j = 0u; j < 7u; ++j) [[unroll]] for (uint r = 0u; r < NR; ++r) temp[j][r] = 0.0;
    for (uint i = sg; i < nb_k; i += NSG) {
        [[unroll]] for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint g = p2 * 2u + h, s0 = 2u * g, s1 = s0 + 1u;
            uint sub0 = i * 8u + s0, sub1 = sub0 + 1u;
            uint bq0[7], bq1[7]; vec2 bds0[7], bds1[7];
            [[unroll]] for (uint j = 0u; j < 7u; ++j) {
                bq0[j]  = bq8.q32[j * k_u32 + sub0 * 8u + l];
                bq1[j]  = bq8.q32[j * k_u32 + sub1 * 8u + l];
                bds0[j] = bs2.bs[boff2 + j * nb32 + sub0];
                bds1[j] = bs2.bs[boff2 + j * nb32 + sub1];
            }
            [[unroll]] for (uint r = 0u; r < NR; ++r) {
                uint b32 = ((first_row + r) * nb_k + i) * BSZ;
                vec2 dm = unpackHalf2x16(a32.w32[b32]);
                uint sc0 = a32.w32[b32 + 1u], sc1 = a32.w32[b32 + 2u], sc2 = a32.w32[b32 + 3u];
                uint raw = a32.w32[b32 + QO_BASE + g * 8u + l];
                uint qlo = raw & 0x0F0F0F0Fu, qhi = (raw >> 4u) & 0x0F0F0F0Fu;
#if IS_Q5 == 1
                uint qh = a32.w32[b32 + 4u + l];
                qlo |= ((qh >> s0) & 0x01010101u) << 4u;
                qhi |= ((qh >> s1) & 0x01010101u) << 4u;
#endif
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
    [[unroll]] for (uint j = 0u; j < 7u; ++j) [[unroll]] for (uint r = 0u; r < NR; ++r) {
        float v = subgroupAdd(temp[j][r]);
        if (lane == 0u) sh[(j * NR + r) * NSG + sg] = v;
    }
    barrier();
    if (tid == 0u) {
        [[unroll]] for (uint j = 0u; j < 7u; ++j) [[unroll]] for (uint r = 0u; r < NR; ++r) {
            float s = 0.0; [[unroll]] for (uint k = 0u; k < NSG; ++k) s += sh[(j * NR + r) * NSG + k];
            dst.outd[j * p.M + first_row + r] = s;
        }
    }
}
)";
    emit(out, "spv_q4k_n7_w64_r2", comp(q45k_n7, "q4k_n7_w64_r2", {{"WG","64"},{"NR","2"},{"IS_Q5","0"}}));
    emit(out, "spv_q4k_n7_w64_r4", comp(q45k_n7, "q4k_n7_w64_r4", {{"WG","64"},{"NR","4"},{"IS_Q5","0"}}));
    emit(out, "spv_q5k_n7_w64_r2", comp(q45k_n7, "q5k_n7_w64_r2", {{"WG","64"},{"NR","2"},{"IS_Q5","1"}}));

    const std::string q6k_n7 = std::string(DHDR) + R"(
layout(binding=0) readonly buffer A16 { uint16_t w16[]; } a16;
layout(binding=1) readonly buffer BF  { vec4 b4[]; } bf;
layout(binding=2) writeonly buffer D  { float outd[]; } dst;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint stride_d; } p;
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;
const uint NSG = 2u, NR = 4u;
shared float sh[7u * NR * NSG];
void main() {
    uint tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint first_row = gl_WorkGroupID.x * NR;
    uint nb_k = p.K >> 8u, k_v4 = p.K >> 2u;
    uint h = lane >> 3u, l = lane & 7u;
    float temp[7][NR];
    [[unroll]] for (uint j = 0u; j < 7u; ++j) [[unroll]] for (uint r = 0u; r < NR; ++r) temp[j][r] = 0.0;
    for (uint i = sg; i < nb_k; i += NSG) {
        uint y0 = i * 64u + h * 32u + l;
        vec4 b0[7], b1[7], b2[7], b3[7];
        [[unroll]] for (uint j = 0u; j < 7u; ++j) {
            uint jb = j * k_v4 + y0;
            b0[j] = bf.b4[jb]; b1[j] = bf.b4[jb + 8u]; b2[j] = bf.b4[jb + 16u]; b3[j] = bf.b4[jb + 24u];
        }
        [[unroll]] for (uint r = 0u; r < NR; ++r) {
            if (first_row + r >= p.M) continue;
            uint b16 = ((first_row + r) * nb_k + i) * 105u;
            float d = unpackHalf2x16(uint(a16.w16[b16 + 104u])).x;
            uint ql0 = uint(a16.w16[b16 + h * 32u + l * 2u])      | (uint(a16.w16[b16 + h * 32u + l * 2u + 1u]) << 16u);
            uint ql1 = uint(a16.w16[b16 + h * 32u + 16u + l * 2u])| (uint(a16.w16[b16 + h * 32u + 16u + l * 2u + 1u]) << 16u);
            uint qh  = uint(a16.w16[b16 + 64u + h * 16u + l * 2u])| (uint(a16.w16[b16 + 64u + h * 16u + l * 2u + 1u]) << 16u);
            uint sc_base = b16 + 96u + h * 4u, sc_sh = (l >> 2u) * 8u;
            float sc0 = d * float((int((uint(a16.w16[sc_base + 0u]) >> sc_sh) & 255u) << 24) >> 24);
            float sc1 = d * float((int((uint(a16.w16[sc_base + 1u]) >> sc_sh) & 255u) << 24) >> 24);
            float sc2 = d * float((int((uint(a16.w16[sc_base + 2u]) >> sc_sh) & 255u) << 24) >> 24);
            float sc3 = d * float((int((uint(a16.w16[sc_base + 3u]) >> sc_sh) & 255u) << 24) >> 24);
            vec4 w0 = (vec4(unpack8((ql0 & 0x0F0F0F0Fu) | (((qh >> 0u) & 0x03030303u) << 4u))) - 32.0) * sc0;
            vec4 w1 = (vec4(unpack8((ql1 & 0x0F0F0F0Fu) | (((qh >> 2u) & 0x03030303u) << 4u))) - 32.0) * sc1;
            vec4 w2 = (vec4(unpack8(((ql0 >> 4u) & 0x0F0F0F0Fu) | (((qh >> 4u) & 0x03030303u) << 4u))) - 32.0) * sc2;
            vec4 w3 = (vec4(unpack8(((ql1 >> 4u) & 0x0F0F0F0Fu) | (((qh >> 6u) & 0x03030303u) << 4u))) - 32.0) * sc3;
            [[unroll]] for (uint j = 0u; j < 7u; ++j)
                temp[j][r] += dot(w0, b0[j]) + dot(w1, b1[j]) + dot(w2, b2[j]) + dot(w3, b3[j]);
        }
    }
    [[unroll]] for (uint j = 0u; j < 7u; ++j) [[unroll]] for (uint r = 0u; r < NR; ++r) {
        float v = subgroupAdd(temp[j][r]);
        if (lane == 0u) sh[(j * NR + r) * NSG + sg] = v;
    }
    barrier();
    if (tid == 0u) {
        [[unroll]] for (uint j = 0u; j < 7u; ++j) [[unroll]] for (uint r = 0u; r < NR; ++r) {
            if (first_row + r < p.M) {
                float s = sh[(j * NR + r) * NSG + 0u] + sh[(j * NR + r) * NSG + 1u];
                dst.outd[j * p.stride_d + first_row + r] = s;
            }
        }
    }
}
)";
    emit(out, "spv_q6k_n7_w32_r4", comp(q6k_n7, "q6k_n7_w32_r4", {}));

    // 23-24. Dual-output RMS (FP16 + q8_256 simultaneously!) so lossless QG FP16 + INT8 Q8_0 K+V share 1 pass!
    const std::string rms_dual = R"(
#version 450
#extension GL_EXT_control_flow_attributes : enable
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
#if POST_ADD == 1
layout(binding=0) readonly  buffer X    { vec4 v[]; } xbuf;
layout(binding=1) readonly  buffer WP   { vec4 v[]; } wpbuf;
layout(binding=2) readonly  buffer RIN  { vec4 v[]; } rbuf;
layout(binding=3) readonly  buffer WPRE { vec4 v[]; } wpre;
layout(binding=4) writeonly buffer ROUT { vec4 v[]; } rout;
layout(binding=5) writeonly buffer Y16  { uvec2 y[]; } y16;
layout(binding=6) writeonly buffer QU   { uint q[]; } qout;
layout(binding=6) writeonly buffer QF   { float d[]; } dout;
#else
layout(binding=0) readonly  buffer X    { vec4 v[]; } xbuf;
layout(binding=1) readonly  buffer WPRE { vec4 v[]; } wpre;
layout(binding=2) writeonly buffer Y16  { uvec2 y[]; } y16;
layout(binding=3) writeonly buffer QU   { uint q[]; } qout;
layout(binding=3) writeonly buffer QF   { float d[]; } dout;
#endif
layout(push_constant) uniform PC { uint K; uint N; uint boff; float eps_post; float eps_pre; uint pad; } p;
shared vec4  s_x[1664];
shared float sh[16];
void main() {
    uint row = gl_WorkGroupID.x, tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint k4 = p.K >> 2u, base = row * k4, nb = p.K >> 8u;
    float s1 = 0.0;
    for (uint i = tid; i < k4; i += 256u) { vec4 xv = xbuf.v[base + i]; s_x[i] = xv; s1 += dot(xv, xv); }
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
    if (tid < 16u) sh[tid] = 0.0;
    barrier();
    if (lane == 0u) sh[sg] = s2;
    barrier();
    float tot2 = 0.0; for (uint i = 0u; i < gl_NumSubgroups; ++i) tot2 += sh[i];
    inv_pre = inversesqrt(tot2 / float(p.K) + p.eps_pre);
#else
    inv_pre = inversesqrt(tot1 / float(p.K) + p.eps_pre);
#endif
    barrier();
    // 4 blocks in parallel (4 groups x 64 threads = 256 threads)
    uint grp = tid >> 6u, li = tid & 63u;
    for (uint blk0 = 0u; blk0 < nb; blk0 += 4u) {
        uint blk = blk0 + grp;
        bool valid = (blk < nb);
        uint idx4 = valid ? (blk * 64u + li) : 0u;
        vec4 z = vec4(0.0);
        float am = 0.0;
        if (valid) {
            z = s_x[idx4] * inv_pre * wpre.v[idx4];
            y16.y[base + idx4] = uvec2(packHalf2x16(z.xy), packHalf2x16(z.zw));
            vec4 az = abs(z);
            am = max(max(az.x, az.y), max(az.z, az.w));
        }
        am = subgroupMax(am);
        if (lane == 0u) sh[sg] = am;
        barrier();
        if (valid) {
            float m = 0.0;
            [[unroll]] for (uint i = 0u; i < 4u; ++i) m = max(m, sh[grp * 4u + i]);
            float d = m / 127.0, id = d > 0.0 ? (1.0 / d) : 0.0;
            ivec4 qv = clamp(ivec4(roundEven(z * id)), ivec4(-127), ivec4(127));
            qout.q[base + idx4] = (uint(qv.x)&255u)|((uint(qv.y)&255u)<<8)|((uint(qv.z)&255u)<<16)|((uint(qv.w)&255u)<<24);
            if (li == 0u) dout.d[p.boff + row * nb + blk] = d;
        }
        barrier();
    }
}
)";
    emit(out, "spv_rms_add_rms_f16_q8_256", comp(rms_dual, "rms_add_rms_f16_q8_256", {{"POST_ADD","1"}}));
    emit(out, "spv_rms_mul_f16_q8_256",     comp(rms_dual, "rms_mul_f16_q8_256",     {{"POST_ADD","0"}}));

    // 25. V4.1 IQ3_S N=7 WG16 NR4 (zero barrier, zero SLM! 0.575 ms = 99.3 GB/s vs V3.8 0.721 ms!)
    const std::string v41_iq3s_n7 = std::string(DHDR) + R"(
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=0) readonly buffer A16 { uint16_t w16[]; } a16;
layout(binding=0) readonly buffer A8  { uint8_t w8[]; } a8;
layout(binding=1) readonly buffer BQ8 { uint q32[]; } bq8;
layout(binding=1) readonly buffer BS  { float bs[]; } bsf;
layout(binding=2) writeonly buffer D  { float outd[]; } dst;
layout(binding=3) readonly buffer G   { uint g[]; } grid_s;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
layout(local_size_x = 16, local_size_y = 1, local_size_z = 1) in;
uint sg_p(uint idx, uint nib) {
    uint b = ((nib & 15u) * 0x00204081u) & 0x01010101u;
    return (grid_s.g[idx] ^ (b * 255u)) + b;
}
void main() {
    uint lane = gl_SubgroupInvocationID;
    uint first_row = gl_WorkGroupID.x * 4u;
    uint s = lane >> 1u, l0 = (lane & 1u) * 2u;
    uint nb_k = p.K >> 8u, k_u32 = p.K >> 2u, nb = p.K >> 5u;
    float temp[7][4];
    [[unroll]] for (uint j = 0u; j < 7u; ++j) [[unroll]] for (uint r = 0u; r < 4u; ++r) temp[j][r] = 0.0;
    for (uint i = 0u; i < nb_k; ++i) {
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
                uint row = first_row + n;
                uint base = ((row >> 7u) * nb_k + i) * 14080u + ((row & 127u) / 8u) * 880u;
                uint m = (row & 7u) >> 1u, stripe = s * 4u + m, ln = 4u * stripe + l;
                vec2 d = unpackHalf2x16(a32.w32[base / 4u + 216u + m]);
                uint sc = uint(a8.w8[base + 832u + stripe]);
                vec2 db = d * vec2(1u + 2u * (sc & 15u), 1u + 2u * (sc >> 4u));
                uint high = uint(a16.w16[base / 2u + 384u + stripe]);
                uint q = a32.w32[base / 4u + ln];
                uint sign = uint(a16.w16[base / 2u + 256u + ln]);
                [[unroll]] for (uint h = 0u; h < 2u; ++h) {
                    uint lo = q >> (16u * h), hi = high >> (8u * h + 2u * l), sgv = sign >> (8u * h);
                    int g0 = int(sg_p((lo & 255u) | ((hi & 1u) << 8u), sgv));
                    int g1 = int(sg_p(((lo >> 8u) & 255u) | ((hi & 2u) << 7u), sgv >> 4u));
                    [[unroll]] for (uint j = 0u; j < 7u; ++j)
                        temp[j][n+h] = fma(db[h] * bsd[j], float(dotPacked4x8EXT(g0, int(bv[j].x)) + dotPacked4x8EXT(g1, int(bv[j].y))), temp[j][n+h]);
                }
            }
        }
    }
    [[unroll]] for (uint j = 0u; j < 7u; ++j) [[unroll]] for (uint r = 0u; r < 4u; ++r) {
        float v = subgroupAdd(temp[j][r]);
        if (lane == 0u) dst.outd[j * p.M + first_row + r] = v;
    }
}
)";
    emit(out, "spv_v41_iq3s_n7_w16_r4", comp(v41_iq3s_n7, "v41_iq3s_n7_w16_r4", {}));

    // 26. V4.1 Q3_K N=7 WG128 NR4 A16 INTL (0.572 ms = 99.8 GB/s vs V3.8 0.746 ms!)
    const std::string v41_q3k_n7 = std::string(DHDR) + R"(
layout(binding=0) readonly buffer A16 { uint16_t w16[]; } a16;
layout(binding=1) readonly buffer BQ8 { uint q32[]; } bq8;
layout(binding=1) readonly buffer BS  { float bs[]; } bsf;
layout(binding=2) writeonly buffer D  { float outd[]; } dst;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
const uint NSG = 8u, NR = 4u;
shared float sh[7u * NR * NSG];
void main() {
    uint tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint first_row = gl_WorkGroupID.x * NR;
    uint nb_k = p.K >> 8u, nb32 = p.K >> 5u, k_u32 = p.K >> 2u;
    uint g = lane >> 3u, r8 = lane & 7u, is_half = r8 >> 2u;
    float temp[7][NR];
    [[unroll]] for (uint j = 0u; j < 7u; ++j) [[unroll]] for (uint r = 0u; r < NR; ++r) temp[j][r] = 0.0;
    for (uint i = sg; i < nb_k; i += NSG) {
        uint sub0 = i * 8u + g * 4u;
        [[unroll]] for (uint jj = 0u; jj < 4u; ++jj) {
            uint bq[7]; float bd[7];
            [[unroll]] for (uint j = 0u; j < 7u; ++j) {
                bq[j] = bq8.q32[j * k_u32 + (sub0 + jj) * 8u + r8];
                bd[j] = bsf.bs[p.boff + j * nb32 + sub0 + jj];
            }
            [[unroll]] for (uint r = 0u; r < NR; ++r) {
                uint b16 = ((first_row + r) * nb_k + i) * 55u;
                uint qs_u = b16 + 16u + g * 16u + r8 * 2u, hm_u = b16 + r8 * 2u;
                uint qs = uint(a16.w16[qs_u]) | (uint(a16.w16[qs_u + 1u]) << 16u);
                uint hm = uint(a16.w16[hm_u]) | (uint(a16.w16[hm_u + 1u]) << 16u);
                uint lo_u = b16 + 48u + (jj >= 2u ? 2u : 0u);
                uint lo_all = uint(a16.w16[lo_u]) | (uint(a16.w16[lo_u + 1u]) << 16u);
                uint hi_all = uint(a16.w16[b16 + 52u]) | (uint(a16.w16[b16 + 53u]) << 16u);
                uint lo = (g == 0u ? lo_all : (lo_all >> 4u)) & 0x0F0F0F0Fu;
                uint sc4 = lo | (((hi_all >> (g * 4u + (jj >= 2u ? 2u : 0u))) & 0x03030303u) << 4u);
                float d = unpackHalf2x16(uint(a16.w16[b16 + 54u])).x;
                uint v = ((qs >> (jj * 2u)) & 0x03030303u) | (((hm >> (jj + g * 4u)) & 0x01010101u) << 2u);
                int w = int(((v | 0x80808080u) - 0x04040404u) ^ 0x80808080u);
                float scf = d * float(int((sc4 >> (((jj & 1u) * 2u + is_half) * 8u)) & 255u) - 32);
                [[unroll]] for (uint j = 0u; j < 7u; ++j)
                    temp[j][r] = fma(float(dotPacked4x8EXT(w, int(bq[j]))) * bd[j], scf, temp[j][r]);
            }
        }
    }
    [[unroll]] for (uint j = 0u; j < 7u; ++j) [[unroll]] for (uint r = 0u; r < NR; ++r) {
        float v = subgroupAdd(temp[j][r]);
        if (lane == 0u) sh[(j * NR + r) * NSG + sg] = v;
    }
    barrier();
    if (tid == 0u) [[unroll]] for (uint j = 0u; j < 7u; ++j) [[unroll]] for (uint r = 0u; r < NR; ++r) {
        float s = 0.0; [[unroll]] for (uint k = 0u; k < NSG; ++k) s += sh[(j * NR + r) * NSG + k];
        dst.outd[j * p.M + first_row + r] = s;
    }
}
)";
    emit(out, "spv_v41_q3k_n7_w128_r4", comp(v41_q3k_n7, "v41_q3k_n7_w128_r4", {}));

    // 27. V4.1 Q8_0 K+V fused N=7 WG16 NR1 (0 barriers, reads q8_soa_ds vec2.x to share attn_q prep!)
    const std::string v41_q8_kv_n7 = std::string(DHDR) + R"(
layout(binding=0) readonly buffer AK16 { uint16_t w16[]; } ak16;
layout(binding=1) readonly buffer AV16 { uint16_t w16[]; } av16;
layout(binding=2) readonly buffer BQ8  { uint q32[]; } bq8;
layout(binding=2) readonly buffer BS2  { vec2 bs[]; } bs2;
layout(binding=3) writeonly buffer DK  { float y[]; } dk;
layout(binding=4) writeonly buffer DV  { float y[]; } dv;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
layout(local_size_x = 16, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint lane = gl_SubgroupInvocationID, wg = gl_WorkGroupID.x;
    bool is_v = (wg >= p.M);
    uint row = is_v ? (wg - p.M) : wg;
    uint nb = p.K >> 5u, k_u32 = p.K >> 2u, boff2 = p.boff >> 1u;
    uint blk_off = lane >> 3u, r8 = lane & 7u;
    float temp[7]; [[unroll]] for (uint j = 0u; j < 7u; ++j) temp[j] = 0.0;
    for (uint ib = blk_off; ib < nb; ib += 2u) {
        uint b16 = (row * nb + ib) * 17u;
        float d = unpackHalf2x16(uint(is_v ? av16.w16[b16] : ak16.w16[b16])).x;
        uint w0 = uint(is_v ? av16.w16[b16 + 1u + r8 * 2u] : ak16.w16[b16 + 1u + r8 * 2u]);
        uint w1 = uint(is_v ? av16.w16[b16 + 2u + r8 * 2u] : ak16.w16[b16 + 2u + r8 * 2u]);
        int q = int(w0 | (w1 << 16u));
        [[unroll]] for (uint j = 0u; j < 7u; ++j) {
            int bq = int(bq8.q32[j * k_u32 + ib * 8u + r8]);
            float bd = bs2.bs[boff2 + j * nb + ib].x;
            temp[j] = fma(float(dotPacked4x8EXT(q, bq)) * bd, d, temp[j]);
        }
    }
    [[unroll]] for (uint j = 0u; j < 7u; ++j) {
        float v = subgroupAdd(temp[j]);
        if (lane == 0u) { if (is_v) dv.y[j * p.M + row] = v; else dk.y[j * p.M + row] = v; }
    }
}
)";
    emit(out, "spv_v41_q8_kv_n7_w16", comp(v41_q8_kv_n7, "v41_q8_kv_n7_w16", {}));

    // 28. V4.1 zero-SLM RMS_ADD_RMS_Q8_256 (K=6656, 0 s_x SLM!)
    const std::string v41_rms_reg = R"(
#version 450
#extension GL_EXT_control_flow_attributes : enable
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly  buffer X    { vec4 v[]; } xbuf;
layout(binding=1) readonly  buffer WP   { vec4 v[]; } wpbuf;
layout(binding=2) readonly  buffer RIN  { vec4 v[]; } rbuf;
layout(binding=3) readonly  buffer WPRE { vec4 v[]; } wpre;
layout(binding=4) writeonly buffer ROUT { vec4 v[]; } rout;
layout(binding=5) writeonly buffer QU   { uint q[]; } qout;
layout(binding=5) writeonly buffer QF   { float d[]; } dout;
layout(push_constant) uniform PC { uint K; uint N; uint boff; float eps_post; float eps_pre; uint pad; } p;
shared float sh[16];
void main() {
    uint row = gl_WorkGroupID.x, tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint base = row * 1664u;
    vec4 xv[7];
    float s1 = 0.0;
    [[unroll]] for (uint k = 0u; k < 7u; ++k) {
        uint i = k * 256u + tid;
        vec4 v = (i < 1664u) ? xbuf.v[base + i] : vec4(0.0);
        xv[k] = v; s1 += dot(v, v);
    }
    s1 = subgroupAdd(s1); if (lane == 0u) sh[sg] = s1; barrier();
    float tot1 = 0.0; [[unroll]] for (uint i = 0u; i < 16u; ++i) tot1 += sh[i];
    float inv_post = inversesqrt(tot1 / 6656.0 + p.eps_post);
    float s2 = 0.0;
    [[unroll]] for (uint k = 0u; k < 7u; ++k) {
        uint i = k * 256u + tid;
        if (i < 1664u) {
            vec4 yv = xv[k] * inv_post * wpbuf.v[i] + rbuf.v[base + i];
            rout.v[base + i] = yv; xv[k] = yv; s2 += dot(yv, yv);
        }
    }
    s2 = subgroupAdd(s2); if (lane == 0u) sh[sg] = s2; barrier();
    float tot2 = 0.0; [[unroll]] for (uint i = 0u; i < 16u; ++i) tot2 += sh[i];
    float inv_pre = inversesqrt(tot2 / 6656.0 + p.eps_pre);
    uint sg0 = sg & ~3u;
    [[unroll]] for (uint k = 0u; k < 7u; ++k) {
        uint i = k * 256u + tid;
        vec4 zv = (i < 1664u) ? (xv[k] * inv_pre * wpre.v[i]) : vec4(0.0);
        vec4 az = abs(zv);
        float m = subgroupMax(max(max(az.x, az.y), max(az.z, az.w)));
        if (lane == 0u) sh[sg] = m;
        barrier();
        if (i < 1664u) {
            float d = max(max(sh[sg0], sh[sg0+1u]), max(sh[sg0+2u], sh[sg0+3u])) / 127.0;
            float id = d > 0.0 ? (1.0 / d) : 0.0;
            ivec4 qv = clamp(ivec4(roundEven(zv * id)), ivec4(-127), ivec4(127));
            qout.q[base + i] = (uint(qv.x)&255u)|((uint(qv.y)&255u)<<8)|((uint(qv.z)&255u)<<16)|((uint(qv.w)&255u)<<24);
            if ((tid & 63u) == 0u) dout.d[p.boff + row * 26u + (i >> 6u)] = d;
        }
        if (k + 1u < 7u) barrier();
    }
}
)";
    emit(out, "spv_v41_rms_add_rms_reg256", comp(v41_rms_reg, "v41_rms_add_rms_reg256", {}));

    // 29-32. V4.1 FA_EXACT_K + V_I8 (100% lossless Q4_0 K + per-token dk, rel=9.3e-04, tok0_rel=7.4e-08!)
    const std::string v41_kv_exk = R"(
#version 450
#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer KU16 { uint16_t u16[]; } kbuf;
layout(binding=1) readonly buffer VU16 { uint16_t u16[]; } vbuf;
layout(binding=2) readonly buffer M16  { uint16_t m[]; } mbuf;
layout(binding=3) writeonly buffer KI8 { uvec4 k[]; } ko;
layout(binding=4) writeonly buffer DK  { float d[]; } dko;
layout(binding=5) writeonly buffer VI8T { uint v[]; } vo;
layout(binding=6) writeonly buffer SCV { float s[]; } scvo;
layout(push_constant) uniform PC {
    uint N_q, KV, H_q, H_kv;
    uint gqa, q_nb1, q_nb2, m_nb1;
    uint k_nb1_u16, k_nb2_u16, v_nb1_u16, v_nb2_u16;
    float scale; uint has_mask, pad0, pad1;
} p;
const uint VTSTR = BC / 4u;
shared float sdv[BC * 4u], mv[4];
shared uint tile_active;
void main() {
    uint tid = gl_LocalInvocationID.x, tile = gl_WorkGroupID.x, h_kv = gl_WorkGroupID.y;
    uint kv0 = tile * BC, n_tiles = (p.KV + BC - 1u) / BC;
    if (p.has_mask != 0u) {
        if (tid == 0u) tile_active = 0u;
        barrier();
        uint active_loc = 0u, kv_end = min(kv0 + BC, p.KV);
        if (kv0 + (tid & (BC - 1u)) < kv_end) {
            uint c = kv0 + (tid & (BC - 1u));
            for (uint tq = 0u; tq < p.N_q; tq += 64u) {
                if (unpackHalf2x16(uint(mbuf.m[tq * p.m_nb1 + c])).x > -1e4) { active_loc = 1u; break; }
            }
            if (active_loc == 0u && p.N_q > 1u && unpackHalf2x16(uint(mbuf.m[(p.N_q - 1u) * p.m_nb1 + c])).x > -1e4) active_loc = 1u;
        }
        if (active_loc != 0u) atomicOr(tile_active, 1u);
        barrier();
        if (tile_active == 0u) return;
    }
    uint k_tile_base = (h_kv * n_tiles + tile) * BC * 8u;
    uint dk_tile_base = (h_kv * n_tiles + tile) * 4u * BC;
    for (uint i = tid; i < BC * 4u; i += 128u) {
        uint c = i >> 2u, blk = i & 3u, pos = kv0 + c;
        float dk = 0.0;
        uint q_lo[4] = uint[4](0u,0u,0u,0u), q_hi[4] = uint[4](0u,0u,0u,0u);
        if (pos < p.KV) {
            uint kb = pos * p.k_nb1_u16 + h_kv * p.k_nb2_u16 + blk * 9u;
            dk = unpackHalf2x16(uint(kbuf.u16[kb])).x;
            [[unroll]] for (uint j = 0u; j < 4u; ++j) {
                uint raw = uint(kbuf.u16[kb+1u+j*2u]) | (uint(kbuf.u16[kb+2u+j*2u]) << 16u);
                uint lo = 0u, hi = 0u;
                [[unroll]] for (uint b = 0u; b < 4u; ++b) {
                    lo |= (uint(int((raw>>(b*8u))&15u)-8) & 255u) << (b*8u);
                    hi |= (uint(int((raw>>(b*8u+4u))&15u)-8) & 255u) << (b*8u);
                }
                q_lo[j] = lo; q_hi[j] = hi;
            }
        }
        dko.d[dk_tile_base + blk * BC + c] = dk;
        ko.k[k_tile_base + c * 8u + blk * 2u + 0u] = uvec4(q_lo[0], q_lo[1], q_lo[2], q_lo[3]);
        ko.k[k_tile_base + c * 8u + blk * 2u + 1u] = uvec4(q_hi[0], q_hi[1], q_hi[2], q_hi[3]);
    }
    for (uint i = tid; i < BC * 4u; i += 128u) {
        uint c = i >> 2u, blk = i & 3u, pos = kv0 + c;
        sdv[i] = (pos < p.KV) ? unpackHalf2x16(uint(vbuf.u16[pos * p.v_nb1_u16 + h_kv * p.v_nb2_u16 + blk * 9u])).x : 0.0;
    }
    barrier();
    if (tid < 4u) {
        float mx = 0.0; for (uint c = 0u; c < BC; ++c) mx = max(mx, sdv[c * 4u + tid]);
        mv[tid] = mx; scvo.s[(h_kv * n_tiles + tile) * 4u + tid] = mx / 15.0;
    }
    barrier();
    uint v_tile_base = (h_kv * n_tiles + tile) * 128u * VTSTR;
    for (uint i = tid; i < (BC / 4u) * 4u; i += 128u) {
        uint c4 = i >> 2u, blk = i & 3u, c0 = c4 * 4u;
        float md = mv[blk], inv_m = (md > 0.0) ? (15.0 / md) : 0.0;
        float f0=sdv[(c0+0u)*4u+blk]*inv_m, f1=sdv[(c0+1u)*4u+blk]*inv_m, f2=sdv[(c0+2u)*4u+blk]*inv_m, f3=sdv[(c0+3u)*4u+blk]*inv_m;
        uint b0 = (kv0+c0)*p.v_nb1_u16 + h_kv*p.v_nb2_u16 + blk*9u, st = p.v_nb1_u16;
        bool ok0=kv0+c0<p.KV, ok1=kv0+c0+1u<p.KV, ok2=kv0+c0+2u<p.KV, ok3=kv0+c0+3u<p.KV;
        [[unroll]] for (uint j = 0u; j < 8u; ++j) {
            uint r0=ok0?uint(vbuf.u16[b0+1u+j]):0u, r1=ok1?uint(vbuf.u16[b0+st+1u+j]):0u;
            uint r2=ok2?uint(vbuf.u16[b0+2u*st+1u+j]):0u, r3=ok3?uint(vbuf.u16[b0+3u*st+1u+j]):0u;
            uint shifts[4]=uint[4](0u,8u,4u,12u), doffs[4]=uint[4](j*2u,j*2u+1u,16u+j*2u,16u+j*2u+1u);
            [[unroll]] for (uint t = 0u; t < 4u; ++t) {
                uint sh = shifts[t];
                int q0=clamp(int(roundEven((float((r0>>sh)&15u)-8.0)*f0)), -127, 127);
                int q1=clamp(int(roundEven((float((r1>>sh)&15u)-8.0)*f1)), -127, 127);
                int q2=clamp(int(roundEven((float((r2>>sh)&15u)-8.0)*f2)), -127, 127);
                int q3=clamp(int(roundEven((float((r3>>sh)&15u)-8.0)*f3)), -127, 127);
                vo.v[v_tile_base + (blk*32u+doffs[t])*VTSTR + c4] = (uint(q0)&255u)|((uint(q1)&255u)<<8)|((uint(q2)&255u)<<16)|((uint(q3)&255u)<<24);
            }
        }
    }
}
)";
    emit(out, "spv_v41_kv_exk_bc64", comp(v41_kv_exk, "v41_kv_exk_bc64", {{"BC","64"}}));
    emit(out, "spv_v41_kv_exk_bc32", comp(v41_kv_exk, "v41_kv_exk_bc32", {{"BC","32"}}));

    const std::string v41_fa_exk = R"(
#version 450
#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_quad : require
#extension GL_KHR_shader_subgroup_clustered : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : enable
const uint NUM_SG = WG / 16u, TOKS_PER_WG = NUM_SG / 2u;
layout(local_size_x = WG, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer QF   { vec4 q4[]; } qbuf;
layout(binding=1) readonly buffer KI8  { uvec4 k[]; } kbuf;
layout(binding=2) readonly buffer DK   { float d[]; } dkbuf;
layout(binding=3) readonly buffer VI8T { uvec4 v[]; } vbuf;
layout(binding=4) readonly buffer SCV  { float s[]; } scvbuf;
layout(binding=5) readonly buffer M16  { uint16_t m[]; } mbuf;
layout(binding=6) writeonly buffer OF  { vec4 o4[]; } obuf;
layout(push_constant) uniform PC {
    uint N_q, KV, H_q, H_kv;
    uint gqa, q_nb1, q_nb2, m_nb1;
    uint k_nb1_u16, k_nb2_u16, v_nb1_u16, v_nb2_u16;
    float scale; uint has_mask, pad0, pad1;
} p;
const uint TM = 8u, TN = 16u, TK = 32u, NT = BC / 16u, KSTEPS = BC / 32u;
const uint KSTR = 32u, VTSTR = BC / 4u, PSTR = BC / 4u;
const float LOG2E = 1.4426950408889634;
shared uint s_k[BC * KSTR];
shared float s_dk[4u * BC];
shared uint s_vt[128u * VTSTR];
#if PACK == 0
shared uint8_t s_p8[NUM_SG * 8u * BC];
#else
shared uint s_p[NUM_SG * 8u * PSTR];
#endif
shared uint s_qtmp[NUM_SG * 8u * 8u];
float s_max16(float v) {
    v=max(v,subgroupQuadSwapHorizontal(v)); v=max(v,subgroupQuadSwapVertical(v));
    v=max(v,subgroupShuffleXor(v,4u)); return max(v,subgroupShuffleXor(v,8u));
}
float s_sum16(float v) {
    v+=subgroupQuadSwapHorizontal(v); v+=subgroupQuadSwapVertical(v);
    v+=subgroupShuffleXor(v,4u); return v+subgroupShuffleXor(v,8u);
}
void main() {
    uint tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint lin = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint h_kv = lin % p.H_kv, tok_base = (lin / p.H_kv) * TOKS_PER_WG;
    uint tok = tok_base + (sg >> 1u), sg_h0 = (sg & 1u) * 8u;
    uint n_tiles = (p.KV + BC - 1u) / BC;
    float scale_log2 = p.scale * LOG2E;
    float qd[8];
    coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> cq[4];
    {
        float invq[8];
        [[unroll]] for (uint r = 0u; r < 8u; ++r) {
            uint h_q = h_kv * p.gqa + sg_h0 + r; float ml = 0.0;
            if (tok < p.N_q) [[unroll]] for (uint j = 0u; j < 2u; ++j) {
                vec4 v = qbuf.q4[h_q * p.q_nb2 + tok * p.q_nb1 + lane + j * 16u];
                ml = max(ml, max(max(abs(v.x),abs(v.y)), max(abs(v.z),abs(v.w))));
            }
            float dq = s_max16(ml) / 127.0; invq[r] = dq > 0.0 ? 1.0/dq : 0.0; qd[r] = dq * scale_log2;
        }
        [[unroll]] for (uint b = 0u; b < 4u; ++b) {
            [[unroll]] for (uint r = 0u; r < 8u; ++r) if (lane < 8u) {
                uint h_q = h_kv * p.gqa + sg_h0 + r;
                vec4 v = (tok < p.N_q) ? qbuf.q4[h_q * p.q_nb2 + tok * p.q_nb1 + b * 8u + lane] : vec4(0.0);
                float iv = invq[r];
                int i0=int(roundEven(v.x*iv)), i1=int(roundEven(v.y*iv)), i2=int(roundEven(v.z*iv)), i3=int(roundEven(v.w*iv));
                s_qtmp[(sg*8u+r)*8u+lane] = (uint(i0)&255u)|((uint(i1)&255u)<<8)|((uint(i2)&255u)<<16)|((uint(i3)&255u)<<24);
            }
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
            coopMatLoad(cq[b], s_qtmp, sg*64u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
        }
    }
    float o_acc[64]; [[unroll]] for (uint i = 0u; i < 64u; ++i) o_acc[i] = 0.0;
    float m_row[8], l_row[8]; [[unroll]] for (uint r = 0u; r < 8u; ++r) { m_row[r] = -1e30; l_row[r] = 0.0; }
    uint bsh = (lane & 3u) * 8u;
    for (uint tile = 0u; tile < n_tiles; ++tile) {
        uint kv0 = tile * BC;
        bool full_unmasked = (kv0 + BC <= p.KV);
        if (p.has_mask != 0u) {
            uint tok_lo = min(tok_base, p.N_q - 1u), tok_hi = min(tok_base + TOKS_PER_WG - 1u, p.N_q - 1u);
            uint kv_last = min(kv0 + BC - 1u, p.KV - 1u);
            float m_lo0 = unpackHalf2x16(uint(mbuf.m[tok_lo * p.m_nb1 + kv0])).x;
            float m_hi0 = unpackHalf2x16(uint(mbuf.m[tok_hi * p.m_nb1 + kv0])).x;
            float m_lo1 = unpackHalf2x16(uint(mbuf.m[tok_lo * p.m_nb1 + kv_last])).x;
            float m_hi1 = unpackHalf2x16(uint(mbuf.m[tok_hi * p.m_nb1 + kv_last])).x;
            if (kv0 > 0u && m_lo0 < -1e4 && m_hi0 < -1e4 && m_lo1 < -1e4 && m_hi1 < -1e4) continue;
            full_unmasked = full_unmasked && (m_lo0 == 0.0 && m_hi0 == 0.0 && m_lo1 == 0.0 && m_hi1 == 0.0);
        }
        uint kb4 = (h_kv * n_tiles + tile) * BC * 8u;
        uint dkb = (h_kv * n_tiles + tile) * 4u * BC;
        uint vb4 = (h_kv * n_tiles + tile) * 128u * (VTSTR / 4u);
        [[unroll]] for (uint i = tid; i < BC * 8u; i += WG) {
            uvec4 q = kbuf.k[kb4 + i]; s_k[i*4u+0u]=q.x; s_k[i*4u+1u]=q.y; s_k[i*4u+2u]=q.z; s_k[i*4u+3u]=q.w;
        }
        [[unroll]] for (uint i = tid; i < 4u * BC; i += WG) s_dk[i] = dkbuf.d[dkb + i];
        [[unroll]] for (uint i = tid; i < 128u * (VTSTR / 4u); i += WG) {
            uvec4 q = vbuf.v[vb4 + i]; s_vt[i*4u+0u]=q.x; s_vt[i*4u+1u]=q.y; s_vt[i*4u+2u]=q.z; s_vt[i*4u+3u]=q.w;
        }
        barrier();
        float sv[NT * 8u]; [[unroll]] for (uint i = 0u; i < NT * 8u; ++i) sv[i] = 0.0;
        [[unroll]] for (uint b = 0u; b < 4u; ++b) {
            [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
                coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> ck;
                coopMatLoad(ck, s_k, (nt * 16u) * KSTR + b * 8u, KSTR, gl_CooperativeMatrixLayoutColumnMajor);
                coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> ci = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
                ci = coopMatMulAdd(cq[b], ck, ci);
                float dkc = s_dk[b * BC + nt * 16u + lane];
                [[unroll]] for (uint r = 0u; r < 8u; ++r) sv[nt * 8u + r] = fma(float(ci[r]), qd[r] * dkc, sv[nt * 8u + r]);
            }
        }
        if (!full_unmasked) {
            [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
                uint kpos = kv0 + nt * 16u + lane; float mv_ = -1e30;
                if (tok < p.N_q && kpos < p.KV) mv_ = (p.has_mask != 0u) ? (unpackHalf2x16(uint(mbuf.m[tok * p.m_nb1 + kpos])).x * LOG2E) : 0.0;
                [[unroll]] for (uint r = 0u; r < 8u; ++r) sv[nt * 8u + r] = (mv_ > -1e4) ? (sv[nt * 8u + r] + mv_) : -1e30;
            }
        }
        float alpha_r[8]; bool any_r = false;
        [[unroll]] for (uint r = 0u; r < 8u; ++r) {
            float ml = sv[r]; [[unroll]] for (uint nt = 1u; nt < NT; ++nt) ml = max(ml, sv[nt*8u+r]);
            float mx = s_max16(ml), m_new = max(m_row[r], mx);
            float corr = (m_row[r] > -1e29) ? ((m_new > m_row[r]) ? exp2(m_row[r] - m_new) : 1.0) : 0.0;
            alpha_r[r] = corr; if (corr != 1.0) any_r = true;
            float l_loc = 0.0;
            [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
                float pv = (sv[nt*8u+r] > -1e29 && m_new > -1e29) ? exp2(max(sv[nt*8u+r] - m_new, -16.0)) : 0.0;
                l_loc += pv;
                uint pq = uint(int(pv * 127.0 + 0.5));
#if PACK == 0
                s_p8[(sg * 8u + r) * BC + nt * 16u + lane] = uint8_t(pq);
#else
                uint pk = subgroupClusteredOr(pq << bsh, 4u);
                if ((lane & 3u) == 0u) s_p[(sg * 8u + r) * PSTR + nt * 4u + (lane >> 2u)] = pk;
#endif
            }
            l_row[r] = l_row[r] * corr + s_sum16(l_loc); m_row[r] = m_new;
        }
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
        if (any_r) [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) [[unroll]] for (uint r = 0u; r < 8u; ++r) o_acc[dt*8u+r] *= alpha_r[r];
        coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> pa[KSTEPS];
        [[unroll]] for (uint ks = 0u; ks < KSTEPS; ++ks) {
#if PACK == 0
            coopMatLoad(pa[ks], s_p8, sg * 8u * BC + ks * 32u, BC, gl_CooperativeMatrixLayoutRowMajor);
#else
            coopMatLoad(pa[ks], s_p,  sg * 8u * PSTR + ks * 8u, PSTR, gl_CooperativeMatrixLayoutRowMajor);
#endif
        }
        uint scv_b = (h_kv * n_tiles + tile) * 4u;
        [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) {
            float vsc = scvbuf.s[scv_b + (dt >> 1u)] / 127.0;
            coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> co = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
            [[unroll]] for (uint ks = 0u; ks < KSTEPS; ++ks) {
                coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cv;
                coopMatLoad(cv, s_vt, (dt * 16u) * VTSTR + ks * 8u, VTSTR, gl_CooperativeMatrixLayoutColumnMajor);
                co = coopMatMulAdd(pa[ks], cv, co);
            }
            [[unroll]] for (uint r = 0u; r < 8u; ++r) o_acc[dt*8u+r] = fma(float(co[r]), vsc, o_acc[dt*8u+r]);
        }
        if (tile + 1u < n_tiles) barrier();
    }
    if (tok < p.N_q) [[unroll]] for (uint r = 0u; r < 8u; ++r) {
        float invl = (l_row[r] > 0.0) ? (1.0 / l_row[r]) : 0.0;
        uint h_q = h_kv * p.gqa + sg_h0 + r;
        [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) {
            float v = o_acc[dt * 8u + r] * invl;
            float v1 = subgroupQuadSwapHorizontal(v), v2 = subgroupQuadSwapVertical(v), v3 = subgroupQuadSwapHorizontal(v2);
            if ((lane & 3u) == 0u) obuf.o4[(tok * p.H_q + h_q) * 32u + dt * 4u + (lane >> 2u)] = vec4(v, v1, v2, v3);
        }
    }
}
)";
    emit(out, "spv_v41_fa_exk_bc64", comp(v41_fa_exk, "v41_fa_exk_bc64", {{"BC","64"},{"WG","256"},{"PACK","1"}}));
    emit(out, "spv_v41_fa_exk_bc32", comp(v41_fa_exk, "v41_fa_exk_bc32", {{"BC","32"},{"WG","128"},{"PACK","0"}}));

    std::fclose(out);
    std::printf("Wrote v40_spv.h\n");
    return 0;
}
