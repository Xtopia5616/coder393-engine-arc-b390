// Generate v48_spv.h (strictly isolated B390 V4.8 shaders):
//   Track B: serp_half K-order + zero-barrier vec4 FP32 dst stores on active V4.7r prefill GEMMs:
//     - spv_v48_iq3s_pk_r4c1_pf2_{gate,up_ip,up_sep}  (uvec2 packed f16 out unchanged)
//     - spv_v48_q3k_pk_r4c1_pf2                        (vec4 f32 out)
//     - spv_v48_{q4k,q5k}_pk_r4c1_pf2                  (buf_da[st_d] fix + vec4 f32 out)
//     - spv_v48_{q4k,q5k}_g_sig_pk_r4c1_pf2            (buf_da[st_d] fix + uint packed f16 out)
//   Track A: FA_DEC 5-shuffle raw Q4_0 V-path exchange + NO_SP (36 KiB -> 32 KiB SLM, rel_L2=0.00e+00):
//     - spv_v48_fa_dec_vmag_t128
//     - spv_v48_fa_dec_vmag_skip16_t128
//     - spv_v48_fa_dec_df2_vmag_wg64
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

static const char *MAP_K_GLSL = R"(
uint map_k(uint ki, uint nb_k, uint gm_id) {
    bool rev = (gm_id & 1u) != 0u;
    uint ph = ((gm_id & 2u) != 0u) ? (nb_k >> 1u) : 0u;
    uint x = (rev ? (nb_k - 1u - ki) : ki) + ph;
    return (x >= nb_k) ? (x - nb_k) : x;
}
)";

int main() {
    FILE *out = std::fopen("v48_spv.h", "w");
    if (!out) return 2;
    std::fprintf(out, "#pragma once\n#include <cstdint>\n");

    // 1. IQ3_S PACKED_B r4c1 PF=2 + serp_half
    const std::string iq3s_pk = std::string(HDR) + R"(
layout(local_size_x = 1024, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A32 { uint w32[]; } ag32;
layout(binding=0) readonly buffer A16 { uint16_t w16[]; } ag16;
layout(binding=0) readonly buffer A8  { uint8_t w8[]; } ag8;
layout(binding=1) readonly buffer BS  { float bs[]; } bscale;
#if MODE == 1
layout(binding=2) buffer D_U32 { uvec2 outu[]; } du2;
layout(binding=4) readonly buffer BPK { uvec4 b128[]; } bpk;
#elif MODE == 2
layout(binding=2) readonly buffer G_U32 { uvec2 outu[]; } gu2;
layout(binding=4) writeonly buffer D_U32 { uvec2 outu[]; } du2;
layout(binding=5) readonly buffer BPK { uvec4 b128[]; } bpk;
#else
layout(binding=2) writeonly buffer D_U32 { uvec2 outu[]; } du2;
layout(binding=4) readonly buffer BPK { uvec4 b128[]; } bpk;
#endif
layout(binding=3) readonly buffer G { uint g[]; } grid_s;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
const uint BM = 64u, BN = 512u, WM = NR * 8u, WN = NC * 16u, TM = 8u, TN = 16u, TK = 32u;
shared uint  s_grid[512];
shared uint  buf_a[2][BM * 8u * 4u];
shared float buf_da[2][BM];
shared float buf_db[2][BN];
)" + MAP_K_GLSL + R"(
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
    uint col_base = gl_WorkGroupID.x * BN, gm_id = gl_WorkGroupID.y, gm_base = gm_id * BM;
    if (gm_base >= p.M || col_base >= p.N) return;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint wr = sg % WR, wc = sg / WR;
    uint nb_k = p.K >> 8, npad16 = (p.N + 15u) & ~15u, cbase = col_base + wc * WN;
    uint cb_safe[NC];
    [[unroll]] for (uint c = 0u; c < NC; ++c) cb_safe[c] = min(cbase + c * TN, npad16 - 16u);
    float sums[32]; [[unroll]] for (uint i = 0u; i < 32u; ++i) sums[i] = 0.0;
    uint ib0 = map_k(0u, nb_k, gm_id);
    load_d(0u, gm_base, ib0, col_base, tid, nb_k);
    load_iq_half(0u, gm_base, ib0, 0u, tid, nb_k);
    barrier();
    for (uint ki = 0u; ki < nb_k; ++ki) {
        uint cur = ki & 1u, nxt = cur ^ 1u, ib_k = map_k(ki, nb_k, gm_id);
        coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> i_cm[4];
        [[unroll]] for (uint i = 0u; i < 4u; ++i) i_cm[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
        coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb_cur[NC], cb_nxt[NC];
        [[unroll]] for (uint c = 0u; c < NC; ++c)
            coopMatLoad(cb_cur[c], bpk.b128, ((ib_k*8u)*npad16 + cb_safe[c])*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
        load_iq_half(1u, gm_base, ib_k, 4u, tid, nb_k);
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[NR];
            [[unroll]] for (uint r = 0u; r < NR; ++r)
                coopMatLoad(ca[r], buf_a[0], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            [[unroll]] for (uint c = 0u; c < NC; ++c)
                coopMatLoad(cb_nxt[c], bpk.b128, ((ib_k*8u+ss+1u)*npad16 + cb_safe[c])*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint r = 0u; r < NR; ++r) [[unroll]] for (uint c = 0u; c < NC; ++c)
                i_cm[r*NC+c] = coopMatMulAdd(ca[r], cb_cur[c], i_cm[r*NC+c]);
            [[unroll]] for (uint c = 0u; c < NC; ++c) cb_cur[c] = cb_nxt[c];
        }
        barrier();
        if (ki + 1u < nb_k) {
            uint ib_n = map_k(ki + 1u, nb_k, gm_id);
            load_d(nxt, gm_base, ib_n, col_base, tid, nb_k);
            load_iq_half(0u, gm_base, ib_n, 0u, tid, nb_k);
        }
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[NR];
            [[unroll]] for (uint r = 0u; r < NR; ++r)
                coopMatLoad(ca[r], buf_a[1], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            if (ss < 3u) { [[unroll]] for (uint c = 0u; c < NC; ++c) coopMatLoad(cb_nxt[c], bpk.b128, ((ib_k*8u+5u+ss)*npad16 + cb_safe[c])*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor); }
            [[unroll]] for (uint r = 0u; r < NR; ++r) [[unroll]] for (uint c = 0u; c < NC; ++c)
                i_cm[r*NC+c] = coopMatMulAdd(ca[r], cb_cur[c], i_cm[r*NC+c]);
            if (ss < 3u) { [[unroll]] for (uint c = 0u; c < NC; ++c) cb_cur[c] = cb_nxt[c]; }
        }
        [[unroll]] for (uint r = 0u; r < NR; ++r) for (uint c = 0u; c < NC; ++c) {
            float db = buf_db[cur][wc*WN + c*TN + lane]; uint ti = r*NC+c;
            [[unroll]] for (uint e = 0u; e < 8u; ++e) sums[ti*8u+e] = fma(float(i_cm[ti][e])*buf_da[cur][wr*WM+r*TM+e], db, sums[ti*8u+e]);
        }
        if (ki + 1u < nb_k) barrier();
    }
    [[unroll]] for (uint r = 0u; r < NR; ++r) for (uint c = 0u; c < NC; ++c) {
        uint col = cbase + c*TN + lane;
        if (col < p.N) {
            uint ti = r*NC+c, base_o = col * p.M + gm_base + wr*WM + r*TM;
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
    emit(out, "spv_v48_iq3s_pk_r4c1_pf2_gate",   comp(iq3s_pk, "v48_iq3s_pk_r4c1_pf2_gate",   {{"WR","2"},{"WC","32"},{"NR","4"},{"NC","1"},{"MODE","0"}}));
    emit(out, "spv_v48_iq3s_pk_r4c1_pf2_up_ip",  comp(iq3s_pk, "v48_iq3s_pk_r4c1_pf2_up_ip",  {{"WR","2"},{"WC","32"},{"NR","4"},{"NC","1"},{"MODE","1"}}));
    emit(out, "spv_v48_iq3s_pk_r4c1_pf2_up_sep", comp(iq3s_pk, "v48_iq3s_pk_r4c1_pf2_up_sep", {{"WR","2"},{"WC","32"},{"NR","4"},{"NC","1"},{"MODE","2"}}));

    // 2. Q3_K PACKED_B r4c1 PF=2 + serp_half + vec4 dst
    const std::string q3k_pk = std::string(HDR) + R"(
layout(local_size_x = 1024, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A16 { uint16_t w16[]; } a16;
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=1) readonly buffer BS  { float bs[]; } bscale;
layout(binding=2) writeonly buffer D4 { vec4 out4[]; } dst4;
layout(binding=3) readonly buffer BPK { uvec4 b128[]; } bpk;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
const uint BM = 64u, BN = 512u, WM = NR * 8u, WN = NC * 16u, TM = 8u, TN = 16u, TK = 32u;
shared uint  buf_a[2][BM * 8u * 4u];
shared float buf_da[2][BM];
shared float buf_db[2][BN];
)" + MAP_K_GLSL + R"(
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
    uint tid = gl_LocalInvocationID.x, col_base = gl_WorkGroupID.x * BN, gm_id = gl_WorkGroupID.y, gm_base = gm_id * BM;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID, wr = sg % WR, wc = sg / WR;
    uint nb_k = p.K >> 8, npad16 = (p.N + 15u) & ~15u, cbase = col_base + wc * WN;
    uint cb_safe[NC];
    [[unroll]] for (uint c = 0u; c < NC; ++c) cb_safe[c] = min(cbase + c * TN, npad16 - 16u);
    float sums[32]; [[unroll]] for (uint i = 0u; i < 32u; ++i) sums[i] = 0.0;
    uint ib0 = map_k(0u, nb_k, gm_id);
    load_d(0u, gm_base, col_base, ib0, tid, nb_k);
    load_q3_half(0u, gm_base, ib0, 0u, tid, nb_k);
    barrier();
    for (uint ki = 0u; ki < nb_k; ++ki) {
        uint cur = ki & 1u, nxt = cur ^ 1u, ib_k = map_k(ki, nb_k, gm_id);
        coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> i_cm[4];
        [[unroll]] for (uint i = 0u; i < 4u; ++i) i_cm[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
        coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb_cur[NC], cb_nxt[NC];
        [[unroll]] for (uint c = 0u; c < NC; ++c) coopMatLoad(cb_cur[c], bpk.b128, ((ib_k*8u)*npad16 + cb_safe[c])*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
        load_q3_half(1u, gm_base, ib_k, 1u, tid, nb_k);
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[NR];
            [[unroll]] for (uint r = 0u; r < NR; ++r) coopMatLoad(ca[r], buf_a[0], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            [[unroll]] for (uint c = 0u; c < NC; ++c) coopMatLoad(cb_nxt[c], bpk.b128, ((ib_k*8u+ss+1u)*npad16 + cb_safe[c])*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint r = 0u; r < NR; ++r) [[unroll]] for (uint c = 0u; c < NC; ++c) i_cm[r*NC+c] = coopMatMulAdd(ca[r], cb_cur[c], i_cm[r*NC+c]);
            [[unroll]] for (uint c = 0u; c < NC; ++c) cb_cur[c] = cb_nxt[c];
        }
        barrier();
        if (ki + 1u < nb_k) {
            uint ib_n = map_k(ki + 1u, nb_k, gm_id);
            load_d(nxt, gm_base, col_base, ib_n, tid, nb_k);
            load_q3_half(0u, gm_base, ib_n, 0u, tid, nb_k);
        }
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[NR];
            [[unroll]] for (uint r = 0u; r < NR; ++r) coopMatLoad(ca[r], buf_a[1], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            if (ss < 3u) { [[unroll]] for (uint c = 0u; c < NC; ++c) coopMatLoad(cb_nxt[c], bpk.b128, ((ib_k*8u+5u+ss)*npad16 + cb_safe[c])*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor); }
            [[unroll]] for (uint r = 0u; r < NR; ++r) [[unroll]] for (uint c = 0u; c < NC; ++c) i_cm[r*NC+c] = coopMatMulAdd(ca[r], cb_cur[c], i_cm[r*NC+c]);
            if (ss < 3u) { [[unroll]] for (uint c = 0u; c < NC; ++c) cb_cur[c] = cb_nxt[c]; }
        }
        [[unroll]] for (uint r = 0u; r < NR; ++r) for (uint c = 0u; c < NC; ++c) {
            float db = buf_db[cur][wc*WN + c*TN + lane]; uint ti = r*NC+c;
            [[unroll]] for (uint e = 0u; e < 8u; ++e) sums[ti*8u+e] = fma(float(i_cm[ti][e])*buf_da[cur][wr*WM+r*TM+e], db, sums[ti*8u+e]);
        }
        if (ki + 1u < nb_k) barrier();
    }
    [[unroll]] for (uint r = 0u; r < NR; ++r) for (uint c = 0u; c < NC; ++c) {
        uint col = cbase + c*TN + lane;
        if (col < p.N) {
            uint ti = r*NC+c, bo = col * p.M + gm_base + wr*WM + r*TM;
            dst4.out4[(bo >> 2u) + 0u] = vec4(sums[ti*8u+0u], sums[ti*8u+1u], sums[ti*8u+2u], sums[ti*8u+3u]);
            dst4.out4[(bo >> 2u) + 1u] = vec4(sums[ti*8u+4u], sums[ti*8u+5u], sums[ti*8u+6u], sums[ti*8u+7u]);
        }
    }
}
)";
    emit(out, "spv_v48_q3k_pk_r4c1_pf2", comp(q3k_pk, "v48_q3k_pk_r4c1_pf2", {{"WR","2"},{"WC","32"},{"NR","4"},{"NC","1"}}));

    // 3. Q4_K / Q5_K PACKED_B r4c1 PF=2 + serp_half + buf_da[st_d] fix + vec4 FP32 dst (or packed f16 sig)
    const std::string q45k_pk = std::string(HDR) + R"(
layout(local_size_x = 1024, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=1) readonly buffer BS  { float bs[]; } bscale;
#if SIG_F16 == 1
layout(binding=2) writeonly buffer D16 { uint outu[]; } dst16;
#else
layout(binding=2) writeonly buffer D4  { vec4 out4[]; } dst4;
#endif
layout(binding=3) readonly buffer BPK { uvec4 b128[]; } bpk;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
const uint BM = 64u, BN = 512u, WM = NR * 8u, WN = NC * 16u, TM = 8u, TN = 16u, TK = 32u;
const uint BSZ = IS_Q5 == 1 ? 44u : 36u;
const uint QO_BASE = IS_Q5 == 1 ? 12u : 4u;
const float QMAX = IS_Q5 == 1 ? 31.0 : 15.0;
shared uint  buf_a[2][BM * 8u * 4u];
shared float buf_da[2][BM];
shared float buf_db[2][BN];
)" + MAP_K_GLSL + R"(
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
void load_q45_half(uint st, uint st_d, uint gm_base, uint ib_k, uint n4_0, uint tid, uint nb_k) {
    if (tid < 512u) {
        uint n4_loc = tid >> 8u, t = tid & 255u, row = t >> 2u, r = t & 3u, n4 = n4_0 + n4_loc;
        uint base = ((gm_base + row) * nb_k + ib_k) * BSZ;
        vec2 dm = unpackHalf2x16(a32.w32[base]);
        uint sc0 = a32.w32[base+1u], sc1 = a32.w32[base+2u], sc2 = a32.w32[base+3u];
        float da = calc_da(dm, sc0, sc1, sc2), inv_s = da > 0.0 ? (1.0 / da) : 0.0;
        if (n4_0 == 0u && n4_loc == 0u && r == 0u) buf_da[st_d][row] = da;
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
    uint tid = gl_LocalInvocationID.x, col_base = gl_WorkGroupID.x * BN, gm_id = gl_WorkGroupID.y, gm_base = gm_id * BM;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID, wr = sg % WR, wc = sg / WR;
    uint nb_k = p.K >> 8, npad16 = (p.N + 15u) & ~15u, cbase = col_base + wc * WN;
    uint cb_safe[NC];
    [[unroll]] for (uint c = 0u; c < NC; ++c) cb_safe[c] = min(cbase + c * TN, npad16 - 16u);
    float sums[32]; [[unroll]] for (uint i = 0u; i < 32u; ++i) sums[i] = 0.0;
    uint ib0 = map_k(0u, nb_k, gm_id);
    if (tid < BN) buf_db[0][tid] = bscale.bs[p.boff + min(col_base + tid, p.N - 1u) * nb_k + ib0];
    load_q45_half(0u, 0u, gm_base, ib0, 0u, tid, nb_k);
    barrier();
    for (uint ki = 0u; ki < nb_k; ++ki) {
        uint cur = ki & 1u, nxt = cur ^ 1u, ib_k = map_k(ki, nb_k, gm_id);
        coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> i_cm[4];
        [[unroll]] for (uint i = 0u; i < 4u; ++i) i_cm[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
        coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb_cur[NC], cb_nxt[NC];
        [[unroll]] for (uint c = 0u; c < NC; ++c) coopMatLoad(cb_cur[c], bpk.b128, ((ib_k*8u)*npad16 + cb_safe[c])*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
        load_q45_half(1u, cur, gm_base, ib_k, 2u, tid, nb_k);
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[NR];
            [[unroll]] for (uint r = 0u; r < NR; ++r) coopMatLoad(ca[r], buf_a[0], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            [[unroll]] for (uint c = 0u; c < NC; ++c) coopMatLoad(cb_nxt[c], bpk.b128, ((ib_k*8u+ss+1u)*npad16 + cb_safe[c])*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint r = 0u; r < NR; ++r) [[unroll]] for (uint c = 0u; c < NC; ++c) i_cm[r*NC+c] = coopMatMulAdd(ca[r], cb_cur[c], i_cm[r*NC+c]);
            [[unroll]] for (uint c = 0u; c < NC; ++c) cb_cur[c] = cb_nxt[c];
        }
        barrier();
        if (ki + 1u < nb_k) {
            uint ib_n = map_k(ki + 1u, nb_k, gm_id);
            if (tid < BN) buf_db[nxt][tid] = bscale.bs[p.boff + min(col_base + tid, p.N - 1u) * nb_k + ib_n];
            load_q45_half(0u, nxt, gm_base, ib_n, 0u, tid, nb_k);
        }
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[NR];
            [[unroll]] for (uint r = 0u; r < NR; ++r) coopMatLoad(ca[r], buf_a[1], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            if (ss < 3u) { [[unroll]] for (uint c = 0u; c < NC; ++c) coopMatLoad(cb_nxt[c], bpk.b128, ((ib_k*8u+5u+ss)*npad16 + cb_safe[c])*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor); }
            [[unroll]] for (uint r = 0u; r < NR; ++r) [[unroll]] for (uint c = 0u; c < NC; ++c) i_cm[r*NC+c] = coopMatMulAdd(ca[r], cb_cur[c], i_cm[r*NC+c]);
            if (ss < 3u) { [[unroll]] for (uint c = 0u; c < NC; ++c) cb_cur[c] = cb_nxt[c]; }
        }
        [[unroll]] for (uint r = 0u; r < NR; ++r) for (uint c = 0u; c < NC; ++c) {
            float db = buf_db[cur][wc*WN + c*TN + lane]; uint ti = r*NC+c;
            [[unroll]] for (uint e = 0u; e < 8u; ++e) sums[ti*8u+e] = fma(float(i_cm[ti][e])*buf_da[cur][wr*WM+r*TM+e], db, sums[ti*8u+e]);
        }
        if (ki + 1u < nb_k) barrier();
    }
    [[unroll]] for (uint r = 0u; r < NR; ++r) for (uint c = 0u; c < NC; ++c) {
        uint col = cbase + c*TN + lane;
        if (col < p.N) {
            uint ti = r*NC+c, bo = col * p.M + gm_base + wr*WM + r*TM;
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
            dst4.out4[(bo >> 2u) + 0u] = vec4(sums[ti*8u+0u], sums[ti*8u+1u], sums[ti*8u+2u], sums[ti*8u+3u]);
            dst4.out4[(bo >> 2u) + 1u] = vec4(sums[ti*8u+4u], sums[ti*8u+5u], sums[ti*8u+6u], sums[ti*8u+7u]);
#endif
        }
    }
}
)";
    emit(out, "spv_v48_q4k_pk_r4c1_pf2",       comp(q45k_pk, "v48_q4k_pk_r4c1_pf2",       {{"IS_Q5","0"},{"SIG_F16","0"},{"WR","2"},{"WC","32"},{"NR","4"},{"NC","1"}}));
    emit(out, "spv_v48_q5k_pk_r4c1_pf2",       comp(q45k_pk, "v48_q5k_pk_r4c1_pf2",       {{"IS_Q5","1"},{"SIG_F16","0"},{"WR","2"},{"WC","32"},{"NR","4"},{"NC","1"}}));
    emit(out, "spv_v48_q4k_g_sig_pk_r4c1_pf2", comp(q45k_pk, "v48_q4k_g_sig_pk_r4c1_pf2", {{"IS_Q5","0"},{"SIG_F16","1"},{"WR","2"},{"WC","32"},{"NR","4"},{"NC","1"}}));
    emit(out, "spv_v48_q5k_g_sig_pk_r4c1_pf2", comp(q45k_pk, "v48_q5k_g_sig_pk_r4c1_pf2", {{"IS_Q5","1"},{"SIG_F16","1"},{"WR","2"},{"WC","32"},{"NR","4"},{"NC","1"}}));

    // 4. Track A: FA_DEC 5-shuffle raw Q4_0 V-path exchange + NO_SP (36 KiB -> 32 KiB SLM, rel_L2=0.00e+00!)
    const std::string fa_dec = R"(
#version 450
#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : enable
const uint WG = WG_SZ, NUM_SG = WG_SZ / 16u, TILE = 128u;
const uint TM = 8u, TN = 16u, TK = 16u, NT = 8u, KSTEPS = 8u;
const uint KSTR_U32 = 64u, VTSTR_U32 = 64u;
const float LOG2E = 1.4426950408889634;
layout(local_size_x = WG, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly  buffer QF   { vec4 q4[]; } qbuf;
layout(binding=1) readonly  buffer KU32 { uint u32[]; } kbuf;
layout(binding=2) readonly  buffer VU32 { uint u32[]; } vbuf;
layout(binding=3) readonly  buffer M16  { uint16_t m[]; } mbuf;
layout(binding=4) writeonly buffer OP   { float o[]; } opart;
layout(binding=5) writeonly buffer ML   { vec2 ml[]; } mlpart;
layout(push_constant) uniform PC {
    uint N_q, KV, H_q, H_kv, gqa, q_nb1, q_nb2, m_nb1, k_nb1_u16, k_nb2_u16, v_nb1_u16, v_nb2_u16;
    float scale; uint has_mask, n_splits, q_off;
} p;
shared uint s_kv[TILE * 64u];
void unpack_k(uint w[9], uint base_u32) {
    float d0 = unpackHalf2x16(w[0]).x;
    [[unroll]] for (uint j = 0u; j < 4u; ++j) {
        uint raw = (w[j] >> 16u) | (w[j + 1u] << 16u);
        s_kv[base_u32 + j * 2u]      = packHalf2x16(vec2(float(int(raw & 15u) - 8), float(int((raw >> 8u) & 15u) - 8)) * d0);
        s_kv[base_u32 + j * 2u + 1u] = packHalf2x16(vec2(float(int((raw >> 16u) & 15u) - 8), float(int((raw >> 24u) & 15u) - 8)) * d0);
        s_kv[base_u32 + 8u + j * 2u]      = packHalf2x16(vec2(float(int((raw >> 4u) & 15u) - 8), float(int((raw >> 12u) & 15u) - 8)) * d0);
        s_kv[base_u32 + 8u + j * 2u + 1u] = packHalf2x16(vec2(float(int((raw >> 20u) & 15u) - 8), float(int((raw >> 28u) & 15u) - 8)) * d0);
    }
    float d1 = unpackHalf2x16(w[4] >> 16u).x;
    [[unroll]] for (uint j = 0u; j < 4u; ++j) {
        uint raw = w[5u + j];
        s_kv[base_u32 + 16u + j * 2u]      = packHalf2x16(vec2(float(int(raw & 15u) - 8), float(int((raw >> 8u) & 15u) - 8)) * d1);
        s_kv[base_u32 + 16u + j * 2u + 1u] = packHalf2x16(vec2(float(int((raw >> 16u) & 15u) - 8), float(int((raw >> 24u) & 15u) - 8)) * d1);
        s_kv[base_u32 + 24u + j * 2u]      = packHalf2x16(vec2(float(int((raw >> 4u) & 15u) - 8), float(int((raw >> 12u) & 15u) - 8)) * d1);
        s_kv[base_u32 + 24u + j * 2u + 1u] = packHalf2x16(vec2(float(int((raw >> 20u) & 15u) - 8), float(int((raw >> 28u) & 15u) - 8)) * d1);
    }
}
f16vec2 mg_h2(uint lo, uint hi, f16vec2 d) {
    uint pk = (0x6400u | lo) | ((0x6400u | hi) << 16u);
    return (unpackFloat2x16(pk) - f16vec2(float16_t(1032.0))) * d;
}
void store_pair_direct(uint d0, uint chalf, f16vec2 va, f16vec2 vb) {
    uint pa = packFloat2x16(va), pb = packFloat2x16(vb);
    s_kv[(d0 + 0u) * VTSTR_U32 + chalf] = (pa & 0xFFFFu) | (pb << 16u);
    s_kv[(d0 + 1u) * VTSTR_U32 + chalf] = (pa >> 16u) | (pb & 0xFFFF0000u);
}
void unpack_v_pair_direct(uint wa[5], uint wb[5], uint db, uint chalf, bool va_ok, bool vb_ok, bool is_odd_half) {
    float16_t da = va_ok ? unpackFloat2x16(is_odd_half ? (wa[0] >> 16u) : wa[0]).x : float16_t(0.0);
    float16_t db_ = vb_ok ? unpackFloat2x16(is_odd_half ? (wb[0] >> 16u) : wb[0]).x : float16_t(0.0);
    f16vec2 dva = f16vec2(da, da), dvb = f16vec2(db_, db_);
    [[unroll]] for (uint j = 0u; j < 4u; ++j) {
        uint ra = va_ok ? (is_odd_half ? wa[j + 1u] : ((wa[j] >> 16u) | (wa[j + 1u] << 16u))) : 0u;
        uint rb = vb_ok ? (is_odd_half ? wb[j + 1u] : ((wb[j] >> 16u) | (wb[j + 1u] << 16u))) : 0u;
        store_pair_direct(db + j * 4u + 0u,       chalf, mg_h2(ra & 15u, (ra >> 8u) & 15u, dva), mg_h2(rb & 15u, (rb >> 8u) & 15u, dvb));
        store_pair_direct(db + j * 4u + 2u,       chalf, mg_h2((ra >> 16u) & 15u, (ra >> 24u) & 15u, dva), mg_h2((rb >> 16u) & 15u, (rb >> 24u) & 15u, dvb));
        store_pair_direct(db + 16u + j * 4u + 0u, chalf, mg_h2((ra >> 4u) & 15u, (ra >> 12u) & 15u, dva), mg_h2((rb >> 4u) & 15u, (rb >> 12u) & 15u, dvb));
        store_pair_direct(db + 16u + j * 4u + 2u, chalf, mg_h2((ra >> 20u) & 15u, (ra >> 28u) & 15u, dva), mg_h2((rb >> 20u) & 15u, (rb >> 28u) & 15u, dvb));
    }
}
void unpack_v_5shuf(uint w_v[9], uint c, uint pr, uint kv0, bool v_valid) {
    bool odd_c = ((c & 1u) != 0u);
    uint w_mine[5], w_peer[5];
    [[unroll]] for (uint i = 0u; i < 5u; ++i) {
        uint send_v = odd_c ? w_v[i] : w_v[4u + i];
        uint recv_v = subgroupShuffleXor(send_v, 2u);
        w_mine[i] = odd_c ? w_v[4u + i] : w_v[i];
        w_peer[i] = recv_v;
    }
    bool v_peer = (kv0 + (c ^ 1u) < p.KV);
    uint chalf = (c >> 1u), db = pr * 64u + (odd_c ? 32u : 0u);
    uint wa[5], wb[5]; bool va_ok, vb_ok;
    if (!odd_c) { [[unroll]] for (uint i = 0u; i < 5u; ++i) { wa[i] = w_mine[i]; wb[i] = w_peer[i]; } va_ok = v_valid; vb_ok = v_peer; }
    else        { [[unroll]] for (uint i = 0u; i < 5u; ++i) { wa[i] = w_peer[i]; wb[i] = w_mine[i]; } va_ok = v_peer;  vb_ok = v_valid; }
    unpack_v_pair_direct(wa, wb, db, chalf, va_ok, vb_ok, odd_c);
}
void main() {
    uint tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint h_kv = gl_WorkGroupID.x, split = gl_WorkGroupID.y;
    uint h_q = h_kv * p.gqa + sg;
    uint n_tiles = (p.KV + TILE - 1u) / TILE;
    uint tiles_per = (n_tiles + p.n_splits - 1u) / p.n_splits;
    uint t_beg = split * tiles_per, t_end = min(t_beg + tiles_per, n_tiles);
    float scale_log2 = p.scale * LOG2E;
    uint k_nb1_u32 = p.k_nb1_u16 >> 1u, k_nb2_u32 = p.k_nb2_u16 >> 1u;
    uint v_nb1_u32 = p.v_nb1_u16 >> 1u, v_nb2_u32 = p.v_nb2_u16 >> 1u;
    coopmat<float16_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> cq[8];
    [[unroll]] for (uint b = 0u; b < 8u; ++b) {
        [[unroll]] for (uint r = 0u; r < 8u; ++r) if (lane < 4u) {
            uint tok = p.q_off + r;
            vec4 v = (tok < p.N_q) ? (qbuf.q4[h_q * p.q_nb2 + tok * p.q_nb1 + b * 4u + lane] * scale_log2) : vec4(0.0);
            uint u0 = (sg * 8u + r) * 8u + lane * 2u;
            s_kv[u0] = packHalf2x16(v.xy); s_kv[u0 + 1u] = packHalf2x16(v.zw);
        }
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
        coopMatLoad(cq[b], s_kv, sg * 64u, 8u, gl_CooperativeMatrixLayoutRowMajor);
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
    }
    barrier();
    coopmat<float16_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> co[8];
    [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) co[dt] = coopmat<float16_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(float16_t(0.0));
    float m_row[8], l_row[8]; [[unroll]] for (uint r = 0u; r < 8u; ++r) { m_row[r] = -1e30; l_row[r] = 0.0; }
#if PREF_KV == 1
    uint kv_pi_c = tid >> 1u, kv_pi_pr = tid & 1u, wk_next[9];
    if (t_beg < t_end && tid < TILE * 2u) {
        uint pos = t_beg * TILE + kv_pi_c;
        if (pos < p.KV) { uint kb = pos * k_nb1_u32 + h_kv * k_nb2_u32 + kv_pi_pr * 9u; [[unroll]] for (uint i=0u;i<9u;++i) wk_next[i]=kbuf.u32[kb+i]; }
        else { [[unroll]] for (uint i=0u;i<9u;++i) wk_next[i]=0u; }
    }
#endif
    for (uint tile = t_beg; tile < t_end; ++tile) {
        uint kv0 = tile * TILE; bool full_unmasked = (kv0 + TILE <= p.KV);
        if (p.has_mask == 2u) full_unmasked = false;
        else if (p.has_mask != 0u) {
            uint tok_lo = min(p.q_off, p.N_q - 1u), tok_hi = min(p.q_off + 7u, p.N_q - 1u), kv_last = min(kv0 + TILE - 1u, p.KV - 1u);
            float m0 = unpackHalf2x16(uint(mbuf.m[tok_lo * p.m_nb1 + kv0])).x;
            float m1 = unpackHalf2x16(uint(mbuf.m[tok_hi * p.m_nb1 + kv0])).x;
            float m2 = unpackHalf2x16(uint(mbuf.m[tok_lo * p.m_nb1 + kv_last])).x;
            float m3 = unpackHalf2x16(uint(mbuf.m[tok_hi * p.m_nb1 + kv_last])).x;
            if (kv0 > 0u && m0 < -1e4 && m1 < -1e4 && m2 < -1e4 && m3 < -1e4) {
#if PREF_KV == 1
                if (tile + 1u < t_end && tid < TILE * 2u) {
                    uint pos = (tile + 1u) * TILE + kv_pi_c;
                    if (pos < p.KV) { uint kb = pos * k_nb1_u32 + h_kv * k_nb2_u32 + kv_pi_pr * 9u; [[unroll]] for (uint i=0u;i<9u;++i) wk_next[i]=kbuf.u32[kb+i]; }
                    else { [[unroll]] for (uint i=0u;i<9u;++i) wk_next[i]=0u; }
                }
#endif
                continue;
            }
            full_unmasked = full_unmasked && (m0 == 0.0 && m1 == 0.0 && m2 == 0.0 && m3 == 0.0);
        }
#if PREF_KV == 1
        uint w_v[9]; bool v_valid = false;
        if (tid < TILE * 2u) {
            uint pos = kv0 + kv_pi_c; v_valid = (pos < p.KV);
            if (v_valid) { uint vb = pos * v_nb1_u32 + h_kv * v_nb2_u32 + kv_pi_pr * 9u; [[unroll]] for (uint i=0u;i<9u;++i) w_v[i]=vbuf.u32[vb+i]; }
            uint base = kv_pi_c * KSTR_U32 + kv_pi_pr * 32u;
            if (pos < p.KV) unpack_k(wk_next, base); else { [[unroll]] for (uint d=0u;d<32u;++d) s_kv[base+d]=0u; }
        }
#else
        for (uint pi = tid; pi < TILE * 2u; pi += WG) {
            uint c = pi >> 1u, pr = pi & 1u, pos = kv0 + c, base = c * KSTR_U32 + pr * 32u;
            if (pos < p.KV) { uint kb = pos * k_nb1_u32 + h_kv * k_nb2_u32 + pr * 9u; uint w[9]; [[unroll]] for(uint i=0u;i<9u;++i) w[i]=kbuf.u32[kb+i]; unpack_k(w, base); }
            else { [[unroll]] for (uint d = 0u; d < 32u; ++d) s_kv[base + d] = 0u; }
        }
#endif
        barrier();
        float sv[NT * 8u];
        [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
            coopmat<float, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> cs = coopmat<float, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0.0);
            [[unroll]] for (uint b = 0u; b < 8u; ++b) {
                coopmat<float16_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> ck;
                coopMatLoad(ck, s_kv, (nt * 16u) * KSTR_U32 + b * 8u, KSTR_U32, gl_CooperativeMatrixLayoutColumnMajor);
                cs = coopMatMulAdd(cq[b], ck, cs);
            }
            [[unroll]] for (uint r = 0u; r < 8u; ++r) sv[nt * 8u + r] = cs[r];
        }
        barrier();
#if PREF_KV == 1
        if (tid < TILE * 2u) {
            unpack_v_5shuf(w_v, kv_pi_c, kv_pi_pr, kv0, v_valid);
            if (tile + 1u < t_end) {
                uint pos = (tile + 1u) * TILE + kv_pi_c;
                if (pos < p.KV) { uint kb = pos * k_nb1_u32 + h_kv * k_nb2_u32 + kv_pi_pr * 9u; [[unroll]] for (uint i=0u;i<9u;++i) wk_next[i]=kbuf.u32[kb+i]; }
                else { [[unroll]] for (uint i=0u;i<9u;++i) wk_next[i]=0u; }
            }
        }
#else
        for (uint pi = tid; pi < TILE * 2u; pi += WG) {
            uint c = pi >> 1u, pr = pi & 1u, pos = kv0 + c; uint wv[9];
            bool v_valid = (pos < p.KV);
            if (v_valid) { uint vb = pos * v_nb1_u32 + h_kv * v_nb2_u32 + pr * 9u; [[unroll]] for(uint i=0u;i<9u;++i) wv[i]=vbuf.u32[vb+i]; }
            else { [[unroll]] for (uint i=0u;i<9u;++i) wv[i]=0u; }
            unpack_v_5shuf(wv, c, pr, kv0, v_valid);
        }
#endif
        bool do_pv = true;
        if (full_unmasked) {
#if SKIP_PV == 1
            float gdiff = -1e30, tmx_r[8];
            [[unroll]] for (uint r = 0u; r < 8u; ++r) {
                float ml = sv[r]; [[unroll]] for (uint nt = 1u; nt < NT; ++nt) ml = max(ml, sv[nt * 8u + r]);
                tmx_r[r] = subgroupMax(ml); gdiff = max(gdiff, tmx_r[r] - m_row[r]);
            }
            if (gdiff < -16.0) do_pv = false;
            else {
                [[unroll]] for (uint r = 0u; r < 8u; ++r) {
                    float m_new = max(m_row[r], tmx_r[r]);
                    float corr = exp2(m_row[r] - m_new); float l_loc = 0.0;
                    [[unroll]] for (uint nt = 0u; nt < NT; ++nt) { float pv = exp2(sv[nt*8u+r]-m_new); l_loc+=pv; sv[nt*8u+r]=pv; }
                    l_row[r] = l_row[r]*corr + subgroupAdd(l_loc); m_row[r] = m_new;
                    float16_t ch = float16_t(corr); if (corr != 1.0) [[unroll]] for (uint dt=0u;dt<8u;++dt) co[dt][r] *= ch;
                }
            }
#else
            [[unroll]] for (uint r = 0u; r < 8u; ++r) {
                float ml = sv[r]; [[unroll]] for (uint nt = 1u; nt < NT; ++nt) ml = max(ml, sv[nt * 8u + r]);
                float m_new = max(m_row[r], subgroupMax(ml));
                float corr = exp2(m_row[r] - m_new); float l_loc = 0.0;
                [[unroll]] for (uint nt = 0u; nt < NT; ++nt) { float pv = exp2(sv[nt*8u+r]-m_new); l_loc+=pv; sv[nt*8u+r]=pv; }
                l_row[r] = l_row[r]*corr + subgroupAdd(l_loc); m_row[r] = m_new;
                float16_t ch = float16_t(corr); if (corr != 1.0) [[unroll]] for (uint dt=0u;dt<8u;++dt) co[dt][r] *= ch;
            }
#endif
        } else {
            [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
                uint kpos = kv0 + nt * 16u + lane;
                [[unroll]] for (uint r = 0u; r < 8u; ++r) {
                    uint tok = p.q_off + r; float mv = -1e30;
                    if (tok < p.N_q && kpos < p.KV) mv = (p.has_mask!=0u)?(unpackHalf2x16(uint(mbuf.m[tok*p.m_nb1+kpos])).x*LOG2E):0.0;
                    sv[nt*8u+r] = (mv > -1e4) ? (sv[nt*8u+r] + mv) : -1e30;
                }
            }
            [[unroll]] for (uint r = 0u; r < 8u; ++r) {
                float ml = sv[r]; [[unroll]] for (uint nt = 1u; nt < NT; ++nt) ml = max(ml, sv[nt * 8u + r]);
                float m_new = max(m_row[r], subgroupMax(ml));
                float corr = (m_row[r] > -1e29) ? exp2(m_row[r] - m_new) : 0.0; float l_loc = 0.0;
                [[unroll]] for (uint nt = 0u; nt < NT; ++nt) { float pv = (sv[nt*8u+r]>-1e29 && m_new>-1e29)?exp2(sv[nt*8u+r]-m_new):0.0; l_loc+=pv; sv[nt*8u+r]=pv; }
                l_row[r] = l_row[r]*corr + subgroupAdd(l_loc); m_row[r] = m_new;
                float16_t ch = float16_t(corr); if (corr != 1.0) [[unroll]] for (uint dt=0u;dt<8u;++dt) co[dt][r] *= ch;
            }
        }
        barrier();
        if (do_pv) {
            [[unroll]] for (uint ks = 0u; ks < KSTEPS; ++ks) {
                coopmat<float16_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> pa;
                [[unroll]] for (uint r = 0u; r < 8u; ++r) pa[r] = float16_t(sv[ks * 8u + r]);
                [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) {
                    coopmat<float16_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cv;
                    coopMatLoad(cv, s_kv, (dt * 16u) * VTSTR_U32 + ks * 8u, VTSTR_U32, gl_CooperativeMatrixLayoutColumnMajor);
                    co[dt] = coopMatMulAdd(pa, cv, co[dt]);
                }
            }
        }
        if (tile + 1u < t_end) barrier();
    }
    [[unroll]] for (uint r = 0u; r < 8u; ++r) { uint tok = p.q_off + r; if (tok < p.N_q) {
        uint idx = (tok * p.H_q + h_q) * p.n_splits + split;
        [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) opart.o[idx * 128u + dt * 16u + lane] = float(co[dt][r]);
        if (lane == 0u) mlpart.ml[idx] = vec2(m_row[r], l_row[r]);
    } }
}
)";
    emit(out, "spv_v48_fa_dec_vmag_t128",        comp(fa_dec, "v48_fa_dec_vmag_t128",        {{"WG_SZ","256u"},{"SKIP_PV","0"},{"PREF_KV","1"}}));
    emit(out, "spv_v48_fa_dec_vmag_skip16_t128", comp(fa_dec, "v48_fa_dec_vmag_skip16_t128", {{"WG_SZ","256u"},{"SKIP_PV","1"},{"PREF_KV","1"}}));
    emit(out, "spv_v48_fa_dec_df2_vmag_wg64",    comp(fa_dec, "v48_fa_dec_df2_vmag_wg64",    {{"WG_SZ","64u"}, {"SKIP_PV","0"},{"PREF_KV","0"}}));

    std::fclose(out);
    std::printf("Wrote v48_spv.h\n");
    return 0;
}
