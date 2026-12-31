// Generate v43_spv.h containing B390 V4.3 shaders:
//   1. spv_v43_pack_b: coalesced SLM 32x16 uvec4 transpose [N, K] -> [K/32, npad16, 32] (512 B contiguous tiles)
//   2. PACKED_B (stride=2 uvec4, bit-exact max_abs_diff=0) variants for ALL 5 prefill shapes,
//      in BOTH 4x16 r2c2 (WR=4,WC=16,NR=2,NC=2) AND 2x32 r4c1 (WR=2,WC=32,NR=4,NC=1):
//        - spv_v43_iq3s_pk_{r2c2,r4c1}_{gate,up_ip,up_sep}
//        - spv_v43_q3k_pk_{r2c2,r4c1}
//        - spv_v43_{q4k,q5k}_pk_{r2c2,r4c1}
//        - spv_v43_{q4k,q5k}_g_sig_pk_{r2c2,r4c1}
//   3. Flash Attention V4.3 SLM variants (with causal/SWA mask skipping + exact > -1e29 guard):
//        - spv_v43_kv_i8_bc128 / spv_v43_kv_exk_bc128
//        - spv_v43_fa_i8_bc128_i32_{exp,schr,poly2}
//        - spv_v43_fa_exk_bc64_{schr,poly2}
//        - spv_v43_fa_exk_bc128_{exp,schr,poly2}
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

static const char *FAHDR = R"(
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
)";

int main() {
    FILE *out = std::fopen("v43_spv.h", "w");
    if (!out) return 2;
    std::fprintf(out, "#pragma once\n#include <cstdint>\n");

    // 1. Coalesced SLM pack_b: [N, K] (uvec4 stride K/16) -> [K/32, npad16, 32] (uvec4 stride 2)
    //    Tile: 16 cols x 16 kt-blocks (= 32 uvec4 along K = 512 B/row)
    //    WG: 256 threads (16x16), each thread moves 2 uvec4 (= 32 B = 1 full kt slice of 1 col)
    //    Read: 16 threads along K (256 B contiguous) x 16 rows
    //    Write: 16 threads along col (512 B contiguous per kt slice!)
    const std::string pack_b = R"(
#version 450
#extension GL_EXT_control_flow_attributes : enable
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly  buffer SRC { uvec4 v[]; } src;
layout(binding=1) writeonly buffer DST { uvec4 v[]; } dst;
layout(push_constant) uniform PC { uint K; uint N; uint npad16; uint pad; } p;
shared uvec4 sm[16][16][2]; // [c_loc][kt_loc][half_k] = 8192 B
void main() {
    uint tid = gl_LocalInvocationID.x;
    uint c0 = gl_WorkGroupID.x * 16u;
    uint kt0 = gl_WorkGroupID.y * 16u;
    uint k_u16 = p.K >> 4u;
    uint n_kt  = p.K >> 5u;
    // Load coalesced along K: ty=c_loc (0..15), tx=uvec4_idx_in_k (0..15 -> half 0..1 of kt 0..7, then +16 -> kt 8..15)
    uint ty = tid >> 4u, tx = tid & 15u;
    uint col = c0 + ty;
    if (col < p.N) {
        uint row_base = col * k_u16 + kt0 * 2u;
        uint k_rem = n_kt - kt0;
        if ((tx >> 1u) < k_rem)
            sm[ty][tx >> 1u][tx & 1u] = src.v[row_base + tx];
        else
            sm[ty][tx >> 1u][tx & 1u] = uvec4(0u);
        if (((tx + 16u) >> 1u) < k_rem)
            sm[ty][(tx + 16u) >> 1u][tx & 1u] = src.v[row_base + tx + 16u];
        else
            sm[ty][(tx + 16u) >> 1u][tx & 1u] = uvec4(0u);
    } else {
        sm[ty][tx >> 1u][tx & 1u] = uvec4(0u);
        sm[ty][(tx + 16u) >> 1u][tx & 1u] = uvec4(0u);
    }
    barrier();
    // Store coalesced along col: kt_loc = tid >> 5 (0..7, +8), c_h = tid & 31 (c_loc = c_h >> 1, half = c_h & 1)
    uint kl0 = tid >> 5u, ch = tid & 31u, cl = ch >> 1u, hk = ch & 1u;
    uint dcol = c0 + cl;
    if (dcol < p.npad16) {
        if (kt0 + kl0 < n_kt)
            dst.v[((kt0 + kl0) * p.npad16 + dcol) * 2u + hk] = sm[cl][kl0][hk];
        if (kt0 + kl0 + 8u < n_kt)
            dst.v[((kt0 + kl0 + 8u) * p.npad16 + dcol) * 2u + hk] = sm[cl][kl0 + 8u][hk];
    }
}
)";
    emit(out, "spv_v43_pack_b", comp(pack_b, "v43_pack_b", {}));

    // 2. IQ3_S PACKED_B 64x512 (binding=1 bscale, binding=5 packed_b!)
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
    uint wr = sg % WR, wc = sg / WR;
    uint nb_k = p.K >> 8, npad16 = (p.N + 15u) & ~15u, cbase = col_base + wc * WN;
    uint cb_safe[NC];
    [[unroll]] for (uint c = 0u; c < NC; ++c) cb_safe[c] = min(cbase + c * TN, npad16 - 16u);
    float sums[32]; [[unroll]] for (uint i = 0u; i < 32u; ++i) sums[i] = 0.0;
    load_d(0u, gm_base, 0u, col_base, tid, nb_k);
    load_iq_half(0u, gm_base, 0u, 0u, tid, nb_k);
    barrier();
    for (uint ib_k = 0u; ib_k < nb_k; ++ib_k) {
        uint cur = ib_k & 1u, nxt = cur ^ 1u;
        coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> i_cm[4];
        [[unroll]] for (uint i = 0u; i < 4u; ++i) i_cm[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
        load_iq_half(1u, gm_base, ib_k, 4u, tid, nb_k);
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[NR];
            [[unroll]] for (uint r = 0u; r < NR; ++r)
                coopMatLoad(ca[r], buf_a[0], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[NC];
            [[unroll]] for (uint c = 0u; c < NC; ++c)
                coopMatLoad(cb[c], bpk.b128, ((ib_k*8u+ss)*npad16 + cb_safe[c])*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint r = 0u; r < NR; ++r) [[unroll]] for (uint c = 0u; c < NC; ++c)
                i_cm[r*NC+c] = coopMatMulAdd(ca[r], cb[c], i_cm[r*NC+c]);
        }
        barrier();
        if (ib_k + 1u < nb_k) {
            load_d(nxt, gm_base, ib_k + 1u, col_base, tid, nb_k);
            load_iq_half(0u, gm_base, ib_k + 1u, 0u, tid, nb_k);
        }
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[NR];
            [[unroll]] for (uint r = 0u; r < NR; ++r)
                coopMatLoad(ca[r], buf_a[1], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[NC];
            [[unroll]] for (uint c = 0u; c < NC; ++c)
                coopMatLoad(cb[c], bpk.b128, ((ib_k*8u+4u+ss)*npad16 + cb_safe[c])*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint r = 0u; r < NR; ++r) [[unroll]] for (uint c = 0u; c < NC; ++c)
                i_cm[r*NC+c] = coopMatMulAdd(ca[r], cb[c], i_cm[r*NC+c]);
        }
        [[unroll]] for (uint r = 0u; r < NR; ++r) for (uint c = 0u; c < NC; ++c) {
            float db = buf_db[cur][wc*WN + c*TN + lane]; uint ti = r*NC+c;
            [[unroll]] for (uint e = 0u; e < 8u; ++e) sums[ti*8u+e] = fma(float(i_cm[ti][e])*buf_da[cur][wr*WM+r*TM+e], db, sums[ti*8u+e]);
        }
        if (ib_k + 1u < nb_k) barrier();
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
    emit(out, "spv_v43_iq3s_pk_r2c2_gate",   comp(iq3s_pk, "v43_iq3s_pk_r2c2_gate",   {{"WR","4"},{"WC","16"},{"NR","2"},{"NC","2"},{"MODE","0"}}));
    emit(out, "spv_v43_iq3s_pk_r2c2_up_ip",  comp(iq3s_pk, "v43_iq3s_pk_r2c2_up_ip",  {{"WR","4"},{"WC","16"},{"NR","2"},{"NC","2"},{"MODE","1"}}));
    emit(out, "spv_v43_iq3s_pk_r2c2_up_sep", comp(iq3s_pk, "v43_iq3s_pk_r2c2_up_sep", {{"WR","4"},{"WC","16"},{"NR","2"},{"NC","2"},{"MODE","2"}}));
    emit(out, "spv_v43_iq3s_pk_r4c1_gate",   comp(iq3s_pk, "v43_iq3s_pk_r4c1_gate",   {{"WR","2"},{"WC","32"},{"NR","4"},{"NC","1"},{"MODE","0"}}));
    emit(out, "spv_v43_iq3s_pk_r4c1_up_ip",  comp(iq3s_pk, "v43_iq3s_pk_r4c1_up_ip",  {{"WR","2"},{"WC","32"},{"NR","4"},{"NC","1"},{"MODE","1"}}));
    emit(out, "spv_v43_iq3s_pk_r4c1_up_sep", comp(iq3s_pk, "v43_iq3s_pk_r4c1_up_sep", {{"WR","2"},{"WC","32"},{"NR","4"},{"NC","1"},{"MODE","2"}}));

    // 3. Q3_K PACKED_B 64x512 (binding=1 bscale, binding=3 packed_b!)
    const std::string q3k_pk = std::string(HDR) + R"(
layout(local_size_x = 1024, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A16 { uint16_t w16[]; } a16;
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=1) readonly buffer BS  { float bs[]; } bscale;
layout(binding=2) writeonly buffer D  { float outd[]; } dst;
layout(binding=3) readonly buffer BPK { uvec4 b128[]; } bpk;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
const uint BM = 64u, BN = 512u, WM = NR * 8u, WN = NC * 16u, TM = 8u, TN = 16u, TK = 32u;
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
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID, wr = sg % WR, wc = sg / WR;
    uint nb_k = p.K >> 8, npad16 = (p.N + 15u) & ~15u, cbase = col_base + wc * WN;
    uint cb_safe[NC];
    [[unroll]] for (uint c = 0u; c < NC; ++c) cb_safe[c] = min(cbase + c * TN, npad16 - 16u);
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
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[NR];
            [[unroll]] for (uint r = 0u; r < NR; ++r) coopMatLoad(ca[r], buf_a[0], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[NC];
            [[unroll]] for (uint c = 0u; c < NC; ++c) coopMatLoad(cb[c], bpk.b128, ((ib_k*8u+ss)*npad16 + cb_safe[c])*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint r = 0u; r < NR; ++r) [[unroll]] for (uint c = 0u; c < NC; ++c) i_cm[r*NC+c] = coopMatMulAdd(ca[r], cb[c], i_cm[r*NC+c]);
        }
        barrier();
        if (ib_k + 1u < nb_k) { load_d(nxt, gm_base, col_base, ib_k + 1u, tid, nb_k); load_q3_half(0u, gm_base, ib_k + 1u, 0u, tid, nb_k); }
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[NR];
            [[unroll]] for (uint r = 0u; r < NR; ++r) coopMatLoad(ca[r], buf_a[1], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[NC];
            [[unroll]] for (uint c = 0u; c < NC; ++c) coopMatLoad(cb[c], bpk.b128, ((ib_k*8u+4u+ss)*npad16 + cb_safe[c])*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint r = 0u; r < NR; ++r) [[unroll]] for (uint c = 0u; c < NC; ++c) i_cm[r*NC+c] = coopMatMulAdd(ca[r], cb[c], i_cm[r*NC+c]);
        }
        [[unroll]] for (uint r = 0u; r < NR; ++r) for (uint c = 0u; c < NC; ++c) {
            float db = buf_db[cur][wc*WN + c*TN + lane]; uint ti = r*NC+c;
            [[unroll]] for (uint e = 0u; e < 8u; ++e) sums[ti*8u+e] = fma(float(i_cm[ti][e])*buf_da[cur][wr*WM+r*TM+e], db, sums[ti*8u+e]);
        }
        if (ib_k + 1u < nb_k) barrier();
    }
    [[unroll]] for (uint r = 0u; r < NR; ++r) for (uint c = 0u; c < NC; ++c) {
        uint col = cbase + c*TN + lane;
        if (col < p.N) { uint ti = r*NC+c; [[unroll]] for (uint e = 0u; e < 8u; ++e) dst.outd[col*p.M+gm_base+wr*WM+r*TM+e] = sums[ti*8u+e]; }
    }
}
)";
    emit(out, "spv_v43_q3k_pk_r2c2", comp(q3k_pk, "v43_q3k_pk_r2c2", {{"WR","4"},{"WC","16"},{"NR","2"},{"NC","2"}}));
    emit(out, "spv_v43_q3k_pk_r4c1", comp(q3k_pk, "v43_q3k_pk_r4c1", {{"WR","2"},{"WC","32"},{"NR","4"},{"NC","1"}}));

    // 4. Q4_K / Q5_K PACKED_B 64x512 (binding=1 bscale, binding=3 packed_b!)
    const std::string q45k_pk = std::string(HDR) + R"(
layout(local_size_x = 1024, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=1) readonly buffer BS  { float bs[]; } bscale;
#if SIG_F16 == 1
layout(binding=2) writeonly buffer D16 { uint outu[]; } dst16;
#else
layout(binding=2) writeonly buffer D   { float outd[]; } dst;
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
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID, wr = sg % WR, wc = sg / WR;
    uint nb_k = p.K >> 8, npad16 = (p.N + 15u) & ~15u, cbase = col_base + wc * WN;
    uint cb_safe[NC];
    [[unroll]] for (uint c = 0u; c < NC; ++c) cb_safe[c] = min(cbase + c * TN, npad16 - 16u);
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
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[NR];
            [[unroll]] for (uint r = 0u; r < NR; ++r) coopMatLoad(ca[r], buf_a[0], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[NC];
            [[unroll]] for (uint c = 0u; c < NC; ++c) coopMatLoad(cb[c], bpk.b128, ((ib_k*8u+ss)*npad16 + cb_safe[c])*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint r = 0u; r < NR; ++r) [[unroll]] for (uint c = 0u; c < NC; ++c) i_cm[r*NC+c] = coopMatMulAdd(ca[r], cb[c], i_cm[r*NC+c]);
        }
        barrier();
        if (ib_k + 1u < nb_k) {
            if (tid < BN) buf_db[nxt][tid] = bscale.bs[p.boff + min(col_base + tid, p.N - 1u) * nb_k + ib_k + 1u];
            load_q45_half(0u, gm_base, ib_k + 1u, 0u, tid, nb_k);
        }
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[NR];
            [[unroll]] for (uint r = 0u; r < NR; ++r) coopMatLoad(ca[r], buf_a[1], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[NC];
            [[unroll]] for (uint c = 0u; c < NC; ++c) coopMatLoad(cb[c], bpk.b128, ((ib_k*8u+4u+ss)*npad16 + cb_safe[c])*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint r = 0u; r < NR; ++r) [[unroll]] for (uint c = 0u; c < NC; ++c) i_cm[r*NC+c] = coopMatMulAdd(ca[r], cb[c], i_cm[r*NC+c]);
        }
        [[unroll]] for (uint r = 0u; r < NR; ++r) for (uint c = 0u; c < NC; ++c) {
            float db = buf_db[cur][wc*WN + c*TN + lane]; uint ti = r*NC+c;
            [[unroll]] for (uint e = 0u; e < 8u; ++e) sums[ti*8u+e] = fma(float(i_cm[ti][e])*buf_da[cur][wr*WM+r*TM+e], db, sums[ti*8u+e]);
        }
        if (ib_k + 1u < nb_k) barrier();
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
            [[unroll]] for (uint e = 0u; e < 8u; ++e) dst.outd[bo + e] = sums[ti*8u+e];
#endif
        }
    }
}
)";
    emit(out, "spv_v43_q4k_pk_r2c2",       comp(q45k_pk, "v43_q4k_pk_r2c2",       {{"IS_Q5","0"},{"SIG_F16","0"},{"WR","4"},{"WC","16"},{"NR","2"},{"NC","2"}}));
    emit(out, "spv_v43_q5k_pk_r2c2",       comp(q45k_pk, "v43_q5k_pk_r2c2",       {{"IS_Q5","1"},{"SIG_F16","0"},{"WR","4"},{"WC","16"},{"NR","2"},{"NC","2"}}));
    emit(out, "spv_v43_q4k_g_sig_pk_r2c2", comp(q45k_pk, "v43_q4k_g_sig_pk_r2c2", {{"IS_Q5","0"},{"SIG_F16","1"},{"WR","4"},{"WC","16"},{"NR","2"},{"NC","2"}}));
    emit(out, "spv_v43_q5k_g_sig_pk_r2c2", comp(q45k_pk, "v43_q5k_g_sig_pk_r2c2", {{"IS_Q5","1"},{"SIG_F16","1"},{"WR","4"},{"WC","16"},{"NR","2"},{"NC","2"}}));
    emit(out, "spv_v43_q4k_pk_r4c1",       comp(q45k_pk, "v43_q4k_pk_r4c1",       {{"IS_Q5","0"},{"SIG_F16","0"},{"WR","2"},{"WC","32"},{"NR","4"},{"NC","1"}}));
    emit(out, "spv_v43_q5k_pk_r4c1",       comp(q45k_pk, "v43_q5k_pk_r4c1",       {{"IS_Q5","1"},{"SIG_F16","0"},{"WR","2"},{"WC","32"},{"NR","4"},{"NC","1"}}));
    emit(out, "spv_v43_q4k_g_sig_pk_r4c1", comp(q45k_pk, "v43_q4k_g_sig_pk_r4c1", {{"IS_Q5","0"},{"SIG_F16","1"},{"WR","2"},{"WC","32"},{"NR","4"},{"NC","1"}}));
    emit(out, "spv_v43_q5k_g_sig_pk_r4c1", comp(q45k_pk, "v43_q5k_g_sig_pk_r4c1", {{"IS_Q5","1"},{"SIG_F16","1"},{"WR","2"},{"WC","32"},{"NR","4"},{"NC","1"}}));

    // 5. KV BC=128 tile-scaled I32 (mode: I32) & EXK (exact per-token dk)
    const std::string kv_i8_bc128 = R"(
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
const uint BC = 128u, VTSTR = BC / 4u;
shared float sdk[BC * 4u], sdv[BC * 4u], mk[4], mv[4];
shared uint tile_active;
void main() {
    uint tid = gl_LocalInvocationID.x, tile = gl_WorkGroupID.x, h_kv = gl_WorkGroupID.y;
    uint kv0 = tile * BC, n_tiles = (p.KV + BC - 1u) / BC;
    if (p.has_mask != 0u) {
        if (tid == 0u) tile_active = 0u;
        barrier();
        uint active_loc = 0u, kv_end = min(kv0 + BC, p.KV);
        if (kv0 + tid < kv_end) {
            uint c = kv0 + tid;
            for (uint tq = 0u; tq < p.N_q; tq += 64u) {
                if (unpackHalf2x16(uint(mbuf.m[tq * p.m_nb1 + c])).x > -1e4) { active_loc = 1u; break; }
            }
            if (active_loc == 0u && p.N_q > 1u && unpackHalf2x16(uint(mbuf.m[(p.N_q - 1u) * p.m_nb1 + c])).x > -1e4) active_loc = 1u;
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
    emit(out, "spv_v43_kv_i8_bc128", comp(kv_i8_bc128, "v43_kv_i8_bc128", {}));

    // 5b. KV BC=128 single-scale K across all 4 blocks (enables pure int32 QK inner loop!)
    const std::string kv_i8_1s_bc128 = R"(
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
const uint BC = 128u, VTSTR = BC / 4u;
shared float sdk[BC * 4u], sdv[BC * 4u], mk[4], mv[4];
shared uint tile_active;
void main() {
    uint tid = gl_LocalInvocationID.x, tile = gl_WorkGroupID.x, h_kv = gl_WorkGroupID.y;
    uint kv0 = tile * BC, n_tiles = (p.KV + BC - 1u) / BC;
    if (p.has_mask != 0u) {
        if (tid == 0u) tile_active = 0u;
        barrier();
        uint active_loc = 0u, kv_end = min(kv0 + BC, p.KV);
        if (kv0 + tid < kv_end) {
            uint c = kv0 + tid;
            for (uint tq = 0u; tq < p.N_q; tq += 64u) {
                if (unpackHalf2x16(uint(mbuf.m[tq * p.m_nb1 + c])).x > -1e4) { active_loc = 1u; break; }
            }
            if (active_loc == 0u && p.N_q > 1u && unpackHalf2x16(uint(mbuf.m[(p.N_q - 1u) * p.m_nb1 + c])).x > -1e4) active_loc = 1u;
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
        if (tid < 4u) { for (uint c = 0u; c < BC; ++c) mx = max(mx, sdk[c * 4u + blk]); mk[blk] = mx; }
        else          { for (uint c = 0u; c < BC; ++c) mx = max(mx, sdv[c * 4u + blk]); mv[blk] = mx; sco.s[(h_kv * n_tiles + tile) * 8u + 4u + blk] = mx / 15.0; }
    }
    barrier();
    if (tid == 0u) {
        float m_all = max(max(mk[0], mk[1]), max(mk[2], mk[3]));
        mk[0] = m_all;
        sco.s[(h_kv * n_tiles + tile) * 8u + 0u] = m_all / 15.0;
    }
    barrier();
    float md_k = mk[0], inv_k = (md_k > 0.0) ? (15.0 / md_k) : 0.0;
    uint k_tile_base = (h_kv * n_tiles + tile) * BC * 8u;
    for (uint i = tid; i < BC * 4u; i += 128u) {
        uint c = i >> 2u, blk = i & 3u, pos = kv0 + c;
        float f = sdk[i] * inv_k;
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
    emit(out, "spv_v43_kv_i8_1s_bc128", comp(kv_i8_1s_bc128, "v43_kv_i8_1s_bc128", {}));

    const std::string kv_exk_bc128 = R"(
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
const uint BC = 128u, VTSTR = BC / 4u;
shared float sdv[BC * 4u], mv[4];
shared uint tile_active;
void main() {
    uint tid = gl_LocalInvocationID.x, tile = gl_WorkGroupID.x, h_kv = gl_WorkGroupID.y;
    uint kv0 = tile * BC, n_tiles = (p.KV + BC - 1u) / BC;
    if (p.has_mask != 0u) {
        if (tid == 0u) tile_active = 0u;
        barrier();
        uint active_loc = 0u, kv_end = min(kv0 + BC, p.KV);
        if (kv0 + tid < kv_end) {
            uint c = kv0 + tid;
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
    emit(out, "spv_v43_kv_exk_bc128", comp(kv_exk_bc128, "v43_kv_exk_bc128", {}));

    // 6. FA V4.3 unified SLM template:
    //    EXK=0 (tile-scaled K + I32 inner loop, bindings: Q,KI8,VI8T,SC,M16,OF)
    //    EXK=1 (exact per-token dk, bindings: Q,KI8,DK,VI8T,SCV,M16,OF)
    //    EXP_MODE: 0=exact exp2, 1=SCHR, 2=POLY2
    //    BC: 64 or 128 (WG=256)
    //    Note: reuses s_p for s_qtmp before tile loop so BC=128 EXK uses 50 KiB SLM instead of 54 KiB!
    const std::string fa_v43 = std::string(FAHDR) + R"(
const uint WG = 256u, NUM_SG = 16u, TOKS_PER_WG = 8u;
layout(local_size_x = WG, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer QF   { vec4 q4[]; } qbuf;
layout(binding=1) readonly buffer KI8  { uvec4 k[]; } kbuf;
#if EXK == 1
layout(binding=2) readonly buffer DK   { float d[]; } dkbuf;
layout(binding=3) readonly buffer VI8T { uvec4 v[]; } vbuf;
layout(binding=4) readonly buffer SCV  { float s[]; } scvbuf;
layout(binding=5) readonly buffer M16  { uint16_t m[]; } mbuf;
layout(binding=6) writeonly buffer OF  { vec4 o4[]; } obuf;
#else
layout(binding=2) readonly buffer VI8T { uvec4 v[]; } vbuf;
layout(binding=3) readonly buffer SC   { float s[]; } scbuf;
layout(binding=4) readonly buffer M16  { uint16_t m[]; } mbuf;
layout(binding=5) writeonly buffer OF  { vec4 o4[]; } obuf;
#endif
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
#if EXK == 1
shared float s_dk[4u * BC];
#endif
shared uint s_vt[128u * VTSTR];
shared uint s_p[NUM_SG * 8u * PSTR]; // also holds Q tmp [NUM_SG*64] before loop!
float s_max16(float v) {
    v=max(v,subgroupQuadSwapHorizontal(v)); v=max(v,subgroupQuadSwapVertical(v));
    v=max(v,subgroupShuffleXor(v,4u)); return max(v,subgroupShuffleXor(v,8u));
}
float s_sum16(float v) {
    v+=subgroupQuadSwapHorizontal(v); v+=subgroupQuadSwapVertical(v);
    v+=subgroupShuffleXor(v,4u); return v+subgroupShuffleXor(v,8u);
}
float fexp2(float x) {
#if EXP_MODE == 1
    float xc = max(x, -16.0);
    return uintBitsToFloat(uint(int(xc * 8388608.0 + 1064866805.0)));
#elif EXP_MODE == 2
    float xc = max(x, -16.0), fi = floor(xc), f = xc - fi;
    return fma(fma(0.343658, f, 0.656342), f, 1.0) * uintBitsToFloat(uint((int(fi) + 127) << 23));
#else
    return exp2(max(x, -16.0));
#endif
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
                s_p[(sg*8u+r)*8u+lane] = (uint(i0)&255u)|((uint(i1)&255u)<<8)|((uint(i2)&255u)<<16)|((uint(i3)&255u)<<24);
            }
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
            coopMatLoad(cq[b], s_p, sg*64u, 8u, gl_CooperativeMatrixLayoutRowMajor);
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
            // Sorted compact rows can have a visible interval inside a tile.
            if (p.has_mask != 3u && kv0 > 0u && m_lo0 < -1e4 && m_hi0 < -1e4 && m_lo1 < -1e4 && m_hi1 < -1e4) continue;
            full_unmasked = full_unmasked && (m_lo0 == 0.0 && m_hi0 == 0.0 && m_lo1 == 0.0 && m_hi1 == 0.0);
        }
        uint kb4 = (h_kv * n_tiles + tile) * BC * 8u;
        uint vb4 = (h_kv * n_tiles + tile) * 128u * (VTSTR / 4u);
#if EXK == 1
        uint dkb = (h_kv * n_tiles + tile) * 4u * BC;
#endif
        [[unroll]] for (uint i = tid; i < BC * 8u; i += WG) {
            uvec4 q = kbuf.k[kb4 + i]; s_k[i*4u+0u]=q.x; s_k[i*4u+1u]=q.y; s_k[i*4u+2u]=q.z; s_k[i*4u+3u]=q.w;
        }
#if EXK == 1
        [[unroll]] for (uint i = tid; i < 4u * BC; i += WG) s_dk[i] = dkbuf.d[dkb + i];
#endif
        [[unroll]] for (uint i = tid; i < 128u * (VTSTR / 4u); i += WG) {
            uvec4 q = vbuf.v[vb4 + i]; s_vt[i*4u+0u]=q.x; s_vt[i*4u+1u]=q.y; s_vt[i*4u+2u]=q.z; s_vt[i*4u+3u]=q.w;
        }
        barrier();
        float sv[NT * 8u]; [[unroll]] for (uint i = 0u; i < NT * 8u; ++i) sv[i] = 0.0;
#if EXK == 1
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
#elif EXK == 2
        float dk_all = scbuf.s[(h_kv * n_tiles + tile) * 8u];
        [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
            coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> ci = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
            [[unroll]] for (uint b = 0u; b < 4u; ++b) {
                coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> ck;
                coopMatLoad(ck, s_k, (nt * 16u) * KSTR + b * 8u, KSTR, gl_CooperativeMatrixLayoutColumnMajor);
                ci = coopMatMulAdd(cq[b], ck, ci);
            }
            [[unroll]] for (uint r = 0u; r < 8u; ++r) sv[nt * 8u + r] = float(ci[r]) * (qd[r] * dk_all);
        }
#else
        uint sc_base = (h_kv * n_tiles + tile) * 8u;
        [[unroll]] for (uint b = 0u; b < 4u; ++b) {
            float dk_m = scbuf.s[sc_base + b];
            [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
                coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> ck;
                coopMatLoad(ck, s_k, (nt * 16u) * KSTR + b * 8u, KSTR, gl_CooperativeMatrixLayoutColumnMajor);
                coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> ci = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
                ci = coopMatMulAdd(cq[b], ck, ci);
                [[unroll]] for (uint r = 0u; r < 8u; ++r) sv[nt * 8u + r] = fma(float(ci[r]), qd[r] * dk_m, sv[nt * 8u + r]);
            }
        }
#endif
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
            float corr = (m_row[r] > -1e29) ? ((m_new > m_row[r]) ? fexp2(m_row[r] - m_new) : 1.0) : 0.0;
            alpha_r[r] = corr; if (corr != 1.0) any_r = true;
            float l_loc = 0.0;
            [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
                float pv = (sv[nt*8u+r] > -1e29 && m_new > -1e29) ? fexp2(sv[nt*8u+r] - m_new) : 0.0;
                l_loc += pv;
                uint pq = uint(int(pv * 127.0 + 0.5));
                uint pk = subgroupClusteredOr(pq << bsh, 4u);
                if ((lane & 3u) == 0u) s_p[(sg * 8u + r) * PSTR + nt * 4u + (lane >> 2u)] = pk;
            }
            l_row[r] = l_row[r] * corr + s_sum16(l_loc); m_row[r] = m_new;
        }
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
        if (any_r) [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) [[unroll]] for (uint r = 0u; r < 8u; ++r) o_acc[dt*8u+r] *= alpha_r[r];
        coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> pa[KSTEPS];
        [[unroll]] for (uint ks = 0u; ks < KSTEPS; ++ks)
            coopMatLoad(pa[ks], s_p, sg * 8u * PSTR + ks * 8u, PSTR, gl_CooperativeMatrixLayoutRowMajor);
#if EXK == 1
        uint scv_b = (h_kv * n_tiles + tile) * 4u;
#else
        uint scv_b = (h_kv * n_tiles + tile) * 8u + 4u;
#endif
        [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) {
#if EXK == 1
            float vsc = scvbuf.s[scv_b + (dt >> 1u)] / 127.0;
#else
            float vsc = scbuf.s[scv_b + (dt >> 1u)] / 127.0;
#endif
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
    emit(out, "spv_v43_fa_i8_bc128_exp",   comp(fa_v43, "v43_fa_i8_bc128_exp",   {{"BC","128"},{"EXK","0"},{"EXP_MODE","0"}}));
    emit(out, "spv_v43_fa_i8_bc128_schr",  comp(fa_v43, "v43_fa_i8_bc128_schr",  {{"BC","128"},{"EXK","0"},{"EXP_MODE","1"}}));
    emit(out, "spv_v43_fa_i8_bc128_poly2", comp(fa_v43, "v43_fa_i8_bc128_poly2", {{"BC","128"},{"EXK","0"},{"EXP_MODE","2"}}));
    emit(out, "spv_v43_fa_i8_1s_bc128_exp",  comp(fa_v43, "v43_fa_i8_1s_bc128_exp",  {{"BC","128"},{"EXK","2"},{"EXP_MODE","0"}}));
    emit(out, "spv_v43_fa_i8_1s_bc128_schr", comp(fa_v43, "v43_fa_i8_1s_bc128_schr", {{"BC","128"},{"EXK","2"},{"EXP_MODE","1"}}));
    emit(out, "spv_v43_fa_i8_1s_bc128_poly2",comp(fa_v43, "v43_fa_i8_1s_bc128_poly2",{{"BC","128"},{"EXK","2"},{"EXP_MODE","2"}}));
    emit(out, "spv_v43_fa_exk_bc64_schr",  comp(fa_v43, "v43_fa_exk_bc64_schr",  {{"BC","64"}, {"EXK","1"},{"EXP_MODE","1"}}));
    emit(out, "spv_v43_fa_exk_bc64_poly2", comp(fa_v43, "v43_fa_exk_bc64_poly2", {{"BC","64"}, {"EXK","1"},{"EXP_MODE","2"}}));
    emit(out, "spv_v43_fa_exk_bc128_exp",  comp(fa_v43, "v43_fa_exk_bc128_exp",  {{"BC","128"},{"EXK","1"},{"EXP_MODE","0"}}));
    emit(out, "spv_v43_fa_exk_bc128_schr", comp(fa_v43, "v43_fa_exk_bc128_schr", {{"BC","128"},{"EXK","1"},{"EXP_MODE","1"}}));
    emit(out, "spv_v43_fa_exk_bc128_poly2",comp(fa_v43, "v43_fa_exk_bc128_poly2",{{"BC","128"},{"EXK","1"},{"EXP_MODE","2"}}));

    std::fclose(out);
    std::printf("Wrote v43_spv.h\n");
    return 0;
}
