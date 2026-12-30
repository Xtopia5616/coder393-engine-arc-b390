// Generate v43c_spv.h containing B390 V4.3c shaders:
//   1. Clean SUM_B=0 fused PACKED_B producers (zero sum_b DRAM write overhead):
//        - spv_v43c_fp16_to_pk
//        - spv_v43c_rms_add_rms_pk
//        - spv_v43c_rms_mul_pk
//        - spv_v43c_fwht64_msig16_pk
//   2. PF1 / PF2 (full ss-loop B double-buffering) & 1024T-dequant PACKED_B matmuls:
//        - spv_v43c_iq3s_pk_r2c2_{pf1,pf2,t1024}_{gate,up_ip,up_sep}
//        - spv_v43c_iq3s_pk_r4c1_pf2_{gate,up_ip,up_sep}
//        - spv_v43c_q3k_pk_{r4c1,r2c2}_pf2
//        - spv_v43c_{q4k,q5k}_pk_{r4c1,r2c2}_pf2
//        - spv_v43c_{q4k,q5k}_g_sig_pk_{r4c1,r2c2}_pf2
//   3. FA V4.3c BC=128 WG=512 48 KiB exact spec-compliant ALIAS (16 tok/WG, 2x KV reuse!):
//        - spv_v43c_fa_i8_1s_bc128_w512_alias          (EXK=2, FWHT_PK=0)
//        - spv_v43c_fa_i8_1s_bc128_w512_alias_fwht64_pk(EXK=2, FWHT_PK=1)
//        - spv_v43c_fa_i8_bc128_w512_alias             (EXK=0, FWHT_PK=0, 4-block K fallback)
//        - spv_v43c_fa_i8_bc128_w512_alias_fwht64_pk   (EXK=0, FWHT_PK=1, 4-block K fallback)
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
    FILE *out = std::fopen("v43c_spv.h", "w");
    if (!out) return 2;
    std::fprintf(out, "#pragma once\n#include <cstdint>\n");

    // 1. Clean SUM_B=0 fused PACKED_B producers
    const std::string fp16_pk = R"(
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
    uint nb_k = p.K >> 8u, npad16 = (p.N + 15u) & ~15u;
    uint k4 = blk * 64u + tid;
    uvec2 raw = src.x[col * (p.K >> 2u) + k4];
    vec4 v = vec4(unpackHalf2x16(raw.x), unpackHalf2x16(raw.y));
    vec4 av = abs(v);
    float m = subgroupMax(max(max(av.x, av.y), max(av.z, av.w)));
    if (gl_SubgroupInvocationID == 0u) smax[sg] = m;
    barrier();
    float d = max(max(smax[0], smax[1]), max(smax[2], smax[3])) / 127.0;
    float id = d > 0.0 ? (1.0 / d) : 0.0;
    ivec4 qv = clamp(ivec4(roundEven(v * id)), ivec4(-127), ivec4(127));
    uint kt = k4 >> 3u, w = k4 & 7u;
    dst_u.q[(kt * npad16 + col) * 8u + w] = (uint(qv.x)&255u)|((uint(qv.y)&255u)<<8)|((uint(qv.z)&255u)<<16)|((uint(qv.w)&255u)<<24);
    if (tid == 0u) dst_f.d[p.boff + col * nb_k + blk] = d;
}
)";
    emit(out, "spv_v43c_fp16_to_pk", comp(fp16_pk, "v43c_fp16_to_pk", {}));

    const std::string rms_pk = R"(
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
    uint k4 = p.K >> 2u, base = row * k4, nb = p.K >> 8u, npad16 = (p.N + 15u) & ~15u;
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
            uint kt = i >> 3u, w = i & 7u;
            qout.q[(kt * npad16 + row) * 8u + w] = (uint(qv.x)&255u)|((uint(qv.y)&255u)<<8)|((uint(qv.z)&255u)<<16)|((uint(qv.w)&255u)<<24);
            if (l64 == 0u) dout.d[p.boff + row * nb + b] = d;
        }
        barrier();
    }
}
)";
    emit(out, "spv_v43c_rms_add_rms_pk", comp(rms_pk, "v43c_rms_add_rms_pk", {{"POST_ADD","1"}}));
    emit(out, "spv_v43c_rms_mul_pk",     comp(rms_pk, "v43c_rms_mul_pk",     {{"POST_ADD","0"}}));

    const std::string fwht_pk = R"(
#version 450
#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_clustered : require
layout(local_size_x=64, local_size_y=1, local_size_z=1) in;
layout(binding=0) readonly  buffer A   { float a[]; } abuf;
layout(binding=1) readonly  buffer S16 { uint16_t s[]; } sig16;
layout(binding=2) writeonly buffer QU  { uint q[]; } qout;
layout(binding=2) writeonly buffer QF  { float d[]; } dout;
layout(push_constant) uniform PC { uint K; uint N; uint qboff; uint pad; } p;
shared float sh[4];
void main() {
    uint blk256 = gl_WorkGroupID.x, tok = gl_WorkGroupID.y;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint k_local = blk256 * 256u + sg * 64u, base = tok * p.K + k_local;
    uint nb_k = p.K >> 8u, npad16 = (p.N + 15u) & ~15u;
    float v[4];
    [[unroll]] for (uint dt = 0u; dt < 4u; ++dt) v[dt] = abuf.a[base + dt * 16u + lane] * 0.125;
    [[unroll]] for (uint hh = 1u; hh < 16u; hh <<= 1u) {
        bool up = (lane & hh) == 0u;
        [[unroll]] for (uint dt = 0u; dt < 4u; ++dt) {
            float a = v[dt], b = subgroupShuffleXor(a, hh);
            v[dt] = up ? (a + b) : (b - a);
        }
    }
    float x, y;
    x = v[0]; y = v[1]; v[0] = x + y; v[1] = x - y;
    x = v[2]; y = v[3]; v[2] = x + y; v[3] = x - y;
    x = v[0]; y = v[2]; v[0] = x + y; v[2] = x - y;
    x = v[1]; y = v[3]; v[1] = x + y; v[3] = x - y;
    float am = 0.0;
    [[unroll]] for (uint dt = 0u; dt < 4u; ++dt) {
        float s = unpackHalf2x16(uint(sig16.s[base + dt * 16u + lane])).x;
        v[dt] *= s;
        am = max(am, abs(v[dt]));
    }
    am = subgroupMax(am);
    if (lane == 0u) sh[sg] = am;
    barrier();
    float mx = max(max(sh[0], sh[1]), max(sh[2], sh[3]));
    float d = mx / 127.0, id = d > 0.0 ? (1.0 / d) : 0.0;
    uint bsh = (lane & 3u) * 8u;
    [[unroll]] for (uint dt = 0u; dt < 4u; ++dt) {
        int iq = clamp(int(roundEven(v[dt] * id)), -127, 127);
        uint pk = subgroupClusteredOr((uint(iq) & 255u) << bsh, 4u);
        uint k4 = (k_local + dt * 16u + lane) >> 2u;
        uint kt = k4 >> 3u, w = k4 & 7u;
        if ((lane & 3u) == 0u) qout.q[(kt * npad16 + tok) * 8u + w] = pk;
    }
    if (gl_LocalInvocationID.x == 0u) dout.d[p.qboff + tok * nb_k + blk256] = d;
}
)";
    emit(out, "spv_v43c_fwht64_msig16_pk", comp(fwht_pk, "v43c_fwht64_msig16_pk", {}));

    // 2. IQ3_S PACKED_B with PF=0/1/2 and T1024 dequant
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
#if T1024 == 1
    uint ss = tid >> 8u, t = tid & 255u;
    uint sub = s0 + ss, row0 = (t >> 3u) * 2u, rh = (t >> 2u) & 1u, r = t & 3u, gm = gm_base + row0;
    uint m_pair = (gm & 127u) >> 1u;
    uint base = ((gm >> 7) * nb_k + ib_k) * 14080u + (m_pair / 4u) * 880u;
    uint ml = m_pair & 3u, stripe = sub * 4u + ml, ln = stripe * 4u + r;
    uint sh_half = rh * 16u;
    uint q16 = (ag32.w32[base/4u+ln] >> sh_half);
    uint sg8 = (uint(ag16.w16[base/2u+256u+ln]) >> (rh * 8u));
    uint hi2 = (uint(ag16.w16[base/2u+384u+stripe]) >> (2u * r + rh * 8u));
    uint sc8 = uint(ag8.w8[base+832u+stripe]);
    int sci = int(1u + 2u * ((sc8 >> (rh * 4u)) & 15u));
    uint ao = (ss * BM + row0 + rh) * 8u + 2u * r;
    buf_a[st][ao+0u] = sg_sc4((q16&255u)|((hi2&1u)<<8), sg8, sci);
    buf_a[st][ao+1u] = sg_sc4(((q16>>8)&255u)|((hi2&2u)<<7), sg8>>4, sci);
#else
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
#endif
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
#if PF >= 1
        coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb_cur[NC];
        [[unroll]] for (uint c = 0u; c < NC; ++c)
            coopMatLoad(cb_cur[c], bpk.b128, ((ib_k*8u)*npad16 + cb_safe[c])*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
#endif
#if PF == 2
        coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb_nxt[NC];
#endif
        load_iq_half(1u, gm_base, ib_k, 4u, tid, nb_k);
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[NR];
            [[unroll]] for (uint r = 0u; r < NR; ++r)
                coopMatLoad(ca[r], buf_a[0], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
#if PF == 2
            [[unroll]] for (uint c = 0u; c < NC; ++c)
                coopMatLoad(cb_nxt[c], bpk.b128, ((ib_k*8u+ss+1u)*npad16 + cb_safe[c])*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint r = 0u; r < NR; ++r) [[unroll]] for (uint c = 0u; c < NC; ++c)
                i_cm[r*NC+c] = coopMatMulAdd(ca[r], cb_cur[c], i_cm[r*NC+c]);
            [[unroll]] for (uint c = 0u; c < NC; ++c) cb_cur[c] = cb_nxt[c];
#elif PF == 1
            coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[NC];
            if (ss == 0u) { [[unroll]] for (uint c = 0u; c < NC; ++c) cb[c] = cb_cur[c]; }
            else { [[unroll]] for (uint c = 0u; c < NC; ++c) coopMatLoad(cb[c], bpk.b128, ((ib_k*8u+ss)*npad16 + cb_safe[c])*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor); }
            [[unroll]] for (uint r = 0u; r < NR; ++r) [[unroll]] for (uint c = 0u; c < NC; ++c)
                i_cm[r*NC+c] = coopMatMulAdd(ca[r], cb[c], i_cm[r*NC+c]);
#else
            coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[NC];
            [[unroll]] for (uint c = 0u; c < NC; ++c)
                coopMatLoad(cb[c], bpk.b128, ((ib_k*8u+ss)*npad16 + cb_safe[c])*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint r = 0u; r < NR; ++r) [[unroll]] for (uint c = 0u; c < NC; ++c)
                i_cm[r*NC+c] = coopMatMulAdd(ca[r], cb[c], i_cm[r*NC+c]);
#endif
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
#if PF == 2
            if (ss < 3u) { [[unroll]] for (uint c = 0u; c < NC; ++c) coopMatLoad(cb_nxt[c], bpk.b128, ((ib_k*8u+5u+ss)*npad16 + cb_safe[c])*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor); }
            [[unroll]] for (uint r = 0u; r < NR; ++r) [[unroll]] for (uint c = 0u; c < NC; ++c)
                i_cm[r*NC+c] = coopMatMulAdd(ca[r], cb_cur[c], i_cm[r*NC+c]);
            if (ss < 3u) { [[unroll]] for (uint c = 0u; c < NC; ++c) cb_cur[c] = cb_nxt[c]; }
#else
            coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[NC];
            [[unroll]] for (uint c = 0u; c < NC; ++c)
                coopMatLoad(cb[c], bpk.b128, ((ib_k*8u+4u+ss)*npad16 + cb_safe[c])*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint r = 0u; r < NR; ++r) [[unroll]] for (uint c = 0u; c < NC; ++c)
                i_cm[r*NC+c] = coopMatMulAdd(ca[r], cb[c], i_cm[r*NC+c]);
#endif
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
    emit(out, "spv_v43c_iq3s_pk_r2c2_pf1_gate",    comp(iq3s_pk, "v43c_iq3s_pk_r2c2_pf1_gate",    {{"WR","4"},{"WC","16"},{"NR","2"},{"NC","2"},{"MODE","0"},{"PF","1"},{"T1024","0"}}));
    emit(out, "spv_v43c_iq3s_pk_r2c2_pf1_up_ip",   comp(iq3s_pk, "v43c_iq3s_pk_r2c2_pf1_up_ip",   {{"WR","4"},{"WC","16"},{"NR","2"},{"NC","2"},{"MODE","1"},{"PF","1"},{"T1024","0"}}));
    emit(out, "spv_v43c_iq3s_pk_r2c2_pf1_up_sep",  comp(iq3s_pk, "v43c_iq3s_pk_r2c2_pf1_up_sep",  {{"WR","4"},{"WC","16"},{"NR","2"},{"NC","2"},{"MODE","2"},{"PF","1"},{"T1024","0"}}));
    emit(out, "spv_v43c_iq3s_pk_r2c2_pf2_gate",    comp(iq3s_pk, "v43c_iq3s_pk_r2c2_pf2_gate",    {{"WR","4"},{"WC","16"},{"NR","2"},{"NC","2"},{"MODE","0"},{"PF","2"},{"T1024","0"}}));
    emit(out, "spv_v43c_iq3s_pk_r2c2_pf2_up_ip",   comp(iq3s_pk, "v43c_iq3s_pk_r2c2_pf2_up_ip",   {{"WR","4"},{"WC","16"},{"NR","2"},{"NC","2"},{"MODE","1"},{"PF","2"},{"T1024","0"}}));
    emit(out, "spv_v43c_iq3s_pk_r2c2_pf2_up_sep",  comp(iq3s_pk, "v43c_iq3s_pk_r2c2_pf2_up_sep",  {{"WR","4"},{"WC","16"},{"NR","2"},{"NC","2"},{"MODE","2"},{"PF","2"},{"T1024","0"}}));
    emit(out, "spv_v43c_iq3s_pk_r4c1_pf2_gate",    comp(iq3s_pk, "v43c_iq3s_pk_r4c1_pf2_gate",    {{"WR","2"},{"WC","32"},{"NR","4"},{"NC","1"},{"MODE","0"},{"PF","2"},{"T1024","0"}}));
    emit(out, "spv_v43c_iq3s_pk_r4c1_pf2_up_ip",   comp(iq3s_pk, "v43c_iq3s_pk_r4c1_pf2_up_ip",   {{"WR","2"},{"WC","32"},{"NR","4"},{"NC","1"},{"MODE","1"},{"PF","2"},{"T1024","0"}}));
    emit(out, "spv_v43c_iq3s_pk_r4c1_pf2_up_sep",  comp(iq3s_pk, "v43c_iq3s_pk_r4c1_pf2_up_sep",  {{"WR","2"},{"WC","32"},{"NR","4"},{"NC","1"},{"MODE","2"},{"PF","2"},{"T1024","0"}}));
    emit(out, "spv_v43c_iq3s_pk_r2c2_t1024_gate",  comp(iq3s_pk, "v43c_iq3s_pk_r2c2_t1024_gate",  {{"WR","4"},{"WC","16"},{"NR","2"},{"NC","2"},{"MODE","0"},{"PF","0"},{"T1024","1"}}));
    emit(out, "spv_v43c_iq3s_pk_r2c2_t1024_up_ip", comp(iq3s_pk, "v43c_iq3s_pk_r2c2_t1024_up_ip", {{"WR","4"},{"WC","16"},{"NR","2"},{"NC","2"},{"MODE","1"},{"PF","0"},{"T1024","1"}}));
    emit(out, "spv_v43c_iq3s_pk_r2c2_t1024_up_sep",comp(iq3s_pk, "v43c_iq3s_pk_r2c2_t1024_up_sep",{{"WR","4"},{"WC","16"},{"NR","2"},{"NC","2"},{"MODE","2"},{"PF","0"},{"T1024","1"}}));

    // 3. Q3_K PACKED_B with PF=2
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
        if (ib_k + 1u < nb_k) { load_d(nxt, gm_base, col_base, ib_k + 1u, tid, nb_k); load_q3_half(0u, gm_base, ib_k + 1u, 0u, tid, nb_k); }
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
        if (ib_k + 1u < nb_k) barrier();
    }
    [[unroll]] for (uint r = 0u; r < NR; ++r) for (uint c = 0u; c < NC; ++c) {
        uint col = cbase + c*TN + lane;
        if (col < p.N) { uint ti = r*NC+c; [[unroll]] for (uint e = 0u; e < 8u; ++e) dst.outd[col*p.M+gm_base+wr*WM+r*TM+e] = sums[ti*8u+e]; }
    }
}
)";
    emit(out, "spv_v43c_q3k_pk_r4c1_pf2", comp(q3k_pk, "v43c_q3k_pk_r4c1_pf2", {{"WR","2"},{"WC","32"},{"NR","4"},{"NC","1"}}));
    emit(out, "spv_v43c_q3k_pk_r2c2_pf2", comp(q3k_pk, "v43c_q3k_pk_r2c2_pf2", {{"WR","4"},{"WC","16"},{"NR","2"},{"NC","2"}}));

    // 4. Q4_K / Q5_K PACKED_B with PF=2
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
        coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb_cur[NC], cb_nxt[NC];
        [[unroll]] for (uint c = 0u; c < NC; ++c) coopMatLoad(cb_cur[c], bpk.b128, ((ib_k*8u)*npad16 + cb_safe[c])*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
        load_q45_half(1u, gm_base, ib_k, 2u, tid, nb_k);
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[NR];
            [[unroll]] for (uint r = 0u; r < NR; ++r) coopMatLoad(ca[r], buf_a[0], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            [[unroll]] for (uint c = 0u; c < NC; ++c) coopMatLoad(cb_nxt[c], bpk.b128, ((ib_k*8u+ss+1u)*npad16 + cb_safe[c])*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint r = 0u; r < NR; ++r) [[unroll]] for (uint c = 0u; c < NC; ++c) i_cm[r*NC+c] = coopMatMulAdd(ca[r], cb_cur[c], i_cm[r*NC+c]);
            [[unroll]] for (uint c = 0u; c < NC; ++c) cb_cur[c] = cb_nxt[c];
        }
        barrier();
        if (ib_k + 1u < nb_k) {
            if (tid < BN) buf_db[nxt][tid] = bscale.bs[p.boff + min(col_base + tid, p.N - 1u) * nb_k + ib_k + 1u];
            load_q45_half(0u, gm_base, ib_k + 1u, 0u, tid, nb_k);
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
    emit(out, "spv_v43c_q4k_pk_r4c1_pf2",       comp(q45k_pk, "v43c_q4k_pk_r4c1_pf2",       {{"IS_Q5","0"},{"SIG_F16","0"},{"WR","2"},{"WC","32"},{"NR","4"},{"NC","1"}}));
    emit(out, "spv_v43c_q5k_pk_r4c1_pf2",       comp(q45k_pk, "v43c_q5k_pk_r4c1_pf2",       {{"IS_Q5","1"},{"SIG_F16","0"},{"WR","2"},{"WC","32"},{"NR","4"},{"NC","1"}}));
    emit(out, "spv_v43c_q4k_g_sig_pk_r4c1_pf2", comp(q45k_pk, "v43c_q4k_g_sig_pk_r4c1_pf2", {{"IS_Q5","0"},{"SIG_F16","1"},{"WR","2"},{"WC","32"},{"NR","4"},{"NC","1"}}));
    emit(out, "spv_v43c_q5k_g_sig_pk_r4c1_pf2", comp(q45k_pk, "v43c_q5k_g_sig_pk_r4c1_pf2", {{"IS_Q5","1"},{"SIG_F16","1"},{"WR","2"},{"WC","32"},{"NR","4"},{"NC","1"}}));
    emit(out, "spv_v43c_q4k_pk_r2c2_pf2",       comp(q45k_pk, "v43c_q4k_pk_r2c2_pf2",       {{"IS_Q5","0"},{"SIG_F16","0"},{"WR","4"},{"WC","16"},{"NR","2"},{"NC","2"}}));
    emit(out, "spv_v43c_q5k_pk_r2c2_pf2",       comp(q45k_pk, "v43c_q5k_pk_r2c2_pf2",       {{"IS_Q5","1"},{"SIG_F16","0"},{"WR","4"},{"WC","16"},{"NR","2"},{"NC","2"}}));
    emit(out, "spv_v43c_q4k_g_sig_pk_r2c2_pf2", comp(q45k_pk, "v43c_q4k_g_sig_pk_r2c2_pf2", {{"IS_Q5","0"},{"SIG_F16","1"},{"WR","4"},{"WC","16"},{"NR","2"},{"NC","2"}}));
    emit(out, "spv_v43c_q5k_g_sig_pk_r2c2_pf2", comp(q45k_pk, "v43c_q5k_g_sig_pk_r2c2_pf2", {{"IS_Q5","1"},{"SIG_F16","1"},{"WR","4"},{"WC","16"},{"NR","2"},{"NC","2"}}));

    // 5. FA V4.3c: BC=128, WG=512 (32 subgroups, 16 tok/WG, 2x KV reuse!), exact 48 KiB spec-compliant ALIAS!
    //    EXK=2 (1S single-scale K pure int32 QK) or EXK=0 (4-block K fallback)
    //    FWHT_PK=1 fuses FWHT(64) + MUL(sig16) + q8_256 PACKED_B directly into epilogue (pad0=qboff, pad1=npad16)!
    const std::string fa_w512_alias = std::string(FAHDR) + R"(
const uint WG = 512u, NUM_SG = 32u, TOKS_PER_WG = 16u, BC = 128u;
layout(local_size_x = WG, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer QF   { vec4 q4[]; } qbuf;
layout(binding=1) readonly buffer KI8  { uvec4 k[]; } kbuf;
layout(binding=2) readonly buffer VI8T { uvec4 v[]; } vbuf;
layout(binding=3) readonly buffer SC   { float s[]; } scbuf;
layout(binding=4) readonly buffer M16  { uint16_t m[]; } mbuf;
#if FWHT_PK == 1
layout(binding=5) readonly  buffer S16 { uint16_t s[]; } sig16;
layout(binding=6) writeonly buffer QU  { uint q[]; } qout;
layout(binding=6) writeonly buffer QFO { float d[]; } dout;
#else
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
shared uint s_kv[BC * KSTR];           // 16 KiB (aliased sequentially between K and V^T)
shared uint s_p[NUM_SG * 8u * PSTR];    // 32 KiB -> TOTAL = 49,152 B (exact maxComputeSharedMemorySize!)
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
                s_p[(sg*8u+r)*8u+lane] = (uint(i0)&255u)|((uint(i1)&255u)<<8)|((uint(i2)&255u)<<16)|((uint(i3)&255u)<<24);
            }
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
            coopMatLoad(cq[b], s_p, sg*64u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
        }
    }
    barrier();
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
        uint vb4 = (h_kv * n_tiles + tile) * 128u * (VTSTR / 4u);
        [[unroll]] for (uint i = tid; i < BC * 8u; i += WG) {
            uvec4 q = kbuf.k[kb4 + i]; s_kv[i*4u+0u]=q.x; s_kv[i*4u+1u]=q.y; s_kv[i*4u+2u]=q.z; s_kv[i*4u+3u]=q.w;
        }
        barrier();
        float sv[NT * 8u];
#if EXK == 2
        float dk_all = scbuf.s[(h_kv * n_tiles + tile) * 8u];
        [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
            coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> ci = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
            [[unroll]] for (uint b = 0u; b < 4u; ++b) {
                coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> ck;
                coopMatLoad(ck, s_kv, (nt * 16u) * KSTR + b * 8u, KSTR, gl_CooperativeMatrixLayoutColumnMajor);
                ci = coopMatMulAdd(cq[b], ck, ci);
            }
            [[unroll]] for (uint r = 0u; r < 8u; ++r) sv[nt * 8u + r] = float(ci[r]) * (qd[r] * dk_all);
        }
#else
        [[unroll]] for (uint i = 0u; i < NT * 8u; ++i) sv[i] = 0.0;
        uint sc_base = (h_kv * n_tiles + tile) * 8u;
        [[unroll]] for (uint b = 0u; b < 4u; ++b) {
            float dk_m = scbuf.s[sc_base + b];
            [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
                coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> ck;
                coopMatLoad(ck, s_kv, (nt * 16u) * KSTR + b * 8u, KSTR, gl_CooperativeMatrixLayoutColumnMajor);
                coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> ci = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
                ci = coopMatMulAdd(cq[b], ck, ci);
                [[unroll]] for (uint r = 0u; r < 8u; ++r) sv[nt * 8u + r] = fma(float(ci[r]), qd[r] * dk_m, sv[nt * 8u + r]);
            }
        }
#endif
        barrier();
        [[unroll]] for (uint i = tid; i < 128u * (VTSTR / 4u); i += WG) {
            uvec4 q = vbuf.v[vb4 + i]; s_kv[i*4u+0u]=q.x; s_kv[i*4u+1u]=q.y; s_kv[i*4u+2u]=q.z; s_kv[i*4u+3u]=q.w;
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
            float corr = (m_row[r] > -1e29) ? ((m_new > m_row[r]) ? exp2(max(m_row[r] - m_new, -16.0)) : 1.0) : 0.0;
            alpha_r[r] = corr; if (corr != 1.0) any_r = true;
            float l_loc = 0.0;
            [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
                float pv = (sv[nt*8u+r] > -1e29 && m_new > -1e29) ? exp2(max(sv[nt*8u+r] - m_new, -16.0)) : 0.0;
                l_loc += pv;
                uint pq = uint(int(pv * 127.0 + 0.5));
                uint pk = subgroupClusteredOr(pq << bsh, 4u);
                if ((lane & 3u) == 0u) s_p[(sg * 8u + r) * PSTR + nt * 4u + (lane >> 2u)] = pk;
            }
            l_row[r] = l_row[r] * corr + s_sum16(l_loc); m_row[r] = m_new;
        }
        if (any_r) [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) [[unroll]] for (uint r = 0u; r < 8u; ++r) o_acc[dt*8u+r] *= alpha_r[r];
        barrier();
        coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> pa[KSTEPS];
        [[unroll]] for (uint ks = 0u; ks < KSTEPS; ++ks)
            coopMatLoad(pa[ks], s_p, sg * 8u * PSTR + ks * 8u, PSTR, gl_CooperativeMatrixLayoutRowMajor);
        uint scv_b = (h_kv * n_tiles + tile) * 8u + 4u;
        [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) {
            float vsc = scbuf.s[scv_b + (dt >> 1u)] / 127.0;
            coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> co = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
            [[unroll]] for (uint ks = 0u; ks < KSTEPS; ++ks) {
                coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cv;
                coopMatLoad(cv, s_kv, (dt * 16u) * VTSTR + ks * 8u, VTSTR, gl_CooperativeMatrixLayoutColumnMajor);
                co = coopMatMulAdd(pa[ks], cv, co);
            }
            [[unroll]] for (uint r = 0u; r < 8u; ++r) o_acc[dt*8u+r] = fma(float(co[r]), vsc, o_acc[dt*8u+r]);
        }
        if (tile + 1u < n_tiles) barrier();
    }
    if (tok < p.N_q) {
#if FWHT_PK == 1
        uint qboff = p.pad0, npad16 = p.pad1;
        [[unroll]] for (uint rp = 0u; rp < 4u; ++rp) {
            uint h0 = h_kv * p.gqa + sg_h0 + rp * 2u;
            float inv0 = (l_row[rp*2u+0u] > 0.0) ? (0.125 / l_row[rp*2u+0u]) : 0.0;
            float inv1 = (l_row[rp*2u+1u] > 0.0) ? (0.125 / l_row[rp*2u+1u]) : 0.0;
            float v0[8], v1[8];
            [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) {
                v0[dt] = o_acc[dt * 8u + rp * 2u + 0u] * inv0;
                v1[dt] = o_acc[dt * 8u + rp * 2u + 1u] * inv1;
            }
            [[unroll]] for (uint hh = 1u; hh < 16u; hh <<= 1u) {
                bool up = (lane & hh) == 0u;
                [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) {
                    float a0 = v0[dt], b0 = subgroupShuffleXor(a0, hh);
                    v0[dt] = up ? (a0 + b0) : (b0 - a0);
                    float a1 = v1[dt], b1 = subgroupShuffleXor(a1, hh);
                    v1[dt] = up ? (a1 + b1) : (b1 - a1);
                }
            }
            [[unroll]] for (uint hf = 0u; hf < 8u; hf += 4u) {
                float a, b;
                a = v0[hf+0u]; b = v0[hf+1u]; v0[hf+0u] = a + b; v0[hf+1u] = a - b;
                a = v0[hf+2u]; b = v0[hf+3u]; v0[hf+2u] = a + b; v0[hf+3u] = a - b;
                a = v0[hf+0u]; b = v0[hf+2u]; v0[hf+0u] = a + b; v0[hf+2u] = a - b;
                a = v0[hf+1u]; b = v0[hf+3u]; v0[hf+1u] = a + b; v0[hf+3u] = a - b;
                a = v1[hf+0u]; b = v1[hf+1u]; v1[hf+0u] = a + b; v1[hf+1u] = a - b;
                a = v1[hf+2u]; b = v1[hf+3u]; v1[hf+2u] = a + b; v1[hf+3u] = a - b;
                a = v1[hf+0u]; b = v1[hf+2u]; v1[hf+0u] = a + b; v1[hf+2u] = a - b;
                a = v1[hf+1u]; b = v1[hf+3u]; v1[hf+1u] = a + b; v1[hf+3u] = a - b;
            }
            float am = 0.0;
            [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) {
                uint d_idx = dt * 16u + lane;
                float sg0 = unpackHalf2x16(uint(sig16.s[(tok * p.H_q + h0 + 0u) * 128u + d_idx])).x;
                float sg1 = unpackHalf2x16(uint(sig16.s[(tok * p.H_q + h0 + 1u) * 128u + d_idx])).x;
                v0[dt] *= sg0; v1[dt] *= sg1;
                am = max(am, max(abs(v0[dt]), abs(v1[dt])));
            }
            float mx = s_max16(am);
            float d = mx / 127.0, id = d > 0.0 ? (1.0 / d) : 0.0;
            [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) {
                int i0 = clamp(int(roundEven(v0[dt] * id)), -127, 127);
                int i1 = clamp(int(roundEven(v1[dt] * id)), -127, 127);
                uint pk0 = subgroupClusteredOr((uint(i0) & 255u) << bsh, 4u);
                uint pk1 = subgroupClusteredOr((uint(i1) & 255u) << bsh, 4u);
                if ((lane & 3u) == 0u) {
                    uint w = (dt & 1u) * 4u + (lane >> 2u);
                    uint kt0 = (h0 + 0u) * 4u + (dt >> 1u);
                    uint kt1 = (h0 + 1u) * 4u + (dt >> 1u);
                    qout.q[(kt0 * npad16 + tok) * 8u + w] = pk0;
                    qout.q[(kt1 * npad16 + tok) * 8u + w] = pk1;
                }
            }
            if (lane == 0u) dout.d[qboff + tok * 16u + (h0 >> 1u)] = d;
        }
#else
        [[unroll]] for (uint r = 0u; r < 8u; ++r) {
            float invl = (l_row[r] > 0.0) ? (1.0 / l_row[r]) : 0.0;
            uint h_q = h_kv * p.gqa + sg_h0 + r;
            [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) {
                float v = o_acc[dt * 8u + r] * invl;
                float v1 = subgroupQuadSwapHorizontal(v), v2 = subgroupQuadSwapVertical(v), v3 = subgroupQuadSwapHorizontal(v2);
                if ((lane & 3u) == 0u) obuf.o4[(tok * p.H_q + h_q) * 32u + dt * 4u + (lane >> 2u)] = vec4(v, v1, v2, v3);
            }
        }
#endif
    }
}
)";
    emit(out, "spv_v43c_fa_i8_1s_bc128_w512_alias",           comp(fa_w512_alias, "v43c_fa_i8_1s_bc128_w512_alias",           {{"EXK","2"},{"FWHT_PK","0"}}));
    emit(out, "spv_v43c_fa_i8_1s_bc128_w512_alias_fwht64_pk", comp(fa_w512_alias, "v43c_fa_i8_1s_bc128_w512_alias_fwht64_pk", {{"EXK","2"},{"FWHT_PK","1"}}));
    emit(out, "spv_v43c_fa_i8_bc128_w512_alias",              comp(fa_w512_alias, "v43c_fa_i8_bc128_w512_alias",              {{"EXK","0"},{"FWHT_PK","0"}}));
    emit(out, "spv_v43c_fa_i8_bc128_w512_alias_fwht64_pk",    comp(fa_w512_alias, "v43c_fa_i8_bc128_w512_alias_fwht64_pk",    {{"EXK","0"},{"FWHT_PK","1"}}));

    std::fclose(out);
    std::printf("Wrote v43c_spv.h\n");
    return 0;
}
