// Generate v43b_spv.h containing:
//   1. Fused PACKED_B producers (write [K/32, npad16, 32] directly, eliminating v43_pack_b pass + 19.1 MB/layer!):
//        - spv_v43b_fp16_to_pk          (SUM_B=0 & 1 -> _sb)
//        - spv_v43b_rms_add_rms_pk      (SUM_B=0 & 1 -> _sb)
//        - spv_v43b_rms_mul_pk          (SUM_B=0 & 1 -> _sb)
//        - spv_v43b_fwht64_msig16_pk    (SUM_B=0 & 1 -> _sb)
//        - spv_v43b_q8_kv_pk            (reads PACKED_B layout from st.q8_buf!)
//   2. Q4_K / Q5_K SUM_B exact asymmetric-dot kernels (NO calc_da, NO inv_s, NO roundEven, NO clamp, NO A requant error!):
//        - spv_v43b_{q4k,q5k}_sumb_{r2c2,r4c1}
//        - spv_v43b_{q4k,q5k}_g_sig_sumb_{r2c2,r4c1}
//   3. IQ3_S PACKED_B 64x512 in-place (reads BPK directly from st.q8_buf, 0 extra binding/buffer!)
//        Note: existing v43_iq3s_pk / v43_q3k_pk / v43_q45k_pk can bind st.q8_buf or d_Y directly as BPK!
//   4. FA V4.3b BC=128 I32_1S + exact exp2 with Q=16? No, first add BC=128 I32_1S + WG=512 (16 tok/WG) test!
//        Wait: also test IQ3_S 128x512? No, keep v43b lean and compile-fast!
//        Include spv_v43b_fa_i8_1s_bc128_wg256_m16 (double-buffered? No, 1s_bc128_exp is already 55.6 ms!)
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

int main() {
    FILE *out = std::fopen("v43b_spv.h", "w");
    if (!out) return 2;
    std::fprintf(out, "#pragma once\n#include <cstdint>\n");

    // 1. fp16_to_pk (writes PACKED_B payload directly into d_Y! Optional sum_b right after bscale!)
    const std::string fp16_pk = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_clustered : require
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
    uint idx4 = col * (p.K >> 2u) + k4;
    uvec2 raw = src.x[idx4];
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
#if SUM_B == 1
    int s4 = qv.x + qv.y + qv.z + qv.w;
    int s32 = subgroupClusteredAdd(s4, 8u);
    if (w == 0u) dst_f.d[p.boff + npad16 * nb_k + kt * npad16 + col] = float(s32);
#endif
}
)";
    emit(out, "spv_v43b_fp16_to_pk_sb", comp(fp16_pk, "v43b_fp16_to_pk_sb", {{"SUM_B","1"}}));

    // 2-3. rms_add_rms_pk_sb & rms_mul_pk_sb (K=6656, writes PACKED_B payload + bscale + sum_b straight to st.q8_buf!)
    const std::string rms_pk = R"(
#version 450
#extension GL_EXT_control_flow_attributes : enable
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_clustered : require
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
#if SUM_B == 1
            int s4 = qv.x + qv.y + qv.z + qv.w;
            int s32 = subgroupClusteredAdd(s4, 8u);
            if (w == 0u) dout.d[p.boff + npad16 * nb + kt * npad16 + row] = float(s32);
#endif
        }
        barrier();
    }
}
)";
    emit(out, "spv_v43b_rms_add_rms_pk_sb", comp(rms_pk, "v43b_rms_add_rms_pk_sb", {{"POST_ADD","1"},{"SUM_B","1"}}));
    emit(out, "spv_v43b_rms_mul_pk_sb",     comp(rms_pk, "v43b_rms_mul_pk_sb",     {{"POST_ADD","0"},{"SUM_B","1"}}));

    // 4. fwht64_mulsig16_pk_sb (K=4096, writes PACKED_B payload + bscale + sum_b straight to d_Y!)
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
    int s_dt[4];
    [[unroll]] for (uint dt = 0u; dt < 4u; ++dt) {
        int iq = clamp(int(roundEven(v[dt] * id)), -127, 127);
        uint pk = subgroupClusteredOr((uint(iq) & 255u) << bsh, 4u);
        uint k4 = (k_local + dt * 16u + lane) >> 2u;
        uint kt = k4 >> 3u, w = k4 & 7u;
        if ((lane & 3u) == 0u) qout.q[(kt * npad16 + tok) * 8u + w] = pk;
#if SUM_B == 1
        s_dt[dt] = subgroupAdd(iq);
#endif
    }
    if (gl_LocalInvocationID.x == 0u) dout.d[p.qboff + tok * nb_k + blk256] = d;
#if SUM_B == 1
    if (lane == 0u) {
        uint sb_base = p.qboff + npad16 * nb_k;
        uint kt0 = (k_local >> 5u);
        dout.d[sb_base + (kt0 + 0u) * npad16 + tok] = float(s_dt[0] + s_dt[1]);
        dout.d[sb_base + (kt0 + 1u) * npad16 + tok] = float(s_dt[2] + s_dt[3]);
    }
#endif
}
)";
    emit(out, "spv_v43b_fwht64_msig16_pk_sb", comp(fwht_pk, "v43b_fwht64_msig16_pk_sb", {{"SUM_B","1"}}));

    // 5. Q8_0 K+V fused INT8 32x512 reading PACKED_B directly from st.q8_buf!
    const std::string q8_kv_pk = std::string(HDR) + R"(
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
    uint nb_k = p.K >> 8u, npad16 = (p.N + 15u) & ~15u;
    uint cb0 = min(col_base + wc*WN, npad16 - 16u), cb1 = min(col_base + wc*WN + TN, npad16 - 16u);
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
                uint kt_b = (ib_k*8u+s0+ss) * npad16;
                coopMatLoad(cb[0], bq8.b128, (kt_b + cb0) * 2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
                coopMatLoad(cb[1], bq8.b128, (kt_b + cb1) * 2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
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
    emit(out, "spv_v43b_q8_kv_pk", comp(q8_kv_pk, "v43b_q8_kv_pk", {}));

    // 6. Q4_K / Q5_K SUM_B exact asymmetric-dot PACKED_B 64x512 (ZERO calc_da, ZERO roundEven, ZERO clamp, ZERO A requant error!)
    //    Binding 1 = BS (holds bscale at p.boff and sum_b at p.boff + npad16*(K>>8))
    //    Binding 3 = BPK (holds PACKED_B int8 payload — SAME buffer as binding 1 when fused!)
    const std::string q45k_sumb = std::string(HDR) + R"(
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
shared uint  buf_a[2][BM * 8u * 4u];
shared float buf_dr[2][4][BM];
shared float buf_mr[2][4][BM];
shared float buf_db[2][BN];
void load_q45_raw(uint st, uint gm_base, uint ib_k, uint n4_0, uint tid, uint nb_k) {
    if (tid < 512u) {
        uint n4_loc = tid >> 8u, t = tid & 255u, row = t >> 2u, r = t & 3u, n4 = n4_0 + n4_loc;
        uint base = ((gm_base + row) * nb_k + ib_k) * BSZ;
        uint q0_raw = a32.w32[base + QO_BASE + n4 * 8u + r * 2u];
        uint q1_raw = a32.w32[base + QO_BASE + n4 * 8u + r * 2u + 1u];
#if IS_Q5 == 1
        uint h0_raw = a32.w32[base + 4u + r * 2u];
        uint h1_raw = a32.w32[base + 4u + r * 2u + 1u];
#endif
        if (r == 0u) {
            vec2 dm = unpackHalf2x16(a32.w32[base]);
            uint sc0 = a32.w32[base+1u], sc1 = a32.w32[base+2u], sc2 = a32.w32[base+3u];
            [[unroll]] for (uint bn = 0u; bn < 2u; ++bn) {
                uint sub = n4 * 2u + bn, sh = (sub & 3u) * 8u;
                uint sc = (sub < 4u) ? ((sc0 >> sh) & 63u) : (((sc2 >> sh) & 15u) | (((sc0 >> (sh + 6u)) & 3u) << 4));
                uint mb = (sub < 4u) ? ((sc1 >> sh) & 63u) : (((sc2 >> (sh + 4u)) & 15u) | (((sc1 >> (sh + 6u)) & 3u) << 4));
                buf_dr[st][n4_loc * 2u + bn][row] = dm.x * float(sc);
                buf_mr[st][n4_loc * 2u + bn][row] = -dm.y * float(mb);
            }
        }
        [[unroll]] for (uint bn = 0u; bn < 2u; ++bn) {
            uint q0 = (q0_raw >> (bn * 4u)) & 0x0F0F0F0Fu;
            uint q1 = (q1_raw >> (bn * 4u)) & 0x0F0F0F0Fu;
#if IS_Q5 == 1
            uint sub = n4 * 2u + bn;
            q0 |= ((h0_raw >> sub) & 0x01010101u) << 4;
            q1 |= ((h1_raw >> sub) & 0x01010101u) << 4;
#endif
            uint ao = ((n4_loc * 2u + bn) * BM + row) * 8u + r * 2u;
            buf_a[st][ao + 0u] = q0;
            buf_a[st][ao + 1u] = q1;
        }
    }
}
void main() {
    uint tid = gl_LocalInvocationID.x, col_base = gl_WorkGroupID.x * BN, gm_base = gl_WorkGroupID.y * BM;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID, wr = sg % WR, wc = sg / WR;
    uint nb_k = p.K >> 8u, npad16 = (p.N + 15u) & ~15u, cbase = col_base + wc * WN;
    uint sboff = p.boff + npad16 * nb_k;
    uint cb_safe[NC];
    [[unroll]] for (uint c = 0u; c < NC; ++c) cb_safe[c] = min(cbase + c * TN, npad16 - 16u);
    float sums[32]; [[unroll]] for (uint i = 0u; i < 32u; ++i) sums[i] = 0.0;
    if (tid < BN) buf_db[0][tid] = bscale.bs[p.boff + min(col_base + tid, p.N - 1u) * nb_k];
    load_q45_raw(0u, gm_base, 0u, 0u, tid, nb_k);
    barrier();
    for (uint ib_k = 0u; ib_k < nb_k; ++ib_k) {
        uint cur = ib_k & 1u, nxt = cur ^ 1u;
        load_q45_raw(1u, gm_base, ib_k, 2u, tid, nb_k);
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[NR];
            [[unroll]] for (uint r = 0u; r < NR; ++r) coopMatLoad(ca[r], buf_a[0], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[NC];
            [[unroll]] for (uint c = 0u; c < NC; ++c) coopMatLoad(cb[c], bpk.b128, ((ib_k*8u+ss)*npad16 + cb_safe[c])*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint c = 0u; c < NC; ++c) {
                float db = buf_db[cur][wc*WN + c*TN + lane];
                float sb = bscale.bs[sboff + (ib_k*8u+ss)*npad16 + cb_safe[c] + lane];
                [[unroll]] for (uint r = 0u; r < NR; ++r) {
                    coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> ci = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
                    ci = coopMatMulAdd(ca[r], cb[c], ci);
                    uint ti = r*NC+c;
                    [[unroll]] for (uint e = 0u; e < 8u; ++e) {
                        uint rr = wr*WM + r*TM + e;
                        sums[ti*8u+e] = fma(fma(float(ci[e]), buf_dr[0][ss][rr], sb * buf_mr[0][ss][rr]), db, sums[ti*8u+e]);
                    }
                }
            }
        }
        barrier();
        if (ib_k + 1u < nb_k) {
            if (tid < BN) buf_db[nxt][tid] = bscale.bs[p.boff + min(col_base + tid, p.N - 1u) * nb_k + ib_k + 1u];
            load_q45_raw(0u, gm_base, ib_k + 1u, 0u, tid, nb_k);
        }
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[NR];
            [[unroll]] for (uint r = 0u; r < NR; ++r) coopMatLoad(ca[r], buf_a[1], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[NC];
            [[unroll]] for (uint c = 0u; c < NC; ++c) coopMatLoad(cb[c], bpk.b128, ((ib_k*8u+4u+ss)*npad16 + cb_safe[c])*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint c = 0u; c < NC; ++c) {
                float db = buf_db[cur][wc*WN + c*TN + lane];
                float sb = bscale.bs[sboff + (ib_k*8u+4u+ss)*npad16 + cb_safe[c] + lane];
                [[unroll]] for (uint r = 0u; r < NR; ++r) {
                    coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> ci = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
                    ci = coopMatMulAdd(ca[r], cb[c], ci);
                    uint ti = r*NC+c;
                    [[unroll]] for (uint e = 0u; e < 8u; ++e) {
                        uint rr = wr*WM + r*TM + e;
                        sums[ti*8u+e] = fma(fma(float(ci[e]), buf_dr[1][ss][rr], sb * buf_mr[1][ss][rr]), db, sums[ti*8u+e]);
                    }
                }
            }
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
    emit(out, "spv_v43b_q4k_sumb_r2c2",       comp(q45k_sumb, "v43b_q4k_sumb_r2c2",       {{"IS_Q5","0"},{"SIG_F16","0"},{"WR","4"},{"WC","16"},{"NR","2"},{"NC","2"}}));
    emit(out, "spv_v43b_q5k_sumb_r2c2",       comp(q45k_sumb, "v43b_q5k_sumb_r2c2",       {{"IS_Q5","1"},{"SIG_F16","0"},{"WR","4"},{"WC","16"},{"NR","2"},{"NC","2"}}));
    emit(out, "spv_v43b_q4k_g_sig_sumb_r2c2", comp(q45k_sumb, "v43b_q4k_g_sig_sumb_r2c2", {{"IS_Q5","0"},{"SIG_F16","1"},{"WR","4"},{"WC","16"},{"NR","2"},{"NC","2"}}));
    emit(out, "spv_v43b_q5k_g_sig_sumb_r2c2", comp(q45k_sumb, "v43b_q5k_g_sig_sumb_r2c2", {{"IS_Q5","1"},{"SIG_F16","1"},{"WR","4"},{"WC","16"},{"NR","2"},{"NC","2"}}));
    emit(out, "spv_v43b_q4k_sumb_r4c1",       comp(q45k_sumb, "v43b_q4k_sumb_r4c1",       {{"IS_Q5","0"},{"SIG_F16","0"},{"WR","2"},{"WC","32"},{"NR","4"},{"NC","1"}}));
    emit(out, "spv_v43b_q5k_sumb_r4c1",       comp(q45k_sumb, "v43b_q5k_sumb_r4c1",       {{"IS_Q5","1"},{"SIG_F16","0"},{"WR","2"},{"WC","32"},{"NR","4"},{"NC","1"}}));
    emit(out, "spv_v43b_q4k_g_sig_sumb_r4c1", comp(q45k_sumb, "v43b_q4k_g_sig_sumb_r4c1", {{"IS_Q5","0"},{"SIG_F16","1"},{"WR","2"},{"WC","32"},{"NR","4"},{"NC","1"}}));
    emit(out, "spv_v43b_q5k_g_sig_sumb_r4c1", comp(q45k_sumb, "v43b_q5k_g_sig_sumb_r4c1", {{"IS_Q5","1"},{"SIG_F16","1"},{"WR","2"},{"WC","32"},{"NR","4"},{"NC","1"}}));

    std::fclose(out);
    std::printf("Wrote v43b_spv.h\n");
    return 0;
}
