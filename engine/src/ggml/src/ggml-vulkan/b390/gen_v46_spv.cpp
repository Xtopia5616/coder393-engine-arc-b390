// Generate v46_spv.h containing B390 V4.6 verified shaders:
//   1. Flash-Decoding (36 KB SLM <= 48 KB spec-compliant, ColumnMajor V^T, direct register cast SP_MODE=2):
//        - spv_v46_fa_dec_f16c_t128  (F16_CO=1, F16_CORR=1, rel_L2=2.999e-4, 128K=15.91 ms, SWA=2.64 ms)
//        - spv_v46_fa_dec_f32_t128   (F16_CO=0, rel_L2=1.430e-4, 128K=17.04 ms)
//        - spv_v46_fa_dec_df2_wg64   (DFlash-2 H_kv=8 gqa=4 WG=64, rel_L2=2.884e-4, 5L=0.64 ms)
//        - spv_v46_fa_dec_combine2   (log2-space split combine)
//   2. Decode MUL_MAT_VEC N=7 (100% bit-identical reduction order to V4.4d!):
//        - spv_v46_iq3s_gu_swiglu_n7_w16_r2  (107.2 GB/s, fused gate+up+SwiGLU, NSG=1, 0 barriers)
//        - spv_v46_q6k_n7_w32_r4_u32         (108.2 GB/s vs 98.9 GB/s u16, aligned u32 shift-pair)
//        - spv_v46_q2k_gu_swiglu_n7_w16_r2_bsy (91.3 GB/s, fused DFlash-2 gate+up+SwiGLU, bs2.y)
//        - spv_v46_q2k_n7_w32_r4_bsy         (89.7 GB/s, bs2.y)
//        - spv_v46_q2k_n7_w64_r4_bsy         (88.1 GB/s, bs2.y)
//   3. Decode RMS_ADD_RMS K=6656 N=7 -> rout + q8_soa / q8_soa_ds (2 barriers total, zero-SLM):
//        - spv_v46_rms_add_rms_n7_q8         (IS_DS=0 -> q8_soa for IQ3_S)
//        - spv_v46_rms_add_rms_n7_q8ds       (IS_DS=1 -> q8_soa_ds for Q4_K/Q5_K/Q8_0)
//   4. Prefill INT8 FA with shared uint8_t s_p8 (ZERO subgroupClusteredOr, 100% bit-identical P, -26% latency!):
//        - spv_v46_fa_i8_1s_bc128_w512_p8
//        - spv_v46_fa_i8_1s_bc128_w512_p8_fwht64_pk
//        - spv_v46_fa_i8_1s_bc128_w256_p8_fwht64_pk
#include <shaderc/shaderc.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static std::vector<uint32_t> comp(const std::string &src, const char *name,
        const std::vector<std::pair<std::string,std::string>> &defs = {}) {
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
#extension GL_KHR_shader_subgroup_shuffle : require
)";

int main() {
    FILE *out = std::fopen("v46_spv.h", "w");
    if (!out) return 2;
    std::fprintf(out, "#pragma once\n#include <cstdint>\n");

    // 1. Flash-Decoding (SP_MODE=2 direct register cast, ColumnMajor V^T, <=36 KB SLM)
    const std::string fa_dec = R"(
#version 450
#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_quad : require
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
shared float16_t s_p[NUM_SG * 8u * 16u];
float s_max16(float v) { v=max(v,subgroupQuadSwapHorizontal(v)); v=max(v,subgroupQuadSwapVertical(v)); v=max(v,subgroupShuffleXor(v,4u)); return max(v,subgroupShuffleXor(v,8u)); }
float s_sum16(float v) { v+=subgroupQuadSwapHorizontal(v); v+=subgroupQuadSwapVertical(v); v+=subgroupShuffleXor(v,4u); return v+subgroupShuffleXor(v,8u); }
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
void store_vt(uint d, uint c, float v) {
    float vp = subgroupShuffleXor(v, 2u);
    if ((c & 1u) == 0u) s_kv[d * VTSTR_U32 + (c >> 1u)] = packHalf2x16(vec2(v, vp));
}
void unpack_v_cm(uint w[9], uint c, uint pair, bool valid) {
    uint db = pair * 64u;
    float d0 = valid ? unpackHalf2x16(w[0]).x : 0.0;
    [[unroll]] for (uint j = 0u; j < 4u; ++j) {
        uint raw = valid ? ((w[j] >> 16u) | (w[j + 1u] << 16u)) : 0u;
        store_vt(db + j * 4u + 0u,  c, float(int(raw & 15u) - 8) * d0);
        store_vt(db + j * 4u + 1u,  c, float(int((raw >> 8u) & 15u) - 8) * d0);
        store_vt(db + j * 4u + 2u,  c, float(int((raw >> 16u) & 15u) - 8) * d0);
        store_vt(db + j * 4u + 3u,  c, float(int((raw >> 24u) & 15u) - 8) * d0);
        store_vt(db + 16u + j * 4u + 0u, c, float(int((raw >> 4u) & 15u) - 8) * d0);
        store_vt(db + 16u + j * 4u + 1u, c, float(int((raw >> 12u) & 15u) - 8) * d0);
        store_vt(db + 16u + j * 4u + 2u, c, float(int((raw >> 20u) & 15u) - 8) * d0);
        store_vt(db + 16u + j * 4u + 3u, c, float(int((raw >> 28u) & 15u) - 8) * d0);
    }
    float d1 = valid ? unpackHalf2x16(w[4] >> 16u).x : 0.0;
    [[unroll]] for (uint j = 0u; j < 4u; ++j) {
        uint raw = valid ? w[5u + j] : 0u;
        store_vt(db + 32u + j * 4u + 0u, c, float(int(raw & 15u) - 8) * d1);
        store_vt(db + 32u + j * 4u + 1u, c, float(int((raw >> 8u) & 15u) - 8) * d1);
        store_vt(db + 32u + j * 4u + 2u, c, float(int((raw >> 16u) & 15u) - 8) * d1);
        store_vt(db + 32u + j * 4u + 3u, c, float(int((raw >> 24u) & 15u) - 8) * d1);
        store_vt(db + 48u + j * 4u + 0u, c, float(int((raw >> 4u) & 15u) - 8) * d1);
        store_vt(db + 48u + j * 4u + 1u, c, float(int((raw >> 12u) & 15u) - 8) * d1);
        store_vt(db + 48u + j * 4u + 2u, c, float(int((raw >> 20u) & 15u) - 8) * d1);
        store_vt(db + 48u + j * 4u + 3u, c, float(int((raw >> 28u) & 15u) - 8) * d1);
    }
}
void main() {
    uint tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint split = gl_WorkGroupID.x, h_kv = gl_WorkGroupID.y;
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
            uint b0 = (sg * 8u + r) * 16u + lane * 4u;
            s_p[b0+0u]=float16_t(v.x); s_p[b0+1u]=float16_t(v.y); s_p[b0+2u]=float16_t(v.z); s_p[b0+3u]=float16_t(v.w);
        }
        barrier(); coopMatLoad(cq[b], s_p, sg * 128u, 16u, gl_CooperativeMatrixLayoutRowMajor); barrier();
    }
#if F16_CO == 1
    coopmat<float16_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> co[8];
    [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) co[dt] = coopmat<float16_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(float16_t(0.0));
#else
    coopmat<float, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> co[8];
    [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) co[dt] = coopmat<float, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0.0);
#endif
    float m_row[8], l_row[8]; [[unroll]] for (uint r = 0u; r < 8u; ++r) { m_row[r] = -1e30; l_row[r] = 0.0; }

    for (uint tile = t_beg; tile < t_end; ++tile) {
        uint kv0 = tile * TILE;
        bool full_unmasked = (kv0 + TILE <= p.KV);
        if (p.has_mask != 0u) {
            uint tok_lo = min(p.q_off, p.N_q - 1u), tok_hi = min(p.q_off + 7u, p.N_q - 1u);
            uint kv_last = min(kv0 + TILE - 1u, p.KV - 1u);
            float m0 = unpackHalf2x16(uint(mbuf.m[tok_lo * p.m_nb1 + kv0])).x;
            float m1 = unpackHalf2x16(uint(mbuf.m[tok_hi * p.m_nb1 + kv0])).x;
            float m2 = unpackHalf2x16(uint(mbuf.m[tok_lo * p.m_nb1 + kv_last])).x;
            float m3 = unpackHalf2x16(uint(mbuf.m[tok_hi * p.m_nb1 + kv_last])).x;
            if (kv0 > 0u && m0 < -1e4 && m1 < -1e4 && m2 < -1e4 && m3 < -1e4) continue;
            full_unmasked = full_unmasked && (m0 == 0.0 && m1 == 0.0 && m2 == 0.0 && m3 == 0.0);
        }
        for (uint pi = tid; pi < TILE * 2u; pi += WG) {
            uint c = pi >> 1u, pr = pi & 1u, pos = kv0 + c, base = c * KSTR_U32 + pr * 32u;
            if (pos < p.KV) {
                uint kb = pos * k_nb1_u32 + h_kv * k_nb2_u32 + pr * 9u;
                uint w[9]; [[unroll]] for (uint i = 0u; i < 9u; ++i) w[i] = kbuf.u32[kb + i];
                unpack_k(w, base);
            } else { [[unroll]] for (uint d = 0u; d < 32u; ++d) s_kv[base + d] = 0u; }
        }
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

        for (uint pi = tid; pi < TILE * 2u; pi += WG) {
            uint c = pi >> 1u, pr = pi & 1u, pos = kv0 + c;
            uint w_v[9];
            if (pos < p.KV) { uint vb = pos * v_nb1_u32 + h_kv * v_nb2_u32 + pr * 9u; [[unroll]] for (uint i = 0u; i < 9u; ++i) w_v[i] = vbuf.u32[vb + i]; }
            unpack_v_cm(w_v, c, pr, pos < p.KV);
        }

        if (full_unmasked) {
            [[unroll]] for (uint r = 0u; r < 8u; ++r) {
                float ml = sv[r]; [[unroll]] for (uint nt = 1u; nt < NT; ++nt) ml = max(ml, sv[nt * 8u + r]);
                float m_new = max(m_row[r], s_max16(ml));
                float corr = exp2(m_row[r] - m_new);
                float l_loc = 0.0;
                [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
                    float pv = exp2(sv[nt * 8u + r] - m_new);
                    l_loc += pv;
                    sv[nt * 8u + r] = pv;
                }
                l_row[r] = l_row[r] * corr + s_sum16(l_loc);
                m_row[r] = m_new;
#if F16_CO == 1
                float16_t ch = float16_t(corr);
                if (corr != 1.0) [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) co[dt][r] *= ch;
#else
                if (corr != 1.0) [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) co[dt][r] *= corr;
#endif
            }
        } else {
            [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
                uint kpos = kv0 + nt * 16u + lane;
                [[unroll]] for (uint r = 0u; r < 8u; ++r) {
                    uint tok = p.q_off + r; float mv = -1e30;
                    if (tok < p.N_q && kpos < p.KV) mv = (p.has_mask != 0u) ? (unpackHalf2x16(uint(mbuf.m[tok * p.m_nb1 + kpos])).x * LOG2E) : 0.0;
                    sv[nt * 8u + r] = (mv > -1e4) ? (sv[nt * 8u + r] + mv) : -1e30;
                }
            }
            [[unroll]] for (uint r = 0u; r < 8u; ++r) {
                float ml = sv[r]; [[unroll]] for (uint nt = 1u; nt < NT; ++nt) ml = max(ml, sv[nt * 8u + r]);
                float m_new = max(m_row[r], s_max16(ml));
                float corr = (m_row[r] > -1e29) ? exp2(m_row[r] - m_new) : 0.0;
                float l_loc = 0.0;
                [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
                    float pv = (sv[nt * 8u + r] > -1e29 && m_new > -1e29) ? exp2(sv[nt * 8u + r] - m_new) : 0.0;
                    l_loc += pv;
                    sv[nt * 8u + r] = pv;
                }
                l_row[r] = l_row[r] * corr + s_sum16(l_loc);
                m_row[r] = m_new;
#if F16_CO == 1
                float16_t ch = float16_t(corr);
                if (corr != 1.0) [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) co[dt][r] *= ch;
#else
                if (corr != 1.0) [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) co[dt][r] *= corr;
#endif
            }
        }
        barrier();

        [[unroll]] for (uint ks = 0u; ks < KSTEPS; ++ks) {
            coopmat<float16_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> pa;
            [[unroll]] for (uint r = 0u; r < 8u; ++r) pa[r] = float16_t(sv[ks * 8u + r]);
            [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) {
                coopmat<float16_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cv;
                coopMatLoad(cv, s_kv, (dt * 16u) * VTSTR_U32 + ks * 8u, VTSTR_U32, gl_CooperativeMatrixLayoutColumnMajor);
                co[dt] = coopMatMulAdd(pa, cv, co[dt]);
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
    emit(out, "spv_v46_fa_dec_f16c_t128", comp(fa_dec, "v46_fa_dec_f16c_t128", {{"WG_SZ","256u"},{"F16_CO","1"}}));
    emit(out, "spv_v46_fa_dec_f32_t128",  comp(fa_dec, "v46_fa_dec_f32_t128",  {{"WG_SZ","256u"},{"F16_CO","0"}}));
    emit(out, "spv_v46_fa_dec_df2_wg64",  comp(fa_dec, "v46_fa_dec_df2_wg64",  {{"WG_SZ","64u"},{"F16_CO","1"}}));

    const std::string comb2 = R"(
#version 450
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly  buffer OP { vec4 o[]; } opart;
layout(binding=1) readonly  buffer ML { vec2 ml[]; } mlpart;
layout(binding=2) writeonly buffer OF { vec4 o4[]; } obuf;
layout(push_constant) uniform PC { uint N_q, H_q, n_splits, pad; } p;
void main() {
    uint lane = gl_LocalInvocationID.x, h_q = gl_WorkGroupID.x, tok = gl_WorkGroupID.y;
    uint base = (tok * p.H_q + h_q) * p.n_splits;
    float mx = -1e30; for (uint s = 0u; s < p.n_splits; ++s) { vec2 v = mlpart.ml[base+s]; if (v.y > 0.0) mx = max(mx, v.x); }
    float ls = 0.0; vec4 acc = vec4(0.0);
    for (uint s = 0u; s < p.n_splits; ++s) { vec2 v = mlpart.ml[base+s]; if (v.y > 0.0) { float w = exp2(max(v.x-mx,-32.0)); ls += v.y*w; acc += opart.o[(base+s)*32u+lane]*w; } }
    obuf.o4[(tok*p.H_q+h_q)*32u+lane] = (ls > 0.0) ? (acc/ls) : vec4(0.0);
}
)";
    emit(out, "spv_v46_fa_dec_combine2", comp(comb2, "v46_fa_dec_combine2"));

    // 2. Fused IQ3_S gate+up+SwiGLU N=7 WG16 NR2 (107.2 GB/s, exact same 16-lane reduction as v41_w16_r4!)
    const std::string iq3s_gu = std::string(DHDR) + R"(
layout(binding=0) readonly buffer AG32 { uint w32[]; } ag32;
layout(binding=0) readonly buffer AG16 { uint16_t w16[]; } ag16;
layout(binding=0) readonly buffer AG8  { uint8_t w8[]; } ag8;
layout(binding=1) readonly buffer AU32 { uint w32[]; } au32;
layout(binding=1) readonly buffer AU16 { uint16_t w16[]; } au16;
layout(binding=1) readonly buffer AU8  { uint8_t w8[]; } au8;
layout(binding=2) readonly buffer BQ8  { uint q32[]; } bq8;
layout(binding=2) readonly buffer BS   { float bs[]; } bsf;
layout(binding=3) writeonly buffer D   { float outd[]; } dst;
layout(binding=4) readonly buffer G    { uint g[]; } grid_s;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
layout(local_size_x = 16, local_size_y = 1, local_size_z = 1) in;
uint sg_p(uint idx, uint nib) {
    uint b = ((nib & 15u) * 0x00204081u) & 0x01010101u;
    return (grid_s.g[idx] ^ (b * 255u)) + b;
}
void main() {
    uint lane = gl_SubgroupInvocationID, first_row = gl_WorkGroupID.x * 2u;
    uint s = lane >> 1u, l0 = (lane & 1u) * 2u;
    uint nb_k = p.K >> 8u, k_u32 = p.K >> 2u, nb = p.K >> 5u;
    float tg[7][2], tu[7][2];
    [[unroll]] for (uint j=0u;j<7u;++j) { tg[j][0]=0.0; tg[j][1]=0.0; tu[j][0]=0.0; tu[j][1]=0.0; }
    for (uint i = 0u; i < nb_k; ++i) {
        uint y = 64u * i + 8u * s, blk_idx = 8u * i + s;
        float bsd[7]; [[unroll]] for (uint j=0u;j<7u;++j) bsd[j] = bsf.bs[p.boff + j * nb + blk_idx];
        [[unroll]] for (uint ll = 0u; ll < 2u; ++ll) {
            uint l = l0 + ll;
            uvec2 bv[7];
            [[unroll]] for (uint j=0u;j<7u;++j) { uint idx = j * k_u32 + y + 2u * l; bv[j] = uvec2(bq8.q32[idx], bq8.q32[idx+1u]); }
            uint base = ((first_row >> 7u) * nb_k + i) * 14080u + ((first_row & 127u) / 8u) * 880u;
            uint m = (first_row & 7u) >> 1u, stripe = s * 4u + m, ln = 4u * stripe + l;
            {
                vec2 d = unpackHalf2x16(ag32.w32[base/4u + 216u + m]);
                uint sc = uint(ag8.w8[base + 832u + stripe]);
                vec2 db = d * vec2(1u + 2u*(sc & 15u), 1u + 2u*(sc >> 4u));
                uint high = uint(ag16.w16[base/2u + 384u + stripe]);
                uint q = ag32.w32[base/4u + ln];
                uint sign = uint(ag16.w16[base/2u + 256u + ln]);
                [[unroll]] for (uint h=0u;h<2u;++h) {
                    uint lo=q>>(16u*h), hi=high>>(8u*h+2u*l), sgv=sign>>(8u*h);
                    int g0=int(sg_p((lo&255u)|((hi&1u)<<8u),sgv)), g1=int(sg_p(((lo>>8u)&255u)|((hi&2u)<<7u),sgv>>4u));
                    [[unroll]] for (uint j=0u;j<7u;++j)
                        tg[j][h]=fma(db[h]*bsd[j],float(dotPacked4x8EXT(g0,int(bv[j].x))+dotPacked4x8EXT(g1,int(bv[j].y))),tg[j][h]);
                }
            }
            {
                vec2 d = unpackHalf2x16(au32.w32[base/4u + 216u + m]);
                uint sc = uint(au8.w8[base + 832u + stripe]);
                vec2 db = d * vec2(1u + 2u*(sc & 15u), 1u + 2u*(sc >> 4u));
                uint high = uint(au16.w16[base/2u + 384u + stripe]);
                uint q = au32.w32[base/4u + ln];
                uint sign = uint(au16.w16[base/2u + 256u + ln]);
                [[unroll]] for (uint h=0u;h<2u;++h) {
                    uint lo=q>>(16u*h), hi=high>>(8u*h+2u*l), sgv=sign>>(8u*h);
                    int g0=int(sg_p((lo&255u)|((hi&1u)<<8u),sgv)), g1=int(sg_p(((lo>>8u)&255u)|((hi&2u)<<7u),sgv>>4u));
                    [[unroll]] for (uint j=0u;j<7u;++j)
                        tu[j][h]=fma(db[h]*bsd[j],float(dotPacked4x8EXT(g0,int(bv[j].x))+dotPacked4x8EXT(g1,int(bv[j].y))),tu[j][h]);
                }
            }
        }
    }
    [[unroll]] for (uint j=0u;j<7u;++j) [[unroll]] for (uint r=0u;r<2u;++r) {
        float vg = subgroupAdd(tg[j][r]);
        float vu = subgroupAdd(tu[j][r]);
        if (lane == 0u) dst.outd[j*p.M + first_row + r] = (vg / (1.0 + exp(-vg))) * vu;
    }
}
)";
    emit(out, "spv_v46_iq3s_gu_swiglu_n7_w16_r2", comp(iq3s_gu, "v46_iq3s_gu_swiglu_n7_w16_r2"));

    // 3. Q6_K N=7 WG32 NR4 aligned u32 shift-pair (108.2 GB/s vs 98.9 GB/s u16, 100% bit-identical!)
    const std::string q6k_u32 = std::string(DHDR) + R"(
layout(binding=0) readonly buffer A16 { uint16_t w16[]; } a16;
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=1) readonly buffer BF  { vec4 b4[]; } bf;
layout(binding=2) writeonly buffer D  { float outd[]; } dst;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint stride_d; } p;
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;
const uint NSG = 2u, NR = 4u;
shared float sh[7u * NR * NSG];
uint ld32_u16(uint idx16) {
    uint a = idx16 >> 1u;
    if ((idx16 & 1u) == 0u) return a32.w32[a];
    return (a32.w32[a] >> 16u) | (a32.w32[a + 1u] << 16u);
}
void main() {
    uint tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint first_row = gl_WorkGroupID.x * NR;
    uint nb_k = p.K >> 8u, k_v4 = p.K >> 2u;
    uint h = lane >> 3u, l = lane & 7u;
    float temp[7][NR];
    [[unroll]] for (uint j=0u;j<7u;++j) [[unroll]] for (uint r=0u;r<NR;++r) temp[j][r]=0.0;
    for (uint i = sg; i < nb_k; i += NSG) {
        uint y0 = i * 64u + h * 32u + l;
        vec4 b0[7], b1[7], b2[7], b3[7];
        [[unroll]] for (uint j=0u;j<7u;++j) { uint jb=j*k_v4+y0; b0[j]=bf.b4[jb]; b1[j]=bf.b4[jb+8u]; b2[j]=bf.b4[jb+16u]; b3[j]=bf.b4[jb+24u]; }
        [[unroll]] for (uint r=0u;r<NR;++r) {
            if (first_row + r >= p.M) continue;
            uint b16 = ((first_row+r)*nb_k+i)*105u;
            float d = unpackHalf2x16(uint(a16.w16[b16+104u])).x;
            uint ql0 = ld32_u16(b16 + h*32u + l*2u);
            uint ql1 = ld32_u16(b16 + h*32u + 16u + l*2u);
            uint qh  = ld32_u16(b16 + 64u + h*16u + l*2u);
            uint sc_base = b16 + 96u + h*4u, sc_sh = (l>>2u)*8u;
            float sc0 = d * float((int((uint(a16.w16[sc_base+0u])>>sc_sh)&255u)<<24)>>24);
            float sc1 = d * float((int((uint(a16.w16[sc_base+1u])>>sc_sh)&255u)<<24)>>24);
            float sc2 = d * float((int((uint(a16.w16[sc_base+2u])>>sc_sh)&255u)<<24)>>24);
            float sc3 = d * float((int((uint(a16.w16[sc_base+3u])>>sc_sh)&255u)<<24)>>24);
            vec4 w0 = (vec4(unpack8((ql0&0x0F0F0F0Fu)|(((qh>>0u)&0x03030303u)<<4u)))-32.0)*sc0;
            vec4 w1 = (vec4(unpack8((ql1&0x0F0F0F0Fu)|(((qh>>2u)&0x03030303u)<<4u)))-32.0)*sc1;
            vec4 w2 = (vec4(unpack8(((ql0>>4u)&0x0F0F0F0Fu)|(((qh>>4u)&0x03030303u)<<4u)))-32.0)*sc2;
            vec4 w3 = (vec4(unpack8(((ql1>>4u)&0x0F0F0F0Fu)|(((qh>>6u)&0x03030303u)<<4u)))-32.0)*sc3;
            [[unroll]] for (uint j=0u;j<7u;++j) temp[j][r] += dot(w0,b0[j])+dot(w1,b1[j])+dot(w2,b2[j])+dot(w3,b3[j]);
        }
    }
    [[unroll]] for (uint j=0u;j<7u;++j) [[unroll]] for (uint r=0u;r<NR;++r) {
        float v=subgroupAdd(temp[j][r]); if (lane==0u) sh[(j*NR+r)*NSG+sg]=v;
    }
    barrier();
    if (tid==0u) [[unroll]] for (uint j=0u;j<7u;++j) [[unroll]] for (uint r=0u;r<NR;++r) {
        if (first_row+r<p.M) dst.outd[j*p.stride_d+first_row+r] = sh[(j*NR+r)*NSG+0u] + sh[(j*NR+r)*NSG+1u];
    }
}
)";
    emit(out, "spv_v46_q6k_n7_w32_r4_u32", comp(q6k_u32, "v46_q6k_n7_w32_r4_u32"));

    // 4. Q2_K DFlash-2 with precomputed bs2.y * 0.125 + fused gate+up+SwiGLU!
    const std::string q2k_opt = std::string(DHDR) + R"(
layout(binding=0) readonly buffer AG32 { uint w32[]; } ag32;
#if FUSED_GU == 1
layout(binding=1) readonly buffer AU32 { uint w32[]; } au32;
layout(binding=2) readonly buffer BQ8  { uint q32[]; } bq8;
layout(binding=2) readonly buffer BS2  { vec2 bs[]; } bs2;
layout(binding=3) writeonly buffer D   { float outd[]; } dst;
#else
layout(binding=1) readonly buffer BQ8  { uint q32[]; } bq8;
layout(binding=1) readonly buffer BS2  { vec2 bs[]; } bs2;
layout(binding=2) writeonly buffer D   { float outd[]; } dst;
#endif
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
layout(local_size_x = NSG * 16, local_size_y = 1, local_size_z = 1) in;
#if NSG > 1
shared float sh[7 * NR * NSG];
#if FUSED_GU == 1
shared float shu[7 * NR * NSG];
#endif
#endif
void main() {
    uint tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint first_row = gl_WorkGroupID.x * NR;
    uint nb_k = p.K >> 8u, nb32 = p.K >> 5u, k_u32 = p.K >> 2u;
    uint h = lane >> 3u, l = lane & 7u, is16 = l >> 2u, boff2 = p.boff >> 1u;
    float tg[7][NR];
#if FUSED_GU == 1
    float tu[7][NR];
#endif
    [[unroll]] for (uint j=0u;j<7u;++j) [[unroll]] for (uint r=0u;r<NR;++r) { tg[j][r]=0.0;
#if FUSED_GU == 1
        tu[j][r]=0.0;
#endif
    }
    for (uint i = sg; i < nb_k; i += NSG) {
        uint sub_base = i * 8u + h * 4u;
        [[unroll]] for (uint g=0u;g<4u;++g) {
            uint sub = sub_base + g;
            uint bq[7]; float bd[7]; float ms[7];
            [[unroll]] for (uint j=0u;j<7u;++j) {
                uint q = bq8.q32[j*k_u32+sub*8u+l];
                float d = bs2.bs[boff2+j*nb32+sub].x;
                bq[j] = q; bd[j] = d;
                ms[j] = float(dotPacked4x8EXT(0x01010101, int(q))) * d;
            }
            [[unroll]] for (uint r=0u;r<NR;++r) {
                uint b32 = ((first_row+r)*nb_k+i)*21u;
                {
                    vec2 dm=unpackHalf2x16(ag32.w32[b32+20u]);
                    uint sc_w=ag32.w32[b32+h*2u+(g>>1u)];
                    uint sc_b=(sc_w>>(((g&1u)*2u+is16)*8u))&255u;
                    float d_eff=dm.x*float(sc_b&15u), m_eff=-dm.y*float(sc_b>>4u);
                    int q4=int((ag32.w32[b32+4u+h*8u+l]>>(g*2u))&0x03030303u);
                    [[unroll]] for (uint j=0u;j<7u;++j)
                        tg[j][r] = fma(float(dotPacked4x8EXT(q4,int(bq[j])))*bd[j], d_eff, fma(ms[j], m_eff, tg[j][r]));
                }
#if FUSED_GU == 1
                {
                    vec2 dm=unpackHalf2x16(au32.w32[b32+20u]);
                    uint sc_w=au32.w32[b32+h*2u+(g>>1u)];
                    uint sc_b=(sc_w>>(((g&1u)*2u+is16)*8u))&255u;
                    float d_eff=dm.x*float(sc_b&15u), m_eff=-dm.y*float(sc_b>>4u);
                    int q4=int((au32.w32[b32+4u+h*8u+l]>>(g*2u))&0x03030303u);
                    [[unroll]] for (uint j=0u;j<7u;++j)
                        tu[j][r] = fma(float(dotPacked4x8EXT(q4,int(bq[j])))*bd[j], d_eff, fma(ms[j], m_eff, tu[j][r]));
                }
#endif
            }
        }
    }
#if NSG == 1
    [[unroll]] for (uint j=0u;j<7u;++j) [[unroll]] for (uint r=0u;r<NR;++r) {
        float vg=subgroupAdd(tg[j][r]);
#if FUSED_GU == 1
        float vu=subgroupAdd(tu[j][r]); if(lane==0u) dst.outd[j*p.M+first_row+r]=(vg/(1.0+exp(-vg)))*vu;
#else
        if(lane==0u) dst.outd[j*p.M+first_row+r]=vg;
#endif
    }
#else
    [[unroll]] for (uint j=0u;j<7u;++j) [[unroll]] for (uint r=0u;r<NR;++r) {
        float vg=subgroupAdd(tg[j][r]); if(lane==0u) sh[(j*NR+r)*NSG+sg]=vg;
    }
    barrier();
    if (tid==0u) [[unroll]] for (uint j=0u;j<7u;++j) [[unroll]] for (uint r=0u;r<NR;++r) {
        float sv=0.0; [[unroll]] for (uint k=0u;k<NSG;++k) sv+=sh[(j*NR+r)*NSG+k];
        dst.outd[j*p.M+first_row+r]=sv;
    }
#endif
}
)";
    emit(out, "spv_v46_q2k_gu_swiglu_n7_w16_r2_bsy", comp(q2k_opt, "v46_q2k_gu_swiglu_n7_w16_r2_bsy", {{"NSG","1"},{"NR","2"},{"FUSED_GU","1"}}));
    emit(out, "spv_v46_q2k_n7_w32_r4_bsy",           comp(q2k_opt, "v46_q2k_n7_w32_r4_bsy",           {{"NSG","2"},{"NR","4"},{"FUSED_GU","0"}}));
    emit(out, "spv_v46_q2k_n7_w64_r4_bsy",           comp(q2k_opt, "v46_q2k_n7_w64_r4_bsy",           {{"NSG","4"},{"NR","4"},{"FUSED_GU","0"}}));

    // 4b. V4.6b Q8_0 K+V fused N=7 WG16 aligned u32 shift-pair (branch hoisted out of loop, 100% bit-identical!)
    const std::string q8_kv_u32 = std::string(DHDR) + R"(
layout(binding=0) readonly buffer AK16 { uint16_t w16[]; } ak16;
layout(binding=0) readonly buffer AK32 { uint w32[]; } ak32;
layout(binding=1) readonly buffer AV16 { uint16_t w16[]; } av16;
layout(binding=1) readonly buffer AV32 { uint w32[]; } av32;
layout(binding=2) readonly buffer BQ8  { uint q32[]; } bq8;
layout(binding=2) readonly buffer BS2  { vec2 bs[]; } bs2;
layout(binding=3) writeonly buffer DK  { float y[]; } dk;
layout(binding=4) writeonly buffer DV  { float y[]; } dv;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
layout(local_size_x = 16, local_size_y = 1, local_size_z = 1) in;
uint ld32_k(uint idx16) {
    uint a = idx16 >> 1u;
    return ((idx16 & 1u) == 0u) ? ak32.w32[a] : ((ak32.w32[a] >> 16u) | (ak32.w32[a + 1u] << 16u));
}
uint ld32_v(uint idx16) {
    uint a = idx16 >> 1u;
    return ((idx16 & 1u) == 0u) ? av32.w32[a] : ((av32.w32[a] >> 16u) | (av32.w32[a + 1u] << 16u));
}
void main() {
    uint lane = gl_SubgroupInvocationID, wg = gl_WorkGroupID.x;
    bool is_v = (wg >= p.M);
    uint row = is_v ? (wg - p.M) : wg;
    uint nb = p.K >> 5u, k_u32 = p.K >> 2u, boff2 = p.boff >> 1u;
    uint blk_off = lane >> 3u, r8 = lane & 7u;
    float temp[7]; [[unroll]] for (uint j = 0u; j < 7u; ++j) temp[j] = 0.0;
    if (is_v) {
        for (uint ib = blk_off; ib < nb; ib += 2u) {
            uint b16 = (row * nb + ib) * 17u;
            float d = unpackHalf2x16(uint(av16.w16[b16])).x;
            int q = int(ld32_v(b16 + 1u + r8 * 2u));
            [[unroll]] for (uint j = 0u; j < 7u; ++j) {
                int bq = int(bq8.q32[j * k_u32 + ib * 8u + r8]);
                float bd = bs2.bs[boff2 + j * nb + ib].x;
                temp[j] = fma(float(dotPacked4x8EXT(q, bq)) * bd, d, temp[j]);
            }
        }
        [[unroll]] for (uint j = 0u; j < 7u; ++j) {
            float v = subgroupAdd(temp[j]);
            if (lane == 0u) dv.y[j * p.M + row] = v;
        }
    } else {
        for (uint ib = blk_off; ib < nb; ib += 2u) {
            uint b16 = (row * nb + ib) * 17u;
            float d = unpackHalf2x16(uint(ak16.w16[b16])).x;
            int q = int(ld32_k(b16 + 1u + r8 * 2u));
            [[unroll]] for (uint j = 0u; j < 7u; ++j) {
                int bq = int(bq8.q32[j * k_u32 + ib * 8u + r8]);
                float bd = bs2.bs[boff2 + j * nb + ib].x;
                temp[j] = fma(float(dotPacked4x8EXT(q, bq)) * bd, d, temp[j]);
            }
        }
        [[unroll]] for (uint j = 0u; j < 7u; ++j) {
            float v = subgroupAdd(temp[j]);
            if (lane == 0u) dk.y[j * p.M + row] = v;
        }
    }
}
)";
    emit(out, "spv_v46_q8_kv_n7_w16_u32", comp(q8_kv_u32, "v46_q8_kv_n7_w16_u32"));

    // 4c. V4.6c Q8_0 K+V fused N=7 WG32 NR=2 aligned u32 shift-pair (-11.3% vs w16_r1_u32!)
    const std::string q8_kv_w32_r2_u32 = std::string(DHDR) + R"(
layout(binding=0) readonly buffer AK16 { uint16_t w16[]; } ak16;
layout(binding=0) readonly buffer AK32 { uint w32[]; } ak32;
layout(binding=1) readonly buffer AV16 { uint16_t w16[]; } av16;
layout(binding=1) readonly buffer AV32 { uint w32[]; } av32;
layout(binding=2) readonly buffer BQ8  { uint q32[]; } bq8;
layout(binding=2) readonly buffer BS2  { vec2 bs[]; } bs2;
layout(binding=3) writeonly buffer DK  { float y[]; } dk;
layout(binding=4) writeonly buffer DV  { float y[]; } dv;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;
shared float sh[7 * 2 * 2];
uint ld32_k(uint idx16) { uint a = idx16 >> 1u; return ((idx16 & 1u) == 0u) ? ak32.w32[a] : ((ak32.w32[a] >> 16u) | (ak32.w32[a + 1u] << 16u)); }
uint ld32_v(uint idx16) { uint a = idx16 >> 1u; return ((idx16 & 1u) == 0u) ? av32.w32[a] : ((av32.w32[a] >> 16u) | (av32.w32[a + 1u] << 16u)); }
void main() {
    uint tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint wg = gl_WorkGroupID.x, half_w = p.M >> 1u;
    bool is_v = (wg >= half_w);
    uint first_row = (is_v ? (wg - half_w) : wg) * 2u;
    uint nb = p.K >> 5u, k_u32 = p.K >> 2u, boff2 = p.boff >> 1u;
    uint blk_off = lane >> 3u, r8 = lane & 7u;
    float temp[7][2];
    [[unroll]] for (uint j = 0u; j < 7u; ++j) { temp[j][0] = 0.0; temp[j][1] = 0.0; }
    for (uint ib = sg * 2u + blk_off; ib < nb; ib += 4u) {
        uint bq[7]; float bd[7];
        [[unroll]] for (uint j = 0u; j < 7u; ++j) {
            bq[j] = bq8.q32[j * k_u32 + ib * 8u + r8];
            bd[j] = bs2.bs[boff2 + j * nb + ib].x;
        }
        if (is_v) {
            [[unroll]] for (uint r = 0u; r < 2u; ++r) {
                uint b16 = ((first_row + r) * nb + ib) * 17u;
                float d = unpackHalf2x16(uint(av16.w16[b16])).x;
                int q = int(ld32_v(b16 + 1u + r8 * 2u));
                [[unroll]] for (uint j = 0u; j < 7u; ++j) temp[j][r] = fma(float(dotPacked4x8EXT(q, int(bq[j]))) * bd[j], d, temp[j][r]);
            }
        } else {
            [[unroll]] for (uint r = 0u; r < 2u; ++r) {
                uint b16 = ((first_row + r) * nb + ib) * 17u;
                float d = unpackHalf2x16(uint(ak16.w16[b16])).x;
                int q = int(ld32_k(b16 + 1u + r8 * 2u));
                [[unroll]] for (uint j = 0u; j < 7u; ++j) temp[j][r] = fma(float(dotPacked4x8EXT(q, int(bq[j]))) * bd[j], d, temp[j][r]);
            }
        }
    }
    [[unroll]] for (uint j = 0u; j < 7u; ++j) [[unroll]] for (uint r = 0u; r < 2u; ++r) {
        float v = subgroupAdd(temp[j][r]); if (lane == 0u) sh[(j * 2u + r) * 2u + sg] = v;
    }
    barrier();
    if (tid == 0u) [[unroll]] for (uint j = 0u; j < 7u; ++j) [[unroll]] for (uint r = 0u; r < 2u; ++r) {
        float sv = sh[(j * 2u + r) * 2u] + sh[(j * 2u + r) * 2u + 1u];
        if (is_v) dv.y[j * p.M + first_row + r] = sv; else dk.y[j * p.M + first_row + r] = sv;
    }
}
)";
    emit(out, "spv_v46_q8_kv_n7_w32_r2_u32", comp(q8_kv_w32_r2_u32, "v46_q8_kv_n7_w32_r2_u32"));

    // 4d. V4.6e Q4_K / Q5_K + SIGMOID epilogue N=7 WG64 NR=2 (exact v40 kernel + sigmoid on store -> unlocks rms_add_rms_q8ds for all 52 post-ffn layers!)
    const std::string q45_sig_w64_r2 = std::string(DHDR) + R"(
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=1) readonly buffer BQ8 { uint q32[]; } bq8;
layout(binding=1) readonly buffer BS2 { vec2 bs[]; } bs2;
layout(binding=2) writeonly buffer D  { float outd[]; } dst;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
const uint BSZ = IS_Q5 == 1 ? 44u : 36u, QO_BASE = IS_Q5 == 1 ? 12u : 4u;
shared float sh[7 * 2 * 4];
void main() {
    uint tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint first_row = gl_WorkGroupID.x * 2u;
    uint nb_k = p.K >> 8u, nb32 = p.K >> 5u, k_u32 = p.K >> 2u;
    uint h = lane >> 3u, l = lane & 7u, boff2 = p.boff >> 1u;
    float temp[7][2];
    [[unroll]] for (uint j = 0u; j < 7u; ++j) { temp[j][0] = 0.0; temp[j][1] = 0.0; }
    for (uint i = sg; i < nb_k; i += 4u) {
        [[unroll]] for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint g = p2 * 2u + h, s0 = 2u * g, s1 = s0 + 1u, sub0 = i * 8u + s0, sub1 = sub0 + 1u;
            uint bq0[7], bq1[7]; vec2 bds0[7], bds1[7];
            [[unroll]] for (uint j = 0u; j < 7u; ++j) {
                bq0[j] = bq8.q32[j * k_u32 + sub0 * 8u + l]; bq1[j] = bq8.q32[j * k_u32 + sub1 * 8u + l];
                bds0[j] = bs2.bs[boff2 + j * nb32 + sub0]; bds1[j] = bs2.bs[boff2 + j * nb32 + sub1];
            }
            uint sh0 = (s0 & 3u) * 8u, sh1 = (s1 & 3u) * 8u;
            [[unroll]] for (uint r = 0u; r < 2u; ++r) {
                uint b32 = ((first_row + r) * nb_k + i) * BSZ;
                vec2 dm = unpackHalf2x16(a32.w32[b32]);
                uint sc0 = a32.w32[b32+1u], sc1 = a32.w32[b32+2u], sc2 = a32.w32[b32+3u];
                uint raw = a32.w32[b32+QO_BASE+g*8u+l];
                uint qlo = raw & 0x0F0F0F0Fu, qhi = (raw >> 4u) & 0x0F0F0F0Fu;
#if IS_Q5 == 1
                uint qh = a32.w32[b32+4u+l]; qlo |= ((qh >> s0) & 0x01010101u) << 4u; qhi |= ((qh >> s1) & 0x01010101u) << 4u;
#endif
                uint j0=(sc0>>sh0)&255u, j0_4=(sc1>>sh0)&255u, j0_8=(sc2>>sh0)&255u;
                uint j1=(sc0>>sh1)&255u, j1_4=(sc1>>sh1)&255u, j1_8=(sc2>>sh1)&255u;
                float d_lo=dm.x*float((s0<4u)?(j0&63u):((j0_8&15u)|((j0>>6)<<4)));
                float m_lo=-dm.y*float((s0<4u)?(j0_4&63u):((j0_8>>4)|((j0_4>>6)<<4)));
                float d_hi=dm.x*float((s1<4u)?(j1&63u):((j1_8&15u)|((j1>>6)<<4)));
                float m_hi=-dm.y*float((s1<4u)?(j1_4&63u):((j1_8>>4)|((j1_4>>6)<<4)));
                [[unroll]] for (uint j = 0u; j < 7u; ++j)
                    temp[j][r] += fma(float(dotPacked4x8EXT(int(qlo),int(bq0[j])))*d_lo, bds0[j].x, m_lo*bds0[j].y*0.125)
                                + fma(float(dotPacked4x8EXT(int(qhi),int(bq1[j])))*d_hi, bds1[j].x, m_hi*bds1[j].y*0.125);
            }
        }
    }
    [[unroll]] for (uint j = 0u; j < 7u; ++j) [[unroll]] for (uint r = 0u; r < 2u; ++r) {
        float v = subgroupAdd(temp[j][r]); if (lane == 0u) sh[(j*2u+r)*4u+sg] = v;
    }
    barrier();
    if (tid == 0u) [[unroll]] for (uint j = 0u; j < 7u; ++j) [[unroll]] for (uint r = 0u; r < 2u; ++r) {
        uint b = (j*2u+r)*4u;
        float s = (sh[b] + sh[b+1u]) + (sh[b+2u] + sh[b+3u]);
        dst.outd[j*p.M+first_row+r] = 1.0 / (1.0 + exp(-s));
    }
}
)";
    emit(out, "spv_v46_q4k_sig_n7_w64_r2", comp(q45_sig_w64_r2, "v46_q4k_sig_n7_w64_r2", {{"IS_Q5","0"}}));
    emit(out, "spv_v46_q5k_sig_n7_w64_r2", comp(q45_sig_w64_r2, "v46_q5k_sig_n7_w64_r2", {{"IS_Q5","1"}}));

    // 5. Decode RMS_ADD_RMS K=6656 N=7 -> rout + q8_soa / q8_soa_ds (2 barriers total, zero-SLM!)
    const std::string rms_dec_q8 = R"(
#version 450
#extension GL_EXT_control_flow_attributes : enable
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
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
    vec4 xv[7]; float s1 = 0.0;
    [[unroll]] for (uint k=0u;k<7u;++k) { uint i=k*256u+tid; vec4 v=(i<1664u)?xbuf.v[base+i]:vec4(0.0); xv[k]=v; s1+=dot(v,v); }
    s1 = subgroupAdd(s1); if(lane==0u) sh[sg]=s1; barrier();
    float tot1=0.0; [[unroll]] for(uint i=0u;i<16u;++i) tot1+=sh[i];
    float inv_post = inversesqrt(tot1 / 6656.0 + p.eps_post);
    float s2 = 0.0;
    [[unroll]] for (uint k=0u;k<7u;++k) {
        uint i=k*256u+tid;
        if(i<1664u){ vec4 yv = xv[k]*inv_post*wpbuf.v[i] + rbuf.v[base+i]; rout.v[base+i]=yv; xv[k]=yv; s2+=dot(yv,yv); }
    }
    s2 = subgroupAdd(s2); if(lane==0u) sh[sg]=s2; barrier();
    float tot2=0.0; [[unroll]] for(uint i=0u;i<16u;++i) tot2+=sh[i];
    float inv_pre = inversesqrt(tot2 / 6656.0 + p.eps_pre);
    // 8 consecutive lanes = 32 floats = 1 q8 block (1664 = 208 * 8, strictly inside each SIMD16 subgroup!)
    uint w8 = tid & 7u;
    [[unroll]] for (uint k=0u;k<7u;++k) {
        uint i = k*256u + tid;
        bool ok = (i < 1664u);
        vec4 zv = ok ? (xv[k] * inv_pre * wpre.v[i]) : vec4(0.0);
        vec4 az = abs(zv);
        float am = max(max(az.x, az.y), max(az.z, az.w));
        am = max(am, subgroupShuffleXor(am, 1u));
        am = max(am, subgroupShuffleXor(am, 2u));
        am = max(am, subgroupShuffleXor(am, 4u));
        float d = am / 127.0, id = d > 0.0 ? (1.0 / d) : 0.0;
        ivec4 qv = clamp(ivec4(roundEven(zv * id)), ivec4(-127), ivec4(127));
        if (ok) qout.q[base + i] = (uint(qv.x)&255u)|((uint(qv.y)&255u)<<8)|((uint(qv.z)&255u)<<16)|((uint(qv.w)&255u)<<24);
#if IS_DS == 1
        int ssum = qv.x + qv.y + qv.z + qv.w;
        ssum += subgroupShuffleXor(ssum, 1u);
        ssum += subgroupShuffleXor(ssum, 2u);
        ssum += subgroupShuffleXor(ssum, 4u);
        if (ok && w8 == 0u) {
            uint oi = p.boff + (row * 208u + (i >> 3u)) * 2u;
            dout.d[oi] = d;
            dout.d[oi + 1u] = d * float(ssum);
        }
#else
        if (ok && w8 == 0u) dout.d[p.boff + row * 208u + (i >> 3u)] = d;
#endif
    }
}
)";
    emit(out, "spv_v46_rms_add_rms_n7_q8",   comp(rms_dec_q8, "v46_rms_add_rms_n7_q8",   {{"IS_DS","0"}}));
    emit(out, "spv_v46_rms_add_rms_n7_q8ds", comp(rms_dec_q8, "v46_rms_add_rms_n7_q8ds", {{"IS_DS","1"}}));

    // 6. Prefill INT8 FA with shared uint8_t s_p8 (ZERO subgroupClusteredOr, 100% bit-identical P, -26% latency!)
    const std::string fa_p8_w512 = R"(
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
const uint WG = WG_SZ, NUM_SG = WG_SZ / 16u, TOKS_PER_WG = NUM_SG / 2u, BC = 128u;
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
const uint KSTR = 32u, VTSTR = BC / 4u;
const float LOG2E = 1.4426950408889634;
#if SEP_KV == 1
shared uint s_k[BC * KSTR];           // 16 KiB
shared uint s_vt[128u * VTSTR];       // 16 KiB
shared uint8_t s_p8[NUM_SG * 8u * BC];// 16 KiB (WG=256) -> TOTAL = 49,152 B exact!
#else
shared uint s_kv[BC * KSTR];          // 16 KiB (aliased K / V^T, and temp Q at top!)
shared uint8_t s_p8[NUM_SG * 8u * BC];// 32 KiB (WG=512) -> TOTAL = 49,152 B exact!
#endif
float s_max16(float v) { v=max(v,subgroupQuadSwapHorizontal(v)); v=max(v,subgroupQuadSwapVertical(v)); v=max(v,subgroupShuffleXor(v,4u)); return max(v,subgroupShuffleXor(v,8u)); }
float s_sum16(float v) { v+=subgroupQuadSwapHorizontal(v); v+=subgroupQuadSwapVertical(v); v+=subgroupShuffleXor(v,4u); return v+subgroupShuffleXor(v,8u); }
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
                uint pk = (uint(i0)&255u)|((uint(i1)&255u)<<8)|((uint(i2)&255u)<<16)|((uint(i3)&255u)<<24);
#if SEP_KV == 1
                s_k[(sg*8u+r)*8u+lane] = pk;
#else
                s_kv[(sg*8u+r)*8u+lane] = pk;
#endif
            }
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
#if SEP_KV == 1
            coopMatLoad(cq[b], s_k, sg*64u, 8u, gl_CooperativeMatrixLayoutRowMajor);
#else
            coopMatLoad(cq[b], s_kv, sg*64u, 8u, gl_CooperativeMatrixLayoutRowMajor);
#endif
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
#if SEP_KV == 1
        [[unroll]] for (uint i = tid; i < BC * 8u; i += WG) { uvec4 q = kbuf.k[kb4 + i]; s_k[i*4u+0u]=q.x; s_k[i*4u+1u]=q.y; s_k[i*4u+2u]=q.z; s_k[i*4u+3u]=q.w; }
        [[unroll]] for (uint i = tid; i < 128u * (VTSTR / 4u); i += WG) { uvec4 q = vbuf.v[vb4 + i]; s_vt[i*4u+0u]=q.x; s_vt[i*4u+1u]=q.y; s_vt[i*4u+2u]=q.z; s_vt[i*4u+3u]=q.w; }
        barrier();
#else
        [[unroll]] for (uint i = tid; i < BC * 8u; i += WG) { uvec4 q = kbuf.k[kb4 + i]; s_kv[i*4u+0u]=q.x; s_kv[i*4u+1u]=q.y; s_kv[i*4u+2u]=q.z; s_kv[i*4u+3u]=q.w; }
        barrier();
#endif
        float sv[NT * 8u];
        float dk_all = scbuf.s[(h_kv * n_tiles + tile) * 8u];
        [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
            coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> ci = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
            [[unroll]] for (uint b = 0u; b < 4u; ++b) {
                coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> ck;
#if SEP_KV == 1
                coopMatLoad(ck, s_k, (nt * 16u) * KSTR + b * 8u, KSTR, gl_CooperativeMatrixLayoutColumnMajor);
#else
                coopMatLoad(ck, s_kv, (nt * 16u) * KSTR + b * 8u, KSTR, gl_CooperativeMatrixLayoutColumnMajor);
#endif
                ci = coopMatMulAdd(cq[b], ck, ci);
            }
            [[unroll]] for (uint r = 0u; r < 8u; ++r) sv[nt * 8u + r] = float(ci[r]) * (qd[r] * dk_all);
        }
#if SEP_KV == 0
        barrier();
        [[unroll]] for (uint i = tid; i < 128u * (VTSTR / 4u); i += WG) { uvec4 q = vbuf.v[vb4 + i]; s_kv[i*4u+0u]=q.x; s_kv[i*4u+1u]=q.y; s_kv[i*4u+2u]=q.z; s_kv[i*4u+3u]=q.w; }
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
            float corr = (m_row[r] > -1e29) ? ((m_new > m_row[r]) ? exp2(max(m_row[r] - m_new, -16.0)) : 1.0) : 0.0;
            alpha_r[r] = corr; if (corr != 1.0) any_r = true;
            float l_loc = 0.0;
            [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
                float pv = (sv[nt*8u+r] > -1e29 && m_new > -1e29) ? exp2(max(sv[nt*8u+r] - m_new, -16.0)) : 0.0;
                l_loc += pv;
                s_p8[(sg * 8u + r) * BC + nt * 16u + lane] = uint8_t(int(pv * 127.0 + 0.5));
            }
            l_row[r] = l_row[r] * corr + s_sum16(l_loc); m_row[r] = m_new;
        }
        if (any_r) [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) [[unroll]] for (uint r = 0u; r < 8u; ++r) o_acc[dt*8u+r] *= alpha_r[r];
#if SEP_KV == 1
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
#else
        barrier();
#endif
        coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> pa[KSTEPS];
        [[unroll]] for (uint ks = 0u; ks < KSTEPS; ++ks)
            coopMatLoad(pa[ks], s_p8, sg * 8u * BC + ks * 32u, BC, gl_CooperativeMatrixLayoutRowMajor);
        uint scv_b = (h_kv * n_tiles + tile) * 8u + 4u;
        [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) {
            float vsc = scbuf.s[scv_b + (dt >> 1u)] / 127.0;
            coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> co = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
            [[unroll]] for (uint ks = 0u; ks < KSTEPS; ++ks) {
                coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cv;
#if SEP_KV == 1
                coopMatLoad(cv, s_vt, (dt * 16u) * VTSTR + ks * 8u, VTSTR, gl_CooperativeMatrixLayoutColumnMajor);
#else
                coopMatLoad(cv, s_kv, (dt * 16u) * VTSTR + ks * 8u, VTSTR, gl_CooperativeMatrixLayoutColumnMajor);
#endif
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
                    float a0 = v0[dt], b0 = subgroupShuffleXor(a0, hh); v0[dt] = up ? (a0 + b0) : (b0 - a0);
                    float a1 = v1[dt], b1 = subgroupShuffleXor(a1, hh); v1[dt] = up ? (a1 + b1) : (b1 - a1);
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
    emit(out, "spv_v46_fa_i8_1s_bc128_w512_p8",           comp(fa_p8_w512, "v46_fa_i8_1s_bc128_w512_p8",           {{"WG_SZ","512u"},{"SEP_KV","0"},{"FWHT_PK","0"}}));
    emit(out, "spv_v46_fa_i8_1s_bc128_w512_p8_fwht64_pk", comp(fa_p8_w512, "v46_fa_i8_1s_bc128_w512_p8_fwht64_pk", {{"WG_SZ","512u"},{"SEP_KV","0"},{"FWHT_PK","1"}}));
    emit(out, "spv_v46_fa_i8_1s_bc128_w256_p8_fwht64_pk", comp(fa_p8_w512, "v46_fa_i8_1s_bc128_w256_p8_fwht64_pk", {{"WG_SZ","256u"},{"SEP_KV","1"},{"FWHT_PK","1"}}));

    // 7. V4.6j Masked-column KV quantization fix (eliminates stale KV pollution in partial tail & SWA boundary tiles!)
    const std::string kv_i8_1s_masked = R"(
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
shared uint col_active[BC];
#ifdef B390_ROW_MAP
layout(binding=6) readonly buffer RowMap { int idx[]; } rows;
shared uint physical[BC];
// Q4_0 can encode d < 0. Reduce magnitudes, then keep the original
// sign during conversion. A one-row tail tile may have no positive d.
#define B390_SCALE_SIZE(d) abs(d)
#else
// Preserve the existing single-slot profile.
#define B390_SCALE_SIZE(d) (d)
#endif
shared uint tile_active;
void main() {
    uint tid = gl_LocalInvocationID.x, tile = gl_WorkGroupID.x, h_kv = gl_WorkGroupID.y;
    uint kv0 = tile * BC, n_tiles = (p.KV + BC - 1u) / BC;
#ifdef B390_ROW_MAP
    // The row list contains one sequence in position order. Reject padding
    // before loading scales. pad0 is the physical cache extent for this pass.
    uint cix = kv0 + tid;
    int row = cix < p.KV ? rows.idx[cix] : -1;
    bool live = row >= 0 && uint(row) < p.pad0;
    // A 512-token batch spans less than the 2048-token sliding window.
    // The first and last queries cover every visible column.
    if (live) live = mbuf.m[cix] == 0u || mbuf.m[(p.N_q - 1u) * p.m_nb1 + cix] == 0u;
    col_active[tid] = live ? 1u : 0u;
    physical[tid] = live ? uint(row) : 0u;
    barrier();
#else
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
        col_active[tid] = active_loc;
        if (active_loc != 0u) atomicOr(tile_active, 1u);
        barrier();
        if (tile_active == 0u) return;
    }
#endif
    for (uint i = tid; i < BC * 4u; i += 128u) {
        uint c = i >> 2u, blk = i & 3u, pos = kv0 + c;
        bool ok = (pos < p.KV) && (p.has_mask == 0u || col_active[c] != 0u);
#ifdef B390_ROW_MAP
        pos = physical[c];
#endif
        sdk[i] = ok ? unpackHalf2x16(uint(kbuf.u16[pos * p.k_nb1_u16 + h_kv * p.k_nb2_u16 + blk * 9u])).x : 0.0;
        sdv[i] = ok ? unpackHalf2x16(uint(vbuf.u16[pos * p.v_nb1_u16 + h_kv * p.v_nb2_u16 + blk * 9u])).x : 0.0;
    }
    barrier();
    if (tid < 8u) {
        uint blk = tid & 3u; float mx = 0.0;
        if (tid < 4u) { for (uint c = 0u; c < BC; ++c) mx = max(mx, B390_SCALE_SIZE(sdk[c * 4u + blk])); mk[blk] = mx; }
        else          { for (uint c = 0u; c < BC; ++c) mx = max(mx, B390_SCALE_SIZE(sdv[c * 4u + blk])); mv[blk] = mx; sco.s[(h_kv * n_tiles + tile) * 8u + 4u + blk] = mx / 15.0; }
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
        if (pos < p.KV && (p.has_mask == 0u || col_active[c] != 0u)) {
#ifdef B390_ROW_MAP
            pos = physical[c];
#endif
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
        bool ok0=(kv0+c0<p.KV)&&(p.has_mask==0u||col_active[c0]!=0u);
        bool ok1=(kv0+c0+1u<p.KV)&&(p.has_mask==0u||col_active[c0+1u]!=0u);
        bool ok2=(kv0+c0+2u<p.KV)&&(p.has_mask==0u||col_active[c0+2u]!=0u);
        bool ok3=(kv0+c0+3u<p.KV)&&(p.has_mask==0u||col_active[c0+3u]!=0u);
#ifdef B390_ROW_MAP
        uint vb0 = physical[c0]    *st + h_kv*p.v_nb2_u16 + blk*9u;
        uint vb1 = physical[c0+1u]*st + h_kv*p.v_nb2_u16 + blk*9u;
        uint vb2 = physical[c0+2u]*st + h_kv*p.v_nb2_u16 + blk*9u;
        uint vb3 = physical[c0+3u]*st + h_kv*p.v_nb2_u16 + blk*9u;
#endif
        [[unroll]] for (uint j = 0u; j < 8u; ++j) {
#ifdef B390_ROW_MAP
            uint r0=ok0?uint(vbuf.u16[vb0+1u+j]):0u, r1=ok1?uint(vbuf.u16[vb1+1u+j]):0u;
            uint r2=ok2?uint(vbuf.u16[vb2+1u+j]):0u, r3=ok3?uint(vbuf.u16[vb3+1u+j]):0u;
#else
            uint r0=ok0?uint(vbuf.u16[b0+1u+j]):0u, r1=ok1?uint(vbuf.u16[b0+st+1u+j]):0u;
            uint r2=ok2?uint(vbuf.u16[b0+2u*st+1u+j]):0u, r3=ok3?uint(vbuf.u16[b0+3u*st+1u+j]):0u;
#endif
            uint shifts[4]=uint[4](0u,8u,4u,12u), doffs[4]=uint[4](j*2u,j*2u+1u,16u+j*2u,16u+j*2u+1u);
            [[unroll]] for (uint t = 0u; t < 4u; ++t) {
                uint sh = shifts[t];
                int q0=ok0?clamp(int(roundEven((float((r0>>sh)&15u)-8.0)*f0)), -127, 127):0;
                int q1=ok1?clamp(int(roundEven((float((r1>>sh)&15u)-8.0)*f1)), -127, 127):0;
                int q2=ok2?clamp(int(roundEven((float((r2>>sh)&15u)-8.0)*f2)), -127, 127):0;
                int q3=ok3?clamp(int(roundEven((float((r3>>sh)&15u)-8.0)*f3)), -127, 127):0;
                vo.v[v_tile_base + (blk*32u+doffs[t])*VTSTR + c4] = (uint(q0)&255u)|((uint(q1)&255u)<<8)|((uint(q2)&255u)<<16)|((uint(q3)&255u)<<24);
            }
        }
    }
}
)";
    emit(out, "spv_v46_kv_i8_1s_bc128_masked", comp(kv_i8_1s_masked, "v46_kv_i8_1s_bc128_masked", {}));
    emit(out, "spv_b390_kv_i8_rows", comp(kv_i8_1s_masked, "b390_kv_i8_rows", {{"B390_ROW_MAP","1"}}));

    std::fclose(out);
    std::printf("Wrote v46_spv.h\n");
    return 0;
}
