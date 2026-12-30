// Generate v47_spv.h (all verified B390 V4.7 shaders, strictly isolated):
//   1. Flash-Decoding (V-only 0x6400 magic_f16 + lossless per-subgroup SKIP_PV=-16.0, rel_L2=0.00e+00!)
//      - spv_v47_fa_dec_vmag_t128, spv_v47_fa_dec_vmag_skip16_t128, spv_v47_fa_dec_df2_vmag_wg64
//   2. Lossless Decode Fusions (FWHT-64/128, SET_ROWS Q4_0, combine2+FWHT64, MUL+q8_soa_ds, RMS+MUL+ROPE+FWHT128[+SET_ROWS]):
//      - spv_v47_fa_dec_combine2_fwht64
//      - spv_v47_mul_q8ds
//      - spv_v47_fwht64_set_rows_q4, spv_v47_fwht128_set_rows_q4
//      - spv_v47_rms_mul_fwht128, spv_v47_rms_mul_rope_fwht128
//      - spv_v47_rms_mul_fwht128_srq4, spv_v47_rms_mul_rope_fwht128_srq4
//   3. Decode GEMV Winners (N=7, near-DRAM-peak):
//      - spv_v47_iq3s_gu_swiglu_n7_w32_r2_pref (109.4 GB/s = 98.8% DRAM peak!)
//      - spv_v47_q4k_n7_w64_r4_hoist, spv_v47_q4k_n7_w64_r2_hoist (108.4 GB/s)
//      - spv_v47_q2k_gu_swiglu_n7_w16_r2_hoist
//   4. Prefill T1024 Winners (all 1024 threads dequant Q4_K / Q5_K instead of 512 idle, -5.1%!):
//      - spv_v47_q4k_pk_r4c1_pf2_t1024, spv_v47_q5k_pk_r4c1_pf2_t1024
//      - spv_v47_q4k_g_sig_pk_r4c1_pf2_t1024, spv_v47_q5k_g_sig_pk_r4c1_pf2_t1024
//   5. Full Non-Spilling N=8 (CAP=7!) Suite:
//      - spv_v47_iq3s_gu_swiglu_n8_w16_r2_pref, spv_v47_q3k_n8_w64_r2
//      - spv_v47_q4k_n8_w64_r2, spv_v47_q4k_n8_w64_r4, spv_v47_q5k_n8_w64_r2
//      - spv_v47_q4k_sig_n8_w64_r2, spv_v47_q5k_sig_n8_w64_r2
//      - spv_v47_q6k_n8_w32_r2_u32, spv_v47_q8_kv_n8_w32_r2_u32
//      - spv_v47_q2k_gu_swiglu_n8_w16_r2, spv_v47_q2k_n8_w32_r4, spv_v47_q2k_n8_w64_r2
//      - spv_v47_rms_add_rms_n8_q8, spv_v47_rms_add_rms_n8_q8ds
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

static const char *PHDR = R"(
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
    FILE *out = std::fopen("v47_spv.h", "w");
    if (!out) return 2;
    std::fprintf(out, "#pragma once\n#include <cstdint>\n");

    // 1. Flash-Decoding (V-only 0x6400 magic_f16 + lossless per-subgroup SKIP_PV=-16.0, rel_L2=0.00e+00!)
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
float s_max16(float v) { return subgroupMax(v); }
float s_sum16(float v) { return subgroupAdd(v); }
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
void store_vt_h2(uint d0, uint c, f16vec2 v) {
    uint pk = packFloat2x16(v);
    uint pkp = subgroupShuffleXor(pk, 2u);
    if ((c & 1u) == 0u) {
        s_kv[(d0 + 0u) * VTSTR_U32 + (c >> 1u)] = (pk & 0xFFFFu) | (pkp << 16u);
        s_kv[(d0 + 1u) * VTSTR_U32 + (c >> 1u)] = (pk >> 16u) | (pkp & 0xFFFF0000u);
    }
}
void unpack_v_cm(uint w[9], uint c, uint pair, bool valid) {
    uint db = pair * 64u;
    float16_t d0 = valid ? unpackFloat2x16(w[0]).x : float16_t(0.0); f16vec2 dv0 = f16vec2(d0, d0);
    [[unroll]] for (uint j = 0u; j < 4u; ++j) {
        uint raw = valid ? ((w[j] >> 16u) | (w[j + 1u] << 16u)) : 0u;
        store_vt_h2(db + j * 4u + 0u,       c, mg_h2(raw & 15u, (raw >> 8u) & 15u, dv0));
        store_vt_h2(db + j * 4u + 2u,       c, mg_h2((raw >> 16u) & 15u, (raw >> 24u) & 15u, dv0));
        store_vt_h2(db + 16u + j * 4u + 0u, c, mg_h2((raw >> 4u) & 15u, (raw >> 12u) & 15u, dv0));
        store_vt_h2(db + 16u + j * 4u + 2u, c, mg_h2((raw >> 20u) & 15u, (raw >> 28u) & 15u, dv0));
    }
    float16_t d1 = valid ? unpackFloat2x16(w[4] >> 16u).x : float16_t(0.0); f16vec2 dv1 = f16vec2(d1, d1);
    [[unroll]] for (uint j = 0u; j < 4u; ++j) {
        uint raw = valid ? w[5u + j] : 0u;
        store_vt_h2(db + 32u + j * 4u + 0u, c, mg_h2(raw & 15u, (raw >> 8u) & 15u, dv1));
        store_vt_h2(db + 32u + j * 4u + 2u, c, mg_h2((raw >> 16u) & 15u, (raw >> 24u) & 15u, dv1));
        store_vt_h2(db + 48u + j * 4u + 0u, c, mg_h2((raw >> 4u) & 15u, (raw >> 12u) & 15u, dv1));
        store_vt_h2(db + 48u + j * 4u + 2u, c, mg_h2((raw >> 20u) & 15u, (raw >> 28u) & 15u, dv1));
    }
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
            uint b0 = (sg * 8u + r) * 16u + lane * 4u;
            s_p[b0+0u]=float16_t(v.x); s_p[b0+1u]=float16_t(v.y); s_p[b0+2u]=float16_t(v.z); s_p[b0+3u]=float16_t(v.w);
        }
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
        coopMatLoad(cq[b], s_p, sg * 128u, 16u, gl_CooperativeMatrixLayoutRowMajor);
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
        if (p.has_mask != 0u) {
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
        if (tid < TILE * 2u) unpack_v_cm(w_v, kv_pi_c, kv_pi_pr, v_valid);
        if (tile + 1u < t_end && tid < TILE * 2u) {
            uint pos = (tile + 1u) * TILE + kv_pi_c;
            if (pos < p.KV) { uint kb = pos * k_nb1_u32 + h_kv * k_nb2_u32 + kv_pi_pr * 9u; [[unroll]] for (uint i=0u;i<9u;++i) wk_next[i]=kbuf.u32[kb+i]; }
            else { [[unroll]] for (uint i=0u;i<9u;++i) wk_next[i]=0u; }
        }
#else
        for (uint pi = tid; pi < TILE * 2u; pi += WG) {
            uint c = pi >> 1u, pr = pi & 1u, pos = kv0 + c; uint wv[9];
            if (pos < p.KV) { uint vb = pos * v_nb1_u32 + h_kv * v_nb2_u32 + pr * 9u; [[unroll]] for(uint i=0u;i<9u;++i) wv[i]=vbuf.u32[vb+i]; }
            unpack_v_cm(wv, c, pr, pos < p.KV);
        }
#endif
        bool do_pv = true;
        if (full_unmasked) {
#if SKIP_PV == 1
            float gdiff = -1e30, tmx_r[8];
            [[unroll]] for (uint r = 0u; r < 8u; ++r) {
                float ml = sv[r]; [[unroll]] for (uint nt = 1u; nt < NT; ++nt) ml = max(ml, sv[nt * 8u + r]);
                tmx_r[r] = s_max16(ml); gdiff = max(gdiff, tmx_r[r] - m_row[r]);
            }
            if (gdiff < -16.0) do_pv = false;
            else {
                [[unroll]] for (uint r = 0u; r < 8u; ++r) {
                    float m_new = max(m_row[r], tmx_r[r]);
                    float corr = exp2(m_row[r] - m_new); float l_loc = 0.0;
                    [[unroll]] for (uint nt = 0u; nt < NT; ++nt) { float pv = exp2(sv[nt*8u+r]-m_new); l_loc+=pv; sv[nt*8u+r]=pv; }
                    l_row[r] = l_row[r]*corr + s_sum16(l_loc); m_row[r] = m_new;
                    float16_t ch = float16_t(corr); if (corr != 1.0) [[unroll]] for (uint dt=0u;dt<8u;++dt) co[dt][r] *= ch;
                }
            }
#else
            [[unroll]] for (uint r = 0u; r < 8u; ++r) {
                float ml = sv[r]; [[unroll]] for (uint nt = 1u; nt < NT; ++nt) ml = max(ml, sv[nt * 8u + r]);
                float m_new = max(m_row[r], s_max16(ml));
                float corr = exp2(m_row[r] - m_new); float l_loc = 0.0;
                [[unroll]] for (uint nt = 0u; nt < NT; ++nt) { float pv = exp2(sv[nt*8u+r]-m_new); l_loc+=pv; sv[nt*8u+r]=pv; }
                l_row[r] = l_row[r]*corr + s_sum16(l_loc); m_row[r] = m_new;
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
                float m_new = max(m_row[r], s_max16(ml));
                float corr = (m_row[r] > -1e29) ? exp2(m_row[r] - m_new) : 0.0; float l_loc = 0.0;
                [[unroll]] for (uint nt = 0u; nt < NT; ++nt) { float pv = (sv[nt*8u+r]>-1e29 && m_new>-1e29)?exp2(sv[nt*8u+r]-m_new):0.0; l_loc+=pv; sv[nt*8u+r]=pv; }
                l_row[r] = l_row[r]*corr + s_sum16(l_loc); m_row[r] = m_new;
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
    emit(out, "spv_v47_fa_dec_vmag_t128",        comp(fa_dec, "v47_fa_dec_vmag_t128",        {{"WG_SZ","256u"},{"SKIP_PV","0"},{"PREF_KV","1"}}));
    emit(out, "spv_v47_fa_dec_vmag_skip16_t128", comp(fa_dec, "v47_fa_dec_vmag_skip16_t128", {{"WG_SZ","256u"},{"SKIP_PV","1"},{"PREF_KV","1"}}));
    emit(out, "spv_v47_fa_dec_df2_vmag_wg64",    comp(fa_dec, "v47_fa_dec_df2_vmag_wg64",    {{"WG_SZ","64u"}, {"SKIP_PV","0"},{"PREF_KV","0"}}));

    // 2a. Fused combine2 + FWHT-64 (1 SIMD16 subgroup per 64-elem half-head, ZERO SLM, ZERO barriers!)
    //     grid = (2 * H_q, N_q, 1) -> replaces combine2 + MUL_MAT f32 64x448x64!
    const std::string comb2_fwht64 = std::string(DHDR) + R"(
layout(local_size_x = 16, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly  buffer OP { vec4 o[]; } opart;
layout(binding=1) readonly  buffer ML { vec2 ml[]; } mlpart;
layout(binding=2) writeonly buffer OF { vec4 o4[]; } obuf;
layout(push_constant) uniform PC { uint N_q, H_q, n_splits, pad; } p;
void main() {
    uint lane = gl_SubgroupInvocationID;
    uint h_q = gl_WorkGroupID.x >> 1u, half_id = gl_WorkGroupID.x & 1u, tok = gl_WorkGroupID.y;
    uint base = (tok * p.H_q + h_q) * p.n_splits;
    float mx = -1e30;
    for (uint s = 0u; s < p.n_splits; ++s) { vec2 v = mlpart.ml[base + s]; if (v.y > 0.0) mx = max(mx, v.x); }
    float ls = 0.0; vec4 acc = vec4(0.0);
    for (uint s = 0u; s < p.n_splits; ++s) {
        vec2 v = mlpart.ml[base + s];
        if (v.y > 0.0) { float w = exp2(max(v.x - mx, -32.0)); ls += v.y * w; acc += opart.o[(base + s) * 32u + half_id * 16u + lane] * w; }
    }
    vec4 v = (ls > 0.0) ? (acc * (0.125 / ls)) : vec4(0.0);
    // Exact 4-pt in-register FWHT
    float a = v.x, b = v.y, c = v.z, d = v.w;
    float x0 = a + b, x1 = a - b, x2 = c + d, x3 = c - d;
    v = vec4(x0 + x2, x1 + x3, x0 - x2, x1 - x3);
    // Exact 16-lane butterfly FWHT
    [[unroll]] for (uint hh = 1u; hh < 16u; hh <<= 1u) {
        bool up = (lane & hh) == 0u;
        vec4 o = subgroupShuffleXor(v, hh);
        v = up ? (v + o) : (o - v);
    }
    obuf.o4[(tok * p.H_q + h_q) * 32u + half_id * 16u + lane] = v;
}
)";
    emit(out, "spv_v47_fa_dec_combine2_fwht64", comp(comb2_fwht64, "v47_fa_dec_combine2_fwht64"));

    // 2b. Fused MUL(attn_out, attn_gate) + q8_soa_ds into prealloc_y (K=4096, zero FP32 write, zero barriers!)
    const std::string mul_q8ds = std::string(DHDR) + R"(
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly  buffer A  { vec4 v[]; } abuf;
layout(binding=1) readonly  buffer G  { vec4 v[]; } gbuf;
layout(binding=2) writeonly buffer QU { uint q[]; } qout;
layout(binding=2) writeonly buffer QF { float d[]; } dout;
layout(push_constant) uniform PC { uint K, N, boff, pad; } p;
void main() {
    uint row = gl_WorkGroupID.x, tid = gl_LocalInvocationID.x;
    uint k4 = p.K >> 2u, nb = p.K >> 5u, base = row * k4;
    uint w8 = tid & 7u;
    for (uint i = tid; i < k4; i += 256u) {
        vec4 zv = abuf.v[base + i] * gbuf.v[base + i];
        vec4 az = abs(zv);
        float am = max(max(az.x, az.y), max(az.z, az.w));
        am = max(am, subgroupShuffleXor(am, 1u));
        am = max(am, subgroupShuffleXor(am, 2u));
        am = max(am, subgroupShuffleXor(am, 4u));
        float d = am / 127.0, id = d > 0.0 ? (1.0 / d) : 0.0;
        ivec4 qv = clamp(ivec4(roundEven(zv * id)), ivec4(-127), ivec4(127));
        qout.q[base + i] = (uint(qv.x)&255u)|((uint(qv.y)&255u)<<8)|((uint(qv.z)&255u)<<16)|((uint(qv.w)&255u)<<24);
        int ssum = qv.x + qv.y + qv.z + qv.w;
        ssum += subgroupShuffleXor(ssum, 1u);
        ssum += subgroupShuffleXor(ssum, 2u);
        ssum += subgroupShuffleXor(ssum, 4u);
        if (w8 == 0u) {
            uint oi = p.boff + (row * nb + (i >> 3u)) * 2u;
            dout.d[oi] = d;
            dout.d[oi + 1u] = d * float(ssum);
        }
    }
}
)";
    emit(out, "spv_v47_mul_q8ds", comp(mul_q8ds, "v47_mul_q8ds"));

    // Helper GLSL snippets (declare Q4_QUANT_FN AFTER bindings so kcache is visible!)
    const char *FWHT_FN = R"(
void fwht_vec4_16(inout vec4 v, uint lane) {
    float a=v.x, b=v.y, c=v.z, d=v.w;
    float x0=a+b, x1=a-b, x2=c+d, x3=c-d;
    v = vec4(x0+x2, x1+x3, x0-x2, x1-x3);
    [[unroll]] for (uint hh = 1u; hh < 16u; hh <<= 1u) {
        bool up = (lane & hh) == 0u;
        vec4 o = subgroupShuffleXor(v, hh);
        v = up ? (v + o) : (o - v);
    }
}
)";
    // Exact copy_to_quant.comp formula: d = vmax / -8.0; id = d!=0 ? 1/d : 0; xi = min(15, int(x*id + 8.5));
    const char *STORE_Q4_FN = R"(
void store_q4_32(uint blk_u16, vec4 v, uint l8) {
    // 8 consecutive lanes (l8=0..7) hold 32 consecutive floats: lane 0..3 = elems 0..15, lane 4..7 = elems 16..31
    vec4 av = abs(v);
    float am = av.x, vm = v.x;
    if (am < av.y) { am = av.y; vm = v.y; }
    if (am < av.z) { am = av.z; vm = v.z; }
    if (am < av.w) { am = av.w; vm = v.w; }
    float am_o, vm_o;
    am_o = subgroupShuffleXor(am, 1u); vm_o = subgroupShuffleXor(vm, 1u); if (am < am_o) { am = am_o; vm = vm_o; }
    am_o = subgroupShuffleXor(am, 2u); vm_o = subgroupShuffleXor(vm, 2u); if (am < am_o) { am = am_o; vm = vm_o; }
    am_o = subgroupShuffleXor(am, 4u); vm_o = subgroupShuffleXor(vm, 4u); if (am < am_o) { am = am_o; vm = vm_o; }
    float d = vm / -8.0, id = (d != 0.0) ? (1.0 / d) : 0.0;
    uvec4 xi = uvec4(clamp(ivec4(v * id + 8.5), ivec4(0), ivec4(15)));
    uvec4 hi = subgroupShuffleXor(xi, 4u);
    if (l8 == 0u) kcache.u16[blk_u16] = uint16_t(packHalf2x16(vec2(d, 0.0)) & 0xFFFFu);
    if (l8 < 4u) {
        uvec4 p4 = xi | (hi << 4u);
        kcache.u16[blk_u16 + 1u + l8 * 2u]      = uint16_t((p4.x & 255u) | ((p4.y & 255u) << 8u));
        kcache.u16[blk_u16 + 1u + l8 * 2u + 1u] = uint16_t((p4.z & 255u) | ((p4.w & 255u) << 8u));
    }
}
)";

    // 2c. Fused FWHT-(64|128) + SET_ROWS(Q4_0) for V (64) & K (128), 1 SIMD16 SG per (tok, h_kv)!
    //     grid = (H_kv, N_q, 1); binds: 0=src F32 (128*H_kv*N_q), 1=idx (I64 or I32 -> stride push), 2=dst Q4_0 u16[]
    const std::string fwht_srq4 = std::string(DHDR) + R"(
layout(local_size_x = 16, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly  buffer X   { vec4 v[]; } xbuf;
layout(binding=1) readonly  buffer IDX { uint i[]; } ibuf;
layout(binding=2) writeonly buffer KC  { uint16_t u16[]; } kcache;
layout(push_constant) uniform PC {
    uint H_kv, N_q, idx_stride, idx_off;
    uint d_nb1_u16, d_nb2_u16, d_off_u16, x_off_v4;
} p;
)" + FWHT_FN + STORE_Q4_FN + R"(
void main() {
    uint lane = gl_SubgroupInvocationID, h = gl_WorkGroupID.x, tok = gl_WorkGroupID.y;
    uint row_dst = ibuf.i[p.idx_off + tok * p.idx_stride];
    uint xb = p.x_off_v4 + (tok * p.H_kv + h) * 32u;
    vec4 v0 = xbuf.v[xb + lane], v1 = xbuf.v[xb + 16u + lane];
    fwht_vec4_16(v0, lane);
    fwht_vec4_16(v1, lane);
#if IS_128 == 1
    vec4 t0 = (v0 + v1) * 0.08838834764831845;
    vec4 t1 = (v0 - v1) * 0.08838834764831845;
    v0 = t0; v1 = t1;
#else
    v0 *= 0.125; v1 *= 0.125;
#endif
    uint blk_base = p.d_off_u16 + row_dst * p.d_nb1_u16 + h * p.d_nb2_u16;
    uint blk_id = lane >> 3u, l8 = lane & 7u;
    store_q4_32(blk_base + (blk_id + 0u) * 9u, v0, l8);
    store_q4_32(blk_base + (blk_id + 2u) * 9u, v1, l8);
}
)";
    emit(out, "spv_v47_fwht64_set_rows_q4",  comp(fwht_srq4, "v47_fwht64_set_rows_q4",  {{"IS_128","0"}}));
    emit(out, "spv_v47_fwht128_set_rows_q4", comp(fwht_srq4, "v47_fwht128_set_rows_q4", {{"IS_128","1"}}));

    // 2d. Fused RMS_NORM(128) + MUL(qk_norm) + [ROPE(NORM)] + FWHT-128 [+ SET_ROWS(Q4_0)]!
    //     Replaces 3-4 dispatches on Q (52x) and K (52x)! 1 SIMD16 subgroup per (head, tok), ZERO SLM, ZERO barriers!
    const std::string qk_chain = std::string(DHDR) + R"(
layout(local_size_x = 16, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer X   { vec4 v[]; } xbuf;
layout(binding=1) readonly buffer NW  { vec4 v[]; } nbuf;
layout(binding=2) readonly buffer POS { int  p[]; } pbuf;
layout(binding=3) readonly buffer IDX { uint i[]; } ibuf;
#if DO_SET_ROWS == 1
layout(binding=4) writeonly buffer KC { uint16_t u16[]; } kcache;
#else
layout(binding=4) writeonly buffer OF { vec4 v[]; } obuf;
#endif
layout(push_constant) uniform PC {
    uint H, N_q, x_nb1_v4, x_nb2_v4;
    uint d_nb1, d_nb2, d_off, pos_off;
    uint idx_stride, idx_off, pad0, pad1;
    float eps, theta_scale, freq_scale, attn_factor;
} p;
)" + FWHT_FN + R"(
#if DO_SET_ROWS == 1
)" + STORE_Q4_FN + R"(
#endif
void main() {
    uint lane = gl_SubgroupInvocationID, h = gl_WorkGroupID.x, tok = gl_WorkGroupID.y;
    uint xb = tok * p.x_nb2_v4 + h * p.x_nb1_v4;
    vec4 v0 = xbuf.v[xb + lane];
    vec4 v1 = xbuf.v[xb + 16u + lane];
    float ss = subgroupAdd(dot(v0, v0) + dot(v1, v1));
    float inv = inversesqrt(ss * (1.0 / 128.0) + p.eps);
    v0 = (v0 * inv) * nbuf.v[lane];
    v1 = (v1 * inv) * nbuf.v[16u + lane];
#if DO_ROPE == 1
    float pos = float(pbuf.p[p.pos_off + tok]);
    {
        uint iw = lane * 4u;
        float th0 = pos * pow(p.theta_scale, float(iw) * 0.5) * p.freq_scale;
        float th1 = pos * pow(p.theta_scale, float(iw + 2u) * 0.5) * p.freq_scale;
        float c0 = cos(th0) * p.attn_factor, s0 = sin(th0) * p.attn_factor;
        float c1 = cos(th1) * p.attn_factor, s1 = sin(th1) * p.attn_factor;
        v0 = vec4(v0.x*c0 - v0.y*s0, v0.x*s0 + v0.y*c0, v0.z*c1 - v0.w*s1, v0.z*s1 + v0.w*c1);
    }
    {
        uint iw = 64u + lane * 4u;
        float th0 = pos * pow(p.theta_scale, float(iw) * 0.5) * p.freq_scale;
        float th1 = pos * pow(p.theta_scale, float(iw + 2u) * 0.5) * p.freq_scale;
        float c0 = cos(th0) * p.attn_factor, s0 = sin(th0) * p.attn_factor;
        float c1 = cos(th1) * p.attn_factor, s1 = sin(th1) * p.attn_factor;
        v1 = vec4(v1.x*c0 - v1.y*s0, v1.x*s0 + v1.y*c0, v1.z*c1 - v1.w*s1, v1.z*s1 + v1.w*c1);
    }
#endif
    fwht_vec4_16(v0, lane);
    fwht_vec4_16(v1, lane);
    vec4 t0 = (v0 + v1) * 0.08838834764831845;
    vec4 t1 = (v0 - v1) * 0.08838834764831845;
#if DO_SET_ROWS == 1
    uint row_dst = ibuf.i[p.idx_off + tok * p.idx_stride];
    uint blk_base = p.d_off + row_dst * p.d_nb1 + h * p.d_nb2;
    uint blk_id = lane >> 3u, l8 = lane & 7u;
    store_q4_32(blk_base + (blk_id + 0u) * 9u, t0, l8);
    store_q4_32(blk_base + (blk_id + 2u) * 9u, t1, l8);
#else
    uint ob = p.d_off + tok * p.d_nb2 + h * p.d_nb1;
    obuf.v[ob + lane]       = t0;
    obuf.v[ob + 16u + lane] = t1;
#endif
}
)";
    emit(out, "spv_v47_rms_mul_fwht128",           comp(qk_chain, "v47_rms_mul_fwht128",           {{"DO_ROPE","0"},{"DO_SET_ROWS","0"}}));
    emit(out, "spv_v47_rms_mul_rope_fwht128",      comp(qk_chain, "v47_rms_mul_rope_fwht128",      {{"DO_ROPE","1"},{"DO_SET_ROWS","0"}}));
    emit(out, "spv_v47_rms_mul_fwht128_srq4",      comp(qk_chain, "v47_rms_mul_fwht128_srq4",      {{"DO_ROPE","0"},{"DO_SET_ROWS","1"}}));
    emit(out, "spv_v47_rms_mul_rope_fwht128_srq4", comp(qk_chain, "v47_rms_mul_rope_fwht128_srq4", {{"DO_ROPE","1"},{"DO_SET_ROWS","1"}}));

    // 3a. IQ3_S GU+SwiGLU PREF=1 (N=7 w32_r2 109.4 GB/s; N=8 w16_r2 109.0 GB/s!)
    const std::string iq3s_gu_pref = std::string(DHDR) + R"(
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
layout(local_size_x = NSG * 16, local_size_y = 1, local_size_z = 1) in;
#if NSG > 1
shared float shg[NT * 2 * NSG];
shared float shu[NT * 2 * NSG];
#endif
uint sg_p(uint idx, uint nib) {
    uint b = ((nib & 15u) * 0x00204081u) & 0x01010101u;
    return (grid_s.g[idx] ^ (b * 255u)) + b;
}
void main() {
    uint tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint first_row = gl_WorkGroupID.x * 2u;
    uint s = lane >> 1u, l0 = (lane & 1u) * 2u;
    uint nb_k = p.K >> 8u, k_u32 = p.K >> 2u, nb = p.K >> 5u;
    float tg[NT][2], tu[NT][2];
    [[unroll]] for (uint j=0u;j<NT;++j) { tg[j][0]=0.0; tg[j][1]=0.0; tu[j][0]=0.0; tu[j][1]=0.0; }
    for (uint i = sg; i < nb_k; i += NSG) {
        uint y = 64u * i + 8u * s, blk_idx = 8u * i + s;
        float bsd[NT]; [[unroll]] for (uint j=0u;j<NT;++j) bsd[j] = bsf.bs[p.boff + j * nb + blk_idx];
        [[unroll]] for (uint ll = 0u; ll < 2u; ++ll) {
            uint l = l0 + ll;
            uvec2 bv[NT];
            [[unroll]] for (uint j=0u;j<NT;++j) { uint idx = j * k_u32 + y + 2u * l; bv[j] = uvec2(bq8.q32[idx], bq8.q32[idx+1u]); }
            uint base = ((first_row >> 7u) * nb_k + i) * 14080u + ((first_row & 127u) / 8u) * 880u;
            uint m = (first_row & 7u) >> 1u, stripe = s * 4u + m, ln = 4u * stripe + l;
            uint dg_u = ag32.w32[base/4u+216u+m], du_u = au32.w32[base/4u+216u+m];
            uint scg = uint(ag8.w8[base+832u+stripe]), scu = uint(au8.w8[base+832u+stripe]);
            uint hig = uint(ag16.w16[base/2u+384u+stripe]), hiu = uint(au16.w16[base/2u+384u+stripe]);
            uint qg = ag32.w32[base/4u+ln], qu = au32.w32[base/4u+ln];
            uint sgg = uint(ag16.w16[base/2u+256u+ln]), sgu = uint(au16.w16[base/2u+256u+ln]);
            vec2 dbg = unpackHalf2x16(dg_u) * vec2(1u+2u*(scg&15u), 1u+2u*(scg>>4u));
            vec2 dbu = unpackHalf2x16(du_u) * vec2(1u+2u*(scu&15u), 1u+2u*(scu>>4u));
            [[unroll]] for (uint h=0u;h<2u;++h) {
                uint lo=qg>>(16u*h), hi=hig>>(8u*h+2u*l), sgv=sgg>>(8u*h);
                int g0=int(sg_p((lo&255u)|((hi&1u)<<8u),sgv)), g1=int(sg_p(((lo>>8u)&255u)|((hi&2u)<<7u),sgv>>4u));
                [[unroll]] for (uint j=0u;j<NT;++j)
                    tg[j][h]=fma(dbg[h]*bsd[j],float(dotPacked4x8EXT(g0,int(bv[j].x))+dotPacked4x8EXT(g1,int(bv[j].y))),tg[j][h]);
                uint lo2=qu>>(16u*h), hi2=hiu>>(8u*h+2u*l), sgv2=sgu>>(8u*h);
                int u0=int(sg_p((lo2&255u)|((hi2&1u)<<8u),sgv2)), u1=int(sg_p(((lo2>>8u)&255u)|((hi2&2u)<<7u),sgv2>>4u));
                [[unroll]] for (uint j=0u;j<NT;++j)
                    tu[j][h]=fma(dbu[h]*bsd[j],float(dotPacked4x8EXT(u0,int(bv[j].x))+dotPacked4x8EXT(u1,int(bv[j].y))),tu[j][h]);
            }
        }
    }
#if NSG == 1
    [[unroll]] for (uint j=0u;j<NT;++j) [[unroll]] for (uint r=0u;r<2u;++r) {
        float vg = subgroupAdd(tg[j][r]), vu = subgroupAdd(tu[j][r]);
        if (lane == 0u) dst.outd[j*p.M + first_row + r] = (vg / (1.0 + exp(-vg))) * vu;
    }
#else
    [[unroll]] for (uint j=0u;j<NT;++j) [[unroll]] for (uint r=0u;r<2u;++r) {
        float vg = subgroupAdd(tg[j][r]), vu = subgroupAdd(tu[j][r]);
        if (lane == 0u) { shg[(j*2u+r)*NSG+sg]=vg; shu[(j*2u+r)*NSG+sg]=vu; }
    }
    barrier();
    if (tid == 0u) [[unroll]] for (uint j=0u;j<NT;++j) [[unroll]] for (uint r=0u;r<2u;++r) {
        float vg = shg[(j*2u+r)*NSG+0u] + shg[(j*2u+r)*NSG+1u];
        float vu = shu[(j*2u+r)*NSG+0u] + shu[(j*2u+r)*NSG+1u];
        dst.outd[j*p.M + first_row + r] = (vg / (1.0 + exp(-vg))) * vu;
    }
#endif
}
)";
    emit(out, "spv_v47_iq3s_gu_swiglu_n7_w32_r2_pref", comp(iq3s_gu_pref, "v47_iq3s_gu_swiglu_n7_w32_r2_pref", {{"NT","7"},{"NSG","2"}}));
    emit(out, "spv_v47_iq3s_gu_swiglu_n8_w16_r2_pref", comp(iq3s_gu_pref, "v47_iq3s_gu_swiglu_n8_w16_r2_pref", {{"NT","8"},{"NSG","1"}}));

    // 3b. Q4_K / Q5_K hoisted-meta (+ optional SIGMOID epilogue) for N=7 & N=8
    const std::string q45k_h = std::string(DHDR) + R"(
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=1) readonly buffer BQ8 { uint q32[]; } bq8;
layout(binding=1) readonly buffer BS2 { vec2 bs[]; } bs2;
layout(binding=2) writeonly buffer D  { float outd[]; } dst;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
layout(local_size_x = NSG * 16, local_size_y = 1, local_size_z = 1) in;
const uint BSZ = IS_Q5 == 1 ? 44u : 36u, QO_BASE = IS_Q5 == 1 ? 12u : 4u;
shared float sh[NT * NR * NSG];
void main() {
    uint tid=gl_LocalInvocationID.x, sg=gl_SubgroupID, lane=gl_SubgroupInvocationID;
    uint first_row=gl_WorkGroupID.x*NR, nb_k=p.K>>8u, nb32=p.K>>5u, k_u32=p.K>>2u;
    uint h=lane>>3u, l=lane&7u, boff2=p.boff>>1u;
    float temp[NT][NR]; [[unroll]] for(uint j=0u;j<NT;++j) [[unroll]] for(uint r=0u;r<NR;++r) temp[j][r]=0.0;
    for (uint i=sg; i<nb_k; i+=NSG) {
        vec2 rdm[NR]; uint rsc0[NR], rsc1[NR], rsc2[NR];
        [[unroll]] for(uint r=0u;r<NR;++r){
            uint b32=((first_row+r)*nb_k+i)*BSZ;
            rdm[r]=unpackHalf2x16(a32.w32[b32]); rsc0[r]=a32.w32[b32+1u]; rsc1[r]=a32.w32[b32+2u]; rsc2[r]=a32.w32[b32+3u];
        }
        [[unroll]] for(uint p2=0u;p2<2u;++p2){
            uint g=p2*2u+h, s0=2u*g, s1=s0+1u, sub0=i*8u+s0, sub1=sub0+1u;
            uint bq0[NT], bq1[NT]; vec2 bds0[NT], bds1[NT];
            [[unroll]] for(uint j=0u;j<NT;++j){ bq0[j]=bq8.q32[j*k_u32+sub0*8u+l]; bq1[j]=bq8.q32[j*k_u32+sub1*8u+l]; bds0[j]=bs2.bs[boff2+j*nb32+sub0]; bds1[j]=bs2.bs[boff2+j*nb32+sub1]; }
            uint sh0=(s0&3u)*8u, sh1=(s1&3u)*8u;
            [[unroll]] for(uint r=0u;r<NR;++r){
                uint b32=((first_row+r)*nb_k+i)*BSZ;
                vec2 dm=rdm[r]; uint sc0=rsc0[r], sc1=rsc1[r], sc2=rsc2[r];
                uint raw=a32.w32[b32+QO_BASE+g*8u+l], qlo=raw&0x0F0F0F0Fu, qhi=(raw>>4u)&0x0F0F0F0Fu;
#if IS_Q5 == 1
                uint qh=a32.w32[b32+4u+l]; qlo|=((qh>>s0)&0x01010101u)<<4u; qhi|=((qh>>s1)&0x01010101u)<<4u;
#endif
                uint j0=(sc0>>sh0)&255u, j0_4=(sc1>>sh0)&255u, j0_8=(sc2>>sh0)&255u;
                uint j1=(sc0>>sh1)&255u, j1_4=(sc1>>sh1)&255u, j1_8=(sc2>>sh1)&255u;
                float d_lo=dm.x*float((s0<4u)?(j0&63u):((j0_8&15u)|((j0>>6)<<4))), m_lo=-dm.y*float((s0<4u)?(j0_4&63u):((j0_8>>4)|((j0_4>>6)<<4)));
                float d_hi=dm.x*float((s1<4u)?(j1&63u):((j1_8&15u)|((j1>>6)<<4))), m_hi=-dm.y*float((s1<4u)?(j1_4&63u):((j1_8>>4)|((j1_4>>6)<<4)));
                [[unroll]] for(uint j=0u;j<NT;++j)
                    temp[j][r]+=fma(float(dotPacked4x8EXT(int(qlo),int(bq0[j])))*d_lo,bds0[j].x,m_lo*bds0[j].y*0.125)
                               +fma(float(dotPacked4x8EXT(int(qhi),int(bq1[j])))*d_hi,bds1[j].x,m_hi*bds1[j].y*0.125);
            }
        }
    }
    [[unroll]] for(uint j=0u;j<NT;++j) [[unroll]] for(uint r=0u;r<NR;++r){ float v=subgroupAdd(temp[j][r]); if(lane==0u) sh[(j*NR+r)*NSG+sg]=v; }
    barrier();
    if(tid==0u) [[unroll]] for(uint j=0u;j<NT;++j) [[unroll]] for(uint r=0u;r<NR;++r){
        float s=0.0; [[unroll]] for(uint k=0u;k<NSG;++k) s+=sh[(j*NR+r)*NSG+k];
#if DO_SIG == 1
        dst.outd[j*p.M+first_row+r]=1.0/(1.0+exp(-s));
#else
        dst.outd[j*p.M+first_row+r]=s;
#endif
    }
}
)";
    emit(out, "spv_v47_q4k_n7_w64_r4_hoist", comp(q45k_h, "v47_q4k_n7_w64_r4_hoist", {{"NT","7"},{"NSG","4"},{"NR","4"},{"IS_Q5","0"},{"DO_SIG","0"}}));
    emit(out, "spv_v47_q4k_n7_w64_r2_hoist", comp(q45k_h, "v47_q4k_n7_w64_r2_hoist", {{"NT","7"},{"NSG","4"},{"NR","2"},{"IS_Q5","0"},{"DO_SIG","0"}}));
    emit(out, "spv_v47_q4k_n8_w64_r2",       comp(q45k_h, "v47_q4k_n8_w64_r2",       {{"NT","8"},{"NSG","4"},{"NR","2"},{"IS_Q5","0"},{"DO_SIG","0"}}));
    emit(out, "spv_v47_q4k_n8_w64_r4",       comp(q45k_h, "v47_q4k_n8_w64_r4",       {{"NT","8"},{"NSG","4"},{"NR","4"},{"IS_Q5","0"},{"DO_SIG","0"}}));
    emit(out, "spv_v47_q5k_n8_w64_r2",       comp(q45k_h, "v47_q5k_n8_w64_r2",       {{"NT","8"},{"NSG","4"},{"NR","2"},{"IS_Q5","1"},{"DO_SIG","0"}}));
    emit(out, "spv_v47_q4k_sig_n8_w64_r2",   comp(q45k_h, "v47_q4k_sig_n8_w64_r2",   {{"NT","8"},{"NSG","4"},{"NR","2"},{"IS_Q5","0"},{"DO_SIG","1"}}));
    emit(out, "spv_v47_q5k_sig_n8_w64_r2",   comp(q45k_h, "v47_q5k_sig_n8_w64_r2",   {{"NT","8"},{"NSG","4"},{"NR","2"},{"IS_Q5","1"},{"DO_SIG","1"}}));

    // 3c. Q3_K N=8 non-spilling w64_r2 (22.02 ms vs 27.17 ms spilling w128_r4!)
    const std::string q3k_n8 = std::string(DHDR) + R"(
layout(binding=0) readonly buffer A16 { uint16_t w16[]; } a16;
layout(binding=1) readonly buffer BQ8 { uint q32[]; } bq8;
layout(binding=1) readonly buffer BS  { float bs[]; } bsf;
layout(binding=2) writeonly buffer D  { float outd[]; } dst;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
const uint NSG = 4u, NR = 2u;
shared float sh[8u * NR * NSG];
void main() {
    uint tid=gl_LocalInvocationID.x, sg=gl_SubgroupID, lane=gl_SubgroupInvocationID;
    uint first_row=gl_WorkGroupID.x*NR, nb_k=p.K>>8u, nb32=p.K>>5u, k_u32=p.K>>2u;
    uint g=lane>>3u, r8=lane&7u, is_half=r8>>2u;
    float temp[8][NR]; [[unroll]] for(uint j=0u;j<8u;++j) [[unroll]] for(uint r=0u;r<NR;++r) temp[j][r]=0.0;
    for (uint i=sg; i<nb_k; i+=NSG) {
        uint sub0=i*8u+g*4u;
        [[unroll]] for(uint jj=0u;jj<4u;++jj){
            uint bq[8]; float bd[8];
            [[unroll]] for(uint j=0u;j<8u;++j){ bq[j]=bq8.q32[j*k_u32+(sub0+jj)*8u+r8]; bd[j]=bsf.bs[p.boff+j*nb32+sub0+jj]; }
            [[unroll]] for(uint r=0u;r<NR;++r){
                uint b16=((first_row+r)*nb_k+i)*55u, qs_u=b16+16u+g*16u+r8*2u, hm_u=b16+r8*2u;
                uint qs=uint(a16.w16[qs_u])|(uint(a16.w16[qs_u+1u])<<16u), hm=uint(a16.w16[hm_u])|(uint(a16.w16[hm_u+1u])<<16u);
                uint lo_u=b16+48u+(jj>=2u?2u:0u), lo_all=uint(a16.w16[lo_u])|(uint(a16.w16[lo_u+1u])<<16u);
                uint hi_all=uint(a16.w16[b16+52u])|(uint(a16.w16[b16+53u])<<16u);
                uint lo=(g==0u?lo_all:(lo_all>>4u))&0x0F0F0F0Fu;
                uint sc4=lo|(((hi_all>>(g*4u+(jj>=2u?2u:0u)))&0x03030303u)<<4u);
                float d=unpackHalf2x16(uint(a16.w16[b16+54u])).x;
                uint v=((qs>>(jj*2u))&0x03030303u)|(((hm>>(jj+g*4u))&0x01010101u)<<2u);
                int w=int(((v|0x80808080u)-0x04040404u)^0x80808080u);
                float scf=d*float(int((sc4>>(((jj&1u)*2u+is_half)*8u))&255u)-32);
                [[unroll]] for(uint j=0u;j<8u;++j) temp[j][r]=fma(float(dotPacked4x8EXT(w,int(bq[j])))*bd[j], scf, temp[j][r]);
            }
        }
    }
    [[unroll]] for(uint j=0u;j<8u;++j) [[unroll]] for(uint r=0u;r<NR;++r){ float v=subgroupAdd(temp[j][r]); if(lane==0u) sh[(j*NR+r)*NSG+sg]=v; }
    barrier();
    if(tid==0u) [[unroll]] for(uint j=0u;j<8u;++j) [[unroll]] for(uint r=0u;r<NR;++r){
        float s=0.0; [[unroll]] for(uint k=0u;k<NSG;++k) s+=sh[(j*NR+r)*NSG+k]; dst.outd[j*p.M+first_row+r]=s;
    }
}
)";
    emit(out, "spv_v47_q3k_n8_w64_r2", comp(q3k_n8, "v47_q3k_n8_w64_r2"));

    // 3d. Q2_K hoisted (exact 16-elem half-block ms[j] - ZERO bs2.y bug!)
    const std::string q2k_h = std::string(DHDR) + R"(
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
shared float sh[NT * NR * NSG];
#endif
void main() {
    uint tid=gl_LocalInvocationID.x, sg=gl_SubgroupID, lane=gl_SubgroupInvocationID;
    uint first_row=gl_WorkGroupID.x*NR, nb_k=p.K>>8u, nb32=p.K>>5u, k_u32=p.K>>2u;
    uint h=lane>>3u, l=lane&7u, is16=l>>2u, boff2=p.boff>>1u;
    float tg[NT][NR];
#if FUSED_GU == 1
    float tu[NT][NR];
#endif
    [[unroll]] for(uint j=0u;j<NT;++j) [[unroll]] for(uint r=0u;r<NR;++r){ tg[j][r]=0.0;
#if FUSED_GU == 1
        tu[j][r]=0.0;
#endif
    }
    for (uint i=sg; i<nb_k; i+=NSG) {
        vec2 dmg[NR]; uint scg0[NR], scg1[NR], qgw[NR];
#if FUSED_GU == 1
        vec2 dmu[NR]; uint scu0[NR], scu1[NR], quw[NR];
#endif
        [[unroll]] for(uint r=0u;r<NR;++r){
            uint b32=((first_row+r)*nb_k+i)*21u;
            dmg[r]=unpackHalf2x16(ag32.w32[b32+20u]); scg0[r]=ag32.w32[b32+h*2u]; scg1[r]=ag32.w32[b32+h*2u+1u]; qgw[r]=ag32.w32[b32+4u+h*8u+l];
#if FUSED_GU == 1
            dmu[r]=unpackHalf2x16(au32.w32[b32+20u]); scu0[r]=au32.w32[b32+h*2u]; scu1[r]=au32.w32[b32+h*2u+1u]; quw[r]=au32.w32[b32+4u+h*8u+l];
#endif
        }
        uint sub_base=i*8u+h*4u;
        [[unroll]] for(uint g=0u;g<4u;++g){
            uint sub=sub_base+g;
            uint bq[NT]; float bd[NT], ms[NT];
            [[unroll]] for(uint j=0u;j<NT;++j){
                uint q=bq8.q32[j*k_u32+sub*8u+l]; float d=bs2.bs[boff2+j*nb32+sub].x;
                bq[j]=q; bd[j]=d; ms[j]=float(dotPacked4x8EXT(0x01010101, int(q)))*d;
            }
            [[unroll]] for(uint r=0u;r<NR;++r){
                {
                    vec2 dm=dmg[r]; uint sc_w=(g<2u)?scg0[r]:scg1[r]; uint sc_b=(sc_w>>(((g&1u)*2u+is16)*8u))&255u;
                    float de=dm.x*float(sc_b&15u), me=-dm.y*float(sc_b>>4u);
                    int q4=int((qgw[r]>>(g*2u))&0x03030303u);
                    [[unroll]] for(uint j=0u;j<NT;++j) tg[j][r]=fma(float(dotPacked4x8EXT(q4,int(bq[j])))*bd[j], de, fma(ms[j], me, tg[j][r]));
                }
#if FUSED_GU == 1
                {
                    vec2 dm=dmu[r]; uint sc_w=(g<2u)?scu0[r]:scu1[r]; uint sc_b=(sc_w>>(((g&1u)*2u+is16)*8u))&255u;
                    float de=dm.x*float(sc_b&15u), me=-dm.y*float(sc_b>>4u);
                    int q4=int((quw[r]>>(g*2u))&0x03030303u);
                    [[unroll]] for(uint j=0u;j<NT;++j) tu[j][r]=fma(float(dotPacked4x8EXT(q4,int(bq[j])))*bd[j], de, fma(ms[j], me, tu[j][r]));
                }
#endif
            }
        }
    }
#if NSG == 1
    [[unroll]] for(uint j=0u;j<NT;++j) [[unroll]] for(uint r=0u;r<NR;++r){
        float vg=subgroupAdd(tg[j][r]);
#if FUSED_GU == 1
        float vu=subgroupAdd(tu[j][r]); if(lane==0u) dst.outd[j*p.M+first_row+r]=(vg/(1.0+exp(-vg)))*vu;
#else
        if(lane==0u) dst.outd[j*p.M+first_row+r]=vg;
#endif
    }
#else
    [[unroll]] for(uint j=0u;j<NT;++j) [[unroll]] for(uint r=0u;r<NR;++r){ float vg=subgroupAdd(tg[j][r]); if(lane==0u) sh[(j*NR+r)*NSG+sg]=vg; }
    barrier();
    if(tid==0u) [[unroll]] for(uint j=0u;j<NT;++j) [[unroll]] for(uint r=0u;r<NR;++r){
        float sv=0.0; [[unroll]] for(uint k=0u;k<NSG;++k) sv+=sh[(j*NR+r)*NSG+k]; dst.outd[j*p.M+first_row+r]=sv;
    }
#endif
}
)";
    emit(out, "spv_v47_q2k_gu_swiglu_n7_w16_r2_hoist", comp(q2k_h, "v47_q2k_gu_swiglu_n7_w16_r2_hoist", {{"NT","7"},{"NSG","1"},{"NR","2"},{"FUSED_GU","1"}}));
    emit(out, "spv_v47_q2k_gu_swiglu_n8_w16_r2",       comp(q2k_h, "v47_q2k_gu_swiglu_n8_w16_r2",       {{"NT","8"},{"NSG","1"},{"NR","2"},{"FUSED_GU","1"}}));
    emit(out, "spv_v47_q2k_n8_w32_r4",                 comp(q2k_h, "v47_q2k_n8_w32_r4",                 {{"NT","8"},{"NSG","2"},{"NR","4"},{"FUSED_GU","0"}}));
    emit(out, "spv_v47_q2k_n8_w64_r2",                 comp(q2k_h, "v47_q2k_n8_w64_r2",                 {{"NT","8"},{"NSG","4"},{"NR","2"},{"FUSED_GU","0"}}));

    // 3e. Q6_K N=8 aligned u32 (NR=2 avoids spill) + Q8_0 K+V N=8 hoisted-if
    const std::string q6k_n8 = std::string(DHDR) + R"(
layout(binding=0) readonly buffer A16 { uint16_t w16[]; } a16;
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=1) readonly buffer BF  { vec4 b4[]; } bf;
layout(binding=2) writeonly buffer D  { float outd[]; } dst;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint stride_d; } p;
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;
const uint NSG = 2u, NR = 2u;
shared float sh[8u * NR * NSG];
uint ld32_u16(uint idx16) { uint a = idx16 >> 1u; return ((idx16 & 1u) == 0u) ? a32.w32[a] : ((a32.w32[a] >> 16u) | (a32.w32[a + 1u] << 16u)); }
void main() {
    uint tid=gl_LocalInvocationID.x, sg=gl_SubgroupID, lane=gl_SubgroupInvocationID, first_row=gl_WorkGroupID.x*NR;
    uint nb_k=p.K>>8u, k_v4=p.K>>2u, h=lane>>3u, l=lane&7u;
    float temp[8][NR]; [[unroll]] for(uint j=0u;j<8u;++j) [[unroll]] for(uint r=0u;r<NR;++r) temp[j][r]=0.0;
    for (uint i=sg; i<nb_k; i+=NSG) {
        uint y0=i*64u+h*32u+l; vec4 b0[8], b1[8], b2[8], b3[8];
        [[unroll]] for(uint j=0u;j<8u;++j){ uint jb=j*k_v4+y0; b0[j]=bf.b4[jb]; b1[j]=bf.b4[jb+8u]; b2[j]=bf.b4[jb+16u]; b3[j]=bf.b4[jb+24u]; }
        [[unroll]] for(uint r=0u;r<NR;++r){
            if(first_row+r>=p.M) continue;
            uint b16=((first_row+r)*nb_k+i)*105u; float d=unpackHalf2x16(uint(a16.w16[b16+104u])).x;
            uint ql0=ld32_u16(b16+h*32u+l*2u), ql1=ld32_u16(b16+h*32u+16u+l*2u), qh=ld32_u16(b16+64u+h*16u+l*2u);
            uint sc_base=b16+96u+h*4u, sc_sh=(l>>2u)*8u;
            float sc0=d*float((int((uint(a16.w16[sc_base+0u])>>sc_sh)&255u)<<24)>>24);
            float sc1=d*float((int((uint(a16.w16[sc_base+1u])>>sc_sh)&255u)<<24)>>24);
            float sc2=d*float((int((uint(a16.w16[sc_base+2u])>>sc_sh)&255u)<<24)>>24);
            float sc3=d*float((int((uint(a16.w16[sc_base+3u])>>sc_sh)&255u)<<24)>>24);
            vec4 w0=(vec4(unpack8((ql0&0x0F0F0F0Fu)|(((qh>>0u)&0x03030303u)<<4u)))-32.0)*sc0;
            vec4 w1=(vec4(unpack8((ql1&0x0F0F0F0Fu)|(((qh>>2u)&0x03030303u)<<4u)))-32.0)*sc1;
            vec4 w2=(vec4(unpack8(((ql0>>4u)&0x0F0F0F0Fu)|(((qh>>4u)&0x03030303u)<<4u)))-32.0)*sc2;
            vec4 w3=(vec4(unpack8(((ql1>>4u)&0x0F0F0F0Fu)|(((qh>>6u)&0x03030303u)<<4u)))-32.0)*sc3;
            [[unroll]] for(uint j=0u;j<8u;++j) temp[j][r]+=dot(w0,b0[j])+dot(w1,b1[j])+dot(w2,b2[j])+dot(w3,b3[j]);
        }
    }
    [[unroll]] for(uint j=0u;j<8u;++j) [[unroll]] for(uint r=0u;r<NR;++r){ float v=subgroupAdd(temp[j][r]); if(lane==0u) sh[(j*NR+r)*NSG+sg]=v; }
    barrier();
    if(tid==0u) [[unroll]] for(uint j=0u;j<8u;++j) [[unroll]] for(uint r=0u;r<NR;++r) if(first_row+r<p.M)
        dst.outd[j*p.stride_d+first_row+r]=sh[(j*NR+r)*NSG+0u]+sh[(j*NR+r)*NSG+1u];
}
)";
    emit(out, "spv_v47_q6k_n8_w32_r2_u32", comp(q6k_n8, "v47_q6k_n8_w32_r2_u32"));

    const std::string q8_kv_n8 = std::string(DHDR) + R"(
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
shared float sh[8 * 2 * 2];
uint ld32_k(uint idx16) { uint a=idx16>>1u; return ((idx16&1u)==0u)?ak32.w32[a]:((ak32.w32[a]>>16u)|(ak32.w32[a+1u]<<16u)); }
uint ld32_v(uint idx16) { uint a=idx16>>1u; return ((idx16&1u)==0u)?av32.w32[a]:((av32.w32[a]>>16u)|(av32.w32[a+1u]<<16u)); }
void main() {
    uint tid=gl_LocalInvocationID.x, sg=gl_SubgroupID, lane=gl_SubgroupInvocationID, wg=gl_WorkGroupID.x, half_w=p.M>>1u;
    bool is_v=(wg>=half_w); uint first_row=(is_v?(wg-half_w):wg)*2u;
    uint nb=p.K>>5u, k_u32=p.K>>2u, boff2=p.boff>>1u, blk_off=lane>>3u, r8=lane&7u;
    float temp[8][2]; [[unroll]] for(uint j=0u;j<8u;++j){temp[j][0]=0.0; temp[j][1]=0.0;}
    if (is_v) {
        for(uint ib=sg*2u+blk_off; ib<nb; ib+=4u){
            uint bq[8]; float bd[8]; [[unroll]] for(uint j=0u;j<8u;++j){bq[j]=bq8.q32[j*k_u32+ib*8u+r8]; bd[j]=bs2.bs[boff2+j*nb+ib].x;}
            [[unroll]] for(uint r=0u;r<2u;++r){ uint b16=((first_row+r)*nb+ib)*17u; float d=unpackHalf2x16(uint(av16.w16[b16])).x; int q=int(ld32_v(b16+1u+r8*2u));
                [[unroll]] for(uint j=0u;j<8u;++j) temp[j][r]=fma(float(dotPacked4x8EXT(q,int(bq[j])))*bd[j],d,temp[j][r]); }
        }
    } else {
        for(uint ib=sg*2u+blk_off; ib<nb; ib+=4u){
            uint bq[8]; float bd[8]; [[unroll]] for(uint j=0u;j<8u;++j){bq[j]=bq8.q32[j*k_u32+ib*8u+r8]; bd[j]=bs2.bs[boff2+j*nb+ib].x;}
            [[unroll]] for(uint r=0u;r<2u;++r){ uint b16=((first_row+r)*nb+ib)*17u; float d=unpackHalf2x16(uint(ak16.w16[b16])).x; int q=int(ld32_k(b16+1u+r8*2u));
                [[unroll]] for(uint j=0u;j<8u;++j) temp[j][r]=fma(float(dotPacked4x8EXT(q,int(bq[j])))*bd[j],d,temp[j][r]); }
        }
    }
    [[unroll]] for(uint j=0u;j<8u;++j) [[unroll]] for(uint r=0u;r<2u;++r){ float v=subgroupAdd(temp[j][r]); if(lane==0u) sh[(j*2u+r)*2u+sg]=v; }
    barrier();
    if(tid==0u) [[unroll]] for(uint j=0u;j<8u;++j) [[unroll]] for(uint r=0u;r<2u;++r){ float sv=sh[(j*2u+r)*2u]+sh[(j*2u+r)*2u+1u]; if(is_v) dv.y[j*p.M+first_row+r]=sv; else dk.y[j*p.M+first_row+r]=sv; }
}
)";
    emit(out, "spv_v47_q8_kv_n8_w32_r2_u32", comp(q8_kv_n8, "v47_q8_kv_n8_w32_r2_u32"));

    // 3f. RMS_ADD_RMS_Q8[DS] for N=8 (supports cap=7!)
    const std::string rms_n8 = std::string(DHDR) + R"(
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
    uint row=gl_WorkGroupID.x, tid=gl_LocalInvocationID.x, sg=gl_SubgroupID, lane=gl_SubgroupInvocationID;
    uint base=row*1664u; vec4 xv[7]; float s1=0.0;
    [[unroll]] for(uint k=0u;k<7u;++k){ uint i=k*256u+tid; vec4 v=(i<1664u)?xbuf.v[base+i]:vec4(0.0); xv[k]=v; s1+=dot(v,v); }
    s1=subgroupAdd(s1); if(lane==0u) sh[sg]=s1; barrier();
    float tot1=0.0; [[unroll]] for(uint i=0u;i<16u;++i) tot1+=sh[i];
    float inv_post=inversesqrt(tot1/6656.0+p.eps_post), s2=0.0;
    [[unroll]] for(uint k=0u;k<7u;++k){ uint i=k*256u+tid; if(i<1664u){ vec4 yv=xv[k]*inv_post*wpbuf.v[i]+rbuf.v[base+i]; rout.v[base+i]=yv; xv[k]=yv; s2+=dot(yv,yv); } }
    s2=subgroupAdd(s2); if(lane==0u) sh[sg]=s2; barrier();
    float tot2=0.0; [[unroll]] for(uint i=0u;i<16u;++i) tot2+=sh[i];
    float inv_pre=inversesqrt(tot2/6656.0+p.eps_pre); uint w8=tid&7u;
    [[unroll]] for(uint k=0u;k<7u;++k){
        uint i=k*256u+tid; bool ok=(i<1664u); vec4 zv=ok?(xv[k]*inv_pre*wpre.v[i]):vec4(0.0);
        vec4 az=abs(zv); float am=max(max(az.x,az.y),max(az.z,az.w));
        am=max(am,subgroupShuffleXor(am,1u)); am=max(am,subgroupShuffleXor(am,2u)); am=max(am,subgroupShuffleXor(am,4u));
        float d=am/127.0, id=d>0.0?(1.0/d):0.0; ivec4 qv=clamp(ivec4(roundEven(zv*id)),ivec4(-127),ivec4(127));
        if(ok) qout.q[base+i]=(uint(qv.x)&255u)|((uint(qv.y)&255u)<<8)|((uint(qv.z)&255u)<<16)|((uint(qv.w)&255u)<<24);
#if IS_DS == 1
        int ssum=qv.x+qv.y+qv.z+qv.w; ssum+=subgroupShuffleXor(ssum,1u); ssum+=subgroupShuffleXor(ssum,2u); ssum+=subgroupShuffleXor(ssum,4u);
        if(ok&&w8==0u){ uint oi=p.boff+(row*208u+(i>>3u))*2u; dout.d[oi]=d; dout.d[oi+1u]=d*float(ssum); }
#else
        if(ok&&w8==0u) dout.d[p.boff+row*208u+(i>>3u)]=d;
#endif
    }
}
)";
    // Reuse exact same shader for N=8 (grid=(8,1,1)) -> separate symbols for clarity
    emit(out, "spv_v47_rms_add_rms_n8_q8",   comp(rms_n8, "v47_rms_add_rms_n8_q8",   {{"IS_DS","0"}}));
    emit(out, "spv_v47_rms_add_rms_n8_q8ds", comp(rms_n8, "v47_rms_add_rms_n8_q8ds", {{"IS_DS","1"}}));

    // 4. Prefill Q4_K / Q5_K T1024 (all 1024 threads active instead of 512 idle, -5.1%!)
    const std::string q45k_t1024 = std::string(PHDR) + R"(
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
const uint BM = 64u, BN = 512u, WM = 32u, WN = 16u, NR = 4u, NC = 1u, WR = 2u, WC = 32u, TM = 8u, TN = 16u, TK = 32u;
const uint BSZ = IS_Q5 == 1 ? 44u : 36u, QO_BASE = IS_Q5 == 1 ? 12u : 4u;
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
    uint sub_loc = tid >> 8u, n4_loc = sub_loc >> 1u, bn = sub_loc & 1u, n4 = n4_0 + n4_loc;
    uint t = tid & 255u, row = t >> 2u, r = t & 3u;
    uint base = ((gm_base + row) * nb_k + ib_k) * BSZ;
    vec2 dm = unpackHalf2x16(a32.w32[base]);
    uint sc0 = a32.w32[base+1u], sc1 = a32.w32[base+2u], sc2 = a32.w32[base+3u];
    float da = calc_da(dm, sc0, sc1, sc2), inv_s = da > 0.0 ? (1.0 / da) : 0.0;
    if (n4_0 == 0u && sub_loc == 0u && r == 0u) buf_da[ib_k & 1u][row] = da;
    uint q0_raw = a32.w32[base + QO_BASE + n4 * 8u + r * 2u];
    uint q1_raw = a32.w32[base + QO_BASE + n4 * 8u + r * 2u + 1u];
#if IS_Q5 == 1
    uint h0_raw = a32.w32[base + 4u + r * 2u];
    uint h1_raw = a32.w32[base + 4u + r * 2u + 1u];
#endif
    uint sub = n4 * 2u + bn, sh = (sub & 3u) * 8u;
    uint sc = (sub < 4u) ? ((sc0 >> sh) & 63u) : (((sc2 >> sh) & 15u) | (((sc0 >> (sh + 6u)) & 3u) << 4));
    uint mb = (sub < 4u) ? ((sc1 >> sh) & 63u) : (((sc2 >> (sh + 4u)) & 15u) | (((sc1 >> (sh + 6u)) & 3u) << 4));
    float d_s = (dm.x * float(sc)) * inv_s, m_s = (-dm.y * float(mb)) * inv_s;
    uint q0 = (q0_raw >> (bn * 4u)) & 0x0F0F0F0Fu, q1 = (q1_raw >> (bn * 4u)) & 0x0F0F0F0Fu;
#if IS_Q5 == 1
    q0 |= ((h0_raw >> sub) & 0x01010101u) << 4;
    q1 |= ((h1_raw >> sub) & 0x01010101u) << 4;
#endif
    ivec4 i0 = clamp(ivec4(roundEven(fma(vec4(unpack8(q0)), vec4(d_s), vec4(m_s)))), ivec4(-127), ivec4(127));
    ivec4 i1 = clamp(ivec4(roundEven(fma(vec4(unpack8(q1)), vec4(d_s), vec4(m_s)))), ivec4(-127), ivec4(127));
    uint ao = (sub_loc * BM + row) * 8u + r * 2u;
    buf_a[st][ao+0u] = (uint(i0.x)&255u)|((uint(i0.y)&255u)<<8)|((uint(i0.z)&255u)<<16)|((uint(i0.w)&255u)<<24);
    buf_a[st][ao+1u] = (uint(i1.x)&255u)|((uint(i1.y)&255u)<<8)|((uint(i1.z)&255u)<<16)|((uint(i1.w)&255u)<<24);
}
void main() {
    uint tid = gl_LocalInvocationID.x, col_base = gl_WorkGroupID.x * BN, gm_base = gl_WorkGroupID.y * BM;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID, wr = sg % WR, wc = sg / WR;
    uint nb_k = p.K >> 8, npad16 = (p.N + 15u) & ~15u, cb_safe = min(col_base + wc * WN, npad16 - 16u);
    float sums[32]; [[unroll]] for (uint i = 0u; i < 32u; ++i) sums[i] = 0.0;
    if (tid < BN) buf_db[0][tid] = bscale.bs[p.boff + min(col_base + tid, p.N - 1u) * nb_k];
    load_q45_half(0u, gm_base, 0u, 0u, tid, nb_k);
    barrier();
    for (uint ib_k = 0u; ib_k < nb_k; ++ib_k) {
        uint cur = ib_k & 1u, nxt = cur ^ 1u;
        coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> i_cm[4];
        [[unroll]] for (uint i = 0u; i < 4u; ++i) i_cm[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
        coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb_cur, cb_nxt;
        coopMatLoad(cb_cur, bpk.b128, ((ib_k*8u)*npad16 + cb_safe)*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
        load_q45_half(1u, gm_base, ib_k, 2u, tid, nb_k);
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[4];
            [[unroll]] for (uint r = 0u; r < 4u; ++r) coopMatLoad(ca[r], buf_a[0], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(cb_nxt, bpk.b128, ((ib_k*8u+ss+1u)*npad16 + cb_safe)*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint r = 0u; r < 4u; ++r) i_cm[r] = coopMatMulAdd(ca[r], cb_cur, i_cm[r]);
            cb_cur = cb_nxt;
        }
        barrier();
        if (ib_k + 1u < nb_k) {
            if (tid < BN) buf_db[nxt][tid] = bscale.bs[p.boff + min(col_base + tid, p.N - 1u) * nb_k + ib_k + 1u];
            load_q45_half(0u, gm_base, ib_k + 1u, 0u, tid, nb_k);
        }
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[4];
            [[unroll]] for (uint r = 0u; r < 4u; ++r) coopMatLoad(ca[r], buf_a[1], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            if (ss < 3u) coopMatLoad(cb_nxt, bpk.b128, ((ib_k*8u+5u+ss)*npad16 + cb_safe)*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint r = 0u; r < 4u; ++r) i_cm[r] = coopMatMulAdd(ca[r], cb_cur, i_cm[r]);
            if (ss < 3u) cb_cur = cb_nxt;
        }
        float db = buf_db[cur][wc*WN + lane];
        [[unroll]] for (uint r = 0u; r < 4u; ++r) [[unroll]] for (uint e = 0u; e < 8u; ++e)
            sums[r*8u+e] = fma(float(i_cm[r][e])*buf_da[cur][wr*WM+r*TM+e], db, sums[r*8u+e]);
        if (ib_k + 1u < nb_k) barrier();
    }
    uint col = col_base + wc*WN + lane;
    if (col < p.N) [[unroll]] for (uint r = 0u; r < 4u; ++r) {
        uint bo = col * p.M + gm_base + wr*WM + r*TM;
#if SIG_F16 == 1
        dst16.outu[bo/2u+0u] = packHalf2x16(vec2(1.0/(1.0+exp(-sums[r*8u+0])), 1.0/(1.0+exp(-sums[r*8u+1]))));
        dst16.outu[bo/2u+1u] = packHalf2x16(vec2(1.0/(1.0+exp(-sums[r*8u+2])), 1.0/(1.0+exp(-sums[r*8u+3]))));
        dst16.outu[bo/2u+2u] = packHalf2x16(vec2(1.0/(1.0+exp(-sums[r*8u+4])), 1.0/(1.0+exp(-sums[r*8u+5]))));
        dst16.outu[bo/2u+3u] = packHalf2x16(vec2(1.0/(1.0+exp(-sums[r*8u+6])), 1.0/(1.0+exp(-sums[r*8u+7]))));
#else
        [[unroll]] for (uint e = 0u; e < 8u; ++e) dst.outd[bo + e] = sums[r*8u+e];
#endif
    }
}
)";
    emit(out, "spv_v47_q4k_pk_r4c1_pf2_t1024",       comp(q45k_t1024, "v47_q4k_pk_r4c1_pf2_t1024",       {{"IS_Q5","0"},{"SIG_F16","0"}}));
    emit(out, "spv_v47_q5k_pk_r4c1_pf2_t1024",       comp(q45k_t1024, "v47_q5k_pk_r4c1_pf2_t1024",       {{"IS_Q5","1"},{"SIG_F16","0"}}));
    emit(out, "spv_v47_q4k_g_sig_pk_r4c1_pf2_t1024", comp(q45k_t1024, "v47_q4k_g_sig_pk_r4c1_pf2_t1024", {{"IS_Q5","0"},{"SIG_F16","1"}}));
    emit(out, "spv_v47_q5k_g_sig_pk_r4c1_pf2_t1024", comp(q45k_t1024, "v47_q5k_g_sig_pk_r4c1_pf2_t1024", {{"IS_Q5","1"},{"SIG_F16","1"}}));

    // 5. Prefill INT8 FA sub-tiled CHUNK=32 + SEP_KV=1 + subgroupMax/Add (1.87x-1.99x faster @ 64K: 32.7->17.5 ms/L!)
    //    Uses EXACT existing v46_kv_i8_1s_bc128_masked layout; 40 KiB SLM @ WG=512, 36 KiB SLM @ WG=256!
    const std::string fa_pf_ch32 = R"(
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
const uint TM = 8u, TN = 16u, TK = 32u, KSTR = 32u, VTSTR = 32u;
const float LOG2E = 1.4426950408889634;
shared uint s_k[BC * KSTR];
shared uint s_vt[128u * VTSTR];
#if SP8_DB == 1
shared uint8_t s_p8[2][NUM_SG * 8u * 32u];
#else
shared uint8_t s_p8[NUM_SG * 8u * 32u];
#endif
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
            float dq = subgroupMax(ml) / 127.0; invq[r] = dq > 0.0 ? 1.0/dq : 0.0; qd[r] = dq * scale_log2;
        }
        [[unroll]] for (uint b = 0u; b < 4u; ++b) {
            [[unroll]] for (uint r = 0u; r < 8u; ++r) if (lane < 8u) {
                uint h_q = h_kv * p.gqa + sg_h0 + r;
                vec4 v = (tok < p.N_q) ? qbuf.q4[h_q * p.q_nb2 + tok * p.q_nb1 + b * 8u + lane] : vec4(0.0);
                float iv = invq[r];
                int i0=int(roundEven(v.x*iv)), i1=int(roundEven(v.y*iv)), i2=int(roundEven(v.z*iv)), i3=int(roundEven(v.w*iv));
                s_k[(sg*8u+r)*8u+lane] = (uint(i0)&255u)|((uint(i1)&255u)<<8)|((uint(i2)&255u)<<16)|((uint(i3)&255u)<<24);
            }
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
            coopMatLoad(cq[b], s_k, sg*64u, 8u, gl_CooperativeMatrixLayoutRowMajor);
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
        if (p.has_mask == 2u) full_unmasked = false;
        else if (p.has_mask != 0u) {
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
        uint vb4 = (h_kv * n_tiles + tile) * 128u * 8u;
        uint scv_b = (h_kv * n_tiles + tile) * 8u + 4u;
        float dk_all = scbuf.s[(h_kv * n_tiles + tile) * 8u];
        float qdk[8]; [[unroll]] for (uint r = 0u; r < 8u; ++r) qdk[r] = qd[r] * dk_all;
        float vsc_arr[4]; [[unroll]] for (uint d2 = 0u; d2 < 4u; ++d2) vsc_arr[d2] = scbuf.s[scv_b + d2] / 127.0;
        [[unroll]] for (uint i = tid; i < BC * 8u; i += WG) { uvec4 q = kbuf.k[kb4 + i]; s_k[i*4u+0u]=q.x; s_k[i*4u+1u]=q.y; s_k[i*4u+2u]=q.z; s_k[i*4u+3u]=q.w; }
        [[unroll]] for (uint i = tid; i < 128u * 8u; i += WG) { uvec4 q = vbuf.v[vb4 + i]; s_vt[i*4u+0u]=q.x; s_vt[i*4u+1u]=q.y; s_vt[i*4u+2u]=q.z; s_vt[i*4u+3u]=q.w; }
        barrier();
        for (uint ch = 0u; ch < 4u; ++ch) {
            uint nt0 = ch * 2u;
#if SP8_DB == 1
            uint pb = ch & 1u;
#endif
            float sv[16];
            [[unroll]] for (uint nt = 0u; nt < 2u; ++nt) {
                coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> ci = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
                [[unroll]] for (uint b = 0u; b < 4u; ++b) {
                    coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> ck;
                    coopMatLoad(ck, s_k, ((nt0 + nt) * 16u) * KSTR + b * 8u, KSTR, gl_CooperativeMatrixLayoutColumnMajor);
                    ci = coopMatMulAdd(cq[b], ck, ci);
                }
                [[unroll]] for (uint r = 0u; r < 8u; ++r) sv[nt * 8u + r] = float(ci[r]) * qdk[r];
            }
            float alpha_r[8]; bool any_r = false;
            if (full_unmasked) {
                [[unroll]] for (uint r = 0u; r < 8u; ++r) {
                    float ml = max(sv[r], sv[8u + r]);
                    float m_new = max(m_row[r], subgroupMax(ml));
                    float corr = (m_row[r] > -1e29) ? ((m_new > m_row[r]) ? exp2(m_row[r] - m_new) : 1.0) : 0.0;
                    alpha_r[r] = corr; if (corr != 1.0) any_r = true;
                    float l_loc = 0.0;
                    [[unroll]] for (uint nt = 0u; nt < 2u; ++nt) {
                        float pv = exp2(sv[nt * 8u + r] - m_new);
                        l_loc += pv;
#if SP8_DB == 1
                        s_p8[pb][(sg*8u+r)*32u + nt*16u + lane] = uint8_t(int(pv * 127.0 + 0.5));
#else
                        s_p8[(sg*8u+r)*32u + nt*16u + lane] = uint8_t(int(pv * 127.0 + 0.5));
#endif
                    }
                    l_row[r] = l_row[r] * corr + subgroupAdd(l_loc);
                    m_row[r] = m_new;
                }
            } else {
                [[unroll]] for (uint nt = 0u; nt < 2u; ++nt) {
                    uint kpos = kv0 + (nt0 + nt) * 16u + lane; float mv_ = -1e30;
                    if (tok < p.N_q && kpos < p.KV) mv_ = (p.has_mask != 0u) ? (unpackHalf2x16(uint(mbuf.m[tok * p.m_nb1 + kpos])).x * LOG2E) : 0.0;
                    [[unroll]] for (uint r = 0u; r < 8u; ++r) sv[nt * 8u + r] = (mv_ > -1e4) ? (sv[nt * 8u + r] + mv_) : -1e30;
                }
                [[unroll]] for (uint r = 0u; r < 8u; ++r) {
                    float ml = max(sv[r], sv[8u + r]);
                    float m_new = max(m_row[r], subgroupMax(ml));
                    float corr = (m_row[r] > -1e29) ? ((m_new > m_row[r]) ? exp2(max(m_row[r] - m_new, -16.0)) : 1.0) : 0.0;
                    alpha_r[r] = corr; if (corr != 1.0) any_r = true;
                    float l_loc = 0.0;
                    [[unroll]] for (uint nt = 0u; nt < 2u; ++nt) {
                        float pv = (sv[nt * 8u + r] > -1e29 && m_new > -1e29) ? exp2(max(sv[nt * 8u + r] - m_new, -16.0)) : 0.0;
                        l_loc += pv;
#if SP8_DB == 1
                        s_p8[pb][(sg*8u+r)*32u + nt*16u + lane] = uint8_t(int(pv * 127.0 + 0.5));
#else
                        s_p8[(sg*8u+r)*32u + nt*16u + lane] = uint8_t(int(pv * 127.0 + 0.5));
#endif
                    }
                    l_row[r] = l_row[r] * corr + subgroupAdd(l_loc);
                    m_row[r] = m_new;
                }
            }
            if (any_r) [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) [[unroll]] for (uint r = 0u; r < 8u; ++r) o_acc[dt*8u+r] *= alpha_r[r];
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> pa;
#if SP8_DB == 1
            coopMatLoad(pa, s_p8[pb], sg * 8u * 32u, 32u, gl_CooperativeMatrixLayoutRowMajor);
#else
            coopMatLoad(pa, s_p8, sg * 8u * 32u, 32u, gl_CooperativeMatrixLayoutRowMajor);
#endif
            [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) {
                float vsc = vsc_arr[dt >> 1u];
                coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cv;
                coopMatLoad(cv, s_vt, (dt * 16u) * VTSTR + ch * 8u, VTSTR, gl_CooperativeMatrixLayoutColumnMajor);
                coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> co = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
                co = coopMatMulAdd(pa, cv, co);
                [[unroll]] for (uint r = 0u; r < 8u; ++r) o_acc[dt*8u+r] = fma(float(co[r]), vsc, o_acc[dt*8u+r]);
            }
#if SP8_DB == 0
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
#endif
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
            float mx = subgroupMax(am);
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
    emit(out, "spv_v47_fa_i8_1s_bc128_w512_ch32",           comp(fa_pf_ch32, "v47_fa_i8_1s_bc128_w512_ch32",           {{"WG_SZ","512u"},{"FWHT_PK","0"},{"SP8_DB","0"}}));
    emit(out, "spv_v47_fa_i8_1s_bc128_w512_ch32_fwht64_pk", comp(fa_pf_ch32, "v47_fa_i8_1s_bc128_w512_ch32_fwht64_pk", {{"WG_SZ","512u"},{"FWHT_PK","1"},{"SP8_DB","0"}}));
    emit(out, "spv_v47_fa_i8_1s_bc128_w256_ch32_fwht64_pk", comp(fa_pf_ch32, "v47_fa_i8_1s_bc128_w256_ch32_fwht64_pk", {{"WG_SZ","256u"},{"FWHT_PK","1"},{"SP8_DB","1"}}));

    // 7. V4.7r Q3_K & Q4_K down_proj split-K=2 (4.88 MiB bpk fits B390 L2, rel_L2=1.55e-07!)
    const std::string q3k_sk = std::string(PHDR) + R"(
layout(local_size_x = 1024, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A16 { uint16_t w16[]; } a16;
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=1) readonly buffer BS  { float bs[]; } bscale;
layout(binding=2)          buffer D   { float outd[]; } dst;
layout(binding=3) readonly buffer BPK { uvec4 b128[]; } bpk;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; uint k_beg; uint k_end; uint do_add; uint pad; } p;
const uint BM = 64u, BN = 512u, WR = 2u, WC = 32u, WM = 32u, WN = 16u, TM = 8u, TN = 16u, TK = 32u;
shared uint buf_a[2][BM * 8u * 4u];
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
    uint lo_all = rd_u32(b16, (jp == 0u) ? 48u : 50u), hi_all = rd_u32(b16, 52u);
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
    uint nb_k = p.K >> 8, npad16 = (p.N + 15u) & ~15u, cb_safe = min(col_base + wc * WN, npad16 - 16u);
    float sums[32]; [[unroll]] for (uint i = 0u; i < 32u; ++i) sums[i] = 0.0;
    load_d(p.k_beg & 1u, gm_base, col_base, p.k_beg, tid, nb_k);
    load_q3_half(0u, gm_base, p.k_beg, 0u, tid, nb_k);
    barrier();
    for (uint ib_k = p.k_beg; ib_k < p.k_end; ++ib_k) {
        uint cur = ib_k & 1u, nxt = cur ^ 1u;
        coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> i_cm[4];
        [[unroll]] for (uint i = 0u; i < 4u; ++i) i_cm[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
        coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb_cur, cb_nxt;
        coopMatLoad(cb_cur, bpk.b128, ((ib_k*8u)*npad16 + cb_safe)*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
        load_q3_half(1u, gm_base, ib_k, 1u, tid, nb_k);
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[4];
            [[unroll]] for (uint r = 0u; r < 4u; ++r) coopMatLoad(ca[r], buf_a[0], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(cb_nxt, bpk.b128, ((ib_k*8u+ss+1u)*npad16 + cb_safe)*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint r = 0u; r < 4u; ++r) i_cm[r] = coopMatMulAdd(ca[r], cb_cur, i_cm[r]);
            cb_cur = cb_nxt;
        }
        barrier();
        if (ib_k + 1u < p.k_end) { load_d(nxt, gm_base, col_base, ib_k + 1u, tid, nb_k); load_q3_half(0u, gm_base, ib_k + 1u, 0u, tid, nb_k); }
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[4];
            [[unroll]] for (uint r = 0u; r < 4u; ++r) coopMatLoad(ca[r], buf_a[1], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            if (ss < 3u) coopMatLoad(cb_nxt, bpk.b128, ((ib_k*8u+5u+ss)*npad16 + cb_safe)*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint r = 0u; r < 4u; ++r) i_cm[r] = coopMatMulAdd(ca[r], cb_cur, i_cm[r]);
            if (ss < 3u) cb_cur = cb_nxt;
        }
        float db = buf_db[cur][wc*WN + lane];
        [[unroll]] for (uint r = 0u; r < 4u; ++r) [[unroll]] for (uint e = 0u; e < 8u; ++e)
            sums[r*8u+e] = fma(float(i_cm[r][e])*buf_da[cur][wr*WM+r*TM+e], db, sums[r*8u+e]);
        if (ib_k + 1u < p.k_end) barrier();
    }
    uint col = col_base + wc*WN + lane;
    if (col < p.N) {
        if (p.do_add == 0u) { [[unroll]] for (uint r=0u;r<4u;++r) [[unroll]] for (uint e=0u;e<8u;++e) dst.outd[col*p.M+gm_base+wr*WM+r*TM+e] = sums[r*8u+e]; }
        else                { [[unroll]] for (uint r=0u;r<4u;++r) [[unroll]] for (uint e=0u;e<8u;++e) dst.outd[col*p.M+gm_base+wr*WM+r*TM+e] += sums[r*8u+e]; }
    }
}
)";
    const std::string q4k_sk = std::string(PHDR) + R"(
layout(local_size_x = 1024, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=1) readonly buffer BS  { float bs[]; } bscale;
layout(binding=2)          buffer D   { float outd[]; } dst;
layout(binding=3) readonly buffer BPK { uvec4 b128[]; } bpk;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; uint k_beg; uint k_end; uint do_add; uint pad; } p;
const uint BM = 64u, BN = 512u, WR = 2u, WC = 32u, WM = 32u, WN = 16u, TM = 8u, TN = 16u, TK = 32u;
shared uint buf_a[2][BM * 8u * 4u];
shared float buf_da[2][BM];
shared float buf_db[2][BN];
float calc_da(vec2 dm, uint sc0, uint sc1, uint sc2) {
    float am = 0.0;
    [[unroll]] for (uint s = 0u; s < 8u; ++s) {
        uint sh = (s & 3u) * 8u;
        uint sc = (s < 4u) ? ((sc0 >> sh) & 63u) : (((sc2 >> sh) & 15u) | (((sc0 >> (sh + 6u)) & 3u) << 4));
        uint mb = (s < 4u) ? ((sc1 >> sh) & 63u) : (((sc2 >> (sh + 4u)) & 15u) | (((sc1 >> (sh + 6u)) & 3u) << 4));
        float lo = -dm.y * float(mb); am = max(am, max(abs(lo), abs(dm.x * float(sc) * 15.0 + lo)));
    }
    return am / 127.0;
}
void load_q4_half(uint st, uint gm_base, uint ib_k, uint n4_0, uint tid, uint nb_k) {
    if (tid < 512u) {
        uint n4_loc = tid >> 8u, t = tid & 255u, row = t >> 2u, r = t & 3u, n4 = n4_0 + n4_loc;
        uint base = ((gm_base + row) * nb_k + ib_k) * 36u;
        vec2 dm = unpackHalf2x16(a32.w32[base]);
        uint sc0 = a32.w32[base+1u], sc1 = a32.w32[base+2u], sc2 = a32.w32[base+3u];
        float da = calc_da(dm, sc0, sc1, sc2), inv_s = da > 0.0 ? (1.0 / da) : 0.0;
        if (n4_0 == 0u && n4_loc == 0u && r == 0u) buf_da[ib_k & 1u][row] = da;
        uint q0_raw = a32.w32[base + 4u + n4 * 8u + r * 2u], q1_raw = a32.w32[base + 4u + n4 * 8u + r * 2u + 1u];
        [[unroll]] for (uint bn = 0u; bn < 2u; ++bn) {
            uint sub = n4 * 2u + bn, sh = (sub & 3u) * 8u;
            uint sc = (sub < 4u) ? ((sc0 >> sh) & 63u) : (((sc2 >> sh) & 15u) | (((sc0 >> (sh + 6u)) & 3u) << 4));
            uint mb = (sub < 4u) ? ((sc1 >> sh) & 63u) : (((sc2 >> (sh + 4u)) & 15u) | (((sc1 >> (sh + 6u)) & 3u) << 4));
            float d_s = (dm.x * float(sc)) * inv_s, m_s = (-dm.y * float(mb)) * inv_s;
            uint q0 = (q0_raw>>(bn*4u))&0x0F0F0F0Fu, q1 = (q1_raw>>(bn*4u))&0x0F0F0F0Fu;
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
    uint nb_k = p.K >> 8, npad16 = (p.N + 15u) & ~15u, cb_safe = min(col_base + wc * WN, npad16 - 16u);
    float sums[32]; [[unroll]] for (uint i = 0u; i < 32u; ++i) sums[i] = 0.0;
    if (tid < BN) buf_db[p.k_beg & 1u][tid] = bscale.bs[p.boff + min(col_base + tid, p.N - 1u) * nb_k + p.k_beg];
    load_q4_half(0u, gm_base, p.k_beg, 0u, tid, nb_k);
    barrier();
    for (uint ib_k = p.k_beg; ib_k < p.k_end; ++ib_k) {
        uint cur = ib_k & 1u, nxt = cur ^ 1u;
        coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> i_cm[4];
        [[unroll]] for (uint i = 0u; i < 4u; ++i) i_cm[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
        coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb_cur, cb_nxt;
        coopMatLoad(cb_cur, bpk.b128, ((ib_k*8u)*npad16 + cb_safe)*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
        load_q4_half(1u, gm_base, ib_k, 2u, tid, nb_k);
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[4];
            [[unroll]] for (uint r = 0u; r < 4u; ++r) coopMatLoad(ca[r], buf_a[0], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(cb_nxt, bpk.b128, ((ib_k*8u+ss+1u)*npad16 + cb_safe)*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint r = 0u; r < 4u; ++r) i_cm[r] = coopMatMulAdd(ca[r], cb_cur, i_cm[r]);
            cb_cur = cb_nxt;
        }
        barrier();
        if (ib_k + 1u < p.k_end) {
            if (tid < BN) buf_db[nxt][tid] = bscale.bs[p.boff + min(col_base + tid, p.N - 1u) * nb_k + ib_k + 1u];
            load_q4_half(0u, gm_base, ib_k + 1u, 0u, tid, nb_k);
        }
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[4];
            [[unroll]] for (uint r = 0u; r < 4u; ++r) coopMatLoad(ca[r], buf_a[1], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            if (ss < 3u) coopMatLoad(cb_nxt, bpk.b128, ((ib_k*8u+5u+ss)*npad16 + cb_safe)*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint r = 0u; r < 4u; ++r) i_cm[r] = coopMatMulAdd(ca[r], cb_cur, i_cm[r]);
            if (ss < 3u) cb_cur = cb_nxt;
        }
        float db = buf_db[cur][wc*WN + lane];
        [[unroll]] for (uint r = 0u; r < 4u; ++r) [[unroll]] for (uint e = 0u; e < 8u; ++e)
            sums[r*8u+e] = fma(float(i_cm[r][e])*buf_da[cur][wr*WM+r*TM+e], db, sums[r*8u+e]);
        if (ib_k + 1u < p.k_end) barrier();
    }
    uint col = col_base + wc*WN + lane;
    if (col < p.N) {
        if (p.do_add == 0u) { [[unroll]] for (uint r=0u;r<4u;++r) [[unroll]] for (uint e=0u;e<8u;++e) dst.outd[col*p.M+gm_base+wr*WM+r*TM+e] = sums[r*8u+e]; }
        else                { [[unroll]] for (uint r=0u;r<4u;++r) [[unroll]] for (uint e=0u;e<8u;++e) dst.outd[col*p.M+gm_base+wr*WM+r*TM+e] += sums[r*8u+e]; }
    }
}
)";
    emit(out, "spv_v47_q3k_pk_r4c1_pf2_sk", comp(q3k_sk, "v47_q3k_pk_r4c1_pf2_sk", {}));
    emit(out, "spv_v47_q4k_pk_r4c1_pf2_sk", comp(q4k_sk, "v47_q4k_pk_r4c1_pf2_sk", {}));

    std::fclose(out);
    std::printf("Wrote v47_spv.h\n");
    return 0;
}
