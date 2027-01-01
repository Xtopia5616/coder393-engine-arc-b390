// Generate v50_spv.h (strictly isolated B390 V5.0 shaders):
//   1. spv_v50_fa_pf_p1_w256_db           : pure unmasked prefix (WG=256, SP8_DB=1, zero mask branch inside loop, 4-corner sentinel check)
//   2. spv_v50_fa_pf_p2_w256_db_fwht64_pk : masked tail + FWHT64 + sig16 + PACKED_B epilogue (fallback t_start=0 on sentinel)
//   3. spv_v50_fa_dec_i8qk_t128           : V4.9 INT8 Q4_0 QK + 5-shuf FP16 PV with PREF_K=0 (drops wk_next[9] across PV, -2.5% bit-exact)
//   4. spv_v50_rms_add_rms_pk_fq          : exact F32 RMS_NORM+MUL+ADD+PK with FAST_Q=1 ping-pong sh[32] (in-place residual safe!)
//   5. spv_v50_rms_add_rms_f16x_w128_pk   : FP16 branch x + WG=128 + FAST_Q=1 + s_x16[1664] (in-place residual safe!)
//   6. spv_v50_{q3k,q4k,q5k}_pk_r4c1_pf2_f16x : serp_half + buf_da[st_d] fix + uvec4 packed FP16 output (halves down/o write traffic!)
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

// 1. FA_PF P1: pure unmasked prefix [0, t_full_end), WG=256, SP8_DB=1, zero mask branch inside loop.
//    Wait: safe convex 4-corner check before loop sets t_full_end=0 & writes ml.y=-1.0 sentinel if non-causal!
static const char *V50_FA_PF_P1_W256_DB = R"(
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
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : enable
const uint WG = 256u, NUM_SG = 16u, TOKS_PER_WG = 8u, BC = 128u;
layout(local_size_x = WG, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly  buffer QF   { vec4 q4[]; } qbuf;
layout(binding=1) readonly  buffer KI8  { uvec4 k[]; } kbuf;
layout(binding=2) readonly  buffer VI8T { uvec4 v[]; } vbuf;
layout(binding=3) readonly  buffer SC   { float s[]; } scbuf;
layout(binding=4) readonly  buffer M16  { uint16_t m[]; } mbuf;
layout(binding=5) writeonly buffer OACC { float o[]; } oacc_out;
layout(binding=6) writeonly buffer ML   { vec2 ml[]; } ml_out;
layout(push_constant) uniform PC { uint N_q, KV, H_q, H_kv, gqa, q_nb1, q_nb2, m_nb1, k_nb1_u16, k_nb2_u16, v_nb1_u16, v_nb2_u16; float scale; uint has_mask, pad0, pad1; } p;
const uint TM = 8u, TN = 16u, TK = 32u, KSTR = 32u, VTSTR = 32u;
const float LOG2E = 1.4426950408889634;
shared uint s_k[BC * KSTR];
shared uint s_vt[128u * VTSTR];
shared uint8_t s_p8[2][NUM_SG * 8u * 32u];
void main() {
    uint tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint lin = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint h_kv = lin % p.H_kv, tok_base = (lin / p.H_kv) * TOKS_PER_WG;
    uint tok = tok_base + (sg >> 1u), sg_h0 = (sg & 1u) * 8u;
    uint n_tiles = (p.KV + BC - 1u) / BC;
    uint t_full_end = (p.has_mask != 0u && p.KV > p.N_q) ? min(n_tiles, (p.KV - p.N_q) / BC) : (p.KV / BC);
    bool mask_ok = true;
    if (p.has_mask != 0u && t_full_end > 0u) {
        uint tok_lo = min(tok_base, p.N_q - 1u), tok_hi = min(tok_base + TOKS_PER_WG - 1u, p.N_q - 1u);
        uint k1 = t_full_end * BC - 1u;
        mask_ok = (unpackHalf2x16(uint(mbuf.m[tok_lo * p.m_nb1])).x == 0.0 &&
                   unpackHalf2x16(uint(mbuf.m[tok_hi * p.m_nb1])).x == 0.0 &&
                   unpackHalf2x16(uint(mbuf.m[tok_lo * p.m_nb1 + k1])).x == 0.0 &&
                   unpackHalf2x16(uint(mbuf.m[tok_hi * p.m_nb1 + k1])).x == 0.0);
        if (!mask_ok) t_full_end = 0u;
    }
    float scale_log2 = p.scale * LOG2E; float qd[8];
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
    for (uint tile = 0u; tile < t_full_end; ++tile) {
        uint kb4 = (h_kv * n_tiles + tile) * BC * 8u, vb4 = (h_kv * n_tiles + tile) * 128u * 8u;
        uint scv_b = (h_kv * n_tiles + tile) * 8u + 4u;
        float dk_all = scbuf.s[(h_kv * n_tiles + tile) * 8u];
        float qdk[8]; [[unroll]] for (uint r = 0u; r < 8u; ++r) qdk[r] = qd[r] * dk_all;
        float vsc_arr[4]; [[unroll]] for (uint d2 = 0u; d2 < 4u; ++d2) vsc_arr[d2] = scbuf.s[scv_b + d2] / 127.0;
        [[unroll]] for (uint i = tid; i < BC * 8u; i += WG) { uvec4 q = kbuf.k[kb4 + i]; s_k[i*4u+0u]=q.x; s_k[i*4u+1u]=q.y; s_k[i*4u+2u]=q.z; s_k[i*4u+3u]=q.w; }
        [[unroll]] for (uint i = tid; i < 128u * 8u; i += WG) { uvec4 q = vbuf.v[vb4 + i]; s_vt[i*4u+0u]=q.x; s_vt[i*4u+1u]=q.y; s_vt[i*4u+2u]=q.z; s_vt[i*4u+3u]=q.w; }
        barrier();
        for (uint ch = 0u; ch < 4u; ++ch) {
            uint nt0 = ch * 2u, pb = ch & 1u; float sv[16];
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
            [[unroll]] for (uint r = 0u; r < 8u; ++r) {
                float ml = max(sv[r], sv[8u + r]);
                float m_new = max(m_row[r], subgroupMax(ml));
                float corr = (m_row[r] > -1e29) ? ((m_new > m_row[r]) ? exp2(m_row[r] - m_new) : 1.0) : 0.0;
                alpha_r[r] = corr; if (corr != 1.0) any_r = true;
                float l_loc = 0.0;
                [[unroll]] for (uint nt = 0u; nt < 2u; ++nt) {
                    float pv = exp2(sv[nt * 8u + r] - m_new); l_loc += pv;
                    s_p8[pb][(sg*8u+r)*32u + nt*16u + lane] = uint8_t(int(pv * 127.0 + 0.5));
                }
                l_row[r] = l_row[r] * corr + subgroupAdd(l_loc); m_row[r] = m_new;
            }
            if (any_r) [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) [[unroll]] for (uint r = 0u; r < 8u; ++r) o_acc[dt*8u+r] *= alpha_r[r];
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> pa;
            coopMatLoad(pa, s_p8[pb], sg * 8u * 32u, 32u, gl_CooperativeMatrixLayoutRowMajor);
            [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) {
                float vsc = vsc_arr[dt >> 1u];
                coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cv;
                coopMatLoad(cv, s_vt, (dt * 16u) * VTSTR + ch * 8u, VTSTR, gl_CooperativeMatrixLayoutColumnMajor);
                coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> co = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
                co = coopMatMulAdd(pa, cv, co);
                [[unroll]] for (uint r = 0u; r < 8u; ++r) o_acc[dt*8u+r] = fma(float(co[r]), vsc, o_acc[dt*8u+r]);
            }
        }
        if (tile + 1u < t_full_end) barrier();
    }
    if (tok < p.N_q) {
        [[unroll]] for (uint r = 0u; r < 8u; ++r) {
            uint h_q = h_kv * p.gqa + sg_h0 + r, hi = tok * p.H_q + h_q;
            [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) oacc_out.o[(hi * 8u + dt) * 16u + lane] = mask_ok ? o_acc[dt * 8u + r] : 0.0;
            if (lane == 0u) ml_out.ml[hi] = mask_ok ? vec2(m_row[r], l_row[r]) : vec2(-1e30, -1.0);
        }
    }
}
)";

// 2. FA_PF P2: masked tail [t_start, n_tiles) + FWHT64 + sig16 + PACKED_B epilogue.
//    Wait: if P1 wrote ml.y=-1.0 (non-causal), P2 safely falls back to t_start=0 using the exact same 4-corner check!
static const char *V50_FA_PF_P2_W256_DB_FWHT64_PK = R"(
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
#extension GL_KHR_shader_subgroup_clustered : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : enable
const uint WG = 256u, NUM_SG = 16u, TOKS_PER_WG = 8u, BC = 128u;
layout(local_size_x = WG, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly  buffer QF   { vec4 q4[]; } qbuf;
layout(binding=1) readonly  buffer KI8  { uvec4 k[]; } kbuf;
layout(binding=2) readonly  buffer VI8T { uvec4 v[]; } vbuf;
layout(binding=3) readonly  buffer SC   { float s[]; } scbuf;
layout(binding=4) readonly  buffer M16  { uint16_t m[]; } mbuf;
layout(binding=5) readonly  buffer S16  { uint16_t s[]; } sig16;
layout(binding=6) writeonly buffer QU   { uint q[]; } qout;
layout(binding=6) writeonly buffer QFO  { float d[]; } dout;
layout(binding=7) readonly  buffer OACC { float o[]; } oacc_in;
layout(binding=8) readonly  buffer ML   { vec2 ml[]; } ml_in;
layout(push_constant) uniform PC { uint N_q, KV, H_q, H_kv, gqa, q_nb1, q_nb2, m_nb1, k_nb1_u16, k_nb2_u16, v_nb1_u16, v_nb2_u16; float scale; uint has_mask, pad0, pad1; } p;
const uint TM = 8u, TN = 16u, TK = 32u, KSTR = 32u, VTSTR = 32u;
const float LOG2E = 1.4426950408889634;
shared uint s_k[BC * KSTR];
shared uint s_vt[128u * VTSTR];
shared uint8_t s_p8[2][NUM_SG * 8u * 32u];
void main() {
    uint tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint lin = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint h_kv = lin % p.H_kv, tok_base = (lin / p.H_kv) * TOKS_PER_WG;
    uint tok = tok_base + (sg >> 1u), sg_h0 = (sg & 1u) * 8u;
    uint n_tiles = (p.KV + BC - 1u) / BC;
    uint t_full_end = (p.has_mask != 0u && p.KV > p.N_q) ? min(n_tiles, (p.KV - p.N_q) / BC) : (p.KV / BC);
    uint t_start = 0u;
    if (t_full_end > 0u && tok_base < p.N_q) {
        uint tok_lo = min(tok_base, p.N_q - 1u), tok_hi = min(tok_base + TOKS_PER_WG - 1u, p.N_q - 1u);
        uint k1 = t_full_end * BC - 1u;
        bool ok = (p.has_mask == 0u) || (unpackHalf2x16(uint(mbuf.m[tok_lo * p.m_nb1])).x == 0.0 &&
                   unpackHalf2x16(uint(mbuf.m[tok_hi * p.m_nb1])).x == 0.0 &&
                   unpackHalf2x16(uint(mbuf.m[tok_lo * p.m_nb1 + k1])).x == 0.0 &&
                   unpackHalf2x16(uint(mbuf.m[tok_hi * p.m_nb1 + k1])).x == 0.0);
        t_start = ok ? t_full_end : 0u;
    }
    float o_acc[64]; float m_row[8], l_row[8];
    if (tok < p.N_q && t_start > 0u) {
        [[unroll]] for (uint r = 0u; r < 8u; ++r) {
            uint hi = tok * p.H_q + h_kv * p.gqa + sg_h0 + r;
            vec2 mlv = ml_in.ml[hi]; m_row[r] = mlv.x; l_row[r] = mlv.y;
            [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) o_acc[dt * 8u + r] = oacc_in.o[(hi * 8u + dt) * 16u + lane];
        }
    } else { [[unroll]] for (uint r=0u;r<8u;++r){m_row[r]=-1e30;l_row[r]=0.0;} [[unroll]] for (uint i=0u;i<64u;++i) o_acc[i]=0.0; }
    float scale_log2 = p.scale * LOG2E; float qd[8];
    coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> cq[4];
    if (t_start < n_tiles) {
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
        barrier();
        for (uint tile = t_start; tile < n_tiles; ++tile) {
            uint kv0 = tile * BC;
            if (p.has_mask == 1u && t_start == 0u) {
                uint tok_lo = min(tok_base, p.N_q - 1u), tok_hi = min(tok_base + TOKS_PER_WG - 1u, p.N_q - 1u);
                uint kv_last = min(kv0 + BC - 1u, p.KV - 1u);
                float m_lo0 = unpackHalf2x16(uint(mbuf.m[tok_lo * p.m_nb1 + kv0])).x;
                float m_hi0 = unpackHalf2x16(uint(mbuf.m[tok_hi * p.m_nb1 + kv0])).x;
                float m_lo1 = unpackHalf2x16(uint(mbuf.m[tok_lo * p.m_nb1 + kv_last])).x;
                float m_hi1 = unpackHalf2x16(uint(mbuf.m[tok_hi * p.m_nb1 + kv_last])).x;
                if (kv0 > 0u && m_lo0 < -1e4 && m_hi0 < -1e4 && m_lo1 < -1e4 && m_hi1 < -1e4) continue;
            }
            uint kb4 = (h_kv * n_tiles + tile) * BC * 8u, vb4 = (h_kv * n_tiles + tile) * 128u * 8u;
            uint scv_b = (h_kv * n_tiles + tile) * 8u + 4u;
            float dk_all = scbuf.s[(h_kv * n_tiles + tile) * 8u];
            float qdk[8]; [[unroll]] for (uint r = 0u; r < 8u; ++r) qdk[r] = qd[r] * dk_all;
            float vsc_arr[4]; [[unroll]] for (uint d2 = 0u; d2 < 4u; ++d2) vsc_arr[d2] = scbuf.s[scv_b + d2] / 127.0;
            [[unroll]] for (uint i = tid; i < BC * 8u; i += WG) { uvec4 q = kbuf.k[kb4 + i]; s_k[i*4u+0u]=q.x; s_k[i*4u+1u]=q.y; s_k[i*4u+2u]=q.z; s_k[i*4u+3u]=q.w; }
            [[unroll]] for (uint i = tid; i < 128u * 8u; i += WG) { uvec4 q = vbuf.v[vb4 + i]; s_vt[i*4u+0u]=q.x; s_vt[i*4u+1u]=q.y; s_vt[i*4u+2u]=q.z; s_vt[i*4u+3u]=q.w; }
            barrier();
            for (uint ch = 0u; ch < 4u; ++ch) {
                uint nt0 = ch * 2u, pb = ch & 1u; float sv[16];
                [[unroll]] for (uint nt = 0u; nt < 2u; ++nt) {
                    coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> ci = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
                    [[unroll]] for (uint b = 0u; b < 4u; ++b) {
                        coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> ck;
                        coopMatLoad(ck, s_k, ((nt0 + nt) * 16u) * KSTR + b * 8u, KSTR, gl_CooperativeMatrixLayoutColumnMajor);
                        ci = coopMatMulAdd(cq[b], ck, ci);
                    }
                    uint kpos = kv0 + (nt0 + nt) * 16u + lane; float mv_ = -1e30;
                    if (tok < p.N_q && kpos < p.KV) mv_ = (p.has_mask != 0u) ? (unpackHalf2x16(uint(mbuf.m[tok * p.m_nb1 + kpos])).x * LOG2E) : 0.0;
                    [[unroll]] for (uint r = 0u; r < 8u; ++r) sv[nt * 8u + r] = (mv_ > -1e4) ? (float(ci[r]) * qdk[r] + mv_) : -1e30;
                }
                float alpha_r[8]; bool any_r = false;
                [[unroll]] for (uint r = 0u; r < 8u; ++r) {
                    float ml = max(sv[r], sv[8u + r]);
                    float m_new = max(m_row[r], subgroupMax(ml));
                    float corr = (m_row[r] > -1e29) ? ((m_new > m_row[r]) ? exp2(max(m_row[r] - m_new, -16.0)) : 1.0) : 0.0;
                    alpha_r[r] = corr; if (corr != 1.0) any_r = true;
                    float l_loc = 0.0;
                    [[unroll]] for (uint nt = 0u; nt < 2u; ++nt) {
                        float pv = (sv[nt * 8u + r] > -1e29 && m_new > -1e29) ? exp2(max(sv[nt * 8u + r] - m_new, -16.0)) : 0.0;
                        l_loc += pv; s_p8[pb][(sg*8u+r)*32u + nt*16u + lane] = uint8_t(int(pv * 127.0 + 0.5));
                    }
                    l_row[r] = l_row[r] * corr + subgroupAdd(l_loc); m_row[r] = m_new;
                }
                if (any_r) [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) [[unroll]] for (uint r = 0u; r < 8u; ++r) o_acc[dt*8u+r] *= alpha_r[r];
                controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
                coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> pa;
                coopMatLoad(pa, s_p8[pb], sg * 8u * 32u, 32u, gl_CooperativeMatrixLayoutRowMajor);
                [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) {
                    float vsc = vsc_arr[dt >> 1u];
                    coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cv;
                    coopMatLoad(cv, s_vt, (dt * 16u) * VTSTR + ch * 8u, VTSTR, gl_CooperativeMatrixLayoutColumnMajor);
                    coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> co = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
                    co = coopMatMulAdd(pa, cv, co);
                    [[unroll]] for (uint r = 0u; r < 8u; ++r) o_acc[dt*8u+r] = fma(float(co[r]), vsc, o_acc[dt*8u+r]);
                }
            }
            if (tile + 1u < n_tiles) barrier();
        }
    }
    if (tok < p.N_q) {
        uint qboff = p.pad0, npad16 = p.pad1, bsh = (lane & 3u) * 8u;
        [[unroll]] for (uint rp = 0u; rp < 4u; ++rp) {
            uint h0 = h_kv * p.gqa + sg_h0 + rp * 2u;
            float inv0 = (l_row[rp*2u+0u] > 0.0) ? (0.125 / l_row[rp*2u+0u]) : 0.0;
            float inv1 = (l_row[rp*2u+1u] > 0.0) ? (0.125 / l_row[rp*2u+1u]) : 0.0;
            float v0[8], v1[8];
            [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) { v0[dt] = o_acc[dt*8u+rp*2u+0u]*inv0; v1[dt] = o_acc[dt*8u+rp*2u+1u]*inv1; }
            [[unroll]] for (uint hh = 1u; hh < 16u; hh <<= 1u) { bool up=(lane&hh)==0u; [[unroll]] for (uint dt=0u;dt<8u;++dt){ float a0=v0[dt],b0=subgroupShuffleXor(a0,hh);v0[dt]=up?(a0+b0):(b0-a0); float a1=v1[dt],b1=subgroupShuffleXor(a1,hh);v1[dt]=up?(a1+b1):(b1-a1); } }
            [[unroll]] for (uint hf=0u;hf<8u;hf+=4u){ float a,b; a=v0[hf];b=v0[hf+1];v0[hf]=a+b;v0[hf+1]=a-b;a=v0[hf+2];b=v0[hf+3];v0[hf+2]=a+b;v0[hf+3]=a-b;a=v0[hf];b=v0[hf+2];v0[hf]=a+b;v0[hf+2]=a-b;a=v0[hf+1];b=v0[hf+3];v0[hf+1]=a+b;v0[hf+3]=a-b; a=v1[hf];b=v1[hf+1];v1[hf]=a+b;v1[hf+1]=a-b;a=v1[hf+2];b=v1[hf+3];v1[hf+2]=a+b;v1[hf+3]=a-b;a=v1[hf];b=v1[hf+2];v1[hf]=a+b;v1[hf+2]=a-b;a=v1[hf+1];b=v1[hf+3];v1[hf+1]=a+b;v1[hf+3]=a-b; }
            float am = 0.0;
            [[unroll]] for (uint dt=0u;dt<8u;++dt){ uint d_idx=dt*16u+lane; float sg0=unpackHalf2x16(uint(sig16.s[(tok*p.H_q+h0+0u)*128u+d_idx])).x, sg1=unpackHalf2x16(uint(sig16.s[(tok*p.H_q+h0+1u)*128u+d_idx])).x; v0[dt]*=sg0; v1[dt]*=sg1; am=max(am,max(abs(v0[dt]),abs(v1[dt]))); }
            float mx=subgroupMax(am), d=mx/127.0, id=d>0.0?(1.0/d):0.0;
            [[unroll]] for (uint dt=0u;dt<8u;++dt){ int i0=clamp(int(roundEven(v0[dt]*id)),-127,127), i1=clamp(int(roundEven(v1[dt]*id)),-127,127); uint pk0=subgroupClusteredOr((uint(i0)&255u)<<bsh,4u), pk1=subgroupClusteredOr((uint(i1)&255u)<<bsh,4u); if((lane&3u)==0u){ uint w=(dt&1u)*4u+(lane>>2u), kt0=(h0+0u)*4u+(dt>>1u), kt1=(h0+1u)*4u+(dt>>1u); qout.q[(kt0*npad16+tok)*8u+w]=pk0; qout.q[(kt1*npad16+tok)*8u+w]=pk1; } }
            if (lane == 0u) dout.d[qboff + tok * 16u + (h0 >> 1u)] = d;
        }
    }
}
)";

// 3. FA_DEC: V4.9 INT8 Q4_0 QK + 5-shuf FP16 PV, with PREF_K=0 (drops wk_next[9] live across PV, bit-exact rel=0.00e+00, -2.5%!)
static const char *V50_FA_DEC_I8QK_T128 = R"(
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
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : enable
const uint WG = 256u, NUM_SG = 16u, TILE = 128u, TM = 8u, TN = 16u, TK8 = 32u, TK16 = 16u, NT = 8u;
const uint KSTR_U32 = 32u, VTSTR_U32 = 64u;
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
#ifdef B390_BATCH_ATTN
shared uint tile_hint[96];
#endif
#ifndef B390_BATCH_ATTN
shared float16_t s_dk[TILE * 4u];
#endif
uint pack_nib4_lo(uint raw) {
#ifdef B390_BATCH_ATTN
    // Each byte stays in [120,135]. Flip its sign bit for signed Q4_0.
    return ((raw & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;
#else
    int a=int(raw&15u)-8, b=int((raw>>8u)&15u)-8, c=int((raw>>16u)&15u)-8, d=int((raw>>24u)&15u)-8;
    return (uint(a)&255u)|((uint(b)&255u)<<8)|((uint(c)&255u)<<16)|((uint(d)&255u)<<24);
#endif
}
void unpack_k_i8(uint w[9], uint t, uint pr, bool valid) {
    uint base = t * KSTR_U32 + pr * 16u;
    if (valid) {
#ifdef B390_BATCH_ATTN
        // The INT8 key tile occupies only the lower half of s_kv.
        // All reads finish at the existing barrier before FP16 values overwrite it.
        s_kv[TILE * KSTR_U32 + t * 2u + pr] = (w[0] & 0xffffu) | (w[4] & 0xffff0000u);
#else
        s_dk[t * 4u + pr * 2u + 0u] = unpackFloat2x16(w[0]).x;
        s_dk[t * 4u + pr * 2u + 1u] = unpackFloat2x16(w[4] >> 16u).x;
#endif
        [[unroll]] for (uint j = 0u; j < 4u; ++j) {
            uint r0 = (w[j] >> 16u) | (w[j + 1u] << 16u), r1 = w[5u + j];
            s_kv[base + j]      = pack_nib4_lo(r0);
            s_kv[base + 4u + j] = pack_nib4_lo(r0 >> 4u);
            s_kv[base + 8u + j] = pack_nib4_lo(r1);
            s_kv[base + 12u + j] = pack_nib4_lo(r1 >> 4u);
        }
    } else {
#ifdef B390_BATCH_ATTN
        s_kv[TILE * KSTR_U32 + t * 2u + pr] = 0u;
#else
        s_dk[t * 4u + pr * 2u + 0u] = float16_t(0.0);
        s_dk[t * 4u + pr * 2u + 1u] = float16_t(0.0);
#endif
        [[unroll]] for (uint j = 0u; j < 16u; ++j) s_kv[base + j] = 0u;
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
    float16_t da  = va_ok ? unpackFloat2x16(is_odd_half ? (wa[0] >> 16u) : wa[0]).x : float16_t(0.0);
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
    bool odd_c = ((c & 1u) != 0u); uint w_mine[5], w_peer[5];
    [[unroll]] for (uint i = 0u; i < 5u; ++i) {
        uint send_v = odd_c ? w_v[i] : w_v[4u + i];
        uint recv_v = subgroupShuffleXor(send_v, 2u);
        w_mine[i] = odd_c ? w_v[4u + i] : w_v[i];
        w_peer[i] = recv_v;
    }
    bool v_peer = (kv0 + (c ^ 1u) < p.KV); uint chalf = (c >> 1u), db = pr * 64u + (odd_c ? 32u : 0u);
    uint wa[5], wb[5]; bool va_ok, vb_ok;
    if (!odd_c) { [[unroll]] for(uint i=0u;i<5u;++i){wa[i]=w_mine[i];wb[i]=w_peer[i];} va_ok=v_valid; vb_ok=v_peer; }
    else        { [[unroll]] for(uint i=0u;i<5u;++i){wa[i]=w_peer[i];wb[i]=w_mine[i];} va_ok=v_peer;  vb_ok=v_valid; }
    unpack_v_pair_direct(wa, wb, db, chalf, va_ok, vb_ok, odd_c);
}
void main() {
    uint tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint h_kv = gl_WorkGroupID.x, split = gl_WorkGroupID.y;
    uint q_off = p.q_off + gl_WorkGroupID.z * 8u;
    uint h_q = h_kv * p.gqa + sg;
    uint n_tiles = (p.KV + TILE - 1u) / TILE, tiles_per = (n_tiles + p.n_splits - 1u) / p.n_splits;
    uint t_beg = split * tiles_per, t_end = min(t_beg + tiles_per, n_tiles);
#ifdef B390_BATCH_ATTN
    // One subgroup scans one complete tile. A visibility bit means that
    // at least one key may be visible in this row. A high bit marks any
    // nonzero mask entry. Classify only uniformly hidden or zero rows.
    const bool classify = p.has_mask == 2u && p.KV >= 4096u && tiles_per <= 96u;
    if (classify) {
        for (uint t = t_beg + sg; t < t_end; t += NUM_SG) {
            uint bits = 0u;
            const uint offset = t * TILE + lane;
            for (uint i = q_off; i < min(q_off + 8u, p.N_q); ++i) {
                uint visible = 0u, nonzero = 0u;
                [[unroll]] for (uint j = 0u; j < TILE; j += 16u) {
                    uint val = offset + j < p.KV ? uint(mbuf.m[i * p.m_nb1 + offset + j]) : 0xfc00u;
                    visible |= val ^ 0xfc00u;
                    nonzero |= val;
                }
                uint flags = (visible != 0u ? 1u : 0u) | (nonzero != 0u ? 256u : 0u);
                bits |= flags << (i - q_off);
            }
            bits = subgroupOr(bits);
            if (lane == 0u) tile_hint[t - t_beg] = bits;
        }
    }
#endif
    float scale_log2 = p.scale * LOG2E;
    uint k_nb1_u32 = p.k_nb1_u16 >> 1u, k_nb2_u32 = p.k_nb2_u16 >> 1u;
    uint v_nb1_u32 = p.v_nb1_u16 >> 1u, v_nb2_u32 = p.v_nb2_u16 >> 1u;
    float qd[8], invq[8];
    [[unroll]] for (uint r = 0u; r < 8u; ++r) {
        uint tok = q_off + r; float ml = 0.0;
        if (tok < p.N_q) [[unroll]] for (uint j = 0u; j < 2u; ++j) {
            vec4 v = qbuf.q4[h_q * p.q_nb2 + tok * p.q_nb1 + lane + j * 16u];
            ml = max(ml, max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w))));
        }
        float dq = subgroupMax(ml) / 127.0; invq[r] = (dq > 0.0) ? (1.0 / dq) : 0.0; qd[r] = dq * scale_log2;
    }
    coopmat<int8_t, gl_ScopeSubgroup, TM, TK8, gl_MatrixUseA> cq[4];
    [[unroll]] for (uint b = 0u; b < 4u; ++b) {
        [[unroll]] for (uint r = 0u; r < 8u; ++r) if (lane < 8u) {
            uint tok = q_off + r;
            vec4 v = (tok < p.N_q) ? qbuf.q4[h_q * p.q_nb2 + tok * p.q_nb1 + b * 8u + lane] : vec4(0.0);
            float iv = invq[r];
            int i0=int(roundEven(v.x*iv)), i1=int(roundEven(v.y*iv)), i2=int(roundEven(v.z*iv)), i3=int(roundEven(v.w*iv));
            s_kv[(sg * 8u + r) * 8u + lane] = (uint(i0)&255u)|((uint(i1)&255u)<<8)|((uint(i2)&255u)<<16)|((uint(i3)&255u)<<24);
        }
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
        coopMatLoad(cq[b], s_kv, sg * 64u, 8u, gl_CooperativeMatrixLayoutRowMajor);
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
    }
    barrier();
    coopmat<float16_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> co[8];
    [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) co[dt] = coopmat<float16_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(float16_t(0.0));
    float m_row[8], l_row[8];
    [[unroll]] for (uint r = 0u; r < 8u; ++r) { m_row[r] = -1e30; l_row[r] = 0.0; }
    uint kv_pi_c = tid >> 1u, kv_pi_pr = tid & 1u;
    uint t_full_end = t_beg;
    if (t_beg < t_end && p.has_mask != 2u) {
        uint cand = (p.has_mask != 0u) ? ((p.KV > p.N_q) ? min(t_end, (p.KV - p.N_q) / TILE) : t_beg) : min(t_end, p.KV / TILE);
        if (cand > t_beg) {
            bool all_zero = true;
            if (p.has_mask != 0u) {
                uint tl = min(q_off, p.N_q - 1u), th = min(q_off + 7u, p.N_q - 1u);
                uint k0 = t_beg * TILE, k1 = cand * TILE - 1u;
                all_zero = (unpackHalf2x16(uint(mbuf.m[tl * p.m_nb1 + k0])).x == 0.0 &&
                            unpackHalf2x16(uint(mbuf.m[th * p.m_nb1 + k0])).x == 0.0 &&
                            unpackHalf2x16(uint(mbuf.m[tl * p.m_nb1 + k1])).x == 0.0 &&
                            unpackHalf2x16(uint(mbuf.m[th * p.m_nb1 + k1])).x == 0.0);
            }
            if (all_zero) t_full_end = cand;
        }
    }
    for (uint tile = t_beg; tile < t_full_end; ++tile) {
        uint kv0 = tile * TILE;
        uint w_k[9], w_v[9];
        uint kb = (kv0 + kv_pi_c) * k_nb1_u32 + h_kv * k_nb2_u32 + kv_pi_pr * 9u;
        uint vb = (kv0 + kv_pi_c) * v_nb1_u32 + h_kv * v_nb2_u32 + kv_pi_pr * 9u;
        [[unroll]] for (uint i = 0u; i < 9u; ++i) { w_k[i] = kbuf.u32[kb + i]; w_v[i] = vbuf.u32[vb + i]; }
        unpack_k_i8(w_k, kv_pi_c, kv_pi_pr, true);
        barrier();
        float sv[NT * 8u];
        [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
            float acc[8]; [[unroll]] for (uint r = 0u; r < 8u; ++r) acc[r] = 0.0;
            uint dkb = (nt * 16u + lane) * 4u;
            [[unroll]] for (uint b = 0u; b < 4u; ++b) {
                coopmat<int8_t, gl_ScopeSubgroup, TK8, TN, gl_MatrixUseB> ck;
                coopMatLoad(ck, s_kv, (nt * 16u) * KSTR_U32 + b * 8u, KSTR_U32, gl_CooperativeMatrixLayoutColumnMajor);
                coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> ci = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
                ci = coopMatMulAdd(cq[b], ck, ci);
#ifdef B390_BATCH_ATTN
                float d = float(unpackFloat2x16(s_kv[TILE * KSTR_U32 + ((dkb + b) >> 1u)])[b & 1u]);
#else
                float d = float(s_dk[dkb + b]);
#endif
                [[unroll]] for (uint r = 0u; r < 8u; ++r) acc[r] = fma(float(ci[r]), qd[r] * d, acc[r]);
            }
            [[unroll]] for (uint r = 0u; r < 8u; ++r) sv[nt * 8u + r] = acc[r];
        }
        barrier();
        unpack_v_5shuf(w_v, kv_pi_c, kv_pi_pr, kv0, true);
        [[unroll]] for (uint r = 0u; r < 8u; ++r) {
            float ml = sv[r]; [[unroll]] for (uint nt = 1u; nt < NT; ++nt) ml = max(ml, sv[nt * 8u + r]);
            float mn = max(m_row[r], subgroupMax(ml)), corr = (m_row[r] > -1e29) ? exp2(m_row[r] - mn) : 0.0, ll = 0.0;
            [[unroll]] for (uint nt = 0u; nt < NT; ++nt) { float pv = exp2(sv[nt * 8u + r] - mn); ll += pv; sv[nt * 8u + r] = pv; }
            l_row[r] = l_row[r] * corr + subgroupAdd(ll); m_row[r] = mn;
            float16_t ch = float16_t(corr); if (corr != 1.0) [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) co[dt][r] *= ch;
        }
        barrier();
        [[unroll]] for (uint ks = 0u; ks < NT; ++ks) {
            coopmat<float16_t, gl_ScopeSubgroup, TM, TK16, gl_MatrixUseA> pa;
            [[unroll]] for (uint r = 0u; r < 8u; ++r) pa[r] = float16_t(sv[ks * 8u + r]);
            [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) {
                coopmat<float16_t, gl_ScopeSubgroup, TK16, TN, gl_MatrixUseB> cv;
                coopMatLoad(cv, s_kv, (dt * 16u) * VTSTR_U32 + ks * 8u, VTSTR_U32, gl_CooperativeMatrixLayoutColumnMajor);
                co[dt] = coopMatMulAdd(pa, cv, co[dt]);
            }
        }
        if (tile + 1u < t_end) barrier();
    }
    for (uint tile = t_full_end; tile < t_end; ++tile) {
#ifdef B390_BATCH_ATTN
        uint hint = classify ? tile_hint[tile - t_beg] : 0xffffu;
        if ((hint & 255u) == 0u) continue;
#endif
        uint kv0 = tile * TILE;
        bool v_valid = (kv0 + kv_pi_c < p.KV);
        uint w_k[9], w_v[9];
        if (v_valid) {
            uint kb = (kv0 + kv_pi_c) * k_nb1_u32 + h_kv * k_nb2_u32 + kv_pi_pr * 9u;
            uint vb = (kv0 + kv_pi_c) * v_nb1_u32 + h_kv * v_nb2_u32 + kv_pi_pr * 9u;
            [[unroll]] for (uint i = 0u; i < 9u; ++i) { w_k[i] = kbuf.u32[kb + i]; w_v[i] = vbuf.u32[vb + i]; }
        } else { [[unroll]] for (uint i = 0u; i < 9u; ++i) { w_k[i] = 0u; w_v[i] = 0u; } }
        unpack_k_i8(w_k, kv_pi_c, kv_pi_pr, v_valid);
        barrier();
        float sv[NT * 8u];
        [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
            float acc[8]; [[unroll]] for (uint r = 0u; r < 8u; ++r) acc[r] = 0.0;
            uint dkb = (nt * 16u + lane) * 4u;
            [[unroll]] for (uint b = 0u; b < 4u; ++b) {
                coopmat<int8_t, gl_ScopeSubgroup, TK8, TN, gl_MatrixUseB> ck;
                coopMatLoad(ck, s_kv, (nt * 16u) * KSTR_U32 + b * 8u, KSTR_U32, gl_CooperativeMatrixLayoutColumnMajor);
                coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> ci = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
                ci = coopMatMulAdd(cq[b], ck, ci);
#ifdef B390_BATCH_ATTN
                float d = float(unpackFloat2x16(s_kv[TILE * KSTR_U32 + ((dkb + b) >> 1u)])[b & 1u]);
#else
                float d = float(s_dk[dkb + b]);
#endif
                [[unroll]] for (uint r = 0u; r < 8u; ++r) acc[r] = fma(float(ci[r]), qd[r] * d, acc[r]);
            }
            uint kp = kv0 + nt * 16u + lane;
#ifdef B390_BATCH_ATTN
            // In a full tile of uniform rows all keys have zero bias or all
            // are hidden, independently for each row. No mask loads needed.
            if ((hint & (hint >> 8u) & 255u) == 0u) {
                [[unroll]] for (uint r = 0u; r < 8u; ++r) {
                    sv[nt * 8u + r] = (hint & (1u << r)) != 0u ? acc[r] : -1e30;
                }
            } else
#endif
            [[unroll]] for (uint r = 0u; r < 8u; ++r) {
                uint tok = q_off + r; float mv = -1e30;
#ifdef B390_BATCH_ATTN
                const uint flags = (hint >> r) & 0x101u;
                if (flags == 1u) mv = 0.0;
                else if (flags == 0x101u && tok < p.N_q && kp < p.KV) mv = (p.has_mask != 0u) ? (unpackHalf2x16(uint(mbuf.m[tok * p.m_nb1 + kp])).x * LOG2E) : 0.0;
#else
                if (tok < p.N_q && kp < p.KV) mv = (p.has_mask != 0u) ? (unpackHalf2x16(uint(mbuf.m[tok * p.m_nb1 + kp])).x * LOG2E) : 0.0;
#endif
                sv[nt * 8u + r] = (mv > -1e4) ? (acc[r] + mv) : -1e30;
            }
        }
        barrier();
        unpack_v_5shuf(w_v, kv_pi_c, kv_pi_pr, kv0, v_valid);
        [[unroll]] for (uint r = 0u; r < 8u; ++r) {
            float ml = sv[r]; [[unroll]] for (uint nt = 1u; nt < NT; ++nt) ml = max(ml, sv[nt * 8u + r]);
            float mn = max(m_row[r], subgroupMax(ml)), corr = (m_row[r] > -1e29) ? exp2(m_row[r] - mn) : 0.0, ll = 0.0;
            [[unroll]] for (uint nt = 0u; nt < NT; ++nt) { float pv = (sv[nt * 8u + r] > -1e29 && mn > -1e29) ? exp2(sv[nt * 8u + r] - mn) : 0.0; ll += pv; sv[nt * 8u + r] = pv; }
            l_row[r] = l_row[r] * corr + subgroupAdd(ll); m_row[r] = mn;
            float16_t ch = float16_t(corr); if (corr != 1.0) [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) co[dt][r] *= ch;
        }
        barrier();
        [[unroll]] for (uint ks = 0u; ks < NT; ++ks) {
            coopmat<float16_t, gl_ScopeSubgroup, TM, TK16, gl_MatrixUseA> pa;
            [[unroll]] for (uint r = 0u; r < 8u; ++r) pa[r] = float16_t(sv[ks * 8u + r]);
            [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) {
                coopmat<float16_t, gl_ScopeSubgroup, TK16, TN, gl_MatrixUseB> cv;
                coopMatLoad(cv, s_kv, (dt * 16u) * VTSTR_U32 + ks * 8u, VTSTR_U32, gl_CooperativeMatrixLayoutColumnMajor);
                co[dt] = coopMatMulAdd(pa, cv, co[dt]);
            }
        }
        if (tile + 1u < t_end) barrier();
    }
    [[unroll]] for (uint r = 0u; r < 8u; ++r) {
        uint tok = q_off + r;
        if (tok < p.N_q) {
            uint idx = (tok * p.H_q + h_q) * p.n_splits + split;
            [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) opart.o[idx * 128u + dt * 16u + lane] = float(co[dt][r]);
            if (lane == 0u) mlpart.ml[idx] = vec2(m_row[r], l_row[r]);
        }
    }
}
)";

// 4-5. RMS_NORM+MUL+ADD+PK with FAST_Q=1 ping-pong sh[32] (safe for rbuf == rout in-place!), F32 WG=256 and FP16-branch-x WG=128
static const std::string V50_RMS_PK = R"(
#version 450
#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x = WG, local_size_y = 1, local_size_z = 1) in;
#if X_F16 == 1
layout(binding=0) readonly  buffer X { uvec2 v[]; } xbuf;
#else
layout(binding=0) readonly  buffer X { vec4 v[]; } xbuf;
#endif
layout(binding=1) readonly  buffer WP   { vec4 v[]; } wpbuf;
layout(binding=2) readonly  buffer RIN  { vec4 v[]; } rbuf;
layout(binding=3) readonly  buffer WPRE { vec4 v[]; } wpre;
layout(binding=4) writeonly buffer ROUT { vec4 v[]; } rout;
layout(binding=5) writeonly buffer QU   { uint q[]; } qout;
layout(binding=5) writeonly buffer QF   { float d[]; } dout;
layout(push_constant) uniform PC { uint K, N, boff; float eps_post, eps_pre; uint pad; } p;
#if X_F16 == 1
shared uvec2 s_x16[1664];
#else
shared vec4  s_x[1664];
#endif
shared float sh[32];
void main() {
    uint row = gl_WorkGroupID.x, tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint k4 = p.K >> 2u, base = row * k4, nb = p.K >> 8u, npad16 = (p.N + 15u) & ~15u;
    uint nsg = WG / 16u;
    float s1 = 0.0;
    for (uint i = tid; i < k4; i += WG) {
#if X_F16 == 1
        uvec2 u = xbuf.v[base + i]; s_x16[i] = u;
        vec4 xv = vec4(unpackHalf2x16(u.x), unpackHalf2x16(u.y));
#else
        vec4 xv = xbuf.v[base + i]; s_x[i] = xv;
#endif
        s1 += dot(xv, xv);
    }
    s1 = subgroupAdd(s1);
    if (lane == 0u) sh[sg] = s1;
    barrier();
    float tot1 = 0.0; for (uint i = 0u; i < nsg; ++i) tot1 += sh[i];
    float inv_post = inversesqrt(tot1 / float(p.K) + p.eps_post);
    barrier();
    float s2 = 0.0;
    for (uint i = tid; i < k4; i += WG) {
#if X_F16 == 1
        uvec2 u = s_x16[i]; vec4 xv = vec4(unpackHalf2x16(u.x), unpackHalf2x16(u.y));
#else
        vec4 xv = s_x[i];
#endif
        vec4 yv = xv * inv_post * wpbuf.v[i] + rbuf.v[base + i];
        rout.v[base + i] = yv;
#if X_F16 == 1
        s_x16[i] = uvec2(packHalf2x16(yv.xy), packHalf2x16(yv.zw));
#else
        s_x[i] = yv;
#endif
        s2 += dot(yv, yv);
    }
    s2 = subgroupAdd(s2);
    if (lane == 0u) sh[sg] = s2;
    barrier();
    float tot2 = 0.0; for (uint i = 0u; i < nsg; ++i) tot2 += sh[i];
    float inv_pre = inversesqrt(tot2 / float(p.K) + p.eps_pre);
    barrier();
    uint b_off = tid >> 6u, l64 = tid & 63u, sg0 = sg & ~3u, nb_step = WG / 64u, iter = 0u;
    for (uint b0 = 0u; b0 < nb; b0 += nb_step) {
        uint b = b0 + b_off; bool valid = (b < nb); uint i = b * 64u + l64;
#if X_F16 == 1
        vec4 zv = valid ? (vec4(unpackHalf2x16(s_x16[i].x), unpackHalf2x16(s_x16[i].y)) * inv_pre * wpre.v[i]) : vec4(0.0);
#else
        vec4 zv = valid ? (s_x[i] * inv_pre * wpre.v[i]) : vec4(0.0);
#endif
        vec4 av = abs(zv);
        float m = subgroupMax(max(max(av.x, av.y), max(av.z, av.w)));
        uint sbase = (iter & 1u) * 16u;
        if (lane == 0u) sh[sbase + sg] = m;
        barrier();
        if (valid) {
            float d = max(max(sh[sbase + sg0], sh[sbase + sg0+1u]), max(sh[sbase + sg0+2u], sh[sbase + sg0+3u])) / 127.0;
            float id = d > 0.0 ? (1.0 / d) : 0.0;
            ivec4 qv = clamp(ivec4(roundEven(zv * id)), ivec4(-127), ivec4(127));
            uint kt = i >> 3u, w = i & 7u;
            qout.q[(kt * npad16 + row) * 8u + w] = (uint(qv.x)&255u)|((uint(qv.y)&255u)<<8)|((uint(qv.z)&255u)<<16)|((uint(qv.w)&255u)<<24);
            if (l64 == 0u) dout.d[p.boff + row * nb + b] = d;
        }
        ++iter;
    }
}
)";

// 6. Q3_K / Q4_K / Q5_K serp_half PF=2 writing uvec4 packed FP16 directly to st.x_f16 (halves down/o write traffic!)
static const std::string V50_Q3K_F16X = std::string(HDR) + R"(
layout(local_size_x = 1024, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A16 { uint16_t w16[]; } a16;
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=1) readonly buffer BS  { float bs[]; } bscale;
layout(binding=2) writeonly buffer D16 { uvec4 out4[]; } dst16;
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
    uint cb_safe[NC]; [[unroll]] for (uint c = 0u; c < NC; ++c) cb_safe[c] = min(cbase + c * TN, npad16 - 16u);
    float sums[32]; [[unroll]] for (uint i = 0u; i < 32u; ++i) sums[i] = 0.0;
    uint ib0 = map_k(0u, nb_k, gm_id);
    load_d(0u, gm_base, col_base, ib0, tid, nb_k); load_q3_half(0u, gm_base, ib0, 0u, tid, nb_k); barrier();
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
        if (ki + 1u < nb_k) { uint ib_n = map_k(ki + 1u, nb_k, gm_id); load_d(nxt, gm_base, col_base, ib_n, tid, nb_k); load_q3_half(0u, gm_base, ib_n, 0u, tid, nb_k); }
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
            dst16.out4[bo >> 3u] = uvec4(
                packHalf2x16(vec2(sums[ti*8u+0u], sums[ti*8u+1u])),
                packHalf2x16(vec2(sums[ti*8u+2u], sums[ti*8u+3u])),
                packHalf2x16(vec2(sums[ti*8u+4u], sums[ti*8u+5u])),
                packHalf2x16(vec2(sums[ti*8u+6u], sums[ti*8u+7u])));
        }
    }
}
)";

static const std::string V50_Q45K_F16X = std::string(HDR) + R"(
layout(local_size_x = 1024, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=1) readonly buffer BS  { float bs[]; } bscale;
layout(binding=2) writeonly buffer D16 { uvec4 out4[]; } dst16;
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
        uint q0_raw = a32.w32[base + QO_BASE + n4 * 8u + r * 2u], q1_raw = a32.w32[base + QO_BASE + n4 * 8u + r * 2u + 1u];
#if IS_Q5 == 1
        uint h0_raw = a32.w32[base + 4u + r * 2u], h1_raw = a32.w32[base + 4u + r * 2u + 1u];
#endif
        [[unroll]] for (uint bn = 0u; bn < 2u; ++bn) {
            uint sub = n4 * 2u + bn, sh = (sub & 3u) * 8u;
            uint sc = (sub < 4u) ? ((sc0 >> sh) & 63u) : (((sc2 >> sh) & 15u) | (((sc0 >> (sh + 6u)) & 3u) << 4));
            uint mb = (sub < 4u) ? ((sc1 >> sh) & 63u) : (((sc2 >> (sh + 4u)) & 15u) | (((sc1 >> (sh + 6u)) & 3u) << 4));
            float d_s = (dm.x * float(sc)) * inv_s, m_s = (-dm.y * float(mb)) * inv_s;
            uint q0 = (q0_raw>>(bn*4u))&0x0F0F0F0Fu, q1 = (q1_raw>>(bn*4u))&0x0F0F0F0Fu;
#if IS_Q5 == 1
            q0 |= ((h0_raw >> sub) & 0x01010101u) << 4; q1 |= ((h1_raw >> sub) & 0x01010101u) << 4;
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
    uint cb_safe[NC]; [[unroll]] for (uint c = 0u; c < NC; ++c) cb_safe[c] = min(cbase + c * TN, npad16 - 16u);
    float sums[32]; [[unroll]] for (uint i = 0u; i < 32u; ++i) sums[i] = 0.0;
    uint ib0 = map_k(0u, nb_k, gm_id);
    if (tid < BN) buf_db[0][tid] = bscale.bs[p.boff + min(col_base + tid, p.N - 1u) * nb_k + ib0];
    load_q45_half(0u, 0u, gm_base, ib0, 0u, tid, nb_k); barrier();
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
            dst16.out4[bo >> 3u] = uvec4(
                packHalf2x16(vec2(sums[ti*8u+0u], sums[ti*8u+1u])),
                packHalf2x16(vec2(sums[ti*8u+2u], sums[ti*8u+3u])),
                packHalf2x16(vec2(sums[ti*8u+4u], sums[ti*8u+5u])),
                packHalf2x16(vec2(sums[ti*8u+6u], sums[ti*8u+7u])));
        }
    }
}
)";

int main() {
    FILE *out = std::fopen("v50_spv.h", "w");
    if (!out) { std::perror("fopen"); return 2; }
    std::fprintf(out, "#pragma once\n#include <cstdint>\n");
    auto emit1 = [&](const char *nm, const std::string &src, const std::vector<std::pair<std::string,std::string>> &d = {}) {
        auto s = comp(src, nm, d);
        emit(out, nm, s);
        std::printf("  %-42s %6zu words\n", nm, s.size());
    };
    emit1("spv_v50_fa_pf_p1_w256_db",           V50_FA_PF_P1_W256_DB);
    emit1("spv_v50_fa_pf_p2_w256_db_fwht64_pk", V50_FA_PF_P2_W256_DB_FWHT64_PK);
    emit1("spv_v50_fa_dec_i8qk_t128",           V50_FA_DEC_I8QK_T128);
    emit1("spv_b390_fa_dec_i8qk_t128",          V50_FA_DEC_I8QK_T128, {{"B390_BATCH_ATTN","1"}});
    emit1("spv_v50_rms_add_rms_pk_fq",          V50_RMS_PK, {{"WG","256u"},{"X_F16","0"}});
    emit1("spv_v50_rms_add_rms_f16x_w128_pk",   V50_RMS_PK, {{"WG","128u"},{"X_F16","1"}});
    emit1("spv_v50_q3k_pk_r4c1_pf2_f16x",       V50_Q3K_F16X, {{"WR","2"},{"WC","32"},{"NR","4"},{"NC","1"}});
    emit1("spv_v50_q4k_pk_r4c1_pf2_f16x",       V50_Q45K_F16X, {{"IS_Q5","0"},{"WR","2"},{"WC","32"},{"NR","4"},{"NC","1"}});
    emit1("spv_v50_q5k_pk_r4c1_pf2_f16x",       V50_Q45K_F16X, {{"IS_Q5","1"},{"WR","2"},{"WC","32"},{"NR","4"},{"NC","1"}});
    std::fclose(out);
    std::printf("Wrote v50_spv.h\n");
    return 0;
}
