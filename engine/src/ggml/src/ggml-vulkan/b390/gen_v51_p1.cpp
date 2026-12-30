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

static const char *shader = R"SHADER(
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

void main() {
    uint tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint lin = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint h_kv = gl_WorkGroupID.y, tok_base = gl_WorkGroupID.x * TOKS_PER_WG;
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
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> pa;
            float alpha_r[8]; bool any_r = false;
            [[unroll]] for (uint r = 0u; r < 8u; ++r) {
                float ml = max(sv[r], sv[8u + r]);
                float m_new = max(m_row[r], subgroupMax(ml));
                float corr = (m_row[r] > -1e29) ? ((m_new > m_row[r]) ? exp2(m_row[r] - m_new) : 1.0) : 0.0;
                alpha_r[r] = corr; if (corr != 1.0) any_r = true;
                float l_loc = 0.0;
                [[unroll]] for (uint nt = 0u; nt < 2u; ++nt) {
                    float pv = exp2(sv[nt * 8u + r] - m_new); l_loc += pv;
                    pa[r * 2u + nt] = int8_t(int(pv * 127.0 + 0.5));
                }
                l_row[r] = l_row[r] * corr + subgroupAdd(l_loc); m_row[r] = m_new;
            }
            if (any_r) [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) [[unroll]] for (uint r = 0u; r < 8u; ++r) o_acc[dt*8u+r] *= alpha_r[r];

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
)SHADER";

int main() {
    const char *symbol = "spv_v51_fa_pf_p1_w256";
    auto words = comp(shader, symbol);
    FILE *out = std::fopen("v51_p1.h", "wb");
    if (!out) return 1;
    std::fprintf(out, "#pragma once\n#include <cstdint>\n// B390 V5.1 P1: pa_hkv, 7 bindings, dispatch {(N_q+7)/8,2,1}.\n");
    emit(out, symbol, words);
    const bool failed = std::ferror(out);
    return std::fclose(out) || failed;
}
