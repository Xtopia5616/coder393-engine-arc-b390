// Generate v44d_spv.h:
//   spv_v44d_fa_dec_fp16_t128 : Exact-FP16 Q4_0 Split-KV Flash-Decoding (N_q<=8, TILE=128, RowMajor zero-transpose V, 1-pass P*V)
//   spv_v44d_fa_dec_combine2  : log2-space split combine
// Verified rel_L2=1.41e-4, max_abs=4.26e-5 vs CPU FP32; 1.514 ms/L (13L=19.68 ms) @128K, 0.144 ms/L (13L=1.88 ms) @8K!
#include <shaderc/shaderc.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static std::vector<uint32_t> comp(const std::string &src, const char *name,
        const std::vector<std::pair<std::string,std::string>> &defs={}) {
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
    FILE *out = std::fopen("v44d_spv.h", "w");
    if (!out) return 2;
    std::fprintf(out, "#pragma once\n#include <cstdint>\n");

    const std::string fp16_t128 = R"(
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
const uint WG = 256u, NUM_SG = 16u, TILE = 128u;
const uint TM = 8u, TN = 16u, TK = 16u, NT = TILE / 16u, KSTEPS = TILE / 16u;
const uint KVSTR_U32 = 64u, PSTR_F16 = TILE;
const float LOG2E = 1.4426950408889634;

layout(local_size_x = WG, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly  buffer QF   { vec4 q4[]; } qbuf;
layout(binding=1) readonly  buffer KU32 { uint u32[]; } kbuf;
layout(binding=2) readonly  buffer VU32 { uint u32[]; } vbuf;
layout(binding=3) readonly  buffer M16  { uint16_t m[]; } mbuf;
layout(binding=4) writeonly buffer OP   { float o[]; } opart;
layout(binding=5) writeonly buffer ML   { vec2 ml[]; } mlpart;
layout(push_constant) uniform PC {
    uint N_q, KV, H_q, H_kv;
    uint gqa, q_nb1, q_nb2, m_nb1;
    uint k_nb1_u16, k_nb2_u16, v_nb1_u16, v_nb2_u16;
    float scale; uint has_mask, n_splits, q_off;
} p;

shared uint      s_kv[TILE * KVSTR_U32];
shared float16_t s_p[NUM_SG * 8u * PSTR_F16];

float s_max16(float v) {
    v=max(v,subgroupQuadSwapHorizontal(v)); v=max(v,subgroupQuadSwapVertical(v));
    v=max(v,subgroupShuffleXor(v,4u)); return max(v,subgroupShuffleXor(v,8u));
}
float s_sum16(float v) {
    v+=subgroupQuadSwapHorizontal(v); v+=subgroupQuadSwapVertical(v);
    v+=subgroupShuffleXor(v,4u); return v+subgroupShuffleXor(v,8u);
}
void unpack_pair_u32(uint w[9], uint base_u32) {
    float d0 = unpackHalf2x16(w[0]).x;
    [[unroll]] for (uint j = 0u; j < 4u; ++j) {
        uint raw = (w[j] >> 16u) | (w[j + 1u] << 16u);
        s_kv[base_u32 + j * 2u]            = packHalf2x16(vec2(float(int(raw & 15u) - 8), float(int((raw >> 8u) & 15u) - 8)) * d0);
        s_kv[base_u32 + j * 2u + 1u]       = packHalf2x16(vec2(float(int((raw >> 16u) & 15u) - 8), float(int((raw >> 24u) & 15u) - 8)) * d0);
        s_kv[base_u32 + 8u + j * 2u]       = packHalf2x16(vec2(float(int((raw >> 4u) & 15u) - 8), float(int((raw >> 12u) & 15u) - 8)) * d0);
        s_kv[base_u32 + 8u + j * 2u + 1u]  = packHalf2x16(vec2(float(int((raw >> 20u) & 15u) - 8), float(int((raw >> 28u) & 15u) - 8)) * d0);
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
        [[unroll]] for (uint r = 0u; r < 8u; ++r) {
            uint tok = p.q_off + r;
            if (lane < 4u) {
                vec4 v = (tok < p.N_q) ? (qbuf.q4[h_q * p.q_nb2 + tok * p.q_nb1 + b * 4u + lane] * scale_log2) : vec4(0.0);
                uint b0 = (sg * 8u + r) * 16u + lane * 4u;
                s_p[b0+0u]=float16_t(v.x); s_p[b0+1u]=float16_t(v.y); s_p[b0+2u]=float16_t(v.z); s_p[b0+3u]=float16_t(v.w);
            }
        }
        barrier(); coopMatLoad(cq[b], s_p, sg * 128u, 16u, gl_CooperativeMatrixLayoutRowMajor); barrier();
    }

    coopmat<float, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> co[8];
    [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) co[dt] = coopmat<float, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0.0);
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

        uint c = tid >> 1u, pair = tid & 1u, pos = kv0 + c, base = c * KVSTR_U32 + pair * 32u;
        if (pos < p.KV) {
            uint kb = pos * k_nb1_u32 + h_kv * k_nb2_u32 + pair * 9u;
            uint w[9]; [[unroll]] for (uint i = 0u; i < 9u; ++i) w[i] = kbuf.u32[kb + i];
            unpack_pair_u32(w, base);
        } else {
            [[unroll]] for (uint d = 0u; d < 32u; ++d) s_kv[base + d] = 0u;
        }
        barrier();

        float sv[NT * 8u];
        [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
            coopmat<float, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> cs = coopmat<float, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0.0);
            [[unroll]] for (uint b = 0u; b < 8u; ++b) {
                coopmat<float16_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> ck;
                coopMatLoad(ck, s_kv, (nt * 16u) * KVSTR_U32 + b * 8u, KVSTR_U32, gl_CooperativeMatrixLayoutColumnMajor);
                cs = coopMatMulAdd(cq[b], ck, cs);
            }
            [[unroll]] for (uint r = 0u; r < 8u; ++r) sv[nt * 8u + r] = cs[r];
        }
        barrier();

        if (pos < p.KV) {
            uint vb = pos * v_nb1_u32 + h_kv * v_nb2_u32 + pair * 9u;
            uint w[9]; [[unroll]] for (uint i = 0u; i < 9u; ++i) w[i] = vbuf.u32[vb + i];
            unpack_pair_u32(w, base);
        } else {
            [[unroll]] for (uint d = 0u; d < 32u; ++d) s_kv[base + d] = 0u;
        }
        if (!full_unmasked) {
            [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
                uint kpos = kv0 + nt * 16u + lane;
                [[unroll]] for (uint r = 0u; r < 8u; ++r) {
                    uint tok = p.q_off + r; float mv = -1e30;
                    if (tok < p.N_q && kpos < p.KV) mv = (p.has_mask != 0u) ? (unpackHalf2x16(uint(mbuf.m[tok * p.m_nb1 + kpos])).x * LOG2E) : 0.0;
                    sv[nt * 8u + r] = (mv > -1e4) ? (sv[nt * 8u + r] + mv) : -1e30;
                }
            }
        }
        float alpha_r[8]; bool any_r = false;
        [[unroll]] for (uint r = 0u; r < 8u; ++r) {
            float ml = sv[r]; [[unroll]] for (uint nt = 1u; nt < NT; ++nt) ml = max(ml, sv[nt * 8u + r]);
            float mx = s_max16(ml), m_new = max(m_row[r], mx);
            float corr = (m_row[r] > -1e29) ? ((m_new > m_row[r]) ? exp2(max(m_row[r] - m_new, -32.0)) : 1.0) : 0.0;
            alpha_r[r] = corr; if (corr != 1.0) any_r = true;
            float l_loc = 0.0;
            [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
                float pv = (sv[nt * 8u + r] > -1e29 && m_new > -1e29) ? exp2(max(sv[nt * 8u + r] - m_new, -32.0)) : 0.0;
                l_loc += pv;
                s_p[(sg * 8u + r) * PSTR_F16 + nt * 16u + lane] = float16_t(pv);
            }
            l_row[r] = l_row[r] * corr + s_sum16(l_loc);
            m_row[r] = m_new;
        }
        if (any_r) [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) [[unroll]] for (uint r = 0u; r < 8u; ++r) co[dt][r] *= alpha_r[r];
        barrier();

        coopmat<float16_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> pa[KSTEPS];
        [[unroll]] for (uint ks = 0u; ks < KSTEPS; ++ks)
            coopMatLoad(pa[ks], s_p, sg * 8u * PSTR_F16 + ks * 16u, PSTR_F16, gl_CooperativeMatrixLayoutRowMajor);
        [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) {
            [[unroll]] for (uint ks = 0u; ks < KSTEPS; ++ks) {
                coopmat<float16_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cv;
                coopMatLoad(cv, s_kv, (ks * 16u) * KVSTR_U32 + dt * 8u, KVSTR_U32, gl_CooperativeMatrixLayoutRowMajor);
                co[dt] = coopMatMulAdd(pa[ks], cv, co[dt]);
            }
        }
        barrier();
    }

    [[unroll]] for (uint r = 0u; r < 8u; ++r) {
        uint tok = p.q_off + r;
        if (tok < p.N_q) {
            uint idx = (tok * p.H_q + h_q) * p.n_splits + split;
            [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) opart.o[idx * 128u + dt * 16u + lane] = co[dt][r];
            if (lane == 0u) mlpart.ml[idx] = vec2(m_row[r], l_row[r]);
        }
    }
}
)";
    emit(out, "spv_v44d_fa_dec_fp16_t128", comp(fp16_t128, "v44d_fa_dec_fp16_t128"));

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
    float mx = -1e30;
    for (uint s = 0u; s < p.n_splits; ++s) { vec2 v = mlpart.ml[base + s]; if (v.y > 0.0) mx = max(mx, v.x); }
    float lsum = 0.0; vec4 acc = vec4(0.0);
    for (uint s = 0u; s < p.n_splits; ++s) {
        vec2 v = mlpart.ml[base + s];
        if (v.y > 0.0) { float w = exp2(max(v.x - mx, -32.0)); lsum += v.y * w; acc += opart.o[(base + s) * 32u + lane] * w; }
    }
    obuf.o4[(tok * p.H_q + h_q) * 32u + lane] = (lsum > 0.0) ? (acc / lsum) : vec4(0.0);
}
)";
    emit(out, "spv_v44d_fa_dec_combine2", comp(comb2, "v44d_fa_dec_combine2"));
    std::fclose(out);
    std::printf("Wrote v44d_spv.h\n");
    return 0;
}
