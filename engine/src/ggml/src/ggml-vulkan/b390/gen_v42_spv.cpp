// Generate v42_spv.h containing ALL new B390 V4.2 shaders:
//   1. BF16 act/residual stream (zero overflow, exact FP32 exponent range):
//        spv_v42_q3k_512_bf16, spv_v42_q4k_512_bf16, spv_v42_q5k_512_bf16
//        spv_v42_rms_add_rms_bf16_q8_256 (bitmask PC: 1=cur_bf16, 2=res_in_bf16, 4=res_out_bf16, 8=skip_f32_out)
//   2. IQ3_S q8_64 intermediate (eliminates f16_tmp 20.45 MB write+read + fp16_to_q8_256!):
//        spv_v42_iq3s_512_gate_q8_64
//        spv_v42_iq3s_512_up_q8_64_to_f16
//        spv_v42_iq3s_512_up_q8_64_to_q8_64
//        spv_v42_q3k_512_q8_64, spv_v42_q4k_512_q8_64
//   3. FA_EXK V2 (per-32 Q + per-tile-max P — cuts BOS-sink max error 2.44 -> 1.48, all_rel -35%!)
//        spv_v42_fa_exk_q32_bc64
//        spv_v42_fa_exk_q32_mulsig16_q8_256  (fuses mul_sig16_q8_256 epilogue: -16.8 MB/layer + -6.3 ms/chunk!)
//        spv_v42_fa_exk_mulsig16_q8_256      (V4.1 FA_EXK + mul_sig16_q8_256 epilogue for A/B!)
//   4. Split-K Q4_0 Flash-Decoding (fixes 128K decode +65 ms/round -> ~6 ms/round, 100% lossless FP32!):
//        spv_v42_fa_dec_split_q4 (generic N_q <= 16, S=32 splits, reads KV ONCE across all N_q * 16 Q heads!)
//        spv_v42_fa_dec_combine
//   5. V4.2 Decode N=1..16 (generalizes V4.0 N=7 near-DRAM-peak to N=5 (cap=4), N=11 (cap=10), N=16 (cap=15)!):
//        spv_v42_iq3s_n_w16_r4 (N=5, 11, 16)
//        spv_v42_q3k_n_w128_r4 (N=5, 11, 16)
//        spv_v42_q4k_n_w64_r2, spv_v42_q4k_n_w64_r4 (N=5, 11, 16)
//        spv_v42_q5k_n_w64_r2  (N=5, 11, 16)
//        spv_v42_q6k_n_w32_r4  (N=5, 11, 16)
//        spv_v42_q2k_n_w32_r4, spv_v42_q2k_n_w64_r4 (N=5, 11, 16)
//        spv_v42_q8_kv_n_w16   (N=5, 11, 16)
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
    FILE *out = std::fopen("v42_spv.h", "w");
    if (!out) return 2;
    std::fprintf(out, "#pragma once\n#include <cstdint>\n");

    // 1. Q3_K 64x512 w1024 variants:
    //    OUT_BF16=1 writes BF16x2 (half DRAM write!)
    //    Q8_64=1 reads q8_64 scales (p.K/64 floats/col instead of p.K/256!)
    const std::string q3k_v42 = std::string(HDR) + R"(
layout(local_size_x = 1024, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A16 { uint16_t w16[]; } a16;
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=1) readonly buffer BQ8 { uvec4 b128[]; } bq8;
layout(binding=1) readonly buffer BS  { float bs[]; } bscale;
#if OUT_BF16 == 1
layout(binding=2) writeonly buffer D { uint outu[]; } dstu;
uint pk_bf16(float a, float b) {
    uint ua = floatBitsToUint(a), ub = floatBitsToUint(b);
    ua = (ua + 0x7FFFu + ((ua >> 16u) & 1u)) >> 16u;
    ub = (ub + 0x7FFFu + ((ub >> 16u) & 1u)) >> 16u;
    return ua | (ub << 16u);
}
#else
layout(binding=2) writeonly buffer D { float outd[]; } dst;
#endif
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
const uint BM = 64u, BN = 512u, WM = 16u, WN = 32u, TM = 8u, TN = 16u, TK = 32u;
shared uint  buf_a[2][BM * 8u * 4u];
shared float buf_da[2][BM];
#if Q8_64 == 1
shared float buf_db[2][4][BN];
#else
shared float buf_db[2][BN];
#endif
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
#if Q8_64 == 1
    uint nb64 = p.K >> 6u;
    if (tid < BN) {
        uint col = min(col_base + tid, p.N - 1u), base = p.boff + col * nb64 + ib_k * 4u;
        buf_db[st][0][tid] = bscale.bs[base + 0u]; buf_db[st][1][tid] = bscale.bs[base + 1u];
        buf_db[st][2][tid] = bscale.bs[base + 2u]; buf_db[st][3][tid] = bscale.bs[base + 3u];
    }
#else
    if (tid < BN) buf_db[st][tid] = bscale.bs[p.boff + min(col_base + tid, p.N - 1u) * nb_k + ib_k];
#endif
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
#if Q8_64 == 1
        load_q3_half(1u, gm_base, ib_k, 1u, tid, nb_k);
        [[unroll]] for (uint g2 = 0u; g2 < 2u; ++g2) {
            coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> i_cm[4];
            [[unroll]] for (uint i = 0u; i < 4u; ++i) i_cm[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
            [[unroll]] for (uint s2 = 0u; s2 < 2u; ++s2) {
                uint ss = g2 * 2u + s2;
                coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[2];
                [[unroll]] for (uint r = 0u; r < 2u; ++r) coopMatLoad(ca[r], buf_a[0], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
                coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[2];
                [[unroll]] for (uint c = 0u; c < 2u; ++c) coopMatLoad(cb[c], bq8.b128, (cbase + c*TN) * k_u16 + (ib_k*8u+ss)*2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
                [[unroll]] for (uint r = 0u; r < 2u; ++r) [[unroll]] for (uint c = 0u; c < 2u; ++c) i_cm[r*2u+c] = coopMatMulAdd(ca[r], cb[c], i_cm[r*2u+c]);
            }
            [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
                float db = buf_db[cur][g2][wc*WN + c*TN + lane]; uint ti = r*2u+c;
                [[unroll]] for (uint e = 0u; e < 8u; ++e) sums[ti*8u+e] = fma(float(i_cm[ti][e])*buf_da[cur][wr*WM+r*TM+e], db, sums[ti*8u+e]);
            }
        }
        barrier();
        if (ib_k + 1u < nb_k) { load_d(nxt, gm_base, col_base, ib_k + 1u, tid, nb_k); load_q3_half(0u, gm_base, ib_k + 1u, 0u, tid, nb_k); }
        [[unroll]] for (uint g2 = 0u; g2 < 2u; ++g2) {
            coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> i_cm[4];
            [[unroll]] for (uint i = 0u; i < 4u; ++i) i_cm[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
            [[unroll]] for (uint s2 = 0u; s2 < 2u; ++s2) {
                uint ss = g2 * 2u + s2;
                coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[2];
                [[unroll]] for (uint r = 0u; r < 2u; ++r) coopMatLoad(ca[r], buf_a[1], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
                coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[2];
                [[unroll]] for (uint c = 0u; c < 2u; ++c) coopMatLoad(cb[c], bq8.b128, (cbase + c*TN) * k_u16 + (ib_k*8u+4u+ss)*2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
                [[unroll]] for (uint r = 0u; r < 2u; ++r) [[unroll]] for (uint c = 0u; c < 2u; ++c) i_cm[r*2u+c] = coopMatMulAdd(ca[r], cb[c], i_cm[r*2u+c]);
            }
            [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
                float db = buf_db[cur][2u+g2][wc*WN + c*TN + lane]; uint ti = r*2u+c;
                [[unroll]] for (uint e = 0u; e < 8u; ++e) sums[ti*8u+e] = fma(float(i_cm[ti][e])*buf_da[cur][wr*WM+r*TM+e], db, sums[ti*8u+e]);
            }
        }
#else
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
#endif
        if (ib_k + 1u < nb_k) barrier();
    }
    [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
        uint col = cbase + c*TN + lane;
        if (col < p.N) {
            uint ti = r*2u+c, bo = col*p.M+gm_base+wr*WM+r*TM;
#if OUT_BF16 == 1
            dstu.outu[bo/2u+0u] = pk_bf16(sums[ti*8u+0u], sums[ti*8u+1u]);
            dstu.outu[bo/2u+1u] = pk_bf16(sums[ti*8u+2u], sums[ti*8u+3u]);
            dstu.outu[bo/2u+2u] = pk_bf16(sums[ti*8u+4u], sums[ti*8u+5u]);
            dstu.outu[bo/2u+3u] = pk_bf16(sums[ti*8u+6u], sums[ti*8u+7u]);
#else
            [[unroll]] for (uint e = 0u; e < 8u; ++e) dst.outd[bo+e] = sums[ti*8u+e];
#endif
        }
    }
}
)";
    emit(out, "spv_v42_q3k_512_bf16",  comp(q3k_v42, "v42_q3k_512_bf16",  {{"OUT_BF16","1"},{"Q8_64","0"}}));
    emit(out, "spv_v42_q3k_512_q8_64", comp(q3k_v42, "v42_q3k_512_q8_64", {{"OUT_BF16","0"},{"Q8_64","1"}}));

    // 2. Q4_K / Q5_K 64x512 w1024 variants (OUT_BF16 / Q8_64)
    const std::string q45k_v42 = std::string(HDR) + R"(
layout(local_size_x = 1024, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=1) readonly buffer BQ8 { uvec4 b128[]; } bq8;
layout(binding=1) readonly buffer BS  { float bs[]; } bscale;
#if OUT_BF16 == 1
layout(binding=2) writeonly buffer D { uint outu[]; } dstu;
uint pk_bf16(float a, float b) {
    uint ua = floatBitsToUint(a), ub = floatBitsToUint(b);
    ua = (ua + 0x7FFFu + ((ua >> 16u) & 1u)) >> 16u;
    ub = (ub + 0x7FFFu + ((ub >> 16u) & 1u)) >> 16u;
    return ua | (ub << 16u);
}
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
#if Q8_64 == 1
shared float buf_db[2][4][BN];
#else
shared float buf_db[2][BN];
#endif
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
void load_db(uint st, uint col_base, uint ib_k, uint tid, uint nb_k) {
#if Q8_64 == 1
    uint nb64 = p.K >> 6u;
    if (tid < BN) {
        uint col = min(col_base + tid, p.N - 1u), base = p.boff + col * nb64 + ib_k * 4u;
        buf_db[st][0][tid] = bscale.bs[base + 0u]; buf_db[st][1][tid] = bscale.bs[base + 1u];
        buf_db[st][2][tid] = bscale.bs[base + 2u]; buf_db[st][3][tid] = bscale.bs[base + 3u];
    }
#else
    if (tid < BN) buf_db[st][tid] = bscale.bs[p.boff + min(col_base + tid, p.N - 1u) * nb_k + ib_k];
#endif
}
void main() {
    uint tid = gl_LocalInvocationID.x, col_base = gl_WorkGroupID.x * BN, gm_base = gl_WorkGroupID.y * BM;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID, wr = sg & 3u, wc = sg >> 2u;
    uint nb_k = p.K >> 8, k_u16 = p.K >> 4, cbase = col_base + wc * WN;
    float sums[32]; [[unroll]] for (uint i = 0u; i < 32u; ++i) sums[i] = 0.0;
    load_db(0u, col_base, 0u, tid, nb_k);
    load_q45_half(0u, gm_base, 0u, 0u, tid, nb_k);
    barrier();
    for (uint ib_k = 0u; ib_k < nb_k; ++ib_k) {
        uint cur = ib_k & 1u, nxt = cur ^ 1u;
#if Q8_64 == 1
        load_q45_half(1u, gm_base, ib_k, 2u, tid, nb_k);
        [[unroll]] for (uint g2 = 0u; g2 < 2u; ++g2) {
            coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> i_cm[4];
            [[unroll]] for (uint i = 0u; i < 4u; ++i) i_cm[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
            [[unroll]] for (uint s2 = 0u; s2 < 2u; ++s2) {
                uint ss = g2 * 2u + s2;
                coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[2];
                [[unroll]] for (uint r = 0u; r < 2u; ++r) coopMatLoad(ca[r], buf_a[0], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
                coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[2];
                [[unroll]] for (uint c = 0u; c < 2u; ++c) coopMatLoad(cb[c], bq8.b128, (cbase + c*TN) * k_u16 + (ib_k*8u+ss)*2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
                [[unroll]] for (uint r = 0u; r < 2u; ++r) [[unroll]] for (uint c = 0u; c < 2u; ++c) i_cm[r*2u+c] = coopMatMulAdd(ca[r], cb[c], i_cm[r*2u+c]);
            }
            [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
                float db = buf_db[cur][g2][wc*WN + c*TN + lane]; uint ti = r*2u+c;
                [[unroll]] for (uint e = 0u; e < 8u; ++e) sums[ti*8u+e] = fma(float(i_cm[ti][e])*buf_da[cur][wr*WM+r*TM+e], db, sums[ti*8u+e]);
            }
        }
        barrier();
        if (ib_k + 1u < nb_k) { load_db(nxt, col_base, ib_k + 1u, tid, nb_k); load_q45_half(0u, gm_base, ib_k + 1u, 0u, tid, nb_k); }
        [[unroll]] for (uint g2 = 0u; g2 < 2u; ++g2) {
            coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> i_cm[4];
            [[unroll]] for (uint i = 0u; i < 4u; ++i) i_cm[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
            [[unroll]] for (uint s2 = 0u; s2 < 2u; ++s2) {
                uint ss = g2 * 2u + s2;
                coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[2];
                [[unroll]] for (uint r = 0u; r < 2u; ++r) coopMatLoad(ca[r], buf_a[1], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
                coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[2];
                [[unroll]] for (uint c = 0u; c < 2u; ++c) coopMatLoad(cb[c], bq8.b128, (cbase + c*TN) * k_u16 + (ib_k*8u+4u+ss)*2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
                [[unroll]] for (uint r = 0u; r < 2u; ++r) [[unroll]] for (uint c = 0u; c < 2u; ++c) i_cm[r*2u+c] = coopMatMulAdd(ca[r], cb[c], i_cm[r*2u+c]);
            }
            [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
                float db = buf_db[cur][2u+g2][wc*WN + c*TN + lane]; uint ti = r*2u+c;
                [[unroll]] for (uint e = 0u; e < 8u; ++e) sums[ti*8u+e] = fma(float(i_cm[ti][e])*buf_da[cur][wr*WM+r*TM+e], db, sums[ti*8u+e]);
            }
        }
#else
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
        if (ib_k + 1u < nb_k) { load_db(nxt, col_base, ib_k + 1u, tid, nb_k); load_q45_half(0u, gm_base, ib_k + 1u, 0u, tid, nb_k); }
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
#endif
        if (ib_k + 1u < nb_k) barrier();
    }
    [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
        uint col = cbase + c*TN + lane;
        if (col < p.N) {
            uint ti = r*2u+c, bo = col*p.M+gm_base+wr*WM+r*TM;
#if OUT_BF16 == 1
            dstu.outu[bo/2u+0u] = pk_bf16(sums[ti*8u+0u], sums[ti*8u+1u]);
            dstu.outu[bo/2u+1u] = pk_bf16(sums[ti*8u+2u], sums[ti*8u+3u]);
            dstu.outu[bo/2u+2u] = pk_bf16(sums[ti*8u+4u], sums[ti*8u+5u]);
            dstu.outu[bo/2u+3u] = pk_bf16(sums[ti*8u+6u], sums[ti*8u+7u]);
#else
            [[unroll]] for (uint e = 0u; e < 8u; ++e) dst.outd[bo+e] = sums[ti*8u+e];
#endif
        }
    }
}
)";
    emit(out, "spv_v42_q4k_512_bf16",  comp(q45k_v42, "v42_q4k_512_bf16",  {{"IS_Q5","0"},{"OUT_BF16","1"},{"Q8_64","0"}}));
    emit(out, "spv_v42_q5k_512_bf16",  comp(q45k_v42, "v42_q5k_512_bf16",  {{"IS_Q5","1"},{"OUT_BF16","1"},{"Q8_64","0"}}));
    emit(out, "spv_v42_q4k_512_q8_64", comp(q45k_v42, "v42_q4k_512_q8_64", {{"IS_Q5","0"},{"OUT_BF16","0"},{"Q8_64","1"}}));

    // 3. RMS_ADD_RMS_BF16_Q8_256 (K=6656): bitmask p.pad: 1=x_bf16, 2=rin_bf16, 4=rout_bf16, 8=skip_rout_f32
    const std::string rms_bf16 = R"(
#version 450
#extension GL_EXT_control_flow_attributes : enable
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly  buffer XF   { vec4 v[]; } xf;
layout(binding=0) readonly  buffer XBF  { uvec2 v[]; } xbf;
layout(binding=1) readonly  buffer WP   { vec4 v[]; } wpbuf;
layout(binding=2) readonly  buffer RINF { vec4 v[]; } rf;
layout(binding=2) readonly  buffer RINB { uvec2 v[]; } rbf;
layout(binding=3) readonly  buffer WPRE { vec4 v[]; } wpre;
layout(binding=4) writeonly buffer ROUTF{ vec4 v[]; } rout;
layout(binding=5) writeonly buffer ROUTB{ uvec2 v[]; } routb;
layout(binding=6) writeonly buffer QU   { uint q[]; } qout;
layout(binding=6) writeonly buffer QF   { float d[]; } dout;
layout(push_constant) uniform PC { uint K; uint N; uint boff; float eps_post; float eps_pre; uint flags; } p;
shared vec4  s_x[1664];
shared float sh[16];
vec4 upk_bf16x4(uvec2 u) {
    return vec4(uintBitsToFloat((u.x & 0xFFFFu) << 16u), uintBitsToFloat(u.x & 0xFFFF0000u),
                uintBitsToFloat((u.y & 0xFFFFu) << 16u), uintBitsToFloat(u.y & 0xFFFF0000u));
}
uint pk_bf16(float a, float b) {
    uint ua = floatBitsToUint(a), ub = floatBitsToUint(b);
    ua = (ua + 0x7FFFu + ((ua >> 16u) & 1u)) >> 16u;
    ub = (ub + 0x7FFFu + ((ub >> 16u) & 1u)) >> 16u;
    return ua | (ub << 16u);
}
void main() {
    uint row = gl_WorkGroupID.x, tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint k4 = 1664u, base = row * k4, nb = 26u;
    bool in_x_bf = (p.flags & 1u) != 0u, in_r_bf = (p.flags & 2u) != 0u;
    bool out_r_bf = (p.flags & 4u) != 0u, out_r_f32 = (p.flags & 8u) == 0u;
    float s1 = 0.0;
    for (uint i = tid; i < k4; i += 256u) {
        vec4 xv = in_x_bf ? upk_bf16x4(xbf.v[base + i]) : xf.v[base + i];
        s_x[i] = xv; s1 += dot(xv, xv);
    }
    s1 = subgroupAdd(s1);
    if (tid < 16u) sh[tid] = 0.0;
    barrier();
    if (lane == 0u) sh[sg] = s1;
    barrier();
    float tot1 = 0.0; [[unroll]] for (uint i = 0u; i < 16u; ++i) tot1 += sh[i];
    float inv_post = inversesqrt(tot1 / 6656.0 + p.eps_post);
    barrier();
    float s2 = 0.0;
    for (uint i = tid; i < k4; i += 256u) {
        vec4 rv = in_r_bf ? upk_bf16x4(rbf.v[base + i]) : rf.v[base + i];
        vec4 yv = s_x[i] * inv_post * wpbuf.v[i] + rv;
        if (out_r_f32) rout.v[base + i] = yv;
        if (out_r_bf)  routb.v[base + i] = uvec2(pk_bf16(yv.x, yv.y), pk_bf16(yv.z, yv.w));
        s_x[i] = yv; s2 += dot(yv, yv);
    }
    s2 = subgroupAdd(s2);
    if (tid < 16u) sh[tid] = 0.0;
    barrier();
    if (lane == 0u) sh[sg] = s2;
    barrier();
    float tot2 = 0.0; [[unroll]] for (uint i = 0u; i < 16u; ++i) tot2 += sh[i];
    float inv_pre = inversesqrt(tot2 / 6656.0 + p.eps_pre);
    barrier();
    uint grp = tid >> 6u, li = tid & 63u;
    for (uint blk0 = 0u; blk0 < nb; blk0 += 4u) {
        uint blk = blk0 + grp;
        bool valid = (blk < nb);
        uint idx4 = valid ? (blk * 64u + li) : 0u;
        vec4 z = vec4(0.0); float am = 0.0;
        if (valid) {
            z = s_x[idx4] * inv_pre * wpre.v[idx4];
            vec4 az = abs(z); am = max(max(az.x, az.y), max(az.z, az.w));
        }
        am = subgroupMax(am);
        if (lane == 0u) sh[sg] = am;
        barrier();
        if (valid) {
            float m = 0.0; [[unroll]] for (uint i = 0u; i < 4u; ++i) m = max(m, sh[grp * 4u + i]);
            float d = m / 127.0, id = d > 0.0 ? (1.0 / d) : 0.0;
            ivec4 qv = clamp(ivec4(roundEven(z * id)), ivec4(-127), ivec4(127));
            qout.q[base + idx4] = (uint(qv.x)&255u)|((uint(qv.y)&255u)<<8)|((uint(qv.z)&255u)<<16)|((uint(qv.w)&255u)<<24);
            if (li == 0u) dout.d[p.boff + row * nb + blk] = d;
        }
        barrier();
    }
}
)";
    emit(out, "spv_v42_rms_add_rms_bf16_q8_256", comp(rms_bf16, "v42_rms_add_rms_bf16_q8_256", {}));

    // 4. IQ3_S 64x512 w1024 q8_64 variants (OUTM: 0=gate q8_64, 1=up reads q8_64 -> f16, 2=up reads q8_64 -> q8_64!)
    const std::string iq3s_q864 = std::string(HDR) + R"(
layout(local_size_x = 1024, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A32 { uint w32[]; } ag32;
layout(binding=0) readonly buffer A16 { uint16_t w16[]; } ag16;
layout(binding=0) readonly buffer A8  { uint8_t w8[]; } ag8;
layout(binding=1) readonly buffer BQ8 { uvec4 b128[]; } bq8;
layout(binding=1) readonly buffer BS  { float bs[]; } bscale;
#if OUTM == 0
layout(binding=2) writeonly buffer D_U32 { uint outu[]; } dq;
layout(binding=2) writeonly buffer D_S   { float ds[]; } dsc;
#elif OUTM == 1
layout(binding=2) readonly  buffer G_U32 { uint gu[]; } gq;
layout(binding=2) readonly  buffer G_S   { float gs[]; } gsc;
layout(binding=4) writeonly buffer D_U32 { uvec2 outu[]; } du2;
#elif OUTM == 2
layout(binding=2) readonly  buffer G_U32 { uint gu[]; } gq;
layout(binding=2) readonly  buffer G_S   { float gs[]; } gsc;
layout(binding=4) writeonly buffer D_U32 { uint outu[]; } dq;
layout(binding=4) writeonly buffer D_S   { float ds[]; } dsc;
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
        uint ss = tid >> 7u, t = tid & 127u, sub = s0 + ss, row0 = (t >> 2u) * 2u, r = t & 3u, gm = gm_base + row0;
        uint m_pair = (gm & 127u) >> 1u;
        uint base = ((gm >> 7) * nb_k + ib_k) * 14080u + (m_pair / 4u) * 880u;
        uint ml = m_pair & 3u, stripe = sub * 4u + ml, ln = stripe * 4u + r;
        uint q32 = ag32.w32[base/4u+ln], sg16 = uint(ag16.w16[base/2u+256u+ln]);
        uint hi16 = uint(ag16.w16[base/2u+384u+stripe]) >> (2u * r), sc8 = uint(ag8.w8[base+832u+stripe]);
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
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID, wr = sg & 3u, wc = sg >> 2u;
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
        [[unroll]] for (uint c = 0u; c < 2u; ++c) coopMatLoad(cb_pf[c], bq8.b128, (cbase + c*TN) * k_u16 + (ib_k*8u)*2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
        load_iq_half(1u, gm_base, ib_k, 4u, tid, nb_k);
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[2];
            [[unroll]] for (uint r = 0u; r < 2u; ++r) coopMatLoad(ca[r], buf_a[0], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[2];
            if (ss == 0u) { cb[0] = cb_pf[0]; cb[1] = cb_pf[1]; }
            else [[unroll]] for (uint c = 0u; c < 2u; ++c) coopMatLoad(cb[c], bq8.b128, (cbase + c*TN) * k_u16 + (ib_k*8u+ss)*2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint r = 0u; r < 2u; ++r) [[unroll]] for (uint c = 0u; c < 2u; ++c) i_cm[r*2u+c] = coopMatMulAdd(ca[r], cb[c], i_cm[r*2u+c]);
        }
        barrier();
        if (ib_k + 1u < nb_k) { load_d(nxt, gm_base, ib_k + 1u, col_base, tid, nb_k); load_iq_half(0u, gm_base, ib_k + 1u, 0u, tid, nb_k); }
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
    uint npad16 = (p.N + 15u) & ~15u, sc_off = (p.M * npad16) / 4u, nb64 = p.M >> 6u, blk64 = gm_base >> 6u;
#if OUTM == 1 || OUTM == 2
    [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
        uint col = cbase + c*TN + lane;
        if (col < p.N) {
            uint ti = r*2u+c, bo = col * p.M + gm_base + wr*WM + r*TM;
            float gs_ = gsc.gs[sc_off + col * nb64 + blk64];
            vec4 gv0 = vec4(unpack8(int(gq.gu[bo/4u]))) * gs_, gv1 = vec4(unpack8(int(gq.gu[bo/4u+1u]))) * gs_;
            [[unroll]] for (uint e = 0u; e < 4u; ++e) { float g = gv0[e]; sums[ti*8u+e] *= (g / (1.0 + exp(-g))); }
            [[unroll]] for (uint e = 0u; e < 4u; ++e) { float g = gv1[e]; sums[ti*8u+e+4u] *= (g / (1.0 + exp(-g))); }
#if OUTM == 1
            du2.outu[bo/4u + 0u] = uvec2(packHalf2x16(vec2(sums[ti*8u],sums[ti*8u+1u])), packHalf2x16(vec2(sums[ti*8u+2u],sums[ti*8u+3u])));
            du2.outu[bo/4u + 1u] = uvec2(packHalf2x16(vec2(sums[ti*8u+4u],sums[ti*8u+5u])), packHalf2x16(vec2(sums[ti*8u+6u],sums[ti*8u+7u])));
#endif
        }
    }
#endif
#if OUTM == 0 || OUTM == 2
    barrier();
    [[unroll]] for (uint c = 0u; c < 2u; ++c) {
        uint col_loc = wc*WN + c*TN + lane; float mx = 0.0;
        [[unroll]] for (uint r = 0u; r < 2u; ++r) [[unroll]] for (uint e = 0u; e < 8u; ++e) mx = max(mx, abs(sums[(r*2u+c)*8u+e]));
        buf_a[0][wr*BN + col_loc] = floatBitsToUint(mx);
    }
    barrier();
    [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
        uint col_loc = wc*WN + c*TN + lane, col = col_base + col_loc;
        if (col < p.N) {
            float m = max(max(uintBitsToFloat(buf_a[0][col_loc]), uintBitsToFloat(buf_a[0][BN+col_loc])),
                          max(uintBitsToFloat(buf_a[0][2u*BN+col_loc]), uintBitsToFloat(buf_a[0][3u*BN+col_loc])));
            float d = m / 127.0, id = d > 0.0 ? (1.0 / d) : 0.0;
            uint ti = r*2u+c, bo = col*p.M + gm_base + wr*WM + r*TM;
            ivec4 i0 = clamp(ivec4(roundEven(vec4(sums[ti*8u],sums[ti*8u+1u],sums[ti*8u+2u],sums[ti*8u+3u])*id)), ivec4(-127), ivec4(127));
            ivec4 i1 = clamp(ivec4(roundEven(vec4(sums[ti*8u+4u],sums[ti*8u+5u],sums[ti*8u+6u],sums[ti*8u+7u])*id)), ivec4(-127), ivec4(127));
            dq.outu[bo/4u]    = (uint(i0.x)&255u)|((uint(i0.y)&255u)<<8)|((uint(i0.z)&255u)<<16)|((uint(i0.w)&255u)<<24);
            dq.outu[bo/4u+1u] = (uint(i1.x)&255u)|((uint(i1.y)&255u)<<8)|((uint(i1.z)&255u)<<16)|((uint(i1.w)&255u)<<24);
            if (wr == 0u && r == 0u) dsc.ds[sc_off + col*nb64 + blk64] = d;
        }
    }
#endif
}
)";
    emit(out, "spv_v42_iq3s_512_gate_q8_64",        comp(iq3s_q864, "v42_iq3s_512_gate_q8_64",        {{"OUTM","0"}}));
    emit(out, "spv_v42_iq3s_512_up_q8_64_to_f16",   comp(iq3s_q864, "v42_iq3s_512_up_q8_64_to_f16",   {{"OUTM","1"}}));
    emit(out, "spv_v42_iq3s_512_up_q8_64_to_q8_64", comp(iq3s_q864, "v42_iq3s_512_up_q8_64_to_q8_64", {{"OUTM","2"}}));

    // 5. FA_EXK V2 (Q32 + PTILE) + optional fused mul_sig16_q8_256 epilogue!
    //    FUSE_SIG=0: writes vec4 o4 (binding 6)
    //    FUSE_SIG=1: reads sig16 (binding 6), writes q8_256 (binding 7)!
    const std::string fa_v42 = std::string(FAHDR) + R"(
const uint NUM_SG = 16u, TOKS_PER_WG = 8u, BC = 64u;
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer QF   { vec4 q4[]; } qbuf;
layout(binding=1) readonly buffer KI8  { uvec4 k[]; } kbuf;
layout(binding=2) readonly buffer DK   { float d[]; } dkbuf;
layout(binding=3) readonly buffer VI8T { uvec4 v[]; } vbuf;
layout(binding=4) readonly buffer SCV  { float s[]; } scvbuf;
layout(binding=5) readonly buffer M16  { uint16_t m[]; } mbuf;
#if FUSE_SIG == 1
layout(binding=6) readonly buffer S16  { uint16_t s[]; } sig16;
layout(binding=7) writeonly buffer QU  { uint q[]; } qout;
layout(binding=7) writeonly buffer QF2 { float d[]; } dout;
#else
layout(binding=6) writeonly buffer OF  { vec4 o4[]; } obuf;
#endif
layout(push_constant) uniform PC {
    uint N_q, KV, H_q, H_kv;
    uint gqa, q_nb1, q_nb2, m_nb1;
    uint k_nb1_u16, k_nb2_u16, v_nb1_u16, v_nb2_u16;
    float scale; uint has_mask, qboff, pad1;
} p;
const uint TM = 8u, TN = 16u, TK = 32u, NT = 4u, KSTEPS = 2u, KSTR = 32u, VTSTR = 16u, PSTR = 16u;
const float LOG2E = 1.4426950408889634;
shared uint s_k[BC * KSTR];
shared float s_dk[4u * BC];
shared uint s_vt[128u * VTSTR];
shared uint s_p[NUM_SG * 8u * PSTR];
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
#if Q32 == 1
    float qd[4][8];
    coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> cq[4];
    [[unroll]] for (uint b = 0u; b < 4u; ++b) {
        [[unroll]] for (uint r = 0u; r < 8u; ++r) {
            uint h_q = h_kv * p.gqa + sg_h0 + r;
            vec4 v = (tok < p.N_q && lane < 8u) ? qbuf.q4[h_q * p.q_nb2 + tok * p.q_nb1 + b * 8u + lane] : vec4(0.0);
            float ml = max(max(abs(v.x),abs(v.y)), max(abs(v.z),abs(v.w)));
            float dq = s_max16(ml) / 127.0; float iv = dq > 0.0 ? 1.0/dq : 0.0; qd[b][r] = dq * scale_log2;
            if (lane < 8u) {
                int i0=int(roundEven(v.x*iv)), i1=int(roundEven(v.y*iv)), i2=int(roundEven(v.z*iv)), i3=int(roundEven(v.w*iv));
                s_qtmp[(sg*8u+r)*8u+lane] = (uint(i0)&255u)|((uint(i1)&255u)<<8)|((uint(i2)&255u)<<16)|((uint(i3)&255u)<<24);
            }
        }
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
        coopMatLoad(cq[b], s_qtmp, sg*64u, 8u, gl_CooperativeMatrixLayoutRowMajor);
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
    }
#else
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
#endif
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
        [[unroll]] for (uint i = tid; i < BC * 8u; i += 256u) {
            uvec4 q = kbuf.k[kb4 + i]; s_k[i*4u+0u]=q.x; s_k[i*4u+1u]=q.y; s_k[i*4u+2u]=q.z; s_k[i*4u+3u]=q.w;
        }
        [[unroll]] for (uint i = tid; i < 4u * BC; i += 256u) s_dk[i] = dkbuf.d[dkb + i];
        [[unroll]] for (uint i = tid; i < 128u * (VTSTR / 4u); i += 256u) {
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
                [[unroll]] for (uint r = 0u; r < 8u; ++r)
#if Q32 == 1
                    sv[nt * 8u + r] = fma(float(ci[r]), qd[b][r] * dkc, sv[nt * 8u + r]);
#else
                    sv[nt * 8u + r] = fma(float(ci[r]), qd[r] * dkc, sv[nt * 8u + r]);
#endif
            }
        }
        if (!full_unmasked) {
            [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
                uint kpos = kv0 + nt * 16u + lane; float mv_ = -1e30;
                if (tok < p.N_q && kpos < p.KV) mv_ = (p.has_mask != 0u) ? (unpackHalf2x16(uint(mbuf.m[tok * p.m_nb1 + kpos])).x * LOG2E) : 0.0;
                [[unroll]] for (uint r = 0u; r < 8u; ++r) sv[nt * 8u + r] = (mv_ > -1e4) ? (sv[nt * 8u + r] + mv_) : -1e30;
            }
        }
        float alpha_r[8], t_sc[8]; bool any_r = false;
        [[unroll]] for (uint r = 0u; r < 8u; ++r) {
            float ml = sv[r]; [[unroll]] for (uint nt = 1u; nt < NT; ++nt) ml = max(ml, sv[nt*8u+r]);
            float mx = s_max16(ml), m_new = max(m_row[r], mx);
            float corr = (m_row[r] > -1e29) ? ((m_new > m_row[r]) ? exp2(m_row[r] - m_new) : 1.0) : 0.0;
            alpha_r[r] = corr; if (corr != 1.0) any_r = true;
#if Q32 == 1
            float t_mul = (mx > -1e29 && m_new > -1e29) ? exp2(mx - m_new) : 0.0;
            t_sc[r] = t_mul;
            float l_loc = 0.0;
            [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
                float pv = (sv[nt*8u+r] > -1e29 && mx > -1e29) ? exp2(max(sv[nt*8u+r] - mx, -24.0)) : 0.0;
                l_loc += pv;
                uint pq = uint(int(pv * 127.0 + 0.5));
                uint pk = subgroupClusteredOr(pq << bsh, 4u);
                if ((lane & 3u) == 0u) s_p[(sg * 8u + r) * PSTR + nt * 4u + (lane >> 2u)] = pk;
            }
            l_row[r] = l_row[r] * corr + s_sum16(l_loc) * t_mul; m_row[r] = m_new;
#else
            t_sc[r] = 1.0;
            float l_loc = 0.0;
            [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
                float pv = (sv[nt*8u+r] > -1e29 && m_new > -1e29) ? exp2(max(sv[nt*8u+r] - m_new, -16.0)) : 0.0;
                l_loc += pv;
                uint pq = uint(int(pv * 127.0 + 0.5));
                uint pk = subgroupClusteredOr(pq << bsh, 4u);
                if ((lane & 3u) == 0u) s_p[(sg * 8u + r) * PSTR + nt * 4u + (lane >> 2u)] = pk;
            }
            l_row[r] = l_row[r] * corr + s_sum16(l_loc); m_row[r] = m_new;
#endif
        }
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
        if (any_r) [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) [[unroll]] for (uint r = 0u; r < 8u; ++r) o_acc[dt*8u+r] *= alpha_r[r];
        coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> pa[2];
        coopMatLoad(pa[0], s_p, sg*8u*PSTR+0u, PSTR, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(pa[1], s_p, sg*8u*PSTR+8u, PSTR, gl_CooperativeMatrixLayoutRowMajor);
        uint scv_b = (h_kv * n_tiles + tile) * 4u;
        [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) {
            float vsc = scvbuf.s[scv_b + (dt >> 1u)] / 127.0;
            coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> co = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
            [[unroll]] for (uint ks = 0u; ks < 2u; ++ks) {
                coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cv;
                coopMatLoad(cv, s_vt, (dt * 16u) * VTSTR + ks * 8u, VTSTR, gl_CooperativeMatrixLayoutColumnMajor);
                co = coopMatMulAdd(pa[ks], cv, co);
            }
            [[unroll]] for (uint r = 0u; r < 8u; ++r) o_acc[dt*8u+r] = fma(float(co[r]), t_sc[r] * vsc, o_acc[dt*8u+r]);
        }
        if (tile + 1u < n_tiles) barrier();
    }
#if FUSE_SIG == 1
    // Epilogue fuses optional in-register FWHT(64) (cache_v_rot!) + mul(attn_out, sig16) + q8_256 quantization!
    // Each subgroup has 8 heads (4 pairs of 2 heads = 4 q8_256 blocks!) for token `tok`!
    if (tok < p.N_q) {
        [[unroll]] for (uint rp = 0u; rp < 4u; ++rp) {
            uint h0 = h_kv * p.gqa + sg_h0 + rp * 2u;
            uint blk256 = h0 >> 1u;
#if FWHT64 == 1
            float inv0 = (l_row[rp*2u+0u] > 0.0) ? (0.125 / l_row[rp*2u+0u]) : 0.0;
            float inv1 = (l_row[rp*2u+1u] > 0.0) ? (0.125 / l_row[rp*2u+1u]) : 0.0;
#else
            float inv0 = (l_row[rp*2u+0u] > 0.0) ? (1.0 / l_row[rp*2u+0u]) : 0.0;
            float inv1 = (l_row[rp*2u+1u] > 0.0) ? (1.0 / l_row[rp*2u+1u]) : 0.0;
#endif
            float v0[8], v1[8];
            [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) {
                v0[dt] = o_acc[dt * 8u + rp * 2u + 0u] * inv0;
                v1[dt] = o_acc[dt * 8u + rp * 2u + 1u] * inv1;
            }
#if FWHT64 == 1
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
#endif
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
                uint p0 = subgroupClusteredOr((uint(i0) & 255u) << bsh, 4u);
                uint p1 = subgroupClusteredOr((uint(i1) & 255u) << bsh, 4u);
                if ((lane & 3u) == 0u) {
                    uint col4 = (tok * p.H_q * 32u);
                    qout.q[col4 + (h0 + 0u) * 32u + dt * 4u + (lane >> 2u)] = p0;
                    qout.q[col4 + (h0 + 1u) * 32u + dt * 4u + (lane >> 2u)] = p1;
                }
            }
            if (lane == 0u) dout.d[p.qboff + tok * 16u + blk256] = d;
        }
    }
#else
    if (tok < p.N_q) [[unroll]] for (uint r = 0u; r < 8u; ++r) {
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
)";
    emit(out, "spv_v42_fa_exk_q32_bc64",            comp(fa_v42, "v42_fa_exk_q32_bc64",            {{"Q32","1"},{"FUSE_SIG","0"},{"FWHT64","0"}}));
    emit(out, "spv_v42_fa_exk_q32_mulsig16_q8_256", comp(fa_v42, "v42_fa_exk_q32_mulsig16_q8_256", {{"Q32","1"},{"FUSE_SIG","1"},{"FWHT64","0"}}));
    emit(out, "spv_v42_fa_exk_q32_fwht64_msig16",   comp(fa_v42, "v42_fa_exk_q32_fwht64_msig16",   {{"Q32","1"},{"FUSE_SIG","1"},{"FWHT64","1"}}));
    emit(out, "spv_v42_fa_exk_mulsig16_q8_256",     comp(fa_v42, "v42_fa_exk_mulsig16_q8_256",     {{"Q32","0"},{"FUSE_SIG","1"},{"FWHT64","0"}}));

    // 6. Split-K Q4_0 Flash-Decoding (100% exact FP32! Reads KV ONCE across all N_q * 16 Q heads!)
    //    Stage 1: grid = (S=32, H_kv=2). WG=256 (16 subgroups of 16 lanes).
    //             Each subgroup processes 1/16 of the split's KV tokens? No: each subgroup owns 1 Q_head?
    //             Even better: 16 subgroups own h_local = 0..15, sharing K/V via 16-token SLM? No, Q4_0 K/V
    //             is small (18B/32 -> 72B/tok)! Wait: if all 16 subgroups iterate over tokens of [kv_beg, kv_end),
    //             loading K/V into SLM in batches of 16 tokens -> 100% coalesced DRAM read, 16× reuse across h_q
    //             AND N_q (up to 7 or 16)!
    //    Let's handle N_q up to 8 (or chunked in calls of <=8 via dispatch z if N_q > 8!).
    //    Each WG: grid=(S, H_kv, ceil(N_q/QCH)). Subgroup sg (0..15) owns Q head h_q = h_kv*16 + sg!
    //    Within a subgroup, 16 lanes own 128 dims (8 dims each = 2 vec4s!). Wait: each lane holds q[QCH][8]!
    //    For each KV token c in [kv0, kv1), ALL 16 lanes dot Q[t][0..127] with K[c][0..127] (subgroupAdd!),
    //    update online softmax (m[t], l[t], o[t][0..7]) — 100% exact FP32 Q4_0, ZERO rounding error!
    //    At S=32, H_kv=2, N_q=7 -> 64 WGs, reads 36.6 MB ONCE @ ~90 GB/s = ~0.41 ms/layer vs 5.0 ms/layer!!
    const std::string fa_dec_split = std::string(FAHDR) + R"(
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly  buffer QF   { vec4 q4[]; } qbuf;
layout(binding=1) readonly  buffer KU16 { uint16_t u16[]; } kbuf;
layout(binding=2) readonly  buffer VU16 { uint16_t u16[]; } vbuf;
layout(binding=3) readonly  buffer M16  { uint16_t m[]; } mbuf;
layout(binding=4) writeonly buffer OP   { vec4 o[]; } opart;
layout(binding=5) writeonly buffer ML   { vec2 ml[]; } mlpart;
layout(push_constant) uniform PC {
    uint N_q, KV, H_q, H_kv;
    uint gqa, q_nb1, q_nb2, m_nb1;
    uint k_nb1_u16, k_nb2_u16, v_nb1_u16, v_nb2_u16;
    float scale; uint has_mask, n_splits, q_off;
} p;
const uint TILE = 16u;
shared vec4 s_k[TILE * 32u];
shared vec4 s_v[TILE * 32u];
void main() {
    uint tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint split = gl_WorkGroupID.x, h_kv = gl_WorkGroupID.y;
    uint q0 = p.q_off + gl_WorkGroupID.z * QCH;
    uint h_q = h_kv * p.gqa + sg;
    uint per = (p.KV + p.n_splits - 1u) / p.n_splits;
    uint kv_beg = split * per;
    uint kv_end = min(kv_beg + per, p.KV);

    vec4 q0_v[QCH], q1_v[QCH];
    float m_r[QCH], l_r[QCH];
    vec4 o0[QCH], o1[QCH];
    [[unroll]] for (uint t = 0u; t < QCH; ++t) {
        uint tok = q0 + t;
        if (tok < p.N_q) {
            q0_v[t] = qbuf.q4[h_q * p.q_nb2 + tok * p.q_nb1 + lane] * p.scale;
            q1_v[t] = qbuf.q4[h_q * p.q_nb2 + tok * p.q_nb1 + lane + 16u] * p.scale;
        } else { q0_v[t] = vec4(0.0); q1_v[t] = vec4(0.0); }
        m_r[t] = -1e30; l_r[t] = 0.0; o0[t] = vec4(0.0); o1[t] = vec4(0.0);
    }

    for (uint kb = kv_beg; kb < kv_end; kb += TILE) {
        uint cnt = min(TILE, kv_end - kb);
        // 256 threads load cnt tokens x 4 Q4_0 blocks (64 threads per token? No: cnt*4 blocks -> 64 threads cover 16*4=64 blocks, 4x unroll!)
        // Wait: 16 tokens * 128 dims / 4 = 512 vec4s -> 2 vec4s per thread! Even cleaner: 256 threads load 64 blocks * 2 (K and V) * 8 vec4s!
        for (uint b = tid; b < cnt * 4u; b += 256u) {
            uint c = b >> 2u, blk = b & 3u, pos = kb + c;
            uint kbase = pos * p.k_nb1_u16 + h_kv * p.k_nb2_u16 + blk * 9u;
            uint vbase = pos * p.v_nb1_u16 + h_kv * p.v_nb2_u16 + blk * 9u;
            float dk = unpackHalf2x16(uint(kbuf.u16[kbase])).x;
            float dv = unpackHalf2x16(uint(vbuf.u16[vbase])).x;
            uint dst_i = c * 32u + blk * 8u;
            [[unroll]] for (uint j = 0u; j < 4u; ++j) {
                uint kr = uint(kbuf.u16[kbase + 1u + j * 2u]) | (uint(kbuf.u16[kbase + 2u + j * 2u]) << 16u);
                uint vr = uint(vbuf.u16[vbase + 1u + j * 2u]) | (uint(vbuf.u16[vbase + 2u + j * 2u]) << 16u);
                vec4 klo = vec4(float(int(kr & 15u)-8), float(int((kr>>8)&15u)-8), float(int((kr>>16)&15u)-8), float(int((kr>>24)&15u)-8)) * dk;
                vec4 khi = vec4(float(int((kr>>4)&15u)-8), float(int((kr>>12)&15u)-8), float(int((kr>>20)&15u)-8), float(int((kr>>28)&15u)-8)) * dk;
                vec4 vlo = vec4(float(int(vr & 15u)-8), float(int((vr>>8)&15u)-8), float(int((vr>>16)&15u)-8), float(int((vr>>24)&15u)-8)) * dv;
                vec4 vhi = vec4(float(int((vr>>4)&15u)-8), float(int((vr>>12)&15u)-8), float(int((vr>>20)&15u)-8), float(int((vr>>28)&15u)-8)) * dv;
                s_k[dst_i + j]      = klo;
                s_k[dst_i + 4u + j] = khi;
                s_v[dst_i + j]      = vlo;
                s_v[dst_i + 4u + j] = vhi;
            }
        }
        barrier();
        for (uint c = 0u; c < cnt; ++c) {
            uint pos = kb + c;
            vec4 k0 = s_k[c * 32u + lane], k1 = s_k[c * 32u + lane + 16u];
            vec4 v0 = s_v[c * 32u + lane], v1 = s_v[c * 32u + lane + 16u];
            [[unroll]] for (uint t = 0u; t < QCH; ++t) {
                uint tok = q0 + t;
                if (tok < p.N_q) {
                    float mv = (p.has_mask != 0u) ? unpackHalf2x16(uint(mbuf.m[tok * p.m_nb1 + pos])).x : 0.0;
                    if (mv > -1e4) {
                        float sc = subgroupAdd(dot(q0_v[t], k0) + dot(q1_v[t], k1)) + mv;
                        float mn = max(m_r[t], sc);
                        float corr = (m_r[t] > -1e29) ? exp(m_r[t] - mn) : 0.0;
                        float w = exp(sc - mn);
                        o0[t] = o0[t] * corr + v0 * w;
                        o1[t] = o1[t] * corr + v1 * w;
                        l_r[t] = l_r[t] * corr + w;
                        m_r[t] = mn;
                    }
                }
            }
        }
        if (kb + TILE < kv_end) barrier();
    }
    [[unroll]] for (uint t = 0u; t < QCH; ++t) {
        uint tok = q0 + t;
        if (tok < p.N_q) {
            uint idx = (tok * p.H_q + h_q) * p.n_splits + split;
            opart.o[idx * 32u + lane]       = o0[t];
            opart.o[idx * 32u + lane + 16u] = o1[t];
            if (lane == 0u) mlpart.ml[idx] = vec2(m_r[t], l_r[t]);
        }
    }
}
)";
    emit(out, "spv_v42_fa_dec_split_q4_c8", comp(fa_dec_split, "v42_fa_dec_split_q4_c8", {{"QCH","8"}}));

    const std::string fa_dec_comb = R"(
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
        if (v.y > 0.0) { float w = exp(v.x - mx); lsum += v.y * w; acc += opart.o[(base + s) * 32u + lane] * w; }
    }
    obuf.o4[(tok * p.H_q + h_q) * 32u + lane] = (lsum > 0.0) ? (acc / lsum) : vec4(0.0);
}
)";
    emit(out, "spv_v42_fa_dec_combine", comp(fa_dec_comb, "v42_fa_dec_combine", {}));

    // 7. Generalized V4.2 Decode kernels for NN = 5 (cap=4), 11 (cap=10), 16 (cap=15)!
    const std::string q2k_n = std::string(DHDR) + R"(
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=1) readonly buffer BQ8 { uint q32[]; } bq8;
layout(binding=1) readonly buffer BS2 { vec2 bs[]; } bs2;
layout(binding=2) writeonly buffer D  { float outd[]; } dst;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
layout(local_size_x = WG, local_size_y = 1, local_size_z = 1) in;
const uint NSG = WG / 16u;
shared float sh[NN * NR * NSG];
void main() {
    uint tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint first_row = gl_WorkGroupID.x * NR;
    uint nb_k = p.K >> 8u, nb32 = p.K >> 5u, k_u32 = p.K >> 2u;
    uint h = lane >> 3u, l = lane & 7u, is16 = l >> 2u, boff2 = p.boff >> 1u;
    float temp[NN][NR];
    [[unroll]] for (uint j = 0u; j < NN; ++j) [[unroll]] for (uint r = 0u; r < NR; ++r) temp[j][r] = 0.0;
    for (uint i = sg; i < nb_k; i += NSG) {
        uint sub_base = i * 8u + h * 4u;
        [[unroll]] for (uint g = 0u; g < 4u; ++g) {
            uint sub = sub_base + g;
            uint bq[NN]; float bd[NN]; float ms[NN];
            [[unroll]] for (uint j = 0u; j < NN; ++j) {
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
                [[unroll]] for (uint j = 0u; j < NN; ++j)
                    temp[j][r] += fma(float(dotPacked4x8EXT(q4, int(bq[j]))) * bd[j], d_eff, ms[j] * m_eff);
            }
        }
    }
    [[unroll]] for (uint j = 0u; j < NN; ++j) [[unroll]] for (uint r = 0u; r < NR; ++r) {
        float v = subgroupAdd(temp[j][r]);
        if (lane == 0u) sh[(j * NR + r) * NSG + sg] = v;
    }
    barrier();
    if (tid == 0u) [[unroll]] for (uint j = 0u; j < NN; ++j) [[unroll]] for (uint r = 0u; r < NR; ++r) {
        float s = 0.0; [[unroll]] for (uint k = 0u; k < NSG; ++k) s += sh[(j * NR + r) * NSG + k];
        dst.outd[j * p.M + first_row + r] = s;
    }
}
)";
    const std::string q45k_n = std::string(DHDR) + R"(
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=1) readonly buffer BQ8 { uint q32[]; } bq8;
layout(binding=1) readonly buffer BS2 { vec2 bs[]; } bs2;
layout(binding=2) writeonly buffer D  { float outd[]; } dst;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
layout(local_size_x = WG, local_size_y = 1, local_size_z = 1) in;
const uint NSG = WG / 16u;
const uint BSZ = IS_Q5 == 1 ? 44u : 36u;
const uint QO_BASE = IS_Q5 == 1 ? 12u : 4u;
shared float sh[NN * NR * NSG];
void main() {
    uint tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint first_row = gl_WorkGroupID.x * NR;
    uint nb_k = p.K >> 8u, nb32 = p.K >> 5u, k_u32 = p.K >> 2u;
    uint h = lane >> 3u, l = lane & 7u, boff2 = p.boff >> 1u;
    float temp[NN][NR];
    [[unroll]] for (uint j = 0u; j < NN; ++j) [[unroll]] for (uint r = 0u; r < NR; ++r) temp[j][r] = 0.0;
    for (uint i = sg; i < nb_k; i += NSG) {
        [[unroll]] for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint g = p2 * 2u + h, s0 = 2u * g, s1 = s0 + 1u;
            uint sub0 = i * 8u + s0, sub1 = sub0 + 1u;
            uint bq0[NN], bq1[NN]; vec2 bds0[NN], bds1[NN];
            [[unroll]] for (uint j = 0u; j < NN; ++j) {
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
                [[unroll]] for (uint j = 0u; j < NN; ++j) {
                    int i0 = dotPacked4x8EXT(int(qlo), int(bq0[j]));
                    int i1 = dotPacked4x8EXT(int(qhi), int(bq1[j]));
                    temp[j][r] += fma(float(i0) * d_lo, bds0[j].x, m_lo * bds0[j].y * 0.125)
                                + fma(float(i1) * d_hi, bds1[j].x, m_hi * bds1[j].y * 0.125);
                }
            }
        }
    }
    [[unroll]] for (uint j = 0u; j < NN; ++j) [[unroll]] for (uint r = 0u; r < NR; ++r) {
        float v = subgroupAdd(temp[j][r]);
        if (lane == 0u) sh[(j * NR + r) * NSG + sg] = v;
    }
    barrier();
    if (tid == 0u) [[unroll]] for (uint j = 0u; j < NN; ++j) [[unroll]] for (uint r = 0u; r < NR; ++r) {
        float s = 0.0; [[unroll]] for (uint k = 0u; k < NSG; ++k) s += sh[(j * NR + r) * NSG + k];
        dst.outd[j * p.M + first_row + r] = s;
    }
}
)";
    const std::string q6k_n = std::string(DHDR) + R"(
layout(binding=0) readonly buffer A16 { uint16_t w16[]; } a16;
layout(binding=1) readonly buffer BF  { vec4 b4[]; } bf;
layout(binding=2) writeonly buffer D  { float outd[]; } dst;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint stride_d; } p;
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;
const uint NSG = 2u, NR = 4u;
shared float sh[NN * NR * NSG];
void main() {
    uint tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint first_row = gl_WorkGroupID.x * NR;
    uint nb_k = p.K >> 8u, k_v4 = p.K >> 2u;
    uint h = lane >> 3u, l = lane & 7u;
    float temp[NN][NR];
    [[unroll]] for (uint j = 0u; j < NN; ++j) [[unroll]] for (uint r = 0u; r < NR; ++r) temp[j][r] = 0.0;
    for (uint i = sg; i < nb_k; i += NSG) {
        uint y0 = i * 64u + h * 32u + l;
        vec4 b0[NN], b1[NN], b2[NN], b3[NN];
        [[unroll]] for (uint j = 0u; j < NN; ++j) {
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
            [[unroll]] for (uint j = 0u; j < NN; ++j)
                temp[j][r] += dot(w0, b0[j]) + dot(w1, b1[j]) + dot(w2, b2[j]) + dot(w3, b3[j]);
        }
    }
    [[unroll]] for (uint j = 0u; j < NN; ++j) [[unroll]] for (uint r = 0u; r < NR; ++r) {
        float v = subgroupAdd(temp[j][r]);
        if (lane == 0u) sh[(j * NR + r) * NSG + sg] = v;
    }
    barrier();
    if (tid == 0u) [[unroll]] for (uint j = 0u; j < NN; ++j) [[unroll]] for (uint r = 0u; r < NR; ++r) {
        if (first_row + r < p.M) {
            float s = sh[(j * NR + r) * NSG + 0u] + sh[(j * NR + r) * NSG + 1u];
            dst.outd[j * p.stride_d + first_row + r] = s;
        }
    }
}
)";
    const std::string iq3s_n = std::string(DHDR) + R"(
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
    uint lane = gl_SubgroupInvocationID, first_row = gl_WorkGroupID.x * 4u;
    uint s = lane >> 1u, l0 = (lane & 1u) * 2u;
    uint nb_k = p.K >> 8u, k_u32 = p.K >> 2u, nb = p.K >> 5u;
    float temp[NN][4];
    [[unroll]] for (uint j = 0u; j < NN; ++j) [[unroll]] for (uint r = 0u; r < 4u; ++r) temp[j][r] = 0.0;
    for (uint i = 0u; i < nb_k; ++i) {
        uint y = 64u * i + 8u * s, blk_idx = 8u * i + s;
        float bsd[NN]; [[unroll]] for (uint j = 0u; j < NN; ++j) bsd[j] = bsf.bs[p.boff + j * nb + blk_idx];
        [[unroll]] for (uint ll = 0u; ll < 2u; ++ll) {
            uint l = l0 + ll; uvec2 bv[NN];
            [[unroll]] for (uint j = 0u; j < NN; ++j) { uint idx = j * k_u32 + y + 2u * l; bv[j] = uvec2(bq8.q32[idx], bq8.q32[idx + 1u]); }
            [[unroll]] for (uint n = 0u; n < 4u; n += 2u) {
                uint row = first_row + n;
                uint base = ((row >> 7u) * nb_k + i) * 14080u + ((row & 127u) / 8u) * 880u;
                uint m = (row & 7u) >> 1u, stripe = s * 4u + m, ln = 4u * stripe + l;
                vec2 d = unpackHalf2x16(a32.w32[base / 4u + 216u + m]);
                uint sc = uint(a8.w8[base + 832u + stripe]);
                vec2 db = d * vec2(1u + 2u * (sc & 15u), 1u + 2u * (sc >> 4u));
                uint high = uint(a16.w16[base / 2u + 384u + stripe]), q = a32.w32[base / 4u + ln], sign = uint(a16.w16[base / 2u + 256u + ln]);
                [[unroll]] for (uint h = 0u; h < 2u; ++h) {
                    uint lo = q >> (16u * h), hi = high >> (8u * h + 2u * l), sgv = sign >> (8u * h);
                    int g0 = int(sg_p((lo & 255u) | ((hi & 1u) << 8u), sgv));
                    int g1 = int(sg_p(((lo >> 8u) & 255u) | ((hi & 2u) << 7u), sgv >> 4u));
                    [[unroll]] for (uint j = 0u; j < NN; ++j)
                        temp[j][n+h] = fma(db[h] * bsd[j], float(dotPacked4x8EXT(g0, int(bv[j].x)) + dotPacked4x8EXT(g1, int(bv[j].y))), temp[j][n+h]);
                }
            }
        }
    }
    [[unroll]] for (uint j = 0u; j < NN; ++j) [[unroll]] for (uint r = 0u; r < 4u; ++r) {
        float v = subgroupAdd(temp[j][r]); if (lane == 0u) dst.outd[j * p.M + first_row + r] = v;
    }
}
)";
    const std::string q3k_n = std::string(DHDR) + R"(
layout(binding=0) readonly buffer A16 { uint16_t w16[]; } a16;
layout(binding=1) readonly buffer BQ8 { uint q32[]; } bq8;
layout(binding=1) readonly buffer BS  { float bs[]; } bsf;
layout(binding=2) writeonly buffer D  { float outd[]; } dst;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
const uint NSG = 8u, NR = 4u;
shared float sh[NN * NR * NSG];
void main() {
    uint tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint first_row = gl_WorkGroupID.x * NR;
    uint nb_k = p.K >> 8u, nb32 = p.K >> 5u, k_u32 = p.K >> 2u;
    uint g = lane >> 3u, r8 = lane & 7u, is_half = r8 >> 2u;
    float temp[NN][NR];
    [[unroll]] for (uint j = 0u; j < NN; ++j) [[unroll]] for (uint r = 0u; r < NR; ++r) temp[j][r] = 0.0;
    for (uint i = sg; i < nb_k; i += NSG) {
        uint sub0 = i * 8u + g * 4u;
        [[unroll]] for (uint jj = 0u; jj < 4u; ++jj) {
            uint bq[NN]; float bd[NN];
            [[unroll]] for (uint j = 0u; j < NN; ++j) { bq[j] = bq8.q32[j * k_u32 + (sub0 + jj) * 8u + r8]; bd[j] = bsf.bs[p.boff + j * nb32 + sub0 + jj]; }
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
                [[unroll]] for (uint j = 0u; j < NN; ++j)
                    temp[j][r] = fma(float(dotPacked4x8EXT(w, int(bq[j]))) * bd[j], scf, temp[j][r]);
            }
        }
    }
    [[unroll]] for (uint j = 0u; j < NN; ++j) [[unroll]] for (uint r = 0u; r < NR; ++r) {
        float v = subgroupAdd(temp[j][r]); if (lane == 0u) sh[(j * NR + r) * NSG + sg] = v;
    }
    barrier();
    if (tid == 0u) [[unroll]] for (uint j = 0u; j < NN; ++j) [[unroll]] for (uint r = 0u; r < NR; ++r) {
        float s = 0.0; [[unroll]] for (uint k = 0u; k < NSG; ++k) s += sh[(j * NR + r) * NSG + k];
        dst.outd[j * p.M + first_row + r] = s;
    }
}
)";
    const std::string q8_kv_n = std::string(DHDR) + R"(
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
    bool is_v = (wg >= p.M); uint row = is_v ? (wg - p.M) : wg;
    uint nb = p.K >> 5u, k_u32 = p.K >> 2u, boff2 = p.boff >> 1u;
    uint blk_off = lane >> 3u, r8 = lane & 7u;
    float temp[NN]; [[unroll]] for (uint j = 0u; j < NN; ++j) temp[j] = 0.0;
    for (uint ib = blk_off; ib < nb; ib += 2u) {
        uint b16 = (row * nb + ib) * 17u;
        float d = unpackHalf2x16(uint(is_v ? av16.w16[b16] : ak16.w16[b16])).x;
        uint w0 = uint(is_v ? av16.w16[b16 + 1u + r8 * 2u] : ak16.w16[b16 + 1u + r8 * 2u]);
        uint w1 = uint(is_v ? av16.w16[b16 + 2u + r8 * 2u] : ak16.w16[b16 + 2u + r8 * 2u]);
        int q = int(w0 | (w1 << 16u));
        [[unroll]] for (uint j = 0u; j < NN; ++j) {
            int bq = int(bq8.q32[j * k_u32 + ib * 8u + r8]);
            float bd = bs2.bs[boff2 + j * nb + ib].x;
            temp[j] = fma(float(dotPacked4x8EXT(q, bq)) * bd, d, temp[j]);
        }
    }
    [[unroll]] for (uint j = 0u; j < NN; ++j) {
        float v = subgroupAdd(temp[j]);
        if (lane == 0u) { if (is_v) dv.y[j * p.M + row] = v; else dk.y[j * p.M + row] = v; }
    }
}
)";
    const std::string q4k_n16_j8 = std::string(DHDR) + R"(
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=1) readonly buffer BQ8 { uint q32[]; } bq8;
layout(binding=1) readonly buffer BS2 { vec2 bs[]; } bs2;
layout(binding=2) writeonly buffer D  { float outd[]; } dst;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
const uint NSG = 4u, NR = 4u;
shared float sh[8u * NR * NSG];
void main() {
    uint tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint first_row = gl_WorkGroupID.x * NR;
    uint nb_k = p.K >> 8u, nb32 = p.K >> 5u, k_u32 = p.K >> 2u;
    uint h = lane >> 3u, l = lane & 7u, boff2 = p.boff >> 1u;
    for (uint jc = 0u; jc < 2u; ++jc) {
        uint jb = jc * 8u;
        float temp[8][NR];
        [[unroll]] for (uint j = 0u; j < 8u; ++j) [[unroll]] for (uint r = 0u; r < NR; ++r) temp[j][r] = 0.0;
        for (uint i = sg; i < nb_k; i += NSG) {
            [[unroll]] for (uint p2 = 0u; p2 < 2u; ++p2) {
                uint g = p2 * 2u + h, s0 = 2u * g, s1 = s0 + 1u;
                uint sub0 = i * 8u + s0, sub1 = sub0 + 1u;
                uint bq0[8], bq1[8]; vec2 bds0[8], bds1[8];
                [[unroll]] for (uint j = 0u; j < 8u; ++j) {
                    uint jj = jb + j;
                    bq0[j]  = bq8.q32[jj * k_u32 + sub0 * 8u + l];
                    bq1[j]  = bq8.q32[jj * k_u32 + sub1 * 8u + l];
                    bds0[j] = bs2.bs[boff2 + jj * nb32 + sub0];
                    bds1[j] = bs2.bs[boff2 + jj * nb32 + sub1];
                }
                [[unroll]] for (uint r = 0u; r < NR; ++r) {
                    uint b32 = ((first_row + r) * nb_k + i) * 36u;
                    vec2 dm = unpackHalf2x16(a32.w32[b32]);
                    uint sc0 = a32.w32[b32 + 1u], sc1 = a32.w32[b32 + 2u], sc2 = a32.w32[b32 + 3u];
                    uint raw = a32.w32[b32 + 4u + g * 8u + l];
                    uint qlo = raw & 0x0F0F0F0Fu, qhi = (raw >> 4u) & 0x0F0F0F0Fu;
                    uint sh0 = (s0 & 3u) * 8u, sh1 = (s1 & 3u) * 8u;
                    uint j0 = (sc0 >> sh0) & 255u, j0_4 = (sc1 >> sh0) & 255u, j0_8 = (sc2 >> sh0) & 255u;
                    uint j1 = (sc0 >> sh1) & 255u, j1_4 = (sc1 >> sh1) & 255u, j1_8 = (sc2 >> sh1) & 255u;
                    float d_lo = dm.x * float((s0 < 4u) ? (j0 & 63u) : ((j0_8 & 15u) | ((j0 >> 6) << 4)));
                    float m_lo = -dm.y * float((s0 < 4u) ? (j0_4 & 63u) : ((j0_8 >> 4) | ((j0_4 >> 6) << 4)));
                    float d_hi = dm.x * float((s1 < 4u) ? (j1 & 63u) : ((j1_8 & 15u) | ((j1 >> 6) << 4)));
                    float m_hi = -dm.y * float((s1 < 4u) ? (j1_4 & 63u) : ((j1_8 >> 4) | ((j1_4 >> 6) << 4)));
                    [[unroll]] for (uint j = 0u; j < 8u; ++j) {
                        int i0 = dotPacked4x8EXT(int(qlo), int(bq0[j]));
                        int i1 = dotPacked4x8EXT(int(qhi), int(bq1[j]));
                        temp[j][r] += fma(float(i0) * d_lo, bds0[j].x, m_lo * bds0[j].y * 0.125)
                                    + fma(float(i1) * d_hi, bds1[j].x, m_hi * bds1[j].y * 0.125);
                    }
                }
            }
        }
        [[unroll]] for (uint j = 0u; j < 8u; ++j) [[unroll]] for (uint r = 0u; r < NR; ++r) {
            float v = subgroupAdd(temp[j][r]);
            if (lane == 0u) sh[(j * NR + r) * NSG + sg] = v;
        }
        barrier();
        if (tid == 0u) [[unroll]] for (uint j = 0u; j < 8u; ++j) [[unroll]] for (uint r = 0u; r < NR; ++r) {
            float s = 0.0; [[unroll]] for (uint k = 0u; k < NSG; ++k) s += sh[(j * NR + r) * NSG + k];
            dst.outd[(jb + j) * p.M + first_row + r] = s;
        }
        if (jc == 0u) barrier();
    }
}
)";
    const std::string iq3s_n16_j8 = std::string(DHDR) + R"(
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
    uint lane = gl_SubgroupInvocationID, first_row = gl_WorkGroupID.x * 4u;
    uint s = lane >> 1u, l0 = (lane & 1u) * 2u;
    uint nb_k = p.K >> 8u, k_u32 = p.K >> 2u, nb = p.K >> 5u;
    for (uint jc = 0u; jc < 2u; ++jc) {
        uint jb = jc * 8u;
        float temp[8][4];
        [[unroll]] for (uint j = 0u; j < 8u; ++j) [[unroll]] for (uint r = 0u; r < 4u; ++r) temp[j][r] = 0.0;
        for (uint i = 0u; i < nb_k; ++i) {
            uint y = 64u * i + 8u * s, blk_idx = 8u * i + s;
            float bsd[8]; [[unroll]] for (uint j = 0u; j < 8u; ++j) bsd[j] = bsf.bs[p.boff + (jb + j) * nb + blk_idx];
            [[unroll]] for (uint ll = 0u; ll < 2u; ++ll) {
                uint l = l0 + ll; uvec2 bv[8];
                [[unroll]] for (uint j = 0u; j < 8u; ++j) { uint idx = (jb + j) * k_u32 + y + 2u * l; bv[j] = uvec2(bq8.q32[idx], bq8.q32[idx + 1u]); }
                [[unroll]] for (uint n = 0u; n < 4u; n += 2u) {
                    uint row = first_row + n;
                    uint base = ((row >> 7u) * nb_k + i) * 14080u + ((row & 127u) / 8u) * 880u;
                    uint m = (row & 7u) >> 1u, stripe = s * 4u + m, ln = 4u * stripe + l;
                    vec2 d = unpackHalf2x16(a32.w32[base / 4u + 216u + m]);
                    uint sc = uint(a8.w8[base + 832u + stripe]);
                    vec2 db = d * vec2(1u + 2u * (sc & 15u), 1u + 2u * (sc >> 4u));
                    uint high = uint(a16.w16[base / 2u + 384u + stripe]), q = a32.w32[base / 4u + ln], sign = uint(a16.w16[base / 2u + 256u + ln]);
                    [[unroll]] for (uint h = 0u; h < 2u; ++h) {
                        uint lo = q >> (16u * h), hi = high >> (8u * h + 2u * l), sgv = sign >> (8u * h);
                        int g0 = int(sg_p((lo & 255u) | ((hi & 1u) << 8u), sgv));
                        int g1 = int(sg_p(((lo >> 8u) & 255u) | ((hi & 2u) << 7u), sgv >> 4u));
                        [[unroll]] for (uint j = 0u; j < 8u; ++j)
                            temp[j][n+h] = fma(db[h] * bsd[j], float(dotPacked4x8EXT(g0, int(bv[j].x)) + dotPacked4x8EXT(g1, int(bv[j].y))), temp[j][n+h]);
                    }
                }
            }
        }
        [[unroll]] for (uint j = 0u; j < 8u; ++j) [[unroll]] for (uint r = 0u; r < 4u; ++r) {
            float v = subgroupAdd(temp[j][r]); if (lane == 0u) dst.outd[(jb + j) * p.M + first_row + r] = v;
        }
    }
}
)";
    for (const char *nn : {"5", "11", "16"}) {
        std::string sfx = std::string("_n") + nn;
        bool is16 = (std::strcmp(nn, "16") == 0);
        emit(out, ("spv_v42_iq3s" + sfx + "_w16_r4").c_str(),  is16 ? comp(iq3s_n16_j8, "iq3s_n16_j8", {}) : comp(iq3s_n,  ("iq3s"+sfx).c_str(),  {{"NN",nn}}));
        emit(out, ("spv_v42_q3k"  + sfx + "_w128_r4").c_str(), comp(q3k_n,   ("q3k"+sfx).c_str(),   {{"NN",nn}}));
        emit(out, ("spv_v42_q4k"  + sfx + "_w64_r2").c_str(),  comp(q45k_n,  ("q4k2"+sfx).c_str(),  {{"NN",nn},{"WG","64"},{"NR","2"},{"IS_Q5","0"}}));
        emit(out, ("spv_v42_q4k"  + sfx + "_w64_r4").c_str(),  is16 ? comp(q4k_n16_j8, "q4k_n16_j8", {}) : comp(q45k_n,  ("q4k4"+sfx).c_str(),  {{"NN",nn},{"WG","64"},{"NR","4"},{"IS_Q5","0"}}));
        emit(out, ("spv_v42_q5k"  + sfx + "_w64_r2").c_str(),  comp(q45k_n,  ("q5k2"+sfx).c_str(),  {{"NN",nn},{"WG","64"},{"NR","2"},{"IS_Q5","1"}}));
        emit(out, ("spv_v42_q6k"  + sfx + "_w32_r4").c_str(),  comp(q6k_n,   ("q6k"+sfx).c_str(),   {{"NN",nn}}));
        emit(out, ("spv_v42_q2k"  + sfx + "_w32_r4").c_str(),  comp(q2k_n,   ("q2k32"+sfx).c_str(), {{"NN",nn},{"WG","32"},{"NR","4"}}));
        emit(out, ("spv_v42_q2k"  + sfx + "_w64_r4").c_str(),  comp(q2k_n,   ("q2k64"+sfx).c_str(), {{"NN",nn},{"WG","64"},{"NR","4"}}));
        emit(out, ("spv_v42_q8_kv"+ sfx + "_w16").c_str(),     comp(q8_kv_n, ("q8kv"+sfx).c_str(),  {{"NN",nn}}));
    }

    // 8. V4.2 BM=128 register B-reuse for Q3_K & Q4_K ffn_down (M=6656, K=19968, N=512: 52 WGs instead of 104!)
    const std::string q3k_128x512 = std::string(HDR) + R"(
layout(local_size_x = 1024, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A16 { uint16_t w16[]; } a16;
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=1) readonly buffer BQ8 { uvec4 b128[]; } bq8;
layout(binding=1) readonly buffer BS  { float bs[]; } bscale;
layout(binding=2) writeonly buffer D  { float outd[]; } dst;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
const uint BM = 64u, BN = 512u, WM = 16u, WN = 32u, TM = 8u, TN = 16u, TK = 32u;
shared uint  buf_a0[BM * 8u * 4u];
shared uint  buf_a1[BM * 8u * 4u];
shared float buf_da0[BM];
shared float buf_da1[BM];
shared float buf_db[BN];
uint rd_u32(uint b16, uint off16) {
    uint idx = b16 + off16;
    if ((idx & 1u) == 0u) return a32.w32[idx >> 1u];
    return uint(a16.w16[idx]) | (uint(a16.w16[idx + 1u]) << 16u);
}
void load_q3_pair(uint gm_base, uint ib_k, uint g, uint tid, uint nb_k) {
    uint jp = tid >> 9u, t2 = tid & 511u, row = t2 >> 3u, hr = t2 & 7u, is_h = hr >> 2u, r = hr & 3u;
    [[unroll]] for (uint halfm = 0u; halfm < 2u; ++halfm) {
        uint gm = gm_base + halfm * BM + row;
        uint b16 = (gm * nb_k + ib_k) * 55u;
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
            uint pk = (uint(qi.x)&255u)|((uint(qi.y)&255u)<<8)|((uint(qi.z)&255u)<<16)|((uint(qi.w)&255u)<<24);
            if (halfm == 0u) buf_a0[(j * BM + row) * 8u + hr] = pk;
            else             buf_a1[(j * BM + row) * 8u + hr] = pk;
        }
    }
}
void main() {
    uint tid = gl_LocalInvocationID.x, col_base = gl_WorkGroupID.x * BN, gm_base = gl_WorkGroupID.y * 128u;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID, wr = sg & 3u, wc = sg >> 2u;
    uint nb_k = p.K >> 8u, k_u16 = p.K >> 4u, cbase = col_base + wc * WN;
    float sums0[32], sums1[32];
    [[unroll]] for (uint i = 0u; i < 32u; ++i) { sums0[i] = 0.0; sums1[i] = 0.0; }
    for (uint ib_k = 0u; ib_k < nb_k; ++ib_k) {
        if (tid < BM) {
            buf_da0[tid] = unpackHalf2x16(uint(a16.w16[((gm_base + tid) * nb_k + ib_k) * 55u + 54u])).x;
            buf_da1[tid] = unpackHalf2x16(uint(a16.w16[((gm_base + BM + tid) * nb_k + ib_k) * 55u + 54u])).x;
        }
        if (tid < BN) buf_db[tid] = bscale.bs[p.boff + min(col_base + tid, p.N - 1u) * nb_k + ib_k];
        coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> ic0[4], ic1[4];
        [[unroll]] for (uint i = 0u; i < 4u; ++i) {
            ic0[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
            ic1[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
        }
        [[unroll]] for (uint g = 0u; g < 2u; ++g) {
            load_q3_pair(gm_base, ib_k, g, tid, nb_k);
            barrier();
            [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
                coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[2];
                [[unroll]] for (uint c = 0u; c < 2u; ++c) coopMatLoad(cb[c], bq8.b128, (cbase + c*TN) * k_u16 + (ib_k*8u+g*4u+ss)*2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
                coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[2];
                [[unroll]] for (uint r = 0u; r < 2u; ++r) coopMatLoad(ca[r], buf_a0, (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
                [[unroll]] for (uint r = 0u; r < 2u; ++r) [[unroll]] for (uint c = 0u; c < 2u; ++c) ic0[r*2u+c] = coopMatMulAdd(ca[r], cb[c], ic0[r*2u+c]);
                [[unroll]] for (uint r = 0u; r < 2u; ++r) coopMatLoad(ca[r], buf_a1, (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
                [[unroll]] for (uint r = 0u; r < 2u; ++r) [[unroll]] for (uint c = 0u; c < 2u; ++c) ic1[r*2u+c] = coopMatMulAdd(ca[r], cb[c], ic1[r*2u+c]);
            }
            barrier();
        }
        [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
            float db = buf_db[wc*WN + c*TN + lane]; uint ti = r*2u+c;
            [[unroll]] for (uint e = 0u; e < 8u; ++e) {
                sums0[ti*8u+e] = fma(float(ic0[ti][e])*buf_da0[wr*WM+r*TM+e], db, sums0[ti*8u+e]);
                sums1[ti*8u+e] = fma(float(ic1[ti][e])*buf_da1[wr*WM+r*TM+e], db, sums1[ti*8u+e]);
            }
        }
    }
    [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
        uint col = cbase + c*TN + lane;
        if (col < p.N) {
            uint ti = r*2u+c, bo0 = col*p.M+gm_base+wr*WM+r*TM, bo1 = bo0 + BM;
            [[unroll]] for (uint e = 0u; e < 8u; ++e) { dst.outd[bo0+e] = sums0[ti*8u+e]; dst.outd[bo1+e] = sums1[ti*8u+e]; }
        }
    }
}
)";
    emit(out, "spv_v42_q3k_128x512", comp(q3k_128x512, "v42_q3k_128x512", {}));

    const std::string q4k_128x512 = std::string(HDR) + R"(
layout(local_size_x = 1024, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=1) readonly buffer BQ8 { uvec4 b128[]; } bq8;
layout(binding=1) readonly buffer BS  { float bs[]; } bscale;
layout(binding=2) writeonly buffer D  { float outd[]; } dst;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
const uint BM = 64u, BN = 512u, WM = 16u, WN = 32u, TM = 8u, TN = 16u, TK = 32u;
shared uint  buf_a0[BM * 8u * 4u];
shared uint  buf_a1[BM * 8u * 4u];
shared float buf_da0[BM];
shared float buf_da1[BM];
shared float buf_db[BN];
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
void load_q4_pair(uint gm_base, uint ib_k, uint n4_0, uint tid, uint nb_k) {
    uint halfm = tid >> 9u, t5 = tid & 511u, n4_loc = t5 >> 8u, t = t5 & 255u, row = t >> 2u, r = t & 3u, n4 = n4_0 + n4_loc;
    uint base = ((gm_base + halfm * BM + row) * nb_k + ib_k) * 36u;
    vec2 dm = unpackHalf2x16(a32.w32[base]);
    uint sc0 = a32.w32[base+1u], sc1 = a32.w32[base+2u], sc2 = a32.w32[base+3u];
    float da = calc_da(dm, sc0, sc1, sc2), inv_s = da > 0.0 ? (1.0 / da) : 0.0;
    if (n4_0 == 0u && n4_loc == 0u && r == 0u) { if (halfm == 0u) buf_da0[row] = da; else buf_da1[row] = da; }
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
        uint pk0 = (uint(i0.x)&255u)|((uint(i0.y)&255u)<<8)|((uint(i0.z)&255u)<<16)|((uint(i0.w)&255u)<<24);
        uint pk1 = (uint(i1.x)&255u)|((uint(i1.y)&255u)<<8)|((uint(i1.z)&255u)<<16)|((uint(i1.w)&255u)<<24);
        if (halfm == 0u) { buf_a0[ao+0u] = pk0; buf_a0[ao+1u] = pk1; }
        else             { buf_a1[ao+0u] = pk0; buf_a1[ao+1u] = pk1; }
    }
}
void main() {
    uint tid = gl_LocalInvocationID.x, col_base = gl_WorkGroupID.x * BN, gm_base = gl_WorkGroupID.y * 128u;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID, wr = sg & 3u, wc = sg >> 2u;
    uint nb_k = p.K >> 8u, k_u16 = p.K >> 4u, cbase = col_base + wc * WN;
    float sums0[32], sums1[32];
    [[unroll]] for (uint i = 0u; i < 32u; ++i) { sums0[i] = 0.0; sums1[i] = 0.0; }
    for (uint ib_k = 0u; ib_k < nb_k; ++ib_k) {
        if (tid < BN) buf_db[tid] = bscale.bs[p.boff + min(col_base + tid, p.N - 1u) * nb_k + ib_k];
        coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> ic0[4], ic1[4];
        [[unroll]] for (uint i = 0u; i < 4u; ++i) {
            ic0[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
            ic1[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
        }
        [[unroll]] for (uint g = 0u; g < 2u; ++g) {
            load_q4_pair(gm_base, ib_k, g * 2u, tid, nb_k);
            barrier();
            [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
                coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[2];
                [[unroll]] for (uint c = 0u; c < 2u; ++c) coopMatLoad(cb[c], bq8.b128, (cbase + c*TN) * k_u16 + (ib_k*8u+g*4u+ss)*2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
                coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[2];
                [[unroll]] for (uint r = 0u; r < 2u; ++r) coopMatLoad(ca[r], buf_a0, (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
                [[unroll]] for (uint r = 0u; r < 2u; ++r) [[unroll]] for (uint c = 0u; c < 2u; ++c) ic0[r*2u+c] = coopMatMulAdd(ca[r], cb[c], ic0[r*2u+c]);
                [[unroll]] for (uint r = 0u; r < 2u; ++r) coopMatLoad(ca[r], buf_a1, (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
                [[unroll]] for (uint r = 0u; r < 2u; ++r) [[unroll]] for (uint c = 0u; c < 2u; ++c) ic1[r*2u+c] = coopMatMulAdd(ca[r], cb[c], ic1[r*2u+c]);
            }
            barrier();
        }
        [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
            float db = buf_db[wc*WN + c*TN + lane]; uint ti = r*2u+c;
            [[unroll]] for (uint e = 0u; e < 8u; ++e) {
                sums0[ti*8u+e] = fma(float(ic0[ti][e])*buf_da0[wr*WM+r*TM+e], db, sums0[ti*8u+e]);
                sums1[ti*8u+e] = fma(float(ic1[ti][e])*buf_da1[wr*WM+r*TM+e], db, sums1[ti*8u+e]);
            }
        }
    }
    [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
        uint col = cbase + c*TN + lane;
        if (col < p.N) {
            uint ti = r*2u+c, bo0 = col*p.M+gm_base+wr*WM+r*TM, bo1 = bo0 + BM;
            [[unroll]] for (uint e = 0u; e < 8u; ++e) { dst.outd[bo0+e] = sums0[ti*8u+e]; dst.outd[bo1+e] = sums1[ti*8u+e]; }
        }
    }
}
)";
    emit(out, "spv_v42_q4k_128x512", comp(q4k_128x512, "v42_q4k_128x512", {}));

    // 9. Standalone lossless FWHT(64) + mul(sig16) + q8_256 (for FA_I8=0 AND layer 51! Eliminates 33.6 MB/layer!)
    //    local_size_x = 64 (4 subgroups x 16 lanes = 4 blocks of 64 = 1 q8_256 block of 256!)
    //    grid = (K/256 = 16, N, 1)
    const std::string fwht64_msig = R"(
#version 450
#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_clustered : require
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly  buffer AF  { float a[]; } abuf;
layout(binding=1) readonly  buffer S16 { uint16_t s[]; } sig16;
layout(binding=2) writeonly buffer QU  { uint q[]; } qout;
layout(binding=2) writeonly buffer QF  { float d[]; } dout;
layout(push_constant) uniform PC { uint K; uint N; uint qboff; uint pad; } p;
shared float sh[4];
void main() {
    uint blk256 = gl_WorkGroupID.x, tok = gl_WorkGroupID.y;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint base = tok * p.K + blk256 * 256u + sg * 64u;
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
        if ((lane & 3u) == 0u) qout.q[(base + dt * 16u + lane) >> 2u] = pk;
    }
    if (gl_LocalInvocationID.x == 0u) dout.d[p.qboff + tok * (p.K >> 8u) + blk256] = d;
}
)";
    emit(out, "spv_v42_fwht64_mulsig16_q8_256", comp(fwht64_msig, "v42_fwht64_mulsig16_q8_256", {}));

    // 10. IQ3_S fused gate+up+SwiGLU 32x512 w512 (full double-buffering, 22.5 KB SLM! Eliminates 41 MB/layer f16_tmp + halves B L3 reads!)
    const std::string iq3s_gu_32x512 = std::string(HDR) + R"(
layout(local_size_x = 512, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly  buffer AG32 { uint w32[]; } ag32;
layout(binding=0) readonly  buffer AG16 { uint16_t w16[]; } ag16;
layout(binding=0) readonly  buffer AG8  { uint8_t w8[]; } ag8;
layout(binding=1) readonly  buffer AU32 { uint w32[]; } au32;
layout(binding=1) readonly  buffer AU16 { uint16_t w16[]; } au16;
layout(binding=1) readonly  buffer AU8  { uint8_t w8[]; } au8;
layout(binding=2) readonly  buffer BQ8  { uvec4 b128[]; } bq8;
layout(binding=2) readonly  buffer BS   { float bs[]; } bscale;
layout(binding=3) writeonly buffer D_U32{ uvec2 outu[]; } du2;
layout(binding=4) readonly  buffer G    { uint g[]; } grid_s;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
const uint BM = 32u, BN = 512u, WM = 16u, WN = 32u, TM = 8u, TN = 16u, TK = 32u;
shared uint  s_grid[512];
shared uint  buf_ag[2][BM * 8u * 4u];
shared uint  buf_au[2][BM * 8u * 4u];
shared float buf_dag[2][BM];
shared float buf_dau[2][BM];
shared float buf_db[2][BN];
uint sg_sc4(uint idx, uint nib, int sc) {
    uint b = ((nib & 15u) * 0x00204081u) & 0x01010101u;
    uint gv = (s_grid[idx] ^ (b * 255u)) + b;
    ivec4 q = (ivec4(unpack8(int(gv))) * sc + 2) >> 2;
    return (uint(q.x)&255u)|((uint(q.y)&255u)<<8)|((uint(q.z)&255u)<<16)|((uint(q.w)&255u)<<24);
}
void load_iq_gu_half(uint st, uint gm_base, uint ib_k, uint s0, uint tid, uint nb_k) {
    uint is_up = tid >> 8u, t8 = tid & 255u, ss = t8 >> 6u, t6 = t8 & 63u;
    uint sub = s0 + ss, row0 = (t6 >> 2u) * 2u, r = t6 & 3u, gm = gm_base + row0;
    uint m_pair = (gm & 127u) >> 1u;
    uint base = ((gm >> 7) * nb_k + ib_k) * 14080u + (m_pair / 4u) * 880u;
    uint ml = m_pair & 3u, stripe = sub * 4u + ml, ln = stripe * 4u + r;
    uint q32, sg16, hi16, sc8;
    if (is_up == 0u) {
        q32 = ag32.w32[base/4u+ln]; sg16 = uint(ag16.w16[base/2u+256u+ln]);
        hi16 = uint(ag16.w16[base/2u+384u+stripe]) >> (2u * r); sc8 = uint(ag8.w8[base+832u+stripe]);
    } else {
        q32 = au32.w32[base/4u+ln]; sg16 = uint(au16.w16[base/2u+256u+ln]);
        hi16 = uint(au16.w16[base/2u+384u+stripe]) >> (2u * r); sc8 = uint(au8.w8[base+832u+stripe]);
    }
    int sci0 = int(1u + 2u * (sc8 & 15u)), sci1 = int(1u + 2u * ((sc8 >> 4u) & 15u));
    uint ao0 = (ss * BM + row0) * 8u + 2u * r, ao1 = ao0 + 8u;
    uint v0 = sg_sc4((q32&255u)|((hi16&1u)<<8), sg16, sci0);
    uint v1 = sg_sc4(((q32>>8)&255u)|((hi16&2u)<<7), sg16>>4, sci0);
    uint q1 = q32 >> 16u, sg1 = sg16 >> 8u, hi1 = hi16 >> 8u;
    uint v2 = sg_sc4((q1&255u)|((hi1&1u)<<8), sg1, sci1);
    uint v3 = sg_sc4(((q1>>8)&255u)|((hi1&2u)<<7), sg1>>4, sci1);
    if (is_up == 0u) {
        buf_ag[st][ao0+0u] = v0; buf_ag[st][ao0+1u] = v1; buf_ag[st][ao1+0u] = v2; buf_ag[st][ao1+1u] = v3;
    } else {
        buf_au[st][ao0+0u] = v0; buf_au[st][ao0+1u] = v1; buf_au[st][ao1+0u] = v2; buf_au[st][ao1+1u] = v3;
    }
}
void load_d(uint st, uint gm_base, uint ib_k, uint col_base, uint tid, uint nb_k) {
    if (tid < 32u) {
        uint is_up = tid >> 4u, ti = tid & 15u, gm = gm_base + 2u * ti;
        uint base = ((gm >> 7) * nb_k + ib_k) * 14080u + (((gm & 127u) >> 1) / 4u) * 880u;
        uint ml = ((gm & 127u) >> 1) & 3u;
        vec2 dg = unpackHalf2x16(is_up == 0u ? ag32.w32[base/4u+216u+ml] : au32.w32[base/4u+216u+ml]);
        if (is_up == 0u) { buf_dag[st][2u*ti+0u] = dg.x * 4.0; buf_dag[st][2u*ti+1u] = dg.y * 4.0; }
        else             { buf_dau[st][2u*ti+0u] = dg.x * 4.0; buf_dau[st][2u*ti+1u] = dg.y * 4.0; }
    }
    buf_db[st][tid] = bscale.bs[p.boff + min(col_base + tid, p.N - 1u) * nb_k + ib_k];
}
void main() {
    uint tid = gl_LocalInvocationID.x;
    s_grid[tid] = grid_s.g[tid];
    barrier();
    uint col_base = gl_WorkGroupID.x * BN, gm_base = gl_WorkGroupID.y * BM;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID, wr = sg & 1u, wc = sg >> 1u;
    uint nb_k = p.K >> 8u, k_u16 = p.K >> 4u, cbase = col_base + wc * WN;
    float sumsg[32], sumsu[32];
    [[unroll]] for (uint i = 0u; i < 32u; ++i) { sumsg[i] = 0.0; sumsu[i] = 0.0; }
    load_d(0u, gm_base, 0u, col_base, tid, nb_k);
    load_iq_gu_half(0u, gm_base, 0u, 0u, tid, nb_k);
    barrier();
    for (uint ib_k = 0u; ib_k < nb_k; ++ib_k) {
        uint cur = ib_k & 1u, nxt = cur ^ 1u;
        coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> ig[4], iu[4];
        [[unroll]] for (uint i = 0u; i < 4u; ++i) {
            ig[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
            iu[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
        }
        load_iq_gu_half(1u, gm_base, ib_k, 4u, tid, nb_k);
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[2];
            [[unroll]] for (uint c = 0u; c < 2u; ++c) coopMatLoad(cb[c], bq8.b128, (cbase + c*TN) * k_u16 + (ib_k*8u+ss)*2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[2];
            [[unroll]] for (uint r = 0u; r < 2u; ++r) coopMatLoad(ca[r], buf_ag[0], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            [[unroll]] for (uint r = 0u; r < 2u; ++r) [[unroll]] for (uint c = 0u; c < 2u; ++c) ig[r*2u+c] = coopMatMulAdd(ca[r], cb[c], ig[r*2u+c]);
            [[unroll]] for (uint r = 0u; r < 2u; ++r) coopMatLoad(ca[r], buf_au[0], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            [[unroll]] for (uint r = 0u; r < 2u; ++r) [[unroll]] for (uint c = 0u; c < 2u; ++c) iu[r*2u+c] = coopMatMulAdd(ca[r], cb[c], iu[r*2u+c]);
        }
        barrier();
        if (ib_k + 1u < nb_k) { load_d(nxt, gm_base, ib_k + 1u, col_base, tid, nb_k); load_iq_gu_half(0u, gm_base, ib_k + 1u, 0u, tid, nb_k); }
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[2];
            [[unroll]] for (uint c = 0u; c < 2u; ++c) coopMatLoad(cb[c], bq8.b128, (cbase + c*TN) * k_u16 + (ib_k*8u+4u+ss)*2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[2];
            [[unroll]] for (uint r = 0u; r < 2u; ++r) coopMatLoad(ca[r], buf_ag[1], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            [[unroll]] for (uint r = 0u; r < 2u; ++r) [[unroll]] for (uint c = 0u; c < 2u; ++c) ig[r*2u+c] = coopMatMulAdd(ca[r], cb[c], ig[r*2u+c]);
            [[unroll]] for (uint r = 0u; r < 2u; ++r) coopMatLoad(ca[r], buf_au[1], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            [[unroll]] for (uint r = 0u; r < 2u; ++r) [[unroll]] for (uint c = 0u; c < 2u; ++c) iu[r*2u+c] = coopMatMulAdd(ca[r], cb[c], iu[r*2u+c]);
        }
        [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
            float db = buf_db[cur][wc*WN + c*TN + lane]; uint ti = r*2u+c;
            [[unroll]] for (uint e = 0u; e < 8u; ++e) {
                sumsg[ti*8u+e] = fma(float(ig[ti][e])*buf_dag[cur][wr*WM+r*TM+e], db, sumsg[ti*8u+e]);
                sumsu[ti*8u+e] = fma(float(iu[ti][e])*buf_dau[cur][wr*WM+r*TM+e], db, sumsu[ti*8u+e]);
            }
        }
        if (ib_k + 1u < nb_k) barrier();
    }
    [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
        uint col = cbase + c*TN + lane;
        if (col < p.N) {
            uint ti = r*2u+c, bo = col * p.M + gm_base + wr*WM + r*TM;
            float act[8];
            [[unroll]] for (uint e = 0u; e < 8u; ++e) { float g = sumsg[ti*8u+e]; act[e] = (g / (1.0 + exp(-g))) * sumsu[ti*8u+e]; }
            du2.outu[bo/4u + 0u] = uvec2(packHalf2x16(vec2(act[0],act[1])), packHalf2x16(vec2(act[2],act[3])));
            du2.outu[bo/4u + 1u] = uvec2(packHalf2x16(vec2(act[4],act[5])), packHalf2x16(vec2(act[6],act[7])));
        }
    }
}
)";
    emit(out, "spv_v42_iq3s_gu_32x512_w512", comp(iq3s_gu_32x512, "v42_iq3s_gu_32x512_w512", {}));

    // 11. Q4_K / Q5_K fused Q+G(sigmoid->fp16) 32x512 w512 (full double-buffering, 20.5 KB SLM! Halves B L3 reads!)
    const std::string q45k_qg_32x512 = std::string(HDR) + R"(
layout(local_size_x = 512, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly  buffer AQ32 { uint w32[]; } aq32;
layout(binding=1) readonly  buffer AG32 { uint w32[]; } ag32;
layout(binding=2) readonly  buffer BQ8  { uvec4 b128[]; } bq8;
layout(binding=2) readonly  buffer BS   { float bs[]; } bscale;
layout(binding=3) writeonly buffer DQ   { float outq[]; } dq;
layout(binding=4) writeonly buffer DS   { uint outu[]; } dsig;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
const uint BM = 32u, BN = 512u, WM = 16u, WN = 32u, TM = 8u, TN = 16u, TK = 32u;
const uint BSZ = IS_Q5 == 1 ? 44u : 36u;
const uint QO_BASE = IS_Q5 == 1 ? 12u : 4u;
const float QMAX = IS_Q5 == 1 ? 31.0 : 15.0;
shared uint  buf_aq[2][BM * 8u * 4u];
shared uint  buf_ag[2][BM * 8u * 4u];
shared float buf_daq[2][BM];
shared float buf_dag[2][BM];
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
void load_q45_qg_half(uint st, uint gm_base, uint ib_k, uint n4_0, uint tid, uint nb_k) {
    uint is_g = tid >> 8u, t8 = tid & 255u, n4_loc = t8 >> 7u, t7 = t8 & 127u, row = t7 >> 2u, r = t7 & 3u, n4 = n4_0 + n4_loc;
    uint base = ((gm_base + row) * nb_k + ib_k) * BSZ;
    vec2 dm = unpackHalf2x16(is_g == 0u ? aq32.w32[base] : ag32.w32[base]);
    uint sc0 = is_g == 0u ? aq32.w32[base+1u] : ag32.w32[base+1u];
    uint sc1 = is_g == 0u ? aq32.w32[base+2u] : ag32.w32[base+2u];
    uint sc2 = is_g == 0u ? aq32.w32[base+3u] : ag32.w32[base+3u];
    float da = calc_da(dm, sc0, sc1, sc2), inv_s = da > 0.0 ? (1.0 / da) : 0.0;
    if (n4_0 == 0u && n4_loc == 0u && r == 0u) {
        if (is_g == 0u) buf_daq[ib_k & 1u][row] = da; else buf_dag[ib_k & 1u][row] = da;
    }
    uint q0_raw = is_g == 0u ? aq32.w32[base + QO_BASE + n4 * 8u + r * 2u] : ag32.w32[base + QO_BASE + n4 * 8u + r * 2u];
    uint q1_raw = is_g == 0u ? aq32.w32[base + QO_BASE + n4 * 8u + r * 2u + 1u] : ag32.w32[base + QO_BASE + n4 * 8u + r * 2u + 1u];
#if IS_Q5 == 1
    uint h0_raw = is_g == 0u ? aq32.w32[base + 4u + r * 2u] : ag32.w32[base + 4u + r * 2u];
    uint h1_raw = is_g == 0u ? aq32.w32[base + 4u + r * 2u + 1u] : ag32.w32[base + 4u + r * 2u + 1u];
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
        uint p0 = (uint(i0.x)&255u)|((uint(i0.y)&255u)<<8)|((uint(i0.z)&255u)<<16)|((uint(i0.w)&255u)<<24);
        uint p1 = (uint(i1.x)&255u)|((uint(i1.y)&255u)<<8)|((uint(i1.z)&255u)<<16)|((uint(i1.w)&255u)<<24);
        if (is_g == 0u) { buf_aq[st][ao+0u] = p0; buf_aq[st][ao+1u] = p1; }
        else            { buf_ag[st][ao+0u] = p0; buf_ag[st][ao+1u] = p1; }
    }
}
void main() {
    uint tid = gl_LocalInvocationID.x, col_base = gl_WorkGroupID.x * BN, gm_base = gl_WorkGroupID.y * BM;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID, wr = sg & 1u, wc = sg >> 1u;
    uint nb_k = p.K >> 8u, k_u16 = p.K >> 4u, cbase = col_base + wc * WN;
    float sumsq[32], sumsg[32];
    [[unroll]] for (uint i = 0u; i < 32u; ++i) { sumsq[i] = 0.0; sumsg[i] = 0.0; }
    buf_db[0][tid] = bscale.bs[p.boff + min(col_base + tid, p.N - 1u) * nb_k];
    load_q45_qg_half(0u, gm_base, 0u, 0u, tid, nb_k);
    barrier();
    for (uint ib_k = 0u; ib_k < nb_k; ++ib_k) {
        uint cur = ib_k & 1u, nxt = cur ^ 1u;
        coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> iq[4], ig[4];
        [[unroll]] for (uint i = 0u; i < 4u; ++i) {
            iq[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
            ig[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
        }
        load_q45_qg_half(1u, gm_base, ib_k, 2u, tid, nb_k);
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[2];
            [[unroll]] for (uint c = 0u; c < 2u; ++c) coopMatLoad(cb[c], bq8.b128, (cbase + c*TN) * k_u16 + (ib_k*8u+ss)*2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[2];
            [[unroll]] for (uint r = 0u; r < 2u; ++r) coopMatLoad(ca[r], buf_aq[0], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            [[unroll]] for (uint r = 0u; r < 2u; ++r) [[unroll]] for (uint c = 0u; c < 2u; ++c) iq[r*2u+c] = coopMatMulAdd(ca[r], cb[c], iq[r*2u+c]);
            [[unroll]] for (uint r = 0u; r < 2u; ++r) coopMatLoad(ca[r], buf_ag[0], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            [[unroll]] for (uint r = 0u; r < 2u; ++r) [[unroll]] for (uint c = 0u; c < 2u; ++c) ig[r*2u+c] = coopMatMulAdd(ca[r], cb[c], ig[r*2u+c]);
        }
        barrier();
        if (ib_k + 1u < nb_k) {
            buf_db[nxt][tid] = bscale.bs[p.boff + min(col_base + tid, p.N - 1u) * nb_k + ib_k + 1u];
            load_q45_qg_half(0u, gm_base, ib_k + 1u, 0u, tid, nb_k);
        }
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb[2];
            [[unroll]] for (uint c = 0u; c < 2u; ++c) coopMatLoad(cb[c], bq8.b128, (cbase + c*TN) * k_u16 + (ib_k*8u+4u+ss)*2u, k_u16, gl_CooperativeMatrixLayoutColumnMajor);
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[2];
            [[unroll]] for (uint r = 0u; r < 2u; ++r) coopMatLoad(ca[r], buf_aq[1], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            [[unroll]] for (uint r = 0u; r < 2u; ++r) [[unroll]] for (uint c = 0u; c < 2u; ++c) iq[r*2u+c] = coopMatMulAdd(ca[r], cb[c], iq[r*2u+c]);
            [[unroll]] for (uint r = 0u; r < 2u; ++r) coopMatLoad(ca[r], buf_ag[1], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            [[unroll]] for (uint r = 0u; r < 2u; ++r) [[unroll]] for (uint c = 0u; c < 2u; ++c) ig[r*2u+c] = coopMatMulAdd(ca[r], cb[c], ig[r*2u+c]);
        }
        [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
            float db = buf_db[cur][wc*WN + c*TN + lane]; uint ti = r*2u+c;
            [[unroll]] for (uint e = 0u; e < 8u; ++e) {
                sumsq[ti*8u+e] = fma(float(iq[ti][e])*buf_daq[cur][wr*WM+r*TM+e], db, sumsq[ti*8u+e]);
                sumsg[ti*8u+e] = fma(float(ig[ti][e])*buf_dag[cur][wr*WM+r*TM+e], db, sumsg[ti*8u+e]);
            }
        }
        if (ib_k + 1u < nb_k) barrier();
    }
    [[unroll]] for (uint r = 0u; r < 2u; ++r) for (uint c = 0u; c < 2u; ++c) {
        uint col = cbase + c*TN + lane;
        if (col < p.N) {
            uint ti = r*2u+c, bo = col * p.M + gm_base + wr*WM + r*TM;
            [[unroll]] for (uint e = 0u; e < 8u; ++e) dq.outq[bo + e] = sumsq[ti*8u+e];
            dsig.outu[bo/2u + 0u] = packHalf2x16(vec2(1.0/(1.0+exp(-sumsg[ti*8u+0])), 1.0/(1.0+exp(-sumsg[ti*8u+1]))));
            dsig.outu[bo/2u + 1u] = packHalf2x16(vec2(1.0/(1.0+exp(-sumsg[ti*8u+2])), 1.0/(1.0+exp(-sumsg[ti*8u+3]))));
            dsig.outu[bo/2u + 2u] = packHalf2x16(vec2(1.0/(1.0+exp(-sumsg[ti*8u+4])), 1.0/(1.0+exp(-sumsg[ti*8u+5]))));
            dsig.outu[bo/2u + 3u] = packHalf2x16(vec2(1.0/(1.0+exp(-sumsg[ti*8u+6])), 1.0/(1.0+exp(-sumsg[ti*8u+7]))));
        }
    }
}
)";
    emit(out, "spv_v42_q4k_qg_32x512_w512", comp(q45k_qg_32x512, "v42_q4k_qg_32x512_w512", {{"IS_Q5","0"}}));
    emit(out, "spv_v42_q5k_qg_32x512_w512", comp(q45k_qg_32x512, "v42_q5k_qg_32x512_w512", {{"IS_Q5","1"}}));

    std::fclose(out);
    std::printf("Wrote v42_spv.h\n");
    return 0;
}
