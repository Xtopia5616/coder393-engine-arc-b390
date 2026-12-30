// Generate v43d_spv.h containing B390 V4.3d breakthroughs:
//   1. Fused IQ3_S gate + up + SwiGLU + q8_256 PACKED_B (100% BIT-EXACT, ZERO fp16_to_pk, 9x less f16_tmp DRAM traffic!):
//        - spv_v43d_iq3s_gu256_pk_b256 (BM=256, BN=256, WG=512, WR=2, WC=16, NR=4, NC=1, PF2; grid=(2,78)=156=13x12 exact!)
//        - spv_v43d_iq3s_gu256_pk_b512 (BM=256, BN=512, WG=1024, WR=2, WC=32, NR=4, NC=1, PF2; grid=(1,78)=78 WGs!)
//      Note: Both also write an extra L3-resident scratch slice in binding 2 (f16_tmp, 128 KB or 256 KB per WG,
//            total 19.97 MB <= 20.45 MB existing f16_tmp! Zero extra VRAM!), track exact per-column abs_max across
//            all 256 rows (4 x 64) in 1 register/thread + 1-2 KB SLM, and write exact PACKED_B q8_256 straight to binding 5 (d_Y)!
//   2. spv_v43d_fa_i8_1s_bc128_w256_fwht64_pk (WG=256, 48 KiB exact NO-ALIAS, EXK=2, fused FWHT64+sig16+PACKED_B!)
//      Used for KV<=8192 in MODE=16 hybrid auto-dispatch (WG256 @ 8K, WG512 ALIAS @ 32K/128K!).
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
    FILE *out = std::fopen("v43d_spv.h", "w");
    if (!out) return 2;
    std::fprintf(out, "#pragma once\n#include <cstdint>\n");

    // 1. Fused IQ3_S gate + up + SwiGLU + q8_256 PACKED_B (BM=256 = 4 x 64 sequential!)
    //    Bindings: 0=A_gate, 1=A_up, 2=B_scale/bpk_in, 3=f16_scratch (19.97 MB L3-hot slices!), 4=grid_s, 5=q8_256_pk_out
    //    PC: M, N, K, boff_in (where boff_in is u32 offset of input bscale; output qboff = (M*npad16)/4!)
    const std::string iq3s_gu256 = std::string(HDR) + R"(
layout(local_size_x = WG, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer AG32 { uint w32[]; } ag32;
layout(binding=0) readonly buffer AG16 { uint16_t w16[]; } ag16;
layout(binding=0) readonly buffer AG8  { uint8_t w8[]; } ag8;
layout(binding=1) readonly buffer AU32 { uint w32[]; } au32;
layout(binding=1) readonly buffer AU16 { uint16_t w16[]; } au16;
layout(binding=1) readonly buffer AU8  { uint8_t w8[]; } au8;
layout(binding=2) readonly buffer BPK  { uvec4 b128[]; } bpk;
layout(binding=2) readonly buffer BS   { float bs[]; } bscale;
layout(binding=3)          buffer SCR  { uvec2 f16[]; } scr;
layout(binding=4) readonly buffer G    { uint g[]; } grid_s;
layout(binding=5) writeonly buffer QU  { uint q[]; } qout;
layout(binding=5) writeonly buffer QFO { float d[]; } dout;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
const uint BM = 64u, BN = BNV, WR = 2u, WC = BNV / 16u, WM = 32u, WN = 16u, TM = 8u, TN = 16u, TK = 32u;
shared uint  s_grid[512];
shared uint  buf_a[2][BM * 8u * 4u];
shared float buf_da[2][BM];
shared float buf_db[2][BN];
shared float buf_max[BN];
uint sg_sc4(uint idx, uint nib, int sc) {
    uint b = ((nib & 15u) * 0x00204081u) & 0x01010101u;
    uint gv = (s_grid[idx] ^ (b * 255u)) + b;
    ivec4 q = (ivec4(unpack8(int(gv))) * sc + 2) >> 2;
    return (uint(q.x)&255u)|((uint(q.y)&255u)<<8)|((uint(q.z)&255u)<<16)|((uint(q.w)&255u)<<24);
}
void load_iq_half(uint is_up, uint st, uint gm_base, uint ib_k, uint s0, uint tid, uint nb_k) {
    if (tid < 512u) {
        uint ss = tid >> 7u, t = tid & 127u;
        uint sub = s0 + ss, row0 = (t >> 2u) * 2u, r = t & 3u, gm = gm_base + row0;
        uint m_pair = (gm & 127u) >> 1u;
        uint base = ((gm >> 7) * nb_k + ib_k) * 14080u + (m_pair / 4u) * 880u;
        uint ml = m_pair & 3u, stripe = sub * 4u + ml, ln = stripe * 4u + r;
        uint q32  = (is_up == 0u) ? ag32.w32[base/4u+ln]                : au32.w32[base/4u+ln];
        uint sg16 = (is_up == 0u) ? uint(ag16.w16[base/2u+256u+ln])     : uint(au16.w16[base/2u+256u+ln]);
        uint hi16 = ((is_up == 0u) ? uint(ag16.w16[base/2u+384u+stripe]) : uint(au16.w16[base/2u+384u+stripe])) >> (2u * r);
        uint sc8  = (is_up == 0u) ? uint(ag8.w8[base+832u+stripe])       : uint(au8.w8[base+832u+stripe]);
        int sci0 = int(1u + 2u * (sc8 & 15u)), sci1 = int(1u + 2u * ((sc8 >> 4u) & 15u));
        uint ao0 = (ss * BM + row0) * 8u + 2u * r, ao1 = ao0 + 8u;
        buf_a[st][ao0+0u] = sg_sc4((q32&255u)|((hi16&1u)<<8), sg16, sci0);
        buf_a[st][ao0+1u] = sg_sc4(((q32>>8)&255u)|((hi16&2u)<<7), sg16>>4, sci0);
        uint q1 = q32 >> 16u, sg1 = sg16 >> 8u, hi1 = hi16 >> 8u;
        buf_a[st][ao1+0u] = sg_sc4((q1&255u)|((hi1&1u)<<8), sg1, sci1);
        buf_a[st][ao1+1u] = sg_sc4(((q1>>8)&255u)|((hi1&2u)<<7), sg1>>4, sci1);
    }
}
void load_d(uint is_up, uint st, uint gm_base, uint ib_k, uint col_base, uint tid, uint nb_k) {
    if (tid < 32u) {
        uint gm = gm_base + 2u * tid;
        uint base = ((gm >> 7) * nb_k + ib_k) * 14080u + (((gm & 127u) >> 1) / 4u) * 880u;
        uint ml = ((gm & 127u) >> 1) & 3u;
        vec2 dg = unpackHalf2x16((is_up == 0u) ? ag32.w32[base/4u+216u+ml] : au32.w32[base/4u+216u+ml]);
        buf_da[st][2u*tid+0u] = dg.x * 4.0; buf_da[st][2u*tid+1u] = dg.y * 4.0;
    }
    if (tid < BN) buf_db[st][tid] = bscale.bs[p.boff + min(col_base + tid, p.N - 1u) * nb_k + ib_k];
}
void run_matmul(uint is_up, uint gm_base, uint col_base, uint tid, uint wr, uint wc, uint lane,
                uint nb_k, uint npad16, uint cb_safe, out float sums[32]) {
    [[unroll]] for (uint i = 0u; i < 32u; ++i) sums[i] = 0.0;
    load_d(is_up, 0u, gm_base, 0u, col_base, tid, nb_k);
    load_iq_half(is_up, 0u, gm_base, 0u, 0u, tid, nb_k);
    barrier();
    for (uint ib_k = 0u; ib_k < nb_k; ++ib_k) {
        uint cur = ib_k & 1u, nxt = cur ^ 1u;
        coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> i_cm[4];
        [[unroll]] for (uint i = 0u; i < 4u; ++i) i_cm[i] = coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0);
        coopmat<int8_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> cb_cur, cb_nxt;
        coopMatLoad(cb_cur, bpk.b128, ((ib_k*8u)*npad16 + cb_safe)*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
        load_iq_half(is_up, 1u, gm_base, ib_k, 4u, tid, nb_k);
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[4];
            [[unroll]] for (uint r = 0u; r < 4u; ++r)
                coopMatLoad(ca[r], buf_a[0], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(cb_nxt, bpk.b128, ((ib_k*8u+ss+1u)*npad16 + cb_safe)*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint r = 0u; r < 4u; ++r) i_cm[r] = coopMatMulAdd(ca[r], cb_cur, i_cm[r]);
            cb_cur = cb_nxt;
        }
        barrier();
        if (ib_k + 1u < nb_k) {
            load_d(is_up, nxt, gm_base, ib_k + 1u, col_base, tid, nb_k);
            load_iq_half(is_up, 0u, gm_base, ib_k + 1u, 0u, tid, nb_k);
        }
        [[unroll]] for (uint ss = 0u; ss < 4u; ++ss) {
            coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> ca[4];
            [[unroll]] for (uint r = 0u; r < 4u; ++r)
                coopMatLoad(ca[r], buf_a[1], (ss * BM + wr*WM + r*TM) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            if (ss < 3u) coopMatLoad(cb_nxt, bpk.b128, ((ib_k*8u+5u+ss)*npad16 + cb_safe)*2u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint r = 0u; r < 4u; ++r) i_cm[r] = coopMatMulAdd(ca[r], cb_cur, i_cm[r]);
            if (ss < 3u) cb_cur = cb_nxt;
        }
        float db = buf_db[cur][wc*WN + lane];
        [[unroll]] for (uint r = 0u; r < 4u; ++r) {
            [[unroll]] for (uint e = 0u; e < 8u; ++e)
                sums[r*8u+e] = fma(float(i_cm[r][e])*buf_da[cur][wr*WM+r*TM+e], db, sums[r*8u+e]);
        }
        barrier();
    }
}
void main() {
    uint tid = gl_LocalInvocationID.x;
    if (tid < 512u) s_grid[tid] = grid_s.g[tid];
    barrier();
    uint col_base = gl_WorkGroupID.x * BN, gm_big = gl_WorkGroupID.y * 256u;
    if (gm_big >= p.M || col_base >= p.N) return;
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint wr = sg & 1u, wc = sg >> 1u;
    uint nb_k = p.K >> 8u, npad16 = (p.N + 15u) & ~15u;
    uint c_loc = wc * WN + lane, col = col_base + c_loc;
    uint cb_safe = min(col_base + wc * WN, npad16 - 16u);
    // Disjoint L3-hot per-WG scratch slice inside f16_tmp (uvec2 = 4 halfs = 8 B -> 256 * BN / 4 uvec2s!)
    uint wg_lin = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint scr_wg = wg_lin * (64u * BN); // 256 rows * BN cols / 4 halfs per uvec2 = 64 * BN uvec2s
    float my_max = 0.0;
    for (uint m4 = 0u; m4 < 4u; ++m4) {
        uint gm_base = gm_big + m4 * 64u;
        float sums[32];
        run_matmul(0u, gm_base, col_base, tid, wr, wc, lane, nb_k, npad16, cb_safe, sums);
        // Save gate tile to thread-private L1/L3 slice (no cross-thread sharing needed!)
        uint s_base = scr_wg + (m4 * BN + c_loc) * 16u + wr * 8u;
        if (col < p.N) {
            [[unroll]] for (uint r = 0u; r < 4u; ++r) {
                scr.f16[s_base + r*2u + 0u] = uvec2(packHalf2x16(vec2(sums[r*8u+0], sums[r*8u+1])), packHalf2x16(vec2(sums[r*8u+2], sums[r*8u+3])));
                scr.f16[s_base + r*2u + 1u] = uvec2(packHalf2x16(vec2(sums[r*8u+4], sums[r*8u+5])), packHalf2x16(vec2(sums[r*8u+6], sums[r*8u+7])));
            }
        }
        run_matmul(1u, gm_base, col_base, tid, wr, wc, lane, nb_k, npad16, cb_safe, sums);
        if (col < p.N) {
            [[unroll]] for (uint r = 0u; r < 4u; ++r) {
                uvec2 g0 = scr.f16[s_base + r*2u + 0u], g1 = scr.f16[s_base + r*2u + 1u];
                vec4 gv0 = vec4(unpackHalf2x16(g0.x), unpackHalf2x16(g0.y));
                vec4 gv1 = vec4(unpackHalf2x16(g1.x), unpackHalf2x16(g1.y));
                float v[8];
                [[unroll]] for (uint e = 0u; e < 4u; ++e) {
                    float g = gv0[e]; v[e] = (g / (1.0 + exp(-g))) * sums[r*8u+e];
                    my_max = max(my_max, abs(v[e]));
                }
                [[unroll]] for (uint e = 0u; e < 4u; ++e) {
                    float g = gv1[e]; v[e+4u] = (g / (1.0 + exp(-g))) * sums[r*8u+e+4u];
                    my_max = max(my_max, abs(v[e+4u]));
                }
                scr.f16[s_base + r*2u + 0u] = uvec2(packHalf2x16(vec2(v[0], v[1])), packHalf2x16(vec2(v[2], v[3])));
                scr.f16[s_base + r*2u + 1u] = uvec2(packHalf2x16(vec2(v[4], v[5])), packHalf2x16(vec2(v[6], v[7])));
            }
        }
    }
    // Exact 2-subgroup reduction for col_max across all 256 rows (wr=0: 128 rows, wr=1: 128 rows)
    if (wr == 0u) buf_max[c_loc] = my_max;
    barrier();
    if (wr == 1u) buf_max[c_loc] = max(buf_max[c_loc], my_max);
    barrier();
    if (col < p.N) {
        float d = buf_max[c_loc] / 127.0, id = (d > 0.0) ? (1.0 / d) : 0.0;
        uint qboff = (p.M * npad16) >> 2u, nb_m = p.M >> 8u;
        if (wr == 0u) dout.d[qboff + col * nb_m + gl_WorkGroupID.y] = d;
        [[unroll]] for (uint m4 = 0u; m4 < 4u; ++m4) {
            uint s_base = scr_wg + (m4 * BN + c_loc) * 16u + wr * 8u;
            uint kt = ((gm_big + m4 * 64u) >> 5u) + wr;
            uint q_base = (kt * npad16 + col) * 8u;
            [[unroll]] for (uint r = 0u; r < 4u; ++r) {
                uvec2 g0 = scr.f16[s_base + r*2u + 0u], g1 = scr.f16[s_base + r*2u + 1u];
                ivec4 i0 = clamp(ivec4(roundEven(vec4(unpackHalf2x16(g0.x), unpackHalf2x16(g0.y)) * id)), ivec4(-127), ivec4(127));
                ivec4 i1 = clamp(ivec4(roundEven(vec4(unpackHalf2x16(g1.x), unpackHalf2x16(g1.y)) * id)), ivec4(-127), ivec4(127));
                qout.q[q_base + r*2u + 0u] = (uint(i0.x)&255u)|((uint(i0.y)&255u)<<8)|((uint(i0.z)&255u)<<16)|((uint(i0.w)&255u)<<24);
                qout.q[q_base + r*2u + 1u] = (uint(i1.x)&255u)|((uint(i1.y)&255u)<<8)|((uint(i1.z)&255u)<<16)|((uint(i1.w)&255u)<<24);
            }
        }
    }
}
)";
    emit(out, "spv_v43d_iq3s_gu256_pk_b256", comp(iq3s_gu256, "v43d_iq3s_gu256_pk_b256", {{"WG","512"}, {"BNV","256"}}));
    emit(out, "spv_v43d_iq3s_gu256_pk_b512", comp(iq3s_gu256, "v43d_iq3s_gu256_pk_b512", {{"WG","1024"},{"BNV","512"}}));

    // 2. FA V4.3d: BC=128, WG=256 (16 subgroups, 8 tok/WG), exact 48 KiB NO-ALIAS, EXK=2 (1S), fused FWHT64+sig16+PACKED_B!
    const std::string fa_w256_fwht = std::string(FAHDR) + R"(
const uint WG = 256u, NUM_SG = 16u, TOKS_PER_WG = 8u, BC = 128u;
layout(local_size_x = WG, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly buffer QF   { vec4 q4[]; } qbuf;
layout(binding=1) readonly buffer KI8  { uvec4 k[]; } kbuf;
layout(binding=2) readonly buffer VI8T { uvec4 v[]; } vbuf;
layout(binding=3) readonly buffer SC   { float s[]; } scbuf;
layout(binding=4) readonly buffer M16  { uint16_t m[]; } mbuf;
layout(binding=5) readonly  buffer S16 { uint16_t s[]; } sig16;
layout(binding=6) writeonly buffer QU  { uint q[]; } qout;
layout(binding=6) writeonly buffer QFO { float d[]; } dout;
layout(push_constant) uniform PC {
    uint N_q, KV, H_q, H_kv;
    uint gqa, q_nb1, q_nb2, m_nb1;
    uint k_nb1_u16, k_nb2_u16, v_nb1_u16, v_nb2_u16;
    float scale; uint has_mask, pad0, pad1;
} p;
const uint TM = 8u, TN = 16u, TK = 32u, NT = BC / 16u, KSTEPS = BC / 32u;
const uint KSTR = 32u, VTSTR = BC / 4u, PSTR = BC / 4u;
const float LOG2E = 1.4426950408889634;
shared uint s_k[BC * KSTR];           // 16 KiB
shared uint s_vt[128u * VTSTR];       // 16 KiB
shared uint s_p[NUM_SG * 8u * PSTR];  // 16 KiB -> TOTAL = 49,152 B (exact maxComputeSharedMemorySize, NO alias!)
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
            uvec4 q = kbuf.k[kb4 + i]; s_k[i*4u+0u]=q.x; s_k[i*4u+1u]=q.y; s_k[i*4u+2u]=q.z; s_k[i*4u+3u]=q.w;
        }
        [[unroll]] for (uint i = tid; i < 128u * (VTSTR / 4u); i += WG) {
            uvec4 q = vbuf.v[vb4 + i]; s_vt[i*4u+0u]=q.x; s_vt[i*4u+1u]=q.y; s_vt[i*4u+2u]=q.z; s_vt[i*4u+3u]=q.w;
        }
        barrier();
        float sv[NT * 8u];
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
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
        if (any_r) [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) [[unroll]] for (uint r = 0u; r < 8u; ++r) o_acc[dt*8u+r] *= alpha_r[r];
        coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> pa[KSTEPS];
        [[unroll]] for (uint ks = 0u; ks < KSTEPS; ++ks)
            coopMatLoad(pa[ks], s_p, sg * 8u * PSTR + ks * 8u, PSTR, gl_CooperativeMatrixLayoutRowMajor);
        uint scv_b = (h_kv * n_tiles + tile) * 8u + 4u;
        [[unroll]] for (uint dt = 0u; dt < 8u; ++dt) {
            float vsc = scbuf.s[scv_b + (dt >> 1u)] / 127.0;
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
    if (tok < p.N_q) {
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
    }
}
)";
    emit(out, "spv_v43d_fa_i8_1s_bc128_w256_fwht64_pk", comp(fa_w256_fwht, "v43d_fa_i8_1s_bc128_w256_fwht64_pk", {}));

    std::fclose(out);
    std::printf("Wrote v43d_spv.h\n");
    return 0;
}
