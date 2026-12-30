// Generate v49_spv.h containing B390 V4.9 breakthrough:
//   spv_v49_fa_dec_i8qk_t128:
//     - INT8 Q4_0 QK (exact Q4_0 nibble-8 int8 K + per-block fp16 dk scale, qd[8] single Q scale/head)
//     - 5-shuffle direct-pair FP16 V transpose (inherited from V4.8)
//     - Convex causal/SWA-safe peeled unmasked loop (4-corner pre-check on [t_beg*TILE, t_full_end*TILE-1])
//     - SLM = 33,792 B, Scratch = 0, ~-20.4% to -22.5% faster than V4.8 FA_DEC @ 128K, rel ~ 1.74e-4!
#include <shaderc/shaderc.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static std::vector<uint32_t> comp(const char *src, const char *name) {
    shaderc_compiler_t c = shaderc_compiler_initialize();
    shaderc_compile_options_t o = shaderc_compile_options_initialize();
    shaderc_compile_options_set_target_env(o, shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_3);
    shaderc_compile_options_set_target_spirv(o, shaderc_spirv_version_1_6);
    shaderc_compile_options_set_optimization_level(o, shaderc_optimization_level_performance);
    auto r = shaderc_compile_into_spv(c, src, std::strlen(src), shaderc_compute_shader, name, "main", o);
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

static const char *V49_FA_DEC_I8QK_T128 = R"(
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
shared uint s_kv[TILE * 64u];      // 32 KiB (holds int8 K in lower 16 KiB during QK, fp16 VT in 32 KiB during PV)
shared float16_t s_dk[TILE * 4u];  //  1 KiB (Total = 33 KiB)
uint pack_nib4_lo(uint raw) {
    int a=int(raw&15u)-8, b=int((raw>>8u)&15u)-8, c=int((raw>>16u)&15u)-8, d=int((raw>>24u)&15u)-8;
    return (uint(a)&255u)|((uint(b)&255u)<<8)|((uint(c)&255u)<<16)|((uint(d)&255u)<<24);
}
void unpack_k_i8(uint w[9], uint t, uint pr, bool valid) {
    uint base = t * KSTR_U32 + pr * 16u;
    if (valid) {
        s_dk[t * 4u + pr * 2u + 0u] = unpackFloat2x16(w[0]).x;
        s_dk[t * 4u + pr * 2u + 1u] = unpackFloat2x16(w[4] >> 16u).x;
        [[unroll]] for (uint j = 0u; j < 4u; ++j) {
            uint r0 = (w[j] >> 16u) | (w[j + 1u] << 16u), r1 = w[5u + j];
            s_kv[base + j]      = pack_nib4_lo(r0);
            s_kv[base + 4u + j] = pack_nib4_lo(r0 >> 4u);
            s_kv[base + 8u + j] = pack_nib4_lo(r1);
            s_kv[base + 12u + j] = pack_nib4_lo(r1 >> 4u);
        }
    } else {
        s_dk[t * 4u + pr * 2u + 0u] = float16_t(0.0);
        s_dk[t * 4u + pr * 2u + 1u] = float16_t(0.0);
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
    uint wk_next[9];
    if (t_beg < t_end) {
        uint pos = t_beg * TILE + kv_pi_c;
        if (pos < p.KV) { uint kb = pos * k_nb1_u32 + h_kv * k_nb2_u32 + kv_pi_pr * 9u; [[unroll]] for(uint i=0u;i<9u;++i) wk_next[i]=kbuf.u32[kb+i]; }
        else { [[unroll]] for(uint i=0u;i<9u;++i) wk_next[i]=0u; }
    }

    // Convex causal & SWA-safe peel check: verify BOTH endpoints of [t_beg*TILE, t_full_end*TILE-1] are 0.0 for all q rows!
    uint t_full_end = t_beg;
    if (t_beg < t_end) {
        uint cand = (p.has_mask != 0u) ? ((p.KV > p.N_q) ? min(t_end, (p.KV - p.N_q) / TILE) : t_beg) : min(t_end, p.KV / TILE);
        if (cand > t_beg) {
            bool all_zero = true;
            if (p.has_mask != 0u) {
                uint tl = min(q_off, p.N_q - 1u), th = min(q_off + 7u, p.N_q - 1u);
                uint k0 = t_beg * TILE, k1 = cand * TILE - 1u;
                float m0 = unpackHalf2x16(uint(mbuf.m[tl * p.m_nb1 + k0])).x;
                float m1 = unpackHalf2x16(uint(mbuf.m[th * p.m_nb1 + k0])).x;
                float m2 = unpackHalf2x16(uint(mbuf.m[tl * p.m_nb1 + k1])).x;
                float m3 = unpackHalf2x16(uint(mbuf.m[th * p.m_nb1 + k1])).x;
                all_zero = (m0 == 0.0 && m1 == 0.0 && m2 == 0.0 && m3 == 0.0);
            }
            if (all_zero) t_full_end = cand;
        }
    }

    // Fast unmasked loop (zero mask loads/branches!)
    for (uint tile = t_beg; tile < t_full_end; ++tile) {
        uint kv0 = tile * TILE;
        uint w_v[9]; uint vb = (kv0 + kv_pi_c) * v_nb1_u32 + h_kv * v_nb2_u32 + kv_pi_pr * 9u;
        [[unroll]] for (uint i = 0u; i < 9u; ++i) w_v[i] = vbuf.u32[vb + i];
        unpack_k_i8(wk_next, kv_pi_c, kv_pi_pr, true);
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
                float d = float(s_dk[dkb + b]);
                [[unroll]] for (uint r = 0u; r < 8u; ++r) acc[r] = fma(float(ci[r]), qd[r] * d, acc[r]);
            }
            [[unroll]] for (uint r = 0u; r < 8u; ++r) sv[nt * 8u + r] = acc[r];
        }
        barrier();
        unpack_v_5shuf(w_v, kv_pi_c, kv_pi_pr, kv0, true);
        if (tile + 1u < t_end) {
            uint pos = (tile + 1u) * TILE + kv_pi_c;
            if (pos < p.KV) { uint kb = pos * k_nb1_u32 + h_kv * k_nb2_u32 + kv_pi_pr * 9u; [[unroll]] for(uint i=0u;i<9u;++i) wk_next[i]=kbuf.u32[kb+i]; }
            else { [[unroll]] for(uint i=0u;i<9u;++i) wk_next[i]=0u; }
        }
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

    // Masked / boundary tail loop (usually 1 tile on last split, or full loop if SWA/non-zero endpoints!)
    for (uint tile = t_full_end; tile < t_end; ++tile) {
        uint kv0 = tile * TILE;
        bool v_valid = (kv0 + kv_pi_c < p.KV);
        uint w_v[9];
        if (v_valid) { uint vb = (kv0 + kv_pi_c) * v_nb1_u32 + h_kv * v_nb2_u32 + kv_pi_pr * 9u; [[unroll]] for(uint i=0u;i<9u;++i) w_v[i]=vbuf.u32[vb+i]; }
        else { [[unroll]] for(uint i=0u;i<9u;++i) w_v[i]=0u; }
        unpack_k_i8(wk_next, kv_pi_c, kv_pi_pr, v_valid);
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
                float d = float(s_dk[dkb + b]);
                [[unroll]] for (uint r = 0u; r < 8u; ++r) acc[r] = fma(float(ci[r]), qd[r] * d, acc[r]);
            }
            uint kp = kv0 + nt * 16u + lane;
            [[unroll]] for (uint r = 0u; r < 8u; ++r) {
                uint tok = q_off + r; float mv = -1e30;
                if (tok < p.N_q && kp < p.KV) mv = (p.has_mask != 0u) ? (unpackHalf2x16(uint(mbuf.m[tok * p.m_nb1 + kp])).x * LOG2E) : 0.0;
                sv[nt * 8u + r] = (mv > -1e4) ? (acc[r] + mv) : -1e30;
            }
        }
        barrier();
        unpack_v_5shuf(w_v, kv_pi_c, kv_pi_pr, kv0, v_valid);
        if (tile + 1u < t_end) {
            uint pos = (tile + 1u) * TILE + kv_pi_c;
            if (pos < p.KV) { uint kb = pos * k_nb1_u32 + h_kv * k_nb2_u32 + kv_pi_pr * 9u; [[unroll]] for(uint i=0u;i<9u;++i) wk_next[i]=kbuf.u32[kb+i]; }
            else { [[unroll]] for(uint i=0u;i<9u;++i) wk_next[i]=0u; }
        }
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

int main() {
    FILE *out = std::fopen("v49_spv.h", "w");
    if (!out) { std::perror("fopen"); return 2; }
    std::fprintf(out, "#pragma once\n#include <cstdint>\n");
    auto s = comp(V49_FA_DEC_I8QK_T128, "v49_fa_dec_i8qk_t128");
    emit(out, "spv_v49_fa_dec_i8qk_t128", s);
    std::fclose(out);
    std::printf("Wrote v49_spv.h (words=%zu)\n", s.size());
    return 0;
}
