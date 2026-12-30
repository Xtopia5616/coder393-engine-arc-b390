// Generate v44_spv.h containing isolated B390 V4.4 shaders:
//   1. spv_v44_iq3s_dp4av_7_w64 : V3.8 WG=64 NR=4 zero-SLM IQ3_S N=7 decode (-24.4 us / -3.9% vs v41_w16_r4, diff=0)
//   2. spv_v44_rms_add_rms_bf16r_pk : FP32 math, BF16 ping-pong residual stream, direct PACKED_B q8_256 output
//        flags: bit0=in_r_bf16, bit1=out_r_bf16, bit2=skip_f32_rout
//   3. spv_v44_fa_i8_1s_bc128_{w512_alias,w256}_fwht64_pk_{sk85,sk100} (+ h_kv-outer flag in pad1 bit31!)
//      Exact dead-tile skip: if max_wg(mx - m_row) < -8.5 (or -10.0), skip V load, exp2, s_p, and 32 PV DPAS!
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
    FILE *out = std::fopen("v44_spv.h", "w");
    if (!out) return 2;
    std::fprintf(out, "#pragma once\n#include <cstdint>\n");

    // 1. V3.8 IQ3_S N=7 WG=64 NR=4 zero-SLM-grid (-24.4 us / -3.9% cold L3 vs v41_w16_r4)
    const std::string iq3s_w64 = R"(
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
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=0) readonly buffer A16 { uint16_t w16[]; } a16;
layout(binding=0) readonly buffer A8  { uint8_t w8[]; } a8;
layout(binding=1) readonly buffer BQ8 { uint q32[]; } bq8;
layout(binding=1) readonly buffer BS  { float bs[]; } bsf;
layout(binding=2) writeonly buffer D  { float outd[]; } dst;
layout(binding=3) readonly buffer G   { uint g[]; } grid_s;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint boff; } p;
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
shared float sh[7][4][4];
uint sg_p(uint idx, uint nib) {
    uint b = ((nib & 15u) * 0x00204081u) & 0x01010101u;
    return (grid_s.g[idx] ^ (b * 255u)) + b;
}
void main() {
    uint tid = gl_LocalInvocationID.x;
    uint first_row = gl_WorkGroupID.x * 4u;
    uint itid = tid & 15u, ix = tid >> 4u;
    uint s = itid >> 1u, l0 = (itid & 1u) * 2u;
    uint nb_k = p.K >> 8u, k_u32 = p.K >> 2u, nb = p.K >> 5u;
    float temp[7][4];
    [[unroll]] for (uint j = 0u; j < 7u; ++j)
        [[unroll]] for (uint r = 0u; r < 4u; ++r) temp[j][r] = 0.0;
    for (uint i = ix; i < nb_k; i += 4u) {
        uint y = 64u * i + 8u * s, blk_idx = 8u * i + s;
        float bsd[7]; [[unroll]] for (uint j = 0u; j < 7u; ++j) bsd[j] = bsf.bs[p.boff + j * nb + blk_idx];
        [[unroll]] for (uint ll = 0u; ll < 2u; ++ll) {
            uint l = l0 + ll;
            uvec2 bv[7];
            [[unroll]] for (uint j = 0u; j < 7u; ++j) {
                uint idx = j * k_u32 + y + 2u * l;
                bv[j] = uvec2(bq8.q32[idx], bq8.q32[idx + 1u]);
            }
            [[unroll]] for (uint n = 0u; n < 4u; n += 2u) {
                uint row = first_row + n;
                uint base = ((row >> 7u) * nb_k + i) * 14080u + ((row & 127u) / 8u) * 880u;
                uint m = (row & 7u) >> 1u, stripe = s * 4u + m, lane = 4u * stripe + l;
                vec2 d = unpackHalf2x16(a32.w32[base / 4u + 216u + m]);
                uint sc = uint(a8.w8[base + 832u + stripe]);
                vec2 db = d * vec2(1u + 2u * (sc & 15u), 1u + 2u * (sc >> 4u));
                uint high = uint(a16.w16[base / 2u + 384u + stripe]);
                uint q = a32.w32[base / 4u + lane];
                uint sign = uint(a16.w16[base / 2u + 256u + lane]);
                [[unroll]] for (uint h = 0u; h < 2u; ++h) {
                    uint lo = q >> (16u * h), hi = high >> (8u * h + 2u * l), sg = sign >> (8u * h);
                    int g0 = int(sg_p((lo & 255u) | ((hi & 1u) << 8u), sg));
                    int g1 = int(sg_p(((lo >> 8u) & 255u) | ((hi & 2u) << 7u), sg >> 4u));
                    [[unroll]] for (uint j = 0u; j < 7u; ++j) {
                        int idot = dotPacked4x8EXT(g0, int(bv[j].x)) + dotPacked4x8EXT(g1, int(bv[j].y));
                        temp[j][n + h] = fma(db[h] * bsd[j], float(idot), temp[j][n + h]);
                    }
                }
            }
        }
    }
    [[unroll]] for (uint j = 0u; j < 7u; ++j)
        [[unroll]] for (uint r = 0u; r < 4u; ++r) {
            float v = subgroupAdd(temp[j][r]);
            if (gl_SubgroupInvocationID == 0u) sh[j][r][gl_SubgroupID] = v;
        }
    barrier();
    if (tid == 0u) {
        [[unroll]] for (uint j = 0u; j < 7u; ++j)
            [[unroll]] for (uint r = 0u; r < 4u; ++r)
                dst.outd[j * p.M + first_row + r] = sh[j][r][0] + sh[j][r][1] + sh[j][r][2] + sh[j][r][3];
    }
}
)";
    emit(out, "spv_v44_iq3s_dp4av_7_w64", comp(iq3s_w64, "v44_iq3s_dp4av_7_w64", {}));

    // 2. BF16 residual-stream RMS_NORM+MUL+ADD+RMS_NORM+MUL -> PACKED_B q8_256 (FP32 internal math!)
    //    Bindings: 0=X(f32), 1=WP(f32), 2=RIN_F32(f32), 3=RIN_BF16(uvec2), 4=WPRE(f32), 5=ROUT_F32(f32), 6=ROUT_BF16(uvec2), 7=Q8_PK
    //    pc.pad flags: bit0=in_r_bf16, bit1=out_r_bf16, bit2=skip_f32_rout
    const std::string rms_bf16r_pk = R"(
#version 450
#extension GL_EXT_control_flow_attributes : enable
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(binding=0) readonly  buffer X    { vec4 v[]; } xbuf;
layout(binding=1) readonly  buffer WP   { vec4 v[]; } wpbuf;
layout(binding=2) readonly  buffer RINF { vec4 v[]; } rinf;
layout(binding=3) readonly  buffer RINB { uvec2 v[]; } rinb;
layout(binding=4) readonly  buffer WPRE { vec4 v[]; } wpre;
layout(binding=5) writeonly buffer ROF  { vec4 v[]; } rout_f;
layout(binding=6) writeonly buffer ROB  { uvec2 v[]; } rout_b;
layout(binding=7) writeonly buffer QU   { uint q[]; } qout;
layout(binding=7) writeonly buffer QF   { float d[]; } dout;
layout(push_constant) uniform PC { uint K; uint N; uint boff; float eps_post; float eps_pre; uint flags; } p;
shared vec4  s_x[1664];
shared float sh[16];
vec4 bf16_to_f32_4(uvec2 u) {
    return vec4(uintBitsToFloat((u.x & 0xFFFFu) << 16u), uintBitsToFloat(u.x & 0xFFFF0000u),
                uintBitsToFloat((u.y & 0xFFFFu) << 16u), uintBitsToFloat(u.y & 0xFFFF0000u));
}
uint f32_to_bf16_rn(float f) {
    uint x = floatBitsToUint(f);
    uint rnd = 0x7FFFu + ((x >> 16u) & 1u);
    return (x + rnd) >> 16u;
}
uvec2 f32_to_bf16_4(vec4 v) {
    return uvec2(f32_to_bf16_rn(v.x) | (f32_to_bf16_rn(v.y) << 16u),
                 f32_to_bf16_rn(v.z) | (f32_to_bf16_rn(v.w) << 16u));
}
void main() {
    uint row = gl_WorkGroupID.x, tid = gl_LocalInvocationID.x, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    uint k4 = p.K >> 2u, base = row * k4, nb = p.K >> 8u, npad16 = (p.N + 15u) & ~15u;
    bool in_bf = (p.flags & 1u) != 0u, out_bf = (p.flags & 2u) != 0u, skip_f32 = (p.flags & 4u) != 0u;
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
    float inv_post = inversesqrt(tot1 / float(p.K) + p.eps_post);
    barrier();
    float s2 = 0.0;
    for (uint i = tid; i < k4; i += 256u) {
        vec4 rv = in_bf ? bf16_to_f32_4(rinb.v[base + i]) : rinf.v[base + i];
        vec4 yv = s_x[i] * inv_post * wpbuf.v[i] + rv;
        if (out_bf) rout_b.v[base + i] = f32_to_bf16_4(yv);
        if (!skip_f32) rout_f.v[base + i] = yv;
        s_x[i] = yv; s2 += dot(yv, yv);
    }
    s2 = subgroupAdd(s2);
    if (lane == 0u) sh[sg] = s2;
    barrier();
    float tot2 = 0.0; for (uint i = 0u; i < gl_NumSubgroups; ++i) tot2 += sh[i];
    float inv_pre = inversesqrt(tot2 / float(p.K) + p.eps_pre);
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
    emit(out, "spv_v44_rms_add_rms_bf16r_pk", comp(rms_bf16r_pk, "v44_rms_add_rms_bf16r_pk", {}));

    // 3. FA V4.4: BC=128, WG=512 ALIAS (or WG=256 NO-ALIAS), EXK=2, fused FWHT64+sig16+PACKED_B,
    //    exact dead-tile skip (if max_wg(mx - m_row) < SKIP_TH, skip V load + exp2 + s_p + 32 PV DPAS!)
    //    pad1 bit31 selects h_kv-outer scheduling (-9.5% to -11.9% L3 win at KV<=32K).
    const std::string fa_v44_sk = std::string(FAHDR) + R"(
#if IS_W512 == 1
const uint WG = 512u, NUM_SG = 32u, TOKS_PER_WG = 16u, BC = 128u;
#else
const uint WG = 256u, NUM_SG = 16u, TOKS_PER_WG = 8u, BC = 128u;
#endif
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
shared uint s_kv[BC * KSTR];           // 16 KiB (aliased cleanly between K and V^T; fits BOTH WG512=48K & WG256=32K!)
shared uint s_p[NUM_SG * 8u * PSTR];    // 32 KiB (WG512) or 16 KiB (WG256)
shared uint s_need_v;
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
    bool hkv_out = (p.pad1 & 0x80000000u) != 0u;
    uint npad16 = p.pad1 & 0x7FFFFFFFu;
    uint n_tok_wg = (p.N_q + TOKS_PER_WG - 1u) / TOKS_PER_WG;
    uint h_kv = hkv_out ? (lin / n_tok_wg) : (lin % p.H_kv);
    uint tok_base = (hkv_out ? (lin % n_tok_wg) : (lin / p.H_kv)) * TOKS_PER_WG;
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
        if (tid == 0u) s_need_v = 0u;
        uint kb4 = (h_kv * n_tiles + tile) * BC * 8u;
        uint vb4 = (h_kv * n_tiles + tile) * 128u * (VTSTR / 4u);
        [[unroll]] for (uint i = tid; i < BC * 8u; i += WG) {
            uvec4 q = kbuf.k[kb4 + i]; s_kv[i*4u+0u]=q.x; s_kv[i*4u+1u]=q.y; s_kv[i*4u+2u]=q.z; s_kv[i*4u+3u]=q.w;
        }
        barrier();
        float sv[NT * 8u];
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
        if (!full_unmasked) {
            [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
                uint kpos = kv0 + nt * 16u + lane; float mv_ = -1e30;
                if (tok < p.N_q && kpos < p.KV) mv_ = (p.has_mask != 0u) ? (unpackHalf2x16(uint(mbuf.m[tok * p.m_nb1 + kpos])).x * LOG2E) : 0.0;
                [[unroll]] for (uint r = 0u; r < 8u; ++r) sv[nt * 8u + r] = (mv_ > -1e4) ? (sv[nt * 8u + r] + mv_) : -1e30;
            }
        }
        float mx_r[8];
        bool sg_need = false;
        [[unroll]] for (uint r = 0u; r < 8u; ++r) {
            float ml = sv[r]; [[unroll]] for (uint nt = 1u; nt < NT; ++nt) ml = max(ml, sv[nt*8u+r]);
            mx_r[r] = s_max16(ml);
            if (tok < p.N_q && mx_r[r] > -1e29 && mx_r[r] >= m_row[r] + SKIP_TH) sg_need = true;
        }
        if (lane == 0u && sg_need) atomicOr(s_need_v, 1u);
        barrier();
        if (s_need_v == 0u) {
            if (tile + 1u < n_tiles) barrier();
            continue;
        }
        [[unroll]] for (uint i = tid; i < 128u * (VTSTR / 4u); i += WG) {
            uvec4 q = vbuf.v[vb4 + i]; s_kv[i*4u+0u]=q.x; s_kv[i*4u+1u]=q.y; s_kv[i*4u+2u]=q.z; s_kv[i*4u+3u]=q.w;
        }
        float alpha_r[8]; bool any_r = false;
        [[unroll]] for (uint r = 0u; r < 8u; ++r) {
            float mx = mx_r[r], m_new = max(m_row[r], mx);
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
        uint qboff = p.pad0;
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
    emit(out, "spv_v44_fa_i8_1s_bc128_w512_alias_fwht64_pk_sk85",  comp(fa_v44_sk, "v44_fa_w512_sk85",  {{"IS_W512","1"},{"SKIP_TH","-8.5"}}));
    emit(out, "spv_v44_fa_i8_1s_bc128_w512_alias_fwht64_pk_sk100", comp(fa_v44_sk, "v44_fa_w512_sk100", {{"IS_W512","1"},{"SKIP_TH","-10.0"}}));
    emit(out, "spv_v44_fa_i8_1s_bc128_w256_alias_fwht64_pk_sk85",  comp(fa_v44_sk, "v44_fa_w256_sk85",  {{"IS_W512","0"},{"SKIP_TH","-8.5"}}));
    emit(out, "spv_v44_fa_i8_1s_bc128_w256_alias_fwht64_pk_sk100", comp(fa_v44_sk, "v44_fa_w256_sk100", {{"IS_W512","0"},{"SKIP_TH","-10.0"}}));

    std::fclose(out);
    std::printf("Wrote v44_spv.h\n");
    return 0;
}
