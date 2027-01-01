#include <shaderc/shaderc.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static std::vector<uint32_t> comp(const std::string &src, const char *name, const std::vector<std::pair<std::string,std::string>> &defs) {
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

static std::string load_txt(const std::string &path) {
    std::ifstream f(path);
    if (!f) { std::fprintf(stderr, "Missing %s\n", path.c_str()); std::exit(2); }
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

int main() {
    const std::string dir = "glsl/";
    FILE *out = std::fopen("v33_spv.h", "w");
    if (!out) return 3;
    std::fprintf(out, "#pragma once\n#include <cstdint>\n");

    // Common header: binding 0=A, 1=B (with inline bscale at u32 offset p.bscale_off!), 2=D, 3=iq3s_grid SSBO
    const std::string hdr = R"(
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
layout(binding=0) readonly buffer A32 { uint w32[]; } a32;
layout(binding=0) readonly buffer A16 { uint16_t w16[]; } a16;
layout(binding=0) readonly buffer A8  { uint8_t w8[]; } a8;
layout(binding=2) writeonly buffer D { float outd[]; } dst;
layout(binding=3) readonly buffer GridS { uint g[]; } grid_s;
layout(binding=1) readonly buffer BScaleRaw { float bs[]; } bscale_raw;
layout(push_constant) uniform PC { uint M; uint N; uint K; uint bscale_off; } p;
uint get_grid(uint idx) { return grid_s.g[idx]; }
uint signed_grid_p(uint idx, uint nibble) {
    uint b = ((nibble & 15u) * 0x00204081u) & 0x01010101u;
    return (get_grid(idx) ^ (b * 255u)) + b;
}
vec4 signed_grid(uint idx, uint nibble) {
    return vec4(unpack8(int(signed_grid_p(idx, nibble))));
}
float get_bscale(uint idx) { return bscale_raw.bs[p.bscale_off + idx]; }
)";

    // 1. quantize_q8_soa: 16-lane subgroup per 32-element block -> writes qs[0..K*N-1] bytes + d[bscale_off..] floats
    const std::string q8_glsl = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
layout(local_size_x=16, local_size_y=1, local_size_z=1) in;
layout(binding=0) readonly buffer Src { float x[]; } src;
layout(binding=1) writeonly buffer DstU { uint q[]; } dst_u;
layout(binding=1) writeonly buffer DstF { float d[]; } dst_f;
layout(push_constant) uniform PC { uint K; uint N; uint bscale_off; uint pad; } p;
void main() {
    uint blk = gl_WorkGroupID.x;
    uint col = gl_WorkGroupID.y;
    uint lane = gl_SubgroupInvocationID; // 0..15 -> 2 elems each!
    uint nb = p.K >> 5;
    uint base = col * p.K + (blk << 5) + 2u * lane;
    float v0 = src.x[base];
    float v1 = src.x[base + 1u];
    float amax = subgroupMax(max(abs(v0), abs(v1)));
    float d = amax / 127.0;
    float id = d > 0.0 ? (1.0 / d) : 0.0;
    int q0 = clamp(int(roundEven(v0 * id)), -127, 127) & 255;
    int q1 = clamp(int(roundEven(v1 * id)), -127, 127) & 255;
    uint pack2 = uint(q0) | (uint(q1) << 8);
    uint partner = subgroupShuffleXor(pack2, 1u);
    if ((lane & 1u) == 0u) {
        dst_u.q[(col * p.K) / 4u + blk * 8u + (lane >> 1)] = pack2 | (partner << 16);
    }
    if (lane == 0u) {
        dst_f.d[p.bscale_off + col * nb + blk] = d;
    }
}
)";
    emit(out, "spv_q8_soa", comp(q8_glsl, "q8_soa", {}));

    // Patch shader bodies to use get_bscale(...) instead of bscale.bs[...]
    auto patch_bs = [](std::string s) {
        const std::string old = "bscale.bs[";
        size_t pos = 0;
        while ((pos = s.find(old, pos)) != std::string::npos) {
            size_t end = s.find(']', pos + old.size());
            std::string arg = s.substr(pos + old.size(), end - (pos + old.size()));
            s.replace(pos, end - pos + 1, "get_bscale(" + arg + ")");
        }
        return s;
    };

    std::string fp16_vec = load_txt(dir + "fp16_vec.glsl");
    std::string fp32_vec = load_txt(dir + "fp32_vec.glsl");
    std::string dp4a_vec = patch_bs(load_txt(dir + "dp4a_vec.glsl"));
    std::string dp4a_mm  = patch_bs(load_txt(dir + "dp4a_mm.glsl"));
    std::string cm_i8    = patch_bs(load_txt(dir + "cm_i8_v2.glsl"));
    std::string cm_f16   = load_txt(dir + "cm_f16.glsl");

    // 2. Zero-Q8 FP16 vec (N=1..8): r4_t16_w16
    for (int n = 1; n <= 8; ++n) {
        std::string nm = "spv_fp16v_n" + std::to_string(n);
        emit(out, nm.c_str(), comp(hdr + fp16_vec, nm.c_str(), {
            {"NUM_ROWS", "4"}, {"NUM_COLS", std::to_string(n)}, {"TPB", "16"}, {"WG_SIZE", "16"}, {"F16_DOT", "0"}
        }));
    }
    // 2b. Zero-sync direct-F32 vec (N=1..7): r4_t16_w16 (eliminates to_fp16 + 2x sync_buffers!)
    for (int n = 1; n <= 7; ++n) {
        std::string nm = "spv_fp32v_n" + std::to_string(n);
        emit(out, nm.c_str(), comp(hdr + fp32_vec, nm.c_str(), {
            {"NUM_ROWS", "4"}, {"NUM_COLS", std::to_string(n)}, {"TPB", "16"}, {"WG_SIZE", "16"}
        }));
    }
    // 3. Zero-Q8 FP16 coopmat (64x16 for N=9..16, 64x32 for N=17..32)
    emit(out, "spv_cmf16_64x16", comp(hdr + cm_f16, "cmf16_64x16", {
        {"BM","64"},{"BN","16"},{"WG_SIZE","128"},{"WM","8"},{"WN","16"},{"DBUF","0"},{"SPAD","0"},{"ACC_F16","1"}
    }));
    emit(out, "spv_cmf16_64x32", comp(hdr + cm_f16, "cmf16_64x32", {
        {"BM","64"},{"BN","32"},{"WG_SIZE","128"},{"WM","16"},{"WN","16"},{"DBUF","0"},{"SPAD","0"},{"ACC_F16","1"}
    }));

    // 4. Q8_1 DP4A vec (N=1..7): r4_t16_w16
    for (int n = 1; n <= 7; ++n) {
        std::string nm = "spv_dp4av_n" + std::to_string(n);
        emit(out, nm.c_str(), comp(hdr + dp4a_vec, nm.c_str(), {
            {"NUM_ROWS", "4"}, {"NUM_COLS", std::to_string(n)}, {"TPB", "16"}, {"WG_SIZE", "16"}, {"ALT_LAYOUT", "0"}
        }));
    }
    // 5. Q8_1 DP4A register-tiled matmul (N=8): 16x8_w64
    emit(out, "spv_dp4am_16x8", comp(hdr + dp4a_mm, "dp4am_16x8", {
        {"BM","16"},{"BN","8"},{"WG_SIZE","64"},{"ALT_LAYOUT","0"}
    }));
    // 6. Q8_1 XMX INT8 coopmat 8x16x32 (N=9..128)
    emit(out, "spv_cmi8_64x16", comp(hdr + cm_i8, "cmi8_64x16", {
        {"BM","64"},{"BN","16"},{"WG_SIZE","128"},{"WM","8"},{"WN","16"},{"BK_STEP","2"},{"DBUF","1"},{"MAGIC","0"},{"SPAD","0"}
    }));
    emit(out, "spv_cmi8_64x32", comp(hdr + cm_i8, "cmi8_64x32", {
        {"BM","64"},{"BN","32"},{"WG_SIZE","128"},{"WM","16"},{"WN","16"},{"BK_STEP","4"},{"DBUF","1"},{"MAGIC","0"},{"SPAD","0"}
    }));
    emit(out, "spv_b390_cmi8_32x16", comp(hdr + cm_i8, "b390_cmi8_32x16", {
        {"BM","32"},{"BN","16"},{"WG_SIZE","64"},{"WM","8"},{"WN","16"},{"BK_STEP","1"},{"DBUF","1"},{"MAGIC","0"},{"SPAD","0"}
    }));
    emit(out, "spv_b390_cmi8_32x32", comp(hdr + cm_i8, "b390_cmi8_32x32", {
        {"BM","32"},{"BN","32"},{"WG_SIZE","64"},{"WM","16"},{"WN","16"},{"BK_STEP","1"},{"DBUF","1"},{"MAGIC","0"},{"SPAD","0"}
    }));
    emit(out, "spv_cmi8_128x64", comp(hdr + cm_i8, "cmi8_128x64", {
        {"BM","128"},{"BN","64"},{"WG_SIZE","256"},{"WM","32"},{"WN","16"},{"BK_STEP","2"},{"DBUF","1"},{"MAGIC","0"},{"SPAD","0"}
    }));
    emit(out, "spv_cmi8_128x128", comp(hdr + cm_i8, "cmi8_128x128", {
        {"BM","128"},{"BN","128"},{"WG_SIZE","256"},{"WM","32"},{"WN","32"},{"BK_STEP","1"},{"DBUF","1"},{"MAGIC","1"},{"SPAD","0"}
    }));

    // 7. K-quant kernels (Q3_K / Q4_K / Q5_K / Q6_K) for BOTH main 30B AND DFlash2!
    const std::string hdr_kq = hdr + R"(
vec2 get_bds(uint idx) { return vec2(bscale_raw.bs[p.bscale_off + idx * 2u], bscale_raw.bs[p.bscale_off + idx * 2u + 1u]); }
)";
    // q8_soa_ds: writes qs[0..K*N-1] + vec2(d, d*sum_q) at bscale_off (for Q4_K/Q5_K)
    const std::string q8_ds_glsl = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
layout(local_size_x=16, local_size_y=1, local_size_z=1) in;
layout(binding=0) readonly buffer Src { float x[]; } src;
layout(binding=1) writeonly buffer DstU { uint q[]; } dst_u;
layout(binding=1) writeonly buffer DstF { float d[]; } dst_f;
layout(push_constant) uniform PC { uint K; uint N; uint bscale_off; uint pad; } p;
void main() {
    uint blk = gl_WorkGroupID.x;
    uint col = gl_WorkGroupID.y;
    uint lane = gl_SubgroupInvocationID;
    uint nb = p.K >> 5;
    uint base = col * p.K + (blk << 5) + 2u * lane;
    float v0 = src.x[base];
    float v1 = src.x[base + 1u];
    float amax = subgroupMax(max(abs(v0), abs(v1)));
    float d = amax / 127.0;
    float id = d > 0.0 ? (1.0 / d) : 0.0;
    int i0 = clamp(int(roundEven(v0 * id)), -127, 127);
    int i1 = clamp(int(roundEven(v1 * id)), -127, 127);
    int s = subgroupAdd(i0 + i1);
    uint pack2 = uint(i0 & 255) | (uint(i1 & 255) << 8);
    uint partner = subgroupShuffleXor(pack2, 1u);
    if ((lane & 1u) == 0u) {
        dst_u.q[(col * p.K) / 4u + blk * 8u + (lane >> 1)] = pack2 | (partner << 16);
    }
    if (lane == 0u) {
        uint oi = p.bscale_off + (col * nb + blk) * 2u;
        dst_f.d[oi] = d;
        dst_f.d[oi + 1u] = d * float(s);
    }
}
)";
    emit(out, "spv_q8_soa_ds", comp(q8_ds_glsl, "q8_soa_ds", {}));

    std::string q3k_dp   = load_txt(dir + "kq_q3k_dp4av.glsl");
    std::string q4k_dp   = load_txt(dir + "kq_q4k_dp4av.glsl");
    std::string q3k_cmv2 = load_txt(dir + "kq_q3k_cm_v2.glsl");
    std::string q3k_cmi8 = load_txt(dir + "kq_q3k_cm_i8.glsl");
    std::string q3k_cmf  = load_txt(dir + "kq_q3k_cm_f16.glsl");
    std::string q4k_cmf  = load_txt(dir + "kq_q4k_cm_f16.glsl");
    std::string q5k_cmi8 = load_txt(dir + "kq_q5k_cm_i8.glsl");
    std::string q6k_vec  = load_txt(dir + "kq_q6k_fp32v_v2.glsl");
    std::string q6k_cmf  = load_txt(dir + "kq_q6k_cm_f16.glsl");

    // Q3_K DP4A vec (N=1..8): 96-106 GB/s (vs stock 0.616..0.812 ms!)
    for (int n = 1; n <= 8; ++n) {
        std::string nm = "spv_q3k_dp4av_n" + std::to_string(n);
        uint32_t nr = (n >= 4 && n <= 7) ? 2u : 1u;
        emit(out, nm.c_str(), comp(hdr_kq + q3k_dp, nm.c_str(), {{"NUM_ROWS", std::to_string(nr)}, {"NUM_COLS", std::to_string(n)}}));
    }
    // Q3_K DP4A vec nr=4 (for huge M=202048 draft_output.weight so gx = 50512 <= 65535!)
    for (int n : {4, 5, 6}) {
        std::string nm = "spv_q3k_dp4av_r4_n" + std::to_string(n);
        emit(out, nm.c_str(), comp(hdr_kq + q3k_dp, nm.c_str(), {{"NUM_ROWS", "4"}, {"NUM_COLS", std::to_string(n)}}));
    }
    // Q4_K DP4A vec (N=7): 0.844 ms (88.5 GB/s, beats stock & cmf16 at cap=6!)
    emit(out, "spv_q4k_dp4av_n7", comp(hdr_kq + q4k_dp, "q4k_dp4av_n7", {{"NUM_ROWS", "4"}, {"NUM_COLS", "7"}}));

    // Q3_K: INT8 XMX (mode 2) & FP16 f32acc XMX (mode 1)
    emit(out, "spv_q3k_cmi8_64x16",  comp(hdr_kq + q3k_cmv2, "q3k_cmi8_64x16",  {{"BM","64"},{"BN","16"},{"WG_SIZE","128"},{"WM","8"},{"WN","16"},{"BK_SUB","4"}}));
    emit(out, "spv_q3k_cmi8_128x32", comp(hdr_kq + q3k_cmv2, "q3k_cmi8_128x32", {{"BM","128"},{"BN","32"},{"WG_SIZE","256"},{"WM","16"},{"WN","16"},{"BK_SUB","4"}}));
    emit(out, "spv_b390_q3k_cmi8_64x16", comp(hdr_kq + q3k_cmv2, "b390_q3k_cmi8_64x16", {
        {"BM","64"},{"BN","16"},{"WG_SIZE","128"},{"WM","8"},{"WN","16"},{"BK_SUB","4"},{"B390_SCALE_PAIRS","1"}
    }));
    emit(out, "spv_b390_q3k_cmi8_64x32", comp(hdr_kq + q3k_cmv2, "b390_q3k_cmi8_64x32", {
        {"BM","64"},{"BN","32"},{"WG_SIZE","256"},{"WM","8"},{"WN","16"},{"BK_SUB","4"},{"B390_SCALE_PAIRS","1"}
    }));
    emit(out, "spv_q3k_cmi8_128x64", comp(hdr_kq + q3k_cmv2, "q3k_cmi8_128x64", {{"BM","128"},{"BN","64"},{"WG_SIZE","256"},{"WM","32"},{"WN","16"},{"BK_SUB","4"}}));
    emit(out, "spv_q3k_cmi8_128x128",comp(hdr_kq + q3k_cmi8, "q3k_cmi8_128x128",{{"BM","128"},{"BN","128"},{"WG_SIZE","256"},{"WM","32"},{"WN","32"},{"BK_STEP","1"},{"DBUF","1"},{"PRE_SCALED","1"}}));
    emit(out, "spv_q3k_cmf_128x16",  comp(hdr_kq + q3k_cmf,  "q3k_cmf_128x16",  {{"BM","128"},{"BN","16"},{"WG_SIZE","256"},{"WM","8"},{"WN","16"}}));
    emit(out, "spv_q3k_cmf_64x32",   comp(hdr_kq + q3k_cmf,  "q3k_cmf_64x32",   {{"BM","64"},{"BN","32"},{"WG_SIZE","128"},{"WM","16"},{"WN","16"}}));
    emit(out, "spv_q3k_cmf_64x64",   comp(hdr_kq + q3k_cmf,  "q3k_cmf_64x64",   {{"BM","64"},{"BN","64"},{"WG_SIZE","256"},{"WM","16"},{"WN","16"}}));

    // Q4_K: FP16 f32acc XMX (zero Q8_1, beats Q4_K INT8!)
    emit(out, "spv_q4k_cmf_64x16",   comp(hdr_kq + q4k_cmf,  "q4k_cmf_64x16",   {{"BM","64"},{"BN","16"},{"WG_SIZE","128"},{"WM","8"},{"WN","16"}}));
    emit(out, "spv_q4k_cmf_64x32",   comp(hdr_kq + q4k_cmf,  "q4k_cmf_64x32",   {{"BM","64"},{"BN","32"},{"WG_SIZE","128"},{"WM","16"},{"WN","16"}}));
    emit(out, "spv_b390_q4k_cmf_64x32", comp(hdr_kq + q4k_cmf, "b390_q4k_cmf_64x32", {
        {"BM","64"},{"BN","32"},{"WG_SIZE","256"},{"WM","8"},{"WN","16"},{"B390_SUBBLOCKS","1"}
    }));
    emit(out, "spv_q4k_cmf_128x64",  comp(hdr_kq + q4k_cmf,  "q4k_cmf_128x64",  {{"BM","128"},{"BN","64"},{"WG_SIZE","256"},{"WM","32"},{"WN","16"}}));

    // Q5_K: INT8 XMX (5.4x faster than stock at N=13!)
    emit(out, "spv_q5k_cmi8_64x16",  comp(hdr_kq + q5k_cmi8, "q5k_cmi8_64x16",  {{"BM","64"},{"BN","16"},{"WG_SIZE","128"},{"WM","8"},{"WN","16"},{"BK_STEP","2"},{"DBUF","1"}}));
    emit(out, "spv_q5k_cmi8_64x32",  comp(hdr_kq + q5k_cmi8, "q5k_cmi8_64x32",  {{"BM","64"},{"BN","32"},{"WG_SIZE","128"},{"WM","16"},{"WN","16"},{"BK_STEP","2"},{"DBUF","1"}}));
    emit(out, "spv_q5k_cmi8_128x64", comp(hdr_kq + q5k_cmi8, "q5k_cmi8_128x64", {{"BM","128"},{"BN","64"},{"WG_SIZE","256"},{"WM","32"},{"WN","16"},{"BK_STEP","2"},{"DBUF","1"}}));

    // Q6_K: zero-sync direct-F32 vec (N=1..7, 102-112 GB/s, split_m safe, nr=4 for N=5..7 so gx <= 65535!)
    for (int n = 1; n <= 7; ++n) {
        std::string nm = "spv_q6k_v2_n" + std::to_string(n);
        uint32_t nr = (n <= 4) ? 2u : 4u;
        emit(out, nm.c_str(), comp(hdr_kq + q6k_vec, nm.c_str(), {{"NUM_ROWS", std::to_string(nr)}, {"NUM_COLS", std::to_string(n)}}));
    }
    // Q6_K: FP16 f32acc XMX (N=8..32, 89-99 GB/s on split 101056 output.weight!)
    emit(out, "spv_q6k_cmf_64x16", comp(hdr_kq + q6k_cmf, "q6k_cmf_64x16", {{"BM","64"},{"BN","16"},{"WG_SIZE","128"},{"WM","8"},{"WN","16"}}));
    emit(out, "spv_q6k_cmf_64x32", comp(hdr_kq + q6k_cmf, "q6k_cmf_64x32", {{"BM","64"},{"BN","32"},{"WG_SIZE","128"},{"WM","16"},{"WN","16"}}));

    std::fclose(out);
    std::printf("Wrote v33_spv.h OK\n");
    return 0;
}
