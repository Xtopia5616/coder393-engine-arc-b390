// B390 V3.3 unified IQ3_S dispatch (shares immutable 110B/block pack_range<4> weights with V3.2 Pair 129..256!)
// Modes via CODER_IQ_V33:
//   0 / unset : exact V3.2 Pair baseline
//   1         : Zero-Q8 (FP16 B + SSBO grid fp16v for N=1..6, cmf16_64x16 for N=7..16, cmf16_64x32 for N=17..32)
//   2         : Q8_1 (q8_soa + dp4av for N=1..7, dp4am_16x8 for N=8, cmi8 for N=9..128)
//   3         : Hybrid (Zero-Q8 fp16v for N=1..3 bit-exact, Q8_1 dp4av/dp4am/cmi8 for N=4..128)
//   4         : Zero-sync direct-F32 (fp32v for N=1..6, cmf16_64x16 for N=7..16, cmf16_64x32 for N=17..32)
#include "v33_spv.h"
#include <mutex>
#include <cstdlib>
#include <cstring>

namespace iq_v33 {
struct push_t { uint32_t M, N, K, bscale_off; };

struct pipes_t {
    vk_device dev = nullptr;
    vk_pipeline q8_soa;
    vk_pipeline q8_soa_ds;
    vk_pipeline fp16v[9];   // 1..8
    vk_pipeline fp32v[8];   // 1..7
    vk_pipeline cmf16_16;
    vk_pipeline cmf16_32;
    vk_pipeline dp4av[8];   // 1..7
    vk_pipeline dp4am_8;
    bool batch_gemm = false;
    vk_pipeline cmi8_16;
    vk_pipeline cmi8_32;
    vk_pipeline cmi8_64;
    vk_pipeline cmi8_128;
    // K-quant fast paths
    vk_pipeline q3k_dp4av[9]; // 1..8
    vk_pipeline q3k_dp4av_r4[7]; // 4..6 for huge M=202048 draft LM head
    vk_pipeline q4k_dp4av_7;
    vk_pipeline q3k_cmi8_16, q3k_cmi8_32, q3k_cmi8_64, q3k_cmi8_128;
    vk_pipeline q3k_batch_16;
    vk_pipeline q3k_batch_32;
    vk_pipeline q3k_cmf_16, q3k_cmf_32, q3k_cmf_64;
    vk_pipeline q4k_cmf_16, q4k_cmf_32, q4k_cmf_64;
    vk_pipeline q4k_batch_32;
    vk_pipeline q5k_cmi8_16, q5k_cmi8_32, q5k_cmi8_64;
    vk_pipeline q6k_v2[8];  // 1..7
    vk_pipeline q6k_cmf_16, q6k_cmf_32;
};

static int mode() {
    static int m = []() {
        const char *e = getenv("CODER_IQ_V33");
        return e ? atoi(e) : 0;
    }();
    return m;
}
static int kq_mode() {
    static int m = []() {
        const char *e = getenv("CODER_KQ_V33");
        return e ? atoi(e) : 0;
    }();
    return m;
}

static vk_pipeline mk(vk_device &dev, const char *name, const uint32_t *spv, size_t bytes, uint32_t nbind) {
    vk_pipeline p = std::make_shared<vk_pipeline_struct>();
    p->name = name;
    p->parameter_count = nbind;
    p->push_constant_size = sizeof(push_t);
    p->wg_denoms = {1, 1, 1};
    p->align = 1;
    ggml_vk_create_pipeline_func(dev, p, bytes, spv, "main", nbind, {1, 1, 1}, {}, true, true, 16);
    p->compiled = true;
    return p;
}

static pipes_t & get_pipes(vk_device &dev) {
    static std::mutex mtx;
    static std::vector<std::unique_ptr<pipes_t>> all;
    std::lock_guard<std::mutex> lock(mtx);
    for (auto &up : all) if (up->dev == dev) return *up;
    auto up = std::make_unique<pipes_t>();
    up->dev = dev;
    up->q8_soa   = mk(dev, "v33_q8_soa",     spv_q8_soa,     sizeof(spv_q8_soa),     2);
    up->q8_soa_ds= mk(dev, "v33_q8_soa_ds",  spv_q8_soa_ds,  sizeof(spv_q8_soa_ds),  2);
    up->fp16v[1] = mk(dev, "v33_fp16v_1",    spv_fp16v_n1,   sizeof(spv_fp16v_n1),   4);
    up->fp16v[2] = mk(dev, "v33_fp16v_2",    spv_fp16v_n2,   sizeof(spv_fp16v_n2),   4);
    up->fp16v[3] = mk(dev, "v33_fp16v_3",    spv_fp16v_n3,   sizeof(spv_fp16v_n3),   4);
    up->fp16v[4] = mk(dev, "v33_fp16v_4",    spv_fp16v_n4,   sizeof(spv_fp16v_n4),   4);
    up->fp16v[5] = mk(dev, "v33_fp16v_5",    spv_fp16v_n5,   sizeof(spv_fp16v_n5),   4);
    up->fp16v[6] = mk(dev, "v33_fp16v_6",    spv_fp16v_n6,   sizeof(spv_fp16v_n6),   4);
    up->fp16v[7] = mk(dev, "v33_fp16v_7",    spv_fp16v_n7,   sizeof(spv_fp16v_n7),   4);
    up->fp16v[8] = mk(dev, "v33_fp16v_8",    spv_fp16v_n8,   sizeof(spv_fp16v_n8),   4);
    up->fp32v[1] = mk(dev, "v33_fp32v_1",    spv_fp32v_n1,   sizeof(spv_fp32v_n1),   4);
    up->fp32v[2] = mk(dev, "v33_fp32v_2",    spv_fp32v_n2,   sizeof(spv_fp32v_n2),   4);
    up->fp32v[3] = mk(dev, "v33_fp32v_3",    spv_fp32v_n3,   sizeof(spv_fp32v_n3),   4);
    up->fp32v[4] = mk(dev, "v33_fp32v_4",    spv_fp32v_n4,   sizeof(spv_fp32v_n4),   4);
    up->fp32v[5] = mk(dev, "v33_fp32v_5",    spv_fp32v_n5,   sizeof(spv_fp32v_n5),   4);
    up->fp32v[6] = mk(dev, "v33_fp32v_6",    spv_fp32v_n6,   sizeof(spv_fp32v_n6),   4);
    up->fp32v[7] = mk(dev, "v33_fp32v_7",    spv_fp32v_n7,   sizeof(spv_fp32v_n7),   4);
    up->cmf16_16 = mk(dev, "v33_cmf16_16",   spv_cmf16_64x16,sizeof(spv_cmf16_64x16),4);
    up->cmf16_32 = mk(dev, "v33_cmf16_32",   spv_cmf16_64x32,sizeof(spv_cmf16_64x32),4);
    up->dp4av[1] = mk(dev, "v33_dp4av_1",    spv_dp4av_n1,   sizeof(spv_dp4av_n1),   4);
    up->dp4av[2] = mk(dev, "v33_dp4av_2",    spv_dp4av_n2,   sizeof(spv_dp4av_n2),   4);
    up->dp4av[3] = mk(dev, "v33_dp4av_3",    spv_dp4av_n3,   sizeof(spv_dp4av_n3),   4);
    up->dp4av[4] = mk(dev, "v33_dp4av_4",    spv_dp4av_n4,   sizeof(spv_dp4av_n4),   4);
    up->dp4av[5] = mk(dev, "v33_dp4av_5",    spv_dp4av_n5,   sizeof(spv_dp4av_n5),   4);
    up->dp4av[6] = mk(dev, "v33_dp4av_6",    spv_dp4av_n6,   sizeof(spv_dp4av_n6),   4);
    up->dp4av[7] = mk(dev, "v33_dp4av_7",    spv_dp4av_n7,   sizeof(spv_dp4av_n7),   4);
    up->dp4am_8  = mk(dev, "v33_dp4am_8",    spv_dp4am_16x8, sizeof(spv_dp4am_16x8), 4);
    // Only change validated feed-forward shapes for the B390 parallel profile.
    const char * slots = std::getenv("CODER_B390_PARALLEL");
    const char * rows  = std::getenv("CODER_B390_PREFILL_ROWS");
    up->batch_gemm = mode() == 2 && rows && std::strcmp(rows, "1") == 0 && slots &&
        (std::strcmp(slots, "2") == 0 || std::strcmp(slots, "4") == 0) && !std::getenv("CODER_B390_NO_BATCH_GEMM");
    if (up->batch_gemm) {
        up->cmi8_16 = mk(dev, "b390_cmi8_16", spv_b390_cmi8_32x16, sizeof(spv_b390_cmi8_32x16), 4);
    } else {
        up->cmi8_16  = mk(dev, "v33_cmi8_16",    spv_cmi8_64x16, sizeof(spv_cmi8_64x16), 4);
    }
    if (up->batch_gemm) {
        up->cmi8_32 = mk(dev, "b390_cmi8_32", spv_b390_cmi8_32x32, sizeof(spv_b390_cmi8_32x32), 4);
    } else {
        up->cmi8_32  = mk(dev, "v33_cmi8_32",    spv_cmi8_64x32, sizeof(spv_cmi8_64x32), 4);
    }
    up->cmi8_64  = mk(dev, "v33_cmi8_64",    spv_cmi8_128x64,sizeof(spv_cmi8_128x64),4);
    up->cmi8_128 = mk(dev, "v33_cmi8_128",   spv_cmi8_128x128,sizeof(spv_cmi8_128x128),4);
    up->q3k_dp4av[1] = mk(dev, "v33_q3k_dp4av_1", spv_q3k_dp4av_n1, sizeof(spv_q3k_dp4av_n1), 4);
    up->q3k_dp4av[2] = mk(dev, "v33_q3k_dp4av_2", spv_q3k_dp4av_n2, sizeof(spv_q3k_dp4av_n2), 4);
    up->q3k_dp4av[3] = mk(dev, "v33_q3k_dp4av_3", spv_q3k_dp4av_n3, sizeof(spv_q3k_dp4av_n3), 4);
    up->q3k_dp4av[4] = mk(dev, "v33_q3k_dp4av_4", spv_q3k_dp4av_n4, sizeof(spv_q3k_dp4av_n4), 4);
    up->q3k_dp4av[5] = mk(dev, "v33_q3k_dp4av_5", spv_q3k_dp4av_n5, sizeof(spv_q3k_dp4av_n5), 4);
    up->q3k_dp4av[6] = mk(dev, "v33_q3k_dp4av_6", spv_q3k_dp4av_n6, sizeof(spv_q3k_dp4av_n6), 4);
    up->q3k_dp4av[7] = mk(dev, "v33_q3k_dp4av_7", spv_q3k_dp4av_n7, sizeof(spv_q3k_dp4av_n7), 4);
    up->q3k_dp4av[8] = mk(dev, "v33_q3k_dp4av_8", spv_q3k_dp4av_n8, sizeof(spv_q3k_dp4av_n8), 4);
    up->q3k_dp4av_r4[4] = mk(dev, "v33_q3k_dp4av_r4_4", spv_q3k_dp4av_r4_n4, sizeof(spv_q3k_dp4av_r4_n4), 4);
    up->q3k_dp4av_r4[5] = mk(dev, "v33_q3k_dp4av_r4_5", spv_q3k_dp4av_r4_n5, sizeof(spv_q3k_dp4av_r4_n5), 4);
    up->q3k_dp4av_r4[6] = mk(dev, "v33_q3k_dp4av_r4_6", spv_q3k_dp4av_r4_n6, sizeof(spv_q3k_dp4av_r4_n6), 4);
    up->q4k_dp4av_7  = mk(dev, "v33_q4k_dp4av_7", spv_q4k_dp4av_n7, sizeof(spv_q4k_dp4av_n7), 4);
    if (up->batch_gemm && kq_mode() == 2) {
        up->q3k_batch_16 = mk(dev, "b390_q3k_cmi8_16", spv_b390_q3k_cmi8_64x16, sizeof(spv_b390_q3k_cmi8_64x16), 4);
        up->q3k_batch_32 = mk(dev, "b390_q3k_cmi8_32", spv_b390_q3k_cmi8_64x32, sizeof(spv_b390_q3k_cmi8_64x32), 4);
    }
    up->q3k_cmi8_16  = mk(dev, "v33_q3k_cmi8_16",  spv_q3k_cmi8_64x16,  sizeof(spv_q3k_cmi8_64x16),  4);
    up->q3k_cmi8_32  = mk(dev, "v33_q3k_cmi8_32",  spv_q3k_cmi8_128x32, sizeof(spv_q3k_cmi8_128x32), 4);
    up->q3k_cmi8_64  = mk(dev, "v33_q3k_cmi8_64",  spv_q3k_cmi8_128x64, sizeof(spv_q3k_cmi8_128x64), 4);
    up->q3k_cmi8_128 = mk(dev, "v33_q3k_cmi8_128", spv_q3k_cmi8_128x128,sizeof(spv_q3k_cmi8_128x128),4);
    up->q3k_cmf_16   = mk(dev, "v33_q3k_cmf_16",   spv_q3k_cmf_128x16,  sizeof(spv_q3k_cmf_128x16),  4);
    up->q3k_cmf_32   = mk(dev, "v33_q3k_cmf_32",   spv_q3k_cmf_64x32,   sizeof(spv_q3k_cmf_64x32),   4);
    up->q3k_cmf_64   = mk(dev, "v33_q3k_cmf_64",   spv_q3k_cmf_64x64,   sizeof(spv_q3k_cmf_64x64),   4);
    up->q4k_cmf_16   = mk(dev, "v33_q4k_cmf_16",   spv_q4k_cmf_64x16,   sizeof(spv_q4k_cmf_64x16),   4);
    up->q4k_cmf_32   = mk(dev, "v33_q4k_cmf_32",   spv_q4k_cmf_64x32,   sizeof(spv_q4k_cmf_64x32),   4);
    if (up->batch_gemm) {
        up->q4k_batch_32 = mk(dev, "b390_q4k_cmf_64x32", spv_b390_q4k_cmf_64x32, sizeof(spv_b390_q4k_cmf_64x32), 4);
    }
    up->q4k_cmf_64   = mk(dev, "v33_q4k_cmf_64",   spv_q4k_cmf_128x64,  sizeof(spv_q4k_cmf_128x64),  4);
    up->q5k_cmi8_16  = mk(dev, "v33_q5k_cmi8_16",  spv_q5k_cmi8_64x16,  sizeof(spv_q5k_cmi8_64x16),  4);
    up->q5k_cmi8_32  = mk(dev, "v33_q5k_cmi8_32",  spv_q5k_cmi8_64x32,  sizeof(spv_q5k_cmi8_64x32),  4);
    up->q5k_cmi8_64  = mk(dev, "v33_q5k_cmi8_64",  spv_q5k_cmi8_128x64, sizeof(spv_q5k_cmi8_128x64), 4);
    up->q6k_v2[1] = mk(dev, "v33_q6k_v2_1", spv_q6k_v2_n1, sizeof(spv_q6k_v2_n1), 4);
    up->q6k_v2[2] = mk(dev, "v33_q6k_v2_2", spv_q6k_v2_n2, sizeof(spv_q6k_v2_n2), 4);
    up->q6k_v2[3] = mk(dev, "v33_q6k_v2_3", spv_q6k_v2_n3, sizeof(spv_q6k_v2_n3), 4);
    up->q6k_v2[4] = mk(dev, "v33_q6k_v2_4", spv_q6k_v2_n4, sizeof(spv_q6k_v2_n4), 4);
    up->q6k_v2[5] = mk(dev, "v33_q6k_v2_5", spv_q6k_v2_n5, sizeof(spv_q6k_v2_n5), 4);
    up->q6k_v2[6] = mk(dev, "v33_q6k_v2_6", spv_q6k_v2_n6, sizeof(spv_q6k_v2_n6), 4);
    up->q6k_v2[7] = mk(dev, "v33_q6k_v2_7", spv_q6k_v2_n7, sizeof(spv_q6k_v2_n7), 4);
    up->q6k_cmf_16 = mk(dev, "v33_q6k_cmf_16", spv_q6k_cmf_64x16, sizeof(spv_q6k_cmf_64x16), 4);
    up->q6k_cmf_32 = mk(dev, "v33_q6k_cmf_32", spv_q6k_cmf_64x32, sizeof(spv_q6k_cmf_64x32), 4);
    pipes_t &ref = *up;
    all.push_back(std::move(up));
    GGML_LOG_INFO("B390 V3.3 pipelines initialized (iq=%d kq=%d)\n", mode(), kq_mode());
    return ref;
}

static bool dispatch(ggml_backend_vk_context *ctx, vk_context &subctx,
                     const ggml_tensor *src0, const ggml_tensor *src1, ggml_tensor *dst) {
    const int m = mode();
    if (m <= 0) return false;
    if (src0->type != GGML_TYPE_IQ3_S || src0->extra != &iq_runtime::layout) return false;
    if (ctx->epilogue || ctx->num_additional_fused_ops != 0 || dst->src[2] != nullptr) return false;
    const uint32_t K = (uint32_t)src0->ne[0], M = (uint32_t)src0->ne[1], N = (uint32_t)src1->ne[1];
    if (K != 6656 || M != 19968 || N < 1 || N > 128) return false;
    if (src1->ne[2] != 1 || src1->ne[3] != 1 || src0->ne[2] != 1 || src0->ne[3] != 1) return false;
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (!ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;
    if ((m == 1 || m == 4) && N > 32) return false; // mode 1/4 uses V3.2 Pair for N=33..256

    const bool use_direct_f32 = (m == 4 && N <= 7);
    const bool use_q8 = (m == 2) || (m == 3 && N >= 4);
    pipes_t &ps = get_pipes(ctx->device);

    vk_subbuffer d_A = ggml_vk_tensor_subbuffer(ctx, src0);
    vk_subbuffer d_B_src = ggml_vk_tensor_subbuffer(ctx, src1);
    vk_subbuffer d_D = ggml_vk_tensor_subbuffer(ctx, dst);
    vk_subbuffer d_G = { ctx->device->iq_grid_buf, 27648, 2048 };

    if (use_direct_f32) {
        vk_pipeline p = ps.fp32v[N];
        ggml_pipeline_request_descriptor_sets(ctx, p, 1);
        push_t pc = { M, N, K, 0u };
        ggml_vk_dispatch_pipeline(ctx, subctx, p, { d_A, d_B_src, d_D, d_G }, pc, { M / 4u, 1u, 1u });
        static std::atomic_flag seen_f32 = ATOMIC_FLAG_INIT;
        if (!seen_f32.test_and_set(std::memory_order_relaxed)) {
            GGML_LOG_INFO("B390 V3.3 hit %s n=%u mode=%d (zero-sync)\n", p->name.c_str(), N, m);
        }
        return true;
    }

    const uint64_t bscale_off_u32 = (uint64_t(K) * N) / 4u;
    const uint64_t y_bytes = use_q8 ? (uint64_t(K) * N + uint64_t(K / 32u) * N * 4u) : (uint64_t(K) * N * 2u);
    if (ctx->prealloc_size_y < y_bytes) {
        ctx->prealloc_size_y = y_bytes;
        ggml_vk_preallocate_buffers(ctx, subctx);
    }

    vk_subbuffer d_Y = { ctx->prealloc_y, 0, y_bytes };

    // Reuse cached prealloc_y across ffn_gate and ffn_up!
    vk_pipeline prep_pipe = use_q8 ? ps.q8_soa : ggml_vk_get_to_fp16(ctx, GGML_TYPE_F32);
    if (ctx->prealloc_y_last_pipeline_used != prep_pipe.get() ||
        ctx->prealloc_y_last_tensor_used != src1 ||
        ctx->prealloc_y_last_k_padded) {
        if (ctx->prealloc_y_need_sync) ggml_vk_sync_buffers(ctx, subctx);
        if (use_q8) {
            ggml_pipeline_request_descriptor_sets(ctx, prep_pipe, 1);
            push_t qpc = { K, N, (uint32_t)bscale_off_u32, 0u };
            ggml_vk_dispatch_pipeline(ctx, subctx, prep_pipe, { d_B_src, d_Y }, qpc, { K / 32u, N, 1u });
        } else {
            ggml_pipeline_request_descriptor_sets(ctx, prep_pipe, 1);
            const std::vector<uint32_t> pc16 = { N, K, K, K, K * N };
            ggml_vk_dispatch_pipeline(ctx, subctx, prep_pipe, { d_B_src, d_Y }, pc16, { K * N, 1u, 1u });
        }
        ggml_vk_sync_buffers(ctx, subctx);
        ctx->prealloc_y_last_pipeline_used = prep_pipe.get();
        ctx->prealloc_y_last_tensor_used = src1;
        ctx->prealloc_y_last_k_padded = false;
    }

    vk_pipeline p;
    uint32_t gx = 0;
    if (!use_q8) {
        if (N <= 6) { p = ps.fp16v[N]; gx = M / 4u; }
        else if (N <= 16) { p = ps.cmf16_16; gx = M / 64u; }
        else { p = ps.cmf16_32; gx = M / 64u; }
    } else {
        if (N <= 7) { p = ps.dp4av[N]; gx = M / 4u; }
        else if (N == 8) { p = ps.dp4am_8; gx = M / 16u; }
        else if (N <= 16) {
            p = ps.cmi8_16;
            gx = M / (ps.batch_gemm ? 32u : 64u);
            static std::atomic_flag seen = ATOMIC_FLAG_INIT;
            if (ps.batch_gemm && !seen.test_and_set(std::memory_order_relaxed)) {
                GGML_LOG_INFO("B390 batch GEMM %s n=%u\n", p->name.c_str(), N);
            }
        }
        else if (N <= 32) {
            p = ps.cmi8_32;
            gx = M / (ps.batch_gemm ? 32u : 64u);
            static std::atomic_flag seen = ATOMIC_FLAG_INIT;
            if (ps.batch_gemm && !seen.test_and_set(std::memory_order_relaxed)) {
                GGML_LOG_INFO("B390 batch GEMM %s n=%u\n", p->name.c_str(), N);
            }
        }
        else if (N <= 64) { p = ps.cmi8_64; gx = M / 128u; }
        else { p = ps.cmi8_128; gx = M / 128u; }
    }

    ggml_pipeline_request_descriptor_sets(ctx, p, 1);
    push_t pc = { M, N, K, (uint32_t)bscale_off_u32 };
    ggml_vk_dispatch_pipeline(ctx, subctx, p, { d_A, d_Y, d_D, d_G }, pc, { gx, 1u, 1u });
    ctx->prealloc_y_need_sync = true;

    static std::atomic_flag seen_vec = ATOMIC_FLAG_INIT, seen_mm = ATOMIC_FLAG_INIT;
    if (N <= 8 && !seen_vec.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_INFO("B390 V3.3 hit %s n=%u mode=%d\n", p->name.c_str(), N, m);
    } else if (N > 8 && !seen_mm.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_INFO("B390 V3.3 hit %s n=%u mode=%d\n", p->name.c_str(), N, m);
    }
    return true;
}

static bool dispatch_kq(ggml_backend_vk_context *ctx, vk_context &subctx,
                        const ggml_tensor *src0, const ggml_tensor *src1, ggml_tensor *dst, bool split_m) {
    const int km = kq_mode();
    if (km <= 0) return false;
    if (ctx->epilogue || ctx->num_additional_fused_ops != 0 || dst->src[2] != nullptr) return false;
    if (src1->ne[2] != 1 || src1->ne[3] != 1 || src0->ne[2] != 1 || src0->ne[3] != 1) return false;
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (!ggml_is_contiguous(src1) || (!split_m && !ggml_is_contiguous(dst))) return false;
    const uint32_t K = (uint32_t)src0->ne[0], M = (uint32_t)src0->ne[1], N = (uint32_t)src1->ne[1];
    if ((K & 255u) != 0u || N < 1 || N > 128) return false;

    const ggml_type t = src0->type;
    // Q6_K zero-sync direct-F32 vec (N=1..7, split_m safe -> 105-112 GB/s on 202K output.weight!)
    if (t == GGML_TYPE_Q6_K && N <= 7) {
        pipes_t &ps = get_pipes(ctx->device);
        vk_pipeline p = ps.q6k_v2[N];
        vk_subbuffer d_A = ggml_vk_tensor_subbuffer(ctx, src0);
        vk_subbuffer d_B = ggml_vk_tensor_subbuffer(ctx, src1);
        vk_subbuffer d_D = ggml_vk_tensor_subbuffer(ctx, dst);
        vk_subbuffer d_G = { ctx->device->iq_grid_buf, 27648, 2048 };
        const uint32_t nr = (N <= 4) ? 2u : 4u;
        const uint32_t stride_d = (uint32_t)(dst->nb[1] / sizeof(float));
        ggml_pipeline_request_descriptor_sets(ctx, p, 1);
        push_t pc = { M, N, K, stride_d };
        ggml_vk_dispatch_pipeline(ctx, subctx, p, { d_A, d_B, d_D, d_G }, pc, { (M + nr - 1u) / nr, 1u, 1u });
        static std::atomic_flag seen_q6 = ATOMIC_FLAG_INIT;
        if (!seen_q6.test_and_set(std::memory_order_relaxed))
            GGML_LOG_INFO("B390 V3.3 KQ hit %s M=%u N=%u stride_d=%u split=%d\n", p->name.c_str(), M, N, stride_d, (int)split_m);
        return true;
    }
    // Q6_K FP16 f32acc XMX (N=8..32, split_m safe -> 89-99 GB/s on 202K output.weight!)
    if (t == GGML_TYPE_Q6_K && N >= 8 && N <= 32) {
        static const bool no_q6cm = getenv("CODER_NO_Q6K_CM") && atoi(getenv("CODER_NO_Q6K_CM")) > 0;
        if (!no_q6cm) {
            pipes_t &ps = get_pipes(ctx->device);
            const uint64_t y_bytes = uint64_t(K) * N * 2u;
            if (ctx->prealloc_size_y < y_bytes) {
                ctx->prealloc_size_y = y_bytes;
                ggml_vk_preallocate_buffers(ctx, subctx);
            }
            vk_subbuffer d_A = ggml_vk_tensor_subbuffer(ctx, src0);
            vk_subbuffer d_B_src = ggml_vk_tensor_subbuffer(ctx, src1);
            vk_subbuffer d_D = ggml_vk_tensor_subbuffer(ctx, dst);
            vk_subbuffer d_Y = { ctx->prealloc_y, 0, y_bytes };
            vk_subbuffer d_G = { ctx->device->iq_grid_buf, 27648, 2048 };
            vk_pipeline prep_pipe = ggml_vk_get_to_fp16(ctx, GGML_TYPE_F32);
            if (ctx->prealloc_y_last_pipeline_used != prep_pipe.get() ||
                ctx->prealloc_y_last_tensor_used != src1 ||
                ctx->prealloc_y_last_k_padded) {
                if (ctx->prealloc_y_need_sync) ggml_vk_sync_buffers(ctx, subctx);
                ggml_pipeline_request_descriptor_sets(ctx, prep_pipe, 1);
                const std::vector<uint32_t> pc16 = { N, K, K, K, K * N };
                ggml_vk_dispatch_pipeline(ctx, subctx, prep_pipe, { d_B_src, d_Y }, pc16, { K * N, 1u, 1u });
                ggml_vk_sync_buffers(ctx, subctx);
                ctx->prealloc_y_last_pipeline_used = prep_pipe.get();
                ctx->prealloc_y_last_tensor_used = src1;
                ctx->prealloc_y_last_k_padded = false;
            }
            vk_pipeline p = (N <= 16) ? ps.q6k_cmf_16 : ps.q6k_cmf_32;
            uint32_t bn = (N <= 16) ? 16u : 32u;
            const uint32_t stride_d = (uint32_t)(dst->nb[1] / sizeof(float));
            ggml_pipeline_request_descriptor_sets(ctx, p, 1);
            push_t pc = { M, N, K, stride_d };
            ggml_vk_dispatch_pipeline(ctx, subctx, p, { d_A, d_Y, d_D, d_G }, pc, { (M + 63u) / 64u, (N + bn - 1u) / bn, 1u });
            ctx->prealloc_y_need_sync = true;
            static std::atomic_flag seen_q6m = ATOMIC_FLAG_INIT;
            if (!seen_q6m.test_and_set(std::memory_order_relaxed))
                GGML_LOG_INFO("B390 V3.4 KQ hit %s M=%u N=%u stride_d=%u split=%d\n", p->name.c_str(), M, N, stride_d, (int)split_m);
            return true;
        }
    }

    if (split_m) return false;
    const bool q3k_big_head = (t == GGML_TYPE_Q3_K && km >= 2 && M > 65535u && (M & 3u) == 0u && N >= 4 && N <= 6);
    const bool q3k_vec = q3k_big_head || (t == GGML_TYPE_Q3_K && km >= 2 && N <= 8 && (M & 127u) == 0u);
    static const bool no_q4v7 = getenv("CODER_NO_Q4K_V7") && atoi(getenv("CODER_NO_Q4K_V7")) > 0;
    const bool q4k_vec7 = (!no_q4v7 && t == GGML_TYPE_Q4_K && km >= 2 && N == 7 && (M & 127u) == 0u);
    if (!q3k_vec && !q4k_vec7) {
        if ((M & 127u) != 0u || N < 9) return false;
        if (t != GGML_TYPE_Q3_K && t != GGML_TYPE_Q4_K && t != GGML_TYPE_Q5_K) return false;
        if (t == GGML_TYPE_Q3_K && ((km == 1 && N > 64) || (km >= 2 && N > 128))) return false;
        if (t == GGML_TYPE_Q4_K && N > 64) return false;
        if (t == GGML_TYPE_Q5_K && (km < 2 || N > 64)) return false;
    }

    const bool use_fp16 = (!q4k_vec7 && t == GGML_TYPE_Q4_K) || (t == GGML_TYPE_Q3_K && km == 1);
    const bool use_ds   = (t == GGML_TYPE_Q5_K) || q4k_vec7;
    pipes_t &ps = get_pipes(ctx->device);

    const uint64_t bscale_off_u32 = (uint64_t(K) * N) / 4u;
    const uint64_t y_bytes = use_fp16 ? (uint64_t(K) * N * 2u)
                           : use_ds   ? (uint64_t(K) * N + uint64_t(K / 32u) * N * 8u)
                                      : (uint64_t(K) * N + uint64_t(K / 32u) * N * 4u);
    if (ctx->prealloc_size_y < y_bytes) {
        ctx->prealloc_size_y = y_bytes;
        ggml_vk_preallocate_buffers(ctx, subctx);
    }

    vk_subbuffer d_A = ggml_vk_tensor_subbuffer(ctx, src0);
    vk_subbuffer d_B_src = ggml_vk_tensor_subbuffer(ctx, src1);
    vk_subbuffer d_D = ggml_vk_tensor_subbuffer(ctx, dst);
    vk_subbuffer d_Y = { ctx->prealloc_y, 0, y_bytes };
    vk_subbuffer d_G = { ctx->device->iq_grid_buf, 27648, 2048 };

    vk_pipeline prep_pipe = use_fp16 ? ggml_vk_get_to_fp16(ctx, GGML_TYPE_F32)
                          : use_ds   ? ps.q8_soa_ds : ps.q8_soa;
    if (ctx->prealloc_y_last_pipeline_used != prep_pipe.get() ||
        ctx->prealloc_y_last_tensor_used != src1 ||
        ctx->prealloc_y_last_k_padded) {
        if (ctx->prealloc_y_need_sync) ggml_vk_sync_buffers(ctx, subctx);
        if (use_fp16) {
            ggml_pipeline_request_descriptor_sets(ctx, prep_pipe, 1);
            const std::vector<uint32_t> pc16 = { N, K, K, K, K * N };
            ggml_vk_dispatch_pipeline(ctx, subctx, prep_pipe, { d_B_src, d_Y }, pc16, { K * N, 1u, 1u });
        } else {
            ggml_pipeline_request_descriptor_sets(ctx, prep_pipe, 1);
            push_t qpc = { K, N, (uint32_t)bscale_off_u32, 0u };
            ggml_vk_dispatch_pipeline(ctx, subctx, prep_pipe, { d_B_src, d_Y }, qpc, { K / 32u, N, 1u });
        }
        ggml_vk_sync_buffers(ctx, subctx);
        ctx->prealloc_y_last_pipeline_used = prep_pipe.get();
        ctx->prealloc_y_last_tensor_used = src1;
        ctx->prealloc_y_last_k_padded = false;
    }

    vk_pipeline p;
    uint32_t gx = 0;
    if (t == GGML_TYPE_Q3_K) {
        if (q3k_big_head) {
            p = ps.q3k_dp4av_r4[N]; gx = M / 4u;
        } else if (N <= 8) {
            uint32_t nr = (N >= 4 && N <= 7) ? 2u : 1u;
            p = ps.q3k_dp4av[N]; gx = M / nr;
        } else if (km == 1) {
            if (N <= 16) { p = ps.q3k_cmf_16; gx = M / 128u; }
            else if (N <= 32) { p = ps.q3k_cmf_32; gx = M / 64u; }
            else { p = ps.q3k_cmf_64; gx = M / 64u; }
        } else if (ps.q3k_batch_16 && K == 19968 && M == 6656 && N > 8 && N <= 16) {
            p = ps.q3k_batch_16;
            gx = M / 64u;
            static std::atomic_flag seen = ATOMIC_FLAG_INIT;
            if (!seen.test_and_set(std::memory_order_relaxed)) {
                GGML_LOG_INFO("B390 batch GEMM %s n=%u\n", p->name.c_str(), N);
            }
        } else if (ps.q3k_batch_32 && K == 19968 && M == 6656 && N > 16 && N <= 32) {
            p = ps.q3k_batch_32;
            gx = M / 64u;
            static std::atomic_flag seen = ATOMIC_FLAG_INIT;
            if (!seen.test_and_set(std::memory_order_relaxed)) {
                GGML_LOG_INFO("B390 batch GEMM %s n=%u\n", p->name.c_str(), N);
            }
        } else {
            if (N <= 16) { p = ps.q3k_cmi8_16; gx = M / 64u; }
            else if (N <= 32) { p = ps.q3k_cmi8_32; gx = M / 128u; }
            else if (N <= 64) { p = ps.q3k_cmi8_64; gx = M / 128u; }
            else { p = ps.q3k_cmi8_128; gx = M / 128u; }
        }
    } else if (t == GGML_TYPE_Q4_K) {
        if (q4k_vec7) { p = ps.q4k_dp4av_7; gx = M / 4u; }
        else if (N <= 16) { p = ps.q4k_cmf_16; gx = M / 64u; }
        else if (N <= 32 && ps.q4k_batch_32 &&
                 ((M == 4096 && K == 6656) || (M == 6656 && (K == 19968 || K == 4096)))) {
            p = ps.q4k_batch_32;
            gx = M / 64u;
            static std::atomic_flag seen = ATOMIC_FLAG_INIT;
            if (!seen.test_and_set(std::memory_order_relaxed)) {
                GGML_LOG_INFO("B390 batch GEMM %s n=%u\n", p->name.c_str(), N);
            }
        } else if (N <= 32) { p = ps.q4k_cmf_32; gx = M / 64u; }
        else { p = ps.q4k_cmf_64; gx = M / 128u; }
    } else { // Q5_K
        if (N <= 16) { p = ps.q5k_cmi8_16; gx = M / 64u; }
        else if (N <= 32) { p = ps.q5k_cmi8_32; gx = M / 64u; }
        else { p = ps.q5k_cmi8_64; gx = M / 128u; }
    }
    ggml_pipeline_request_descriptor_sets(ctx, p, 1);
    push_t pc = { M, N, K, (uint32_t)bscale_off_u32 };
    ggml_vk_dispatch_pipeline(ctx, subctx, p, { d_A, d_Y, d_D, d_G }, pc, { gx, 1u, 1u });
    ctx->prealloc_y_need_sync = true;

    static std::atomic_flag seen_q3 = ATOMIC_FLAG_INIT, seen_q4 = ATOMIC_FLAG_INIT, seen_q5 = ATOMIC_FLAG_INIT;
    auto *fl = (t == GGML_TYPE_Q3_K) ? &seen_q3 : (t == GGML_TYPE_Q4_K) ? &seen_q4 : &seen_q5;
    if (!fl->test_and_set(std::memory_order_relaxed))
        GGML_LOG_INFO("B390 V3.3 KQ hit %s M=%u N=%u K=%u kq_mode=%d\n", p->name.c_str(), M, N, K, km);
    return true;
}
} // namespace iq_v33
