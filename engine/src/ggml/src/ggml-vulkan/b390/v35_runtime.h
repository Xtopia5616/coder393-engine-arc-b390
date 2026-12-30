// B390 V3.5 / V3.5.1 Prefill INT8 XMX & SwiGLU Fusion runtime (all independently toggleable via env vars!):
//   CODER_V35_Q3K=1      : Q3_K RAW K256 ping-pong SLM 64x256 w512 16x32 (N=129..256, 3.354 -> 2.310 ms / 29.5 TOPS)
//   CODER_V35_Q3K_TAIL=1 : Q3_K RAW K256 64x128 w256 16x32 (N=65..128, 2.66 -> 1.466 ms!)
//   CODER_V35_FUSE_GLU=1 : fuse SwiGLU + q8_256 directly into prealloc_y for Q3_K ffn_down (eliminates 40.9 MB/layer!)
//   CODER_V35_FUSE_GLU=2 : ALSO fuse SwiGLU + to_fp16 directly into prealloc_y for Q4_K/Q3_K/Q5_K (exact FP16!)
//   CODER_V35_IQ=1       : IQ3_S p4 per-32 INT8 128x128 w256 32x32 k1 d1
//   CODER_V35_Q4K=1      : Q4_K RAW ffn_down 128x128 w256 k2 d0
#include "v35_spv.h"
#include <mutex>

namespace v35_rt {
struct pipes_t {
    vk_device dev = nullptr;
    vk_pipeline q8_256;
    vk_pipeline swiglu_q8_256;
    vk_pipeline swiglu_q8_soa_ds;
    vk_pipeline swiglu_to_fp16;
    vk_pipeline q3k_pp2;
    vk_pipeline q3k_128;
    vk_pipeline iq3s_128;
    vk_pipeline q4k_128, q5k_128;
    vk_pipeline q4k_v7_r2;
    vk_pipeline iq3s_v7_w64;
    vk_pipeline q3k_v7_r2;
    vk_pipeline q5k_v7_r2;
};

static int env_i(const char *k, int def = 0) {
    const char *e = getenv(k);
    return e ? atoi(e) : def;
}
static int f_q3k()      { static int v = env_i("CODER_V35_Q3K", 0);      return v; }
static int f_q3k_tail() { static int v = env_i("CODER_V35_Q3K_TAIL", 0); return v; }
static int f_fuse()     { static int v = env_i("CODER_V35_FUSE_GLU", 0); return v; }
static int f_iq()       { static int v = env_i("CODER_V35_IQ",  0);      return v; }
static int f_q4k()      { static int v = env_i("CODER_V35_Q4K", 0);      return v; }
static int f_q4k_v7()   { static int v = env_i("CODER_V37_Q4K_V7", 0);   return v; }
static int f_v38_dec()  { static int v = env_i("CODER_V38_DECODE", 0);   return v; }

static pipes_t & get_pipes(vk_device &dev) {
    static std::mutex mtx;
    static std::vector<std::unique_ptr<pipes_t>> all;
    std::lock_guard<std::mutex> lock(mtx);
    for (auto &up : all) if (up->dev == dev) return *up;
    auto up = std::make_unique<pipes_t>();
    up->dev = dev;
    up->q8_256         = iq_v33::mk(dev, "v35_q8_256",         spv_q8_256,                  sizeof(spv_q8_256),                  2);
    up->swiglu_q8_256  = iq_v33::mk(dev, "v35_swiglu_q8_256",  spv_swiglu_q8_256,           sizeof(spv_swiglu_q8_256),           3);
    up->swiglu_q8_soa_ds = iq_v33::mk(dev, "v37_swiglu_q8_ds", spv_swiglu_q8_soa_ds,        sizeof(spv_swiglu_q8_soa_ds),        3);
    up->swiglu_to_fp16 = iq_v33::mk(dev, "v35_swiglu_to_fp16", spv_swiglu_to_fp16,          sizeof(spv_swiglu_to_fp16),          3);
    up->q3k_pp2        = iq_v33::mk(dev, "v35_q3k_pp2",        spv_q3k_raw_k256_pp2_64x256, sizeof(spv_q3k_raw_k256_pp2_64x256), 4);
    up->q3k_128        = iq_v33::mk(dev, "v35_q3k_128",        spv_q3k_raw_k256_64x128,     sizeof(spv_q3k_raw_k256_64x128),     4);
    up->iq3s_128       = iq_v33::mk(dev, "v35_iq3s_128",       spv_iq3s_cmi8_128x128_k1d1,  sizeof(spv_iq3s_cmi8_128x128_k1d1),  4);
    up->q4k_128        = iq_v33::mk(dev, "v35_q4k_128",        spv_q4k_cmi8_128x128_k2d0,   sizeof(spv_q4k_cmi8_128x128_k2d0),   4);
    if (env_i("CODER_V38_INT_ATTN") & 2)
        up->q5k_128 = iq_v33::mk(dev, "v38_q5k_128", spv_q5k_cmi8_128x128_k2d0, sizeof(spv_q5k_cmi8_128x128_k2d0), 4);
    up->q4k_v7_r2      = iq_v33::mk(dev, "v37_q4k_dp4av_7_r2", spv_q4k_dp4av_7_r2,          sizeof(spv_q4k_dp4av_7_r2),          4);
    up->iq3s_v7_w64    = iq_v33::mk(dev, "v38_iq3s_v7_w64",    spv_iq3s_dp4av_7_w64,        sizeof(spv_iq3s_dp4av_7_w64),        4);
    up->q3k_v7_r2      = iq_v33::mk(dev, "v38_q3k_v7_r2",      spv_q3k_dp4av_7_r2,          sizeof(spv_q3k_dp4av_7_r2),          4);
    up->q5k_v7_r2      = iq_v33::mk(dev, "v38_q5k_v7_r2",      spv_q5k_dp4av_7_r2,          sizeof(spv_q5k_dp4av_7_r2),          4);
    pipes_t &ref = *up;
    all.push_back(std::move(up));
    GGML_LOG_INFO("B390 V3.8 pipelines initialized (q3k=%d tail=%d fuse=%d iq=%d q4k=%d q4v7=%d v38=%d)\n",
                  f_q3k(), f_q3k_tail(), f_fuse(), f_iq(), f_q4k(), f_q4k_v7(), f_v38_dec());
    return ref;
}

static bool dispatch_glu_fused(ggml_backend_vk_context *ctx, vk_context &subctx,
                               const ggml_cgraph *cgraph, int node_idx,
                               const ggml_tensor *src0, const ggml_tensor *src1, ggml_tensor *node) {
    const int fm = f_fuse();
    if (fm <= 0) return false;
    if (!src0 || !src1 || ctx->epilogue || ctx->num_additional_fused_ops != 0) return false;
    if (ggml_get_glu_op(node) != GGML_GLU_OP_SWIGLU) return false;
    if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32) return false;
    if (node->ne[2] != 1 || node->ne[3] != 1 || src0->ne[2] != 1 || src1->ne[2] != 1) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(node)) return false;
    const uint32_t K = (uint32_t)node->ne[0], N = (uint32_t)node->ne[1];
    if ((K & 255u) != 0u || N < 9 || N > 256) return false;
    if (node->flags & GGML_TENSOR_FLAG_OUTPUT) return false;
    if (node_idx + 1 >= cgraph->n_nodes) return false;

    const ggml_tensor *next = cgraph->nodes[node_idx + 1];
    if (next->op != GGML_OP_MUL_MAT || next->src[1] != node || next->src[2] != nullptr) return false;
    const ggml_tensor *w = next->src[0];
    if (!w || w->ne[2] != 1 || w->ne[3] != 1 || next->type != GGML_TYPE_F32 || !ggml_is_contiguous(next)) return false;
    if ((uint32_t)w->ne[0] != K || (uint32_t)next->ne[1] != N) return false;

    const ggml_type wt = w->type;
    const bool q3_hit = f_q3k() > 0 && wt == GGML_TYPE_Q3_K && (((uint32_t)w->ne[1]) & 63u) == 0u &&
                        (N >= 129 || (f_q3k_tail() > 0 && N >= 65));
    const bool q4_hit = !q3_hit && f_q4k() >= 2 && wt == GGML_TYPE_Q4_K && w->ne[1] == 6656 && K == 19968 && N >= 129;
    const bool f16_hit = !q3_hit && !q4_hit && fm >= 2 && w->ne[1] <= 65535 &&
                         ((wt == GGML_TYPE_Q4_K && N >= 9) ||
                          (wt == GGML_TYPE_Q3_K && f_q3k() == 0 && N >= 129) ||
                          (wt == GGML_TYPE_Q5_K && N >= 65));
    if (!q3_hit && !q4_hit && !f16_hit) return false;

    // Confirm no later node reads `node` (so we can safely skip writing the 20.45 MB F32 buffer!)
    for (int j = node_idx + 2; j < cgraph->n_nodes; ++j) {
        const ggml_tensor *later = cgraph->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (later->src[s] == node) return false;
        }
    }

    pipes_t &ps = get_pipes(ctx->device);
    const uint32_t npad = f16_hit ? ((N + 255u) & ~255u) : N;
    const uint64_t y_bytes = q3_hit ? (uint64_t(K) * N + uint64_t(K / 256u) * N * 4u)
                           : q4_hit ? (uint64_t(K) * N + uint64_t(K / 32u)  * N * 8u)
                                    : (uint64_t(K) * npad * 2u);
    if (ctx->prealloc_size_y < y_bytes) {
        ctx->prealloc_size_y = y_bytes;
        ggml_vk_preallocate_buffers(ctx, subctx);
    }
    if (ctx->prealloc_y_need_sync) ggml_vk_sync_buffers(ctx, subctx);

    vk_subbuffer d_Gate = ggml_vk_tensor_subbuffer(ctx, src0);
    vk_subbuffer d_Up   = ggml_vk_tensor_subbuffer(ctx, src1);
    vk_subbuffer d_Y    = { ctx->prealloc_y, 0, y_bytes };

    if (q3_hit) {
        const uint32_t bscale_off_u32 = (uint32_t)((uint64_t(K) * N) / 4u);
        ggml_pipeline_request_descriptor_sets(ctx, ps.swiglu_q8_256, 1);
        iq_v33::push_t pc = { K, N, bscale_off_u32, 0u };
        ggml_vk_dispatch_pipeline(ctx, subctx, ps.swiglu_q8_256, { d_Gate, d_Up, d_Y }, pc, { K / 256u, N, 1u });
        ggml_vk_sync_buffers(ctx, subctx);
        ctx->prealloc_y_last_pipeline_used = ps.q8_256.get();
        ctx->prealloc_y_last_tensor_used = node;
        ctx->prealloc_y_last_k_padded = false;
        static std::atomic_flag s_fgq = ATOMIC_FLAG_INIT;
        if (!s_fgq.test_and_set(std::memory_order_relaxed))
            GGML_LOG_INFO("B390 V3.5.1 hit swiglu_q8_256 -> %s K=%u N=%u\n", ggml_type_name(wt), K, N);
    } else if (q4_hit) {
        iq_v33::pipes_t &ps33 = iq_v33::get_pipes(ctx->device);
        const uint32_t bscale_off_u32 = (uint32_t)((uint64_t(K) * N) / 4u);
        ggml_pipeline_request_descriptor_sets(ctx, ps.swiglu_q8_soa_ds, 1);
        iq_v33::push_t pc = { K, N, bscale_off_u32, 0u };
        ggml_vk_dispatch_pipeline(ctx, subctx, ps.swiglu_q8_soa_ds, { d_Gate, d_Up, d_Y }, pc, { K / 64u, N, 1u });
        ggml_vk_sync_buffers(ctx, subctx);
        ctx->prealloc_y_last_pipeline_used = ps33.q8_soa_ds.get();
        ctx->prealloc_y_last_tensor_used = node;
        ctx->prealloc_y_last_k_padded = false;
        static std::atomic_flag s_fg4 = ATOMIC_FLAG_INIT;
        if (!s_fg4.test_and_set(std::memory_order_relaxed))
            GGML_LOG_INFO("B390 V3.7 hit swiglu_q8_soa_ds -> q4_K K=%u N=%u\n", K, N);
    } else {
        const uint32_t n4 = (uint32_t)((uint64_t(K) * N) / 4u);
        ggml_pipeline_request_descriptor_sets(ctx, ps.swiglu_to_fp16, 1);
        iq_v33::push_t pc = { n4, 0u, 0u, 0u };
        ggml_vk_dispatch_pipeline(ctx, subctx, ps.swiglu_to_fp16, { d_Gate, d_Up, d_Y }, pc, { (n4 + 255u) / 256u, 1u, 1u });
        ggml_vk_sync_buffers(ctx, subctx);
        const bool to_v33_q4 = (wt == GGML_TYPE_Q4_K && N <= 64);
        ctx->prealloc_y_last_pipeline_used = to_v33_q4
            ? ggml_vk_get_to_fp16(ctx, GGML_TYPE_F32).get()
            : ggml_vk_get_cpy_pipeline(ctx, node, nullptr, GGML_TYPE_F16).get();
        ctx->prealloc_y_last_tensor_used = node;
        ctx->prealloc_y_last_k_padded = false;
        static std::atomic_flag s_fgf = ATOMIC_FLAG_INIT;
        if (!s_fgf.test_and_set(std::memory_order_relaxed))
            GGML_LOG_INFO("B390 V3.5.1 hit swiglu_to_fp16 -> %s K=%u N=%u\n", ggml_type_name(wt), K, N);
    }
    return true;
}

static bool dispatch_decode(ggml_backend_vk_context *ctx, vk_context &subctx,
                            const ggml_tensor *src0, const ggml_tensor *src1, ggml_tensor *dst) {
    if (f_q4k_v7() <= 0 && f_v38_dec() <= 0) return false;
    if (ctx->epilogue || ctx->num_additional_fused_ops != 0 || dst->src[2] != nullptr) return false;
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (src1->ne[1] != 7 || src1->ne[2] != 1 || src1->ne[3] != 1 || src0->ne[2] != 1 || src0->ne[3] != 1) return false;
    if (!ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;
    const ggml_type t = src0->type;
    const uint32_t K = (uint32_t)src0->ne[0], M = (uint32_t)src0->ne[1], N = 7u;
    if ((K & 255u) != 0u) return false;

    const bool hit_q4 = f_q4k_v7() > 0 && t == GGML_TYPE_Q4_K && (M & 1u) == 0u && (f_q4k_v7() >= 2 || M >= 4096u);
    const bool hit_iq = f_v38_dec() > 0 && t == GGML_TYPE_IQ3_S && src0->extra == &iq_runtime::layout && M == 19968u && K == 6656u;
    const bool hit_q3 = f_v38_dec() > 0 && t == GGML_TYPE_Q3_K && (M & 1u) == 0u && M <= 65535u;
    const bool hit_q5 = f_v38_dec() > 0 && t == GGML_TYPE_Q5_K && (M & 1u) == 0u && M >= 4096u;
    if (!hit_q4 && !hit_iq && !hit_q3 && !hit_q5) return false;

    const bool use_ds = hit_q4 || hit_q5;
    pipes_t &ps = get_pipes(ctx->device);
    iq_v33::pipes_t &ps33 = iq_v33::get_pipes(ctx->device);
    const uint64_t bscale_off_u32 = (uint64_t(K) * N) / 4u;
    const uint64_t y_bytes = uint64_t(K) * N + uint64_t(K / 32u) * N * (use_ds ? 8u : 4u);
    if (ctx->prealloc_size_y < y_bytes) {
        ctx->prealloc_size_y = y_bytes;
        ggml_vk_preallocate_buffers(ctx, subctx);
    }
    vk_subbuffer d_A = ggml_vk_tensor_subbuffer(ctx, src0);
    vk_subbuffer d_B_src = ggml_vk_tensor_subbuffer(ctx, src1);
    vk_subbuffer d_D = ggml_vk_tensor_subbuffer(ctx, dst);
    vk_subbuffer d_Y = { ctx->prealloc_y, 0, y_bytes };
    vk_subbuffer d_G = { ctx->device->iq_grid_buf, 27648, 2048 };
    vk_pipeline prep_pipe = use_ds ? ps33.q8_soa_ds : ps33.q8_soa;
    if (ctx->prealloc_y_last_pipeline_used != prep_pipe.get() ||
        ctx->prealloc_y_last_tensor_used != src1 ||
        ctx->prealloc_y_last_k_padded) {
        if (ctx->prealloc_y_need_sync) ggml_vk_sync_buffers(ctx, subctx);
        ggml_pipeline_request_descriptor_sets(ctx, prep_pipe, 1);
        iq_v33::push_t qpc = { K, N, (uint32_t)bscale_off_u32, 0u };
        ggml_vk_dispatch_pipeline(ctx, subctx, prep_pipe, { d_B_src, d_Y }, qpc, { K / 32u, N, 1u });
        ggml_vk_sync_buffers(ctx, subctx);
        ctx->prealloc_y_last_pipeline_used = prep_pipe.get();
        ctx->prealloc_y_last_tensor_used = src1;
        ctx->prealloc_y_last_k_padded = false;
    }
    vk_pipeline p = hit_iq ? ps.iq3s_v7_w64 : hit_q3 ? ps.q3k_v7_r2 : hit_q5 ? ps.q5k_v7_r2 : ps.q4k_v7_r2;
    uint32_t gx = hit_iq ? (M / 4u) : (M / 2u);
    ggml_pipeline_request_descriptor_sets(ctx, p, 1);
    iq_v33::push_t pc = { M, N, K, (uint32_t)bscale_off_u32 };
    ggml_vk_dispatch_pipeline(ctx, subctx, p, { d_A, d_Y, d_D, d_G }, pc, { gx, 1u, 1u });
    ctx->prealloc_y_need_sync = true;
    static std::atomic_flag s_q4 = ATOMIC_FLAG_INIT, s_iq = ATOMIC_FLAG_INIT, s_q3 = ATOMIC_FLAG_INIT, s_q5 = ATOMIC_FLAG_INIT;
    auto *fl = hit_iq ? &s_iq : hit_q3 ? &s_q3 : hit_q5 ? &s_q5 : &s_q4;
    if (!fl->test_and_set(std::memory_order_relaxed))
        GGML_LOG_INFO("B390 V3.8 hit %s M=%u K=%u\n", p->name.c_str(), M, K);
    return true;
}

static bool dispatch_prefill(ggml_backend_vk_context *ctx, vk_context &subctx,
                             const ggml_tensor *src0, const ggml_tensor *src1, ggml_tensor *dst) {
    static const int attn = env_i("CODER_V38_INT_ATTN");
    if (!f_q3k() && !f_iq() && !f_q4k() && !attn) return false;
    if (ctx->epilogue || ctx->num_additional_fused_ops != 0 || dst->src[2] != nullptr) return false;
    if (src1->ne[2] != 1 || src1->ne[3] != 1 || src0->ne[2] != 1 || src0->ne[3] != 1) return false;
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (!ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;
    const uint32_t K = (uint32_t)src0->ne[0], M = (uint32_t)src0->ne[1], N = (uint32_t)src1->ne[1];
    if (N < 65 || N > 256 || (K & 255u) != 0u) return false;

    const ggml_type t = src0->type;
    const bool hit_q3_big  = f_q3k() > 0 && t == GGML_TYPE_Q3_K && (M & 63u) == 0u && N >= 129;
    const bool hit_q3_tail = f_q3k() > 0 && f_q3k_tail() > 0 && t == GGML_TYPE_Q3_K && (M & 63u) == 0u && N >= 65 && N <= 128;
    const bool hit_q3 = hit_q3_big || hit_q3_tail;
    const bool hit_iq = N >= 129 && f_iq()  > 0 && t == GGML_TYPE_IQ3_S && src0->extra == &iq_runtime::layout && M == 19968 && K == 6656;
    const bool projection = attn && N == 256 && ggml_is_contiguous(src0) &&
        ((M == 4096 && K == 6656) || (M == 6656 && K == 4096)) &&
        ctx->device->architecture == INTEL_XE2 && strstr(ctx->device->properties.deviceName.data(),"B390");
    const bool hit_q5 = projection && (attn & 2) && t == GGML_TYPE_Q5_K;
    const bool hit_q4 = hit_q5 || (projection && (attn & 1) && t == GGML_TYPE_Q4_K) ||
        (N >= 129 && f_q4k() > 0 && t == GGML_TYPE_Q4_K && M == 6656 && K == 19968);
    if (!hit_q3 && !hit_iq && !hit_q4) return false;

    pipes_t &ps = get_pipes(ctx->device);
    iq_v33::pipes_t &ps33 = iq_v33::get_pipes(ctx->device);

    const uint64_t bscale_off_u32 = (uint64_t(K) * N) / 4u;
    const uint64_t y_bytes = hit_q3 ? (uint64_t(K) * N + uint64_t(K / 256u) * N * 4u)
                           : hit_q4 ? (uint64_t(K) * N + uint64_t(K / 32u)  * N * 8u)
                                    : (uint64_t(K) * N + uint64_t(K / 32u)  * N * 4u);
    if (ctx->prealloc_size_y < y_bytes) {
        ctx->prealloc_size_y = y_bytes;
        ggml_vk_preallocate_buffers(ctx, subctx);
    }

    vk_subbuffer d_A = ggml_vk_tensor_subbuffer(ctx, src0);
    vk_subbuffer d_B_src = ggml_vk_tensor_subbuffer(ctx, src1);
    vk_subbuffer d_D = ggml_vk_tensor_subbuffer(ctx, dst);
    vk_subbuffer d_Y = { ctx->prealloc_y, 0, y_bytes };
    vk_subbuffer d_G = { ctx->device->iq_grid_buf, 27648, 2048 };

    vk_pipeline prep_pipe = hit_q3 ? ps.q8_256 : hit_q4 ? ps33.q8_soa_ds : ps33.q8_soa;
    if (ctx->prealloc_y_last_pipeline_used != prep_pipe.get() ||
        ctx->prealloc_y_last_tensor_used != src1 ||
        ctx->prealloc_y_last_k_padded) {
        if (ctx->prealloc_y_need_sync) ggml_vk_sync_buffers(ctx, subctx);
        ggml_pipeline_request_descriptor_sets(ctx, prep_pipe, 1);
        iq_v33::push_t qpc = { K, N, (uint32_t)bscale_off_u32, 0u };
        uint32_t qgx = hit_q3 ? (K / 256u) : (K / 32u);
        ggml_vk_dispatch_pipeline(ctx, subctx, prep_pipe, { d_B_src, d_Y }, qpc, { qgx, N, 1u });
        ggml_vk_sync_buffers(ctx, subctx);
        ctx->prealloc_y_last_pipeline_used = prep_pipe.get();
        ctx->prealloc_y_last_tensor_used = src1;
        ctx->prealloc_y_last_k_padded = false;
    }

    vk_pipeline p = hit_q3_big ? ps.q3k_pp2 : hit_q3_tail ? ps.q3k_128 : hit_q5 ? ps.q5k_128 : hit_q4 ? ps.q4k_128 : ps.iq3s_128;
    uint32_t gx = hit_q3 ? (M / 64u) : (M / 128u);
    uint32_t gy = hit_q3 ? 1u : ((N + 127u) / 128u);
    ggml_pipeline_request_descriptor_sets(ctx, p, 1);
    iq_v33::push_t pc = { M, N, K, (uint32_t)bscale_off_u32 };
    ggml_vk_dispatch_pipeline(ctx, subctx, p, { d_A, d_Y, d_D, d_G }, pc, { gx, gy, 1u });
    ctx->prealloc_y_need_sync = true;

    static std::atomic_flag s_q3 = ATOMIC_FLAG_INIT, s_q3t = ATOMIC_FLAG_INIT, s_iq = ATOMIC_FLAG_INIT, s_q4 = ATOMIC_FLAG_INIT, s_q5 = ATOMIC_FLAG_INIT;
    auto *fl = hit_q3_big ? &s_q3 : hit_q3_tail ? &s_q3t : hit_q5 ? &s_q5 : hit_q4 ? &s_q4 : &s_iq;
    if (!fl->test_and_set(std::memory_order_relaxed))
        GGML_LOG_INFO("B390 V3.5.1 hit %s M=%u N=%u K=%u\n", p->name.c_str(), M, N, K);
    return true;
}
} // namespace v35_rt
