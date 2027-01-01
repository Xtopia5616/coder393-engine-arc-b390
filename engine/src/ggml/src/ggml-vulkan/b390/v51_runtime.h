// B390 V4.2 Runtime (isolated copy/evolution of v40_runtime.h; v39 & v40 remain untouched!)
// Independently toggleable V4.2 flags (all default 0 so V4.0/V4.1 behavior is 100% preserved!):
//   CODER_V42_BF16_ACT=1     : BF16 shadow stream for cur (o/down -> rms) & res (rms -> rms)
//   CODER_V42_Q8_64=1|2      : 1=IQ3_S gate q8_64 -> up f16, 2=IQ3_S gate+up q8_64 -> Q3_K/Q4_K q8_64
//   CODER_V42_FA_Q32=1       : FA_EXK V2 (per-32 Q + per-tile-max P, -35% rel error, max 2.44->1.48!)
//   CODER_V42_FA_MUL_SIG=1   : Fuse mul(attn_out, sig16) + q8_256 into FA_EXK epilogue!
//   CODER_V42_FA_DEC_SPLIT=1 : Split-K exact FP32 Q4_0 Flash-Decoding for N<=16, KV>=4096 (128K decode!)
//   CODER_V42_DEC_ANY=1      : Extend near-DRAM-peak decode kernels from N=7 to N in {5, 7, 11, 16}
#include "v39_spv.h"
#include "v40_spv.h"
#include "v42_spv.h"
#include "v43_spv.h"
#include "v43b_spv.h"
#include "v43c_spv.h"
#include "v43d_spv.h"
#include "v44_spv.h"
#include "v44b_spv.h"
#include "v44d_spv.h"
#include "v46_spv.h"
#include "v47_spv.h"
#include "v48_spv.h"
#include "v49_spv.h"
#include "v50_spv.h"
#include "v51_p1.h"
#include "ggml-b390-prefill.h"
#include <mutex>
#include <unordered_map>
#include <unordered_set>

namespace v39_rt {
struct push6_t { uint32_t K, N, boff; float eps_post, eps_pre; uint32_t pad; };
struct fa_pc_t {
    uint32_t N_q, KV, H_q, H_kv;
    uint32_t gqa, q_nb1, q_nb2, m_nb1;
    uint32_t k_nb1_u16, k_nb2_u16, v_nb1_u16, v_nb2_u16;
    float scale; uint32_t has_mask, pad0, pad1;
};
struct comb_pc_t { uint32_t N_q, H_q, n_splits, pad; };
struct sr_pc_t { uint32_t H_kv, N_q, idx_stride, idx_off, d_nb1_u16, d_nb2_u16, d_off_u16, x_off_v4; };
struct qk_pc_t { uint32_t H, N_q, x_nb1_v4, x_nb2_v4, d_nb1, d_nb2, d_off, pos_off, idx_stride, idx_off, pad0, pad1; float eps, theta_scale, freq_scale, attn_factor; };
struct sk_pc_t { uint32_t M, N, K, boff, k_beg, k_end, do_add, pad; };

struct dec_set_t {
    vk_pipeline iq3s, q3k, q4k_r2, q4k_r4, q5k_r2, q6k, q2k_32, q2k_64, q8_kv;
};

struct pipes_t {
    vk_device dev = nullptr;
    // V3.9 base
    vk_pipeline iq3s_fused, fp16_to_q8_256, q4k_qg, q5k_qg;
    vk_pipeline rms_add_rms_q8, rms_add_rms_f16, rms_mul_q8, rms_mul_f16;
    vk_pipeline q3k_pp2_gxn, mul_sig_f16, mul_sig_f32, q3k_dirb_swz2;
    vk_pipeline q4k_i8_dirb, q5k_i8_dirb, mul_sig_q8_256;
    vk_pipeline iq3s_s_dirb_swz2, iq3s_up_swiglu_ip, iq3s_up_swiglu_sep;
    vk_pipeline rms_add_rms_q8_256, rms_mul_q8_256;
    vk_pipeline q4k_qg_dirb, q5k_qg_dirb, q3k_dirb_pf1;
    vk_pipeline iq3s_bk128_gate, iq3s_bk128_up_ip, iq3s_bk128_up_sep;
    vk_pipeline q4k_bk128, q5k_bk128, q3k_bk128;
    vk_pipeline iq3s_pair_bk128_gate, iq3s_pair_bk128_up_ip, iq3s_pair_bk128_up_sep;
    vk_pipeline q3k_j2_bk128, q4k_nib_bk128, q5k_nib_bk128;
    vk_pipeline q4k_qg_64_dirb_pp1, q5k_qg_64_dirb_pp1;
    // V4.0 / V4.1
    vk_pipeline iq3s_512_gate, iq3s_512_up_ip, iq3s_512_up_sep;
    vk_pipeline q3k_512, q4k_512, q5k_512;
    vk_pipeline q4k_g_sig_512, q5k_g_sig_512;
    vk_pipeline q4k_qg_s16, q5k_qg_s16;
    vk_pipeline q8_kv_512;
    vk_pipeline mul_sig16_q8_256, mul_sig16_f16, mul_sig16_f32;
    vk_pipeline rms_add_rms_dual, rms_mul_dual;
    vk_pipeline kv_i8_bc64, fa_i8_bc64, kv_i8_bc32, fa_i8_bc32;
    vk_pipeline kv_exk_bc64, fa_exk_bc64, kv_exk_bc32, fa_exk_bc32;
    vk_pipeline rms_add_rms_reg256;
    // V4.2 new
    vk_pipeline q3k_512_bf16, q4k_512_bf16, q5k_512_bf16;
    vk_pipeline rms_bf16_q8_256;
    vk_pipeline iq3s_gate_q8_64, iq3s_up_q8_64_f16, iq3s_up_q8_64_q8_64;
    vk_pipeline q3k_512_q8_64, q4k_512_q8_64;
    vk_pipeline fa_exk_q32_bc64, fa_exk_q32_mulsig16, fa_exk_q32_fwht64_msig16, fa_exk_mulsig16;
    vk_pipeline q3k_128x512, q4k_128x512;
    vk_pipeline fwht64_mulsig16, iq3s_gu_32x512, q4k_qg_32x512, q5k_qg_32x512;
    vk_pipeline fa_dec_split_q4, fa_dec_combine;
    // V4.3 PACKED_B + r4c1 + FA BC128/SCHR/POLY2/1S
    vk_pipeline v43_pack_b;
    vk_pipeline v43_iq3s_pk_r2c2_gate, v43_iq3s_pk_r2c2_up_ip, v43_iq3s_pk_r2c2_up_sep;
    vk_pipeline v43_iq3s_pk_r4c1_gate, v43_iq3s_pk_r4c1_up_ip, v43_iq3s_pk_r4c1_up_sep;
    vk_pipeline v43_q3k_pk_r2c2, v43_q3k_pk_r4c1;
    vk_pipeline v43_q4k_pk_r2c2, v43_q5k_pk_r2c2, v43_q4k_g_sig_pk_r2c2, v43_q5k_g_sig_pk_r2c2;
    vk_pipeline v43_q4k_pk_r4c1, v43_q5k_pk_r4c1, v43_q4k_g_sig_pk_r4c1, v43_q5k_g_sig_pk_r4c1;
    vk_pipeline v43_kv_i8_bc128, v43_kv_i8_1s_bc128, v43_kv_exk_bc128;
    vk_pipeline v43_fa_i8_bc128_exp, v43_fa_i8_bc128_schr, v43_fa_i8_bc128_poly2;
    vk_pipeline v43_fa_i8_1s_bc128_exp, v43_fa_i8_1s_bc128_schr, v43_fa_i8_1s_bc128_poly2;
    vk_pipeline v43_fa_exk_bc64_schr, v43_fa_exk_bc64_poly2;
    vk_pipeline v43_fa_exk_bc128_exp, v43_fa_exk_bc128_schr, v43_fa_exk_bc128_poly2;
    // V4.3b fused PACKED_B producers + Q4_K/Q5_K SUM_B
    vk_pipeline v43b_fp16_to_pk_sb, v43b_rms_add_rms_pk_sb, v43b_rms_mul_pk_sb, v43b_fwht64_msig16_pk_sb, v43b_q8_kv_pk;
    vk_pipeline v43b_q4k_sumb_r2c2, v43b_q5k_sumb_r2c2, v43b_q4k_g_sig_sumb_r2c2, v43b_q5k_g_sig_sumb_r2c2;
    vk_pipeline v43b_q4k_sumb_r4c1, v43b_q5k_sumb_r4c1, v43b_q4k_g_sig_sumb_r4c1, v43b_q5k_g_sig_sumb_r4c1;
    // V4.3c clean SUM_B=0 producers + PF1/PF2/T1024 + FA BC128 WG512 48K ALIAS (+ fused FWHT64_PK)
    vk_pipeline v43c_fp16_to_pk, v43c_rms_add_rms_pk, v43c_rms_mul_pk, v43c_fwht64_msig16_pk;
    vk_pipeline v43c_q3k_pk_r4c1_pf2, v43c_q3k_pk_r2c2_pf2;
    vk_pipeline v43c_q4k_pk_r4c1_pf2, v43c_q5k_pk_r4c1_pf2, v43c_q4k_g_sig_pk_r4c1_pf2, v43c_q5k_g_sig_pk_r4c1_pf2;
    vk_pipeline v43c_q4k_pk_r2c2_pf2, v43c_q5k_pk_r2c2_pf2, v43c_q4k_g_sig_pk_r2c2_pf2, v43c_q5k_g_sig_pk_r2c2_pf2;
    vk_pipeline v43c_fa_i8_1s_bc128_w512_alias, v43c_fa_i8_1s_bc128_w512_alias_fwht64_pk;
    vk_pipeline v43c_fa_i8_bc128_w512_alias, v43c_fa_i8_bc128_w512_alias_fwht64_pk;
    // V4.3d fused IQ3_S BM=256 gate+up+SwiGLU+q8_256 PACKED_B + hybrid FA MODE=16
    vk_pipeline v43d_iq3s_gu256_pk_b256, v43d_iq3s_gu256_pk_b512;
    vk_pipeline v43d_fa_i8_1s_bc128_w256_fwht64_pk;
    // V4.4
    vk_pipeline v44_iq3s_v7_w64;
    vk_pipeline v44_rms_add_rms_bf16r_pk;
    vk_pipeline v44b_rms_add_rms_fp16r_pk;
    vk_pipeline v44_fa_w512_sk85, v44_fa_w512_sk100, v44_fa_w256_sk85, v44_fa_w256_sk100;
    vk_pipeline v44b_fa_w512_hkvout, v44b_fa_w512_sgskip85, v44b_fa_w512_sgskip100;
    vk_pipeline v44d_fa_dec_fp16_t128, v44d_fa_dec_combine2;
    // V4.6
    vk_pipeline v46_fa_dec_f16c_t128, v46_fa_dec_f32_t128, v46_fa_dec_df2_wg64, v46_fa_dec_combine2;
    vk_pipeline v46_iq3s_gu_swiglu_n7_w16_r2, v46_q6k_n7_w32_r4_u32;
    vk_pipeline v46_q2k_gu_swiglu_n7_w16_r2_bsy, v46_q2k_n7_w32_r4_bsy, v46_q2k_n7_w64_r4_bsy, v46_q8_kv_n7_w32_r2_u32, v46_q4k_sig_n7_w64_r2, v46_q5k_sig_n7_w64_r2;
    vk_pipeline v46_rms_add_rms_n7_q8, v46_rms_add_rms_n7_q8ds;
    vk_pipeline v46_fa_i8_1s_bc128_w512_p8, v46_fa_i8_1s_bc128_w512_p8_fwht64_pk, v46_fa_i8_1s_bc128_w256_p8_fwht64_pk, v46_kv_i8_1s_bc128_masked;
    vk_pipeline b390_kv_i8_rows;
    // V4.7
    vk_pipeline v47_fa_dec_vmag_t128, v47_fa_dec_vmag_skip16_t128, v47_fa_dec_df2_vmag_wg64, v47_fa_dec_combine2_fwht64;
    vk_pipeline v47_mul_q8ds, v47_fwht64_set_rows_q4, v47_fwht128_set_rows_q4;
    vk_pipeline v47_rms_mul_fwht128, v47_rms_mul_rope_fwht128, v47_rms_mul_fwht128_srq4, v47_rms_mul_rope_fwht128_srq4;
    vk_pipeline v47_iq3s_gu_swiglu_n7_w32_r2_pref, v47_q4k_n7_w64_r4_hoist, v47_q4k_n7_w64_r2_hoist, v47_q2k_gu_swiglu_n7_w16_r2_hoist;
    vk_pipeline v47_q4k_pk_r4c1_pf2_t1024, v47_q5k_pk_r4c1_pf2_t1024, v47_q4k_g_sig_pk_r4c1_pf2_t1024, v47_q5k_g_sig_pk_r4c1_pf2_t1024;
    vk_pipeline v47_fa_i8_1s_bc128_w512_ch32, v47_fa_i8_1s_bc128_w512_ch32_fwht64_pk, v47_fa_i8_1s_bc128_w256_ch32_fwht64_pk;
    vk_pipeline v47_q3k_pk_r4c1_pf2_sk, v47_q4k_pk_r4c1_pf2_sk;
    vk_pipeline v47_iq3s_gu_swiglu_n8_w16_r2_pref, v47_q4k_sig_n8_w64_r2, v47_q5k_sig_n8_w64_r2;
    vk_pipeline v47_q2k_gu_swiglu_n8_w16_r2, v47_rms_add_rms_n8_q8, v47_rms_add_rms_n8_q8ds;
    // V4.8
    vk_pipeline v48_iq3s_pk_r4c1_pf2_gate, v48_iq3s_pk_r4c1_pf2_up_ip, v48_iq3s_pk_r4c1_pf2_up_sep;
    vk_pipeline v48_q3k_pk_r4c1_pf2, v48_q4k_pk_r4c1_pf2, v48_q5k_pk_r4c1_pf2;
    vk_pipeline v48_q4k_g_sig_pk_r4c1_pf2, v48_q5k_g_sig_pk_r4c1_pf2;
    vk_pipeline v48_fa_dec_vmag_t128, v48_fa_dec_vmag_skip16_t128, v48_fa_dec_df2_vmag_wg64;
    // V4.9
    vk_pipeline v49_fa_dec_i8qk_t128;
    // V5.0
    vk_pipeline v50_fa_pf_p1_w256_db, v50_fa_pf_p2_w256_db_fwht64_pk, v50_fa_dec_i8qk_t128;
    vk_pipeline b390_fa_dec_i8qk_t128;
    vk_pipeline v50_rms_add_rms_pk_fq, v50_rms_add_rms_f16x_w128_pk;
    vk_pipeline v50_q3k_pk_r4c1_pf2_f16x, v50_q4k_pk_r4c1_pf2_f16x, v50_q5k_pk_r4c1_pf2_f16x;
    dec_set_t dec5, dec7, dec8, dec11, dec16;
};

static int env_i(const char *k, int def = 0) { const char *e = getenv(k); return e ? atoi(e) : def; }
static int f_iq_fused() { static int v = env_i("CODER_V39_IQ_FUSED", 0); return v; }
static int f_iq_fast()  { static int v = env_i("CODER_V39_IQ_FAST",  0); return v; }
static int f_bk128()    { static int v = env_i("CODER_V39_BK128",    0); return v; }
static int f_qg_fuse()  { static int v = env_i("CODER_V39_QG_FUSE",  0); return v; }
static int f_qg_dirb()  { static int v = env_i("CODER_V39_QG_DIRB",  0); return v; }
static int f_rms_fuse() { static int v = env_i("CODER_V39_RMS_FUSE", 0); return v; }
static int f_ub512()    { static int v = env_i("CODER_V39_UB512",    0); return v; }
static int f_fa_mode()  { static int v = env_i("CODER_V39_FA_MODE",  0); return v; }
static int f_q3k_dirb() { static int v = env_i("CODER_V39_Q3K_DIRB", 0); return v; }
static int f_q45_i8()   { static int v = env_i("CODER_V39_Q45_I8",   0); return v; }
static int f_v40_mm512() { static int v = env_i("CODER_V40_MM512", 0); return v; }
static int f_v40_qg_i8() { static int v = env_i("CODER_V40_QG_I8", 0); return v; }
static int f_v40_q8_kv() { static int v = env_i("CODER_V40_Q8_KV", 0); return v; }
static int f_v40_sig16() { static int v = env_i("CODER_V40_SIG16", 0); return v; }
static int f_v40_fa_i8() { static int v = env_i("CODER_V40_FA_I8", 0); return v; }
static int f_v40_dec()   { static int v = env_i("CODER_V40_DEC",   0); return v; }
static int f_v41_rms()   { static int v = env_i("CODER_V41_RMS_REG", 0); return v; }
// V4.2
static int f_v42_bf16()     { static int v = env_i("CODER_V42_BF16_ACT",     0); return v; }
static int f_v42_bf16_m()   { static int v = env_i("CODER_V42_BF16_MODE",    3); return v; }
static int f_v42_dec_nm()   { static int v = env_i("CODER_V42_DEC_NMASK",    7); return v; }
static int f_v42_dec_km()   { static int v = env_i("CODER_V42_DEC_KMASK",  127); return v; }
static int f_v42_bm128()    { static int v = env_i("CODER_V42_BM128",        0); return v; }
static int f_v42_fwht_msig(){ static int v = env_i("CODER_V42_FWHT_MSIG",    0); return v; }
static int f_v42_iq_gu()    { static int v = env_i("CODER_V42_IQ_GU",        0); return v; }
static int f_v42_qg512()    { static int v = env_i("CODER_V42_QG_FUSE512",   0); return v; }
static int f_v42_q864()     { static int v = env_i("CODER_V42_Q8_64",        0); return v; }
static int f_v42_fa_q32()   { static int v = env_i("CODER_V42_FA_Q32",       0); return v; }
static int f_v42_fa_msig()  { static int v = env_i("CODER_V42_FA_MUL_SIG",   0); return v; }
static int f_v42_fa_dspl()  { static int v = env_i("CODER_V42_FA_DEC_SPLIT", 0); return v; }
static int f_v42_fa_dmin()  { static int v = env_i("CODER_V42_FA_DEC_MINKV", 4096); return v; }
static int f_v42_dec_any()  { static int v = env_i("CODER_V42_DEC_ANY",      0); return v; }
// V4.3
static int f_v43_pack_b()   { static int v = env_i("CODER_V43_PACK_B",       0); return v; }
static int f_v43_r4c1()     { static int v = env_i("CODER_V43_R4C1",         0); return v; }
static int f_v43_fa_mode()  { static int v = env_i("CODER_V43_FA_MODE",      0); return v; }
static int f_v43_fuse_pk()  { static int v = env_i("CODER_V43_FUSE_PK",      0); return v; }
static int f_v43_sumb()     { static int v = env_i("CODER_V43_Q45_SUMB",     0); return v; }
static int f_v43_pf2_mask() { static int v = env_i("CODER_V43_PF2_MASK",     0); return v; }
static int f_v43_iq_pf()    { static int v = env_i("CODER_V43_IQ_PF",        0); return v; }
static int f_v43_iq_t1024() { static int v = env_i("CODER_V43_IQ_T1024",     0); return v; }
static int f_v43_iq_gu256() { static int v = env_i("CODER_V43_IQ_GU256",     0); return v; }
// V4.4
static int f_v44_iq_dec7()  { static int v = env_i("CODER_V44_IQ_DEC7",      0); return v; }
static int f_v44_fa_skip()  { static int v = env_i("CODER_V44_FA_SKIP",      0); return v; }
static int f_v44_fa_hkv()   { static int v = env_i("CODER_V44_FA_HKVOUT",    0); return v; }
static int f_v44_res16()    { static int v = env_i("CODER_V44_RES16",        0); return v; }
static int f_v44_fa_dec()   { static int v = env_i("CODER_V44_FA_DEC",       0); return v; }
static int f_v44_fa_dmin()  { static int v = env_i("CODER_V44_FA_DEC_MINKV", 4096); return v; }
// V4.6
static int f_v46_fa_dec()   { static int v = env_i("CODER_V46_FA_DEC",       0); return v; }
static int f_v46_fa_dmin()  { static int v = env_i("CODER_V46_FA_DEC_MINKV", 2048); return v; }
static int f_v46_dec_gemm() { static int v = env_i("CODER_V46_DEC_GEMM",     0); return v; }
static int f_v46_q2gu()     { static int v = env_i("CODER_V46_Q2GU",         1); return v; }
static int f_v46_q4r4()     { static int v = env_i("CODER_V46_Q4R4",         0); return v; }
static int f_v46_qg()       { static int v = env_i("CODER_V46_QG",           0); return v; }
static int f_v46_rms_dec()  { static int v = env_i("CODER_V46_RMS_DEC",      0); return v; }
static int f_v46_fa_pf()    { static int v = env_i("CODER_V46_FA_PF",        0); return v; }
static int f_v46_kv_mask()  { static int v = env_i("CODER_V46_KV_MASK",      1); return v; }
// V4.7
static int f_v47_fa_dec()     { static int v = env_i("CODER_V47_FA_DEC",     0); return v; }
static int f_v47_fa_skip_pv() { static int v = env_i("CODER_V47_FA_SKIP_PV", 0); return v; }
static int f_v47_dec_gemm()   { static int v = env_i("CODER_V47_DEC_GEMM",   0); return v; }
static int f_v47_fuse_dec()   { static int v = env_i("CODER_V47_FUSE_DEC",   0); return v; }
static int f_v47_fuse_mask()  { static int v = env_i("CODER_V47_FUSE_MASK", 127); return v; }
static int f_v47_pf_t1024()   { static int v = env_i("CODER_V47_PF_T1024",   0); return v; }
static int f_v47_fa_pf()      { static int v = env_i("CODER_V47_FA_PF",      0); return v; }
static int f_v47_down_sk()    { static int v = env_i("CODER_V47_DOWN_SK",    0); return v; }
static int f_v47_cap7()       { static int v = env_i("CODER_V47_CAP7",       0); return v; }
// V4.8
static int f_v48_serp_pf()    { static int v = env_i("CODER_V48_SERP_PF",    0); return v; }
static int f_v48_fa_dec()     { static int v = env_i("CODER_V48_FA_DEC",     0); return v; }
// V4.9
static int f_v49_fa_dec()     { static int v = env_i("CODER_V49_FA_DEC_I8QK", 0); return v; }
// V5.0
static bool f_v51_p1() { static bool v = env_i("CODER_V51_P1", 0) == 1; return v; }
static int f_v50_fa_pf2k()    { static int v = env_i("CODER_V50_FA_PF2K",     0); return v; }
static int f_v50_fa_dec()     { static int v = env_i("CODER_V50_FA_DEC",      0); return v; }
static int f_v50_rms_opt()    { static int v = env_i("CODER_V50_RMS_OPT",     0); return v; }
static int f_v50_rms_noip()   { static int v = env_i("CODER_V50_RMS_NOIP",    0); return v; }
static int f_v50_ip_max()     { static int v = env_i("CODER_V50_IP_MAX",   9999); return v; }
static inline bool v47_dec_n_ok(uint32_t N) { return (N == 7u) || (f_v47_cap7() > 0 && N == 8u); }

static inline bool q45_i8_hit(ggml_type wt, uint32_t M, uint32_t K) {
    const int m = f_q45_i8();
    if (m <= 0 || (wt != GGML_TYPE_Q4_K && wt != GGML_TYPE_Q5_K)) return false;
    if (wt == GGML_TYPE_Q4_K && M == 6656u && K == 19968u) return (m & 1) != 0;
    if (M == 6656u && K == 4096u) return (m & 2) != 0;
    if (M == 4096u && K == 6656u) return (m & 4) != 0;
    if (f_v40_mm512() > 0 && wt == GGML_TYPE_Q4_K && ((M == 6656u && K == 33280u) || (M == 1024u && K == 6656u))) return true;
    return false;
}
static inline uint32_t pad16(uint32_t n) { return (n + 15u) & ~15u; }

static vk_pipeline mk4(vk_device &dev, const char *name, const uint32_t *spv, size_t bytes, uint32_t nbind) {
    return iq_v33::mk(dev, name, spv, bytes, nbind);
}
static vk_pipeline mk_pc(vk_device &dev, const char *name, const uint32_t *spv, size_t bytes, uint32_t nbind, uint32_t pcsz) {
    vk_pipeline p = std::make_shared<vk_pipeline_struct>();
    p->name = name;
    p->parameter_count = nbind;
    p->push_constant_size = pcsz;
    p->wg_denoms = {1, 1, 1};
    p->align = 1;
    ggml_vk_create_pipeline_func(dev, p, bytes, spv, "main", nbind, {1, 1, 1}, {}, true, true, 16);
    p->compiled = true;
    return p;
}
static vk_pipeline mk6(vk_device &dev, const char *name, const uint32_t *spv, size_t bytes, uint32_t nbind) {
    return mk_pc(dev, name, spv, bytes, nbind, sizeof(push6_t));
}

#define INIT_DEC_SET(DST, PFX) \
    DST.iq3s   = mk4(dev, #PFX "_iq3s",   spv_##PFX##_w16_r4_iq_dummy, 0, 4)

static pipes_t & get_pipes(vk_device &dev) {
    static std::mutex mtx;
    static std::vector<std::unique_ptr<pipes_t>> all;
    std::lock_guard<std::mutex> lock(mtx);
    for (auto &up : all) if (up->dev == dev) return *up;
    auto up = std::make_unique<pipes_t>();
    up->dev = dev;
    up->iq3s_fused      = mk4(dev, "v39_iq3s_fused",      spv_iq3s_fused_i8_128x256, sizeof(spv_iq3s_fused_i8_128x256), 5);
    up->fp16_to_q8_256  = mk4(dev, "v39_fp16_to_q8_256",  spv_fp16_to_q8_256,        sizeof(spv_fp16_to_q8_256),        2);
    up->q4k_qg          = mk4(dev, "v39_q4k_qg",          spv_q4k_qg_f16_128x256,    sizeof(spv_q4k_qg_f16_128x256),    5);
    up->q5k_qg          = mk4(dev, "v39_q5k_qg",          spv_q5k_qg_f16_128x256,    sizeof(spv_q5k_qg_f16_128x256),    5);
    up->rms_add_rms_q8  = mk6(dev, "v39_rms_add_rms_q8",  spv_rms_add_rms_q8,        sizeof(spv_rms_add_rms_q8),        6);
    up->rms_add_rms_f16 = mk6(dev, "v39_rms_add_rms_f16", spv_rms_add_rms_f16,       sizeof(spv_rms_add_rms_f16),       6);
    up->rms_mul_q8      = mk6(dev, "v39_rms_mul_q8",      spv_rms_mul_q8,            sizeof(spv_rms_mul_q8),            3);
    up->rms_mul_f16     = mk6(dev, "v39_rms_mul_f16",     spv_rms_mul_f16,           sizeof(spv_rms_mul_f16),           3);
    up->q3k_pp2_gxn     = mk4(dev, "v39_q3k_pp2_gxn",     spv_q3k_pp2_gxn,           sizeof(spv_q3k_pp2_gxn),           4);
    up->mul_sig_f16     = mk4(dev, "v39_mul_sig_f16",     spv_mul_sig_f16,           sizeof(spv_mul_sig_f16),           3);
    up->mul_sig_f32     = mk4(dev, "v39_mul_sig_f32",     spv_mul_sig_f32,           sizeof(spv_mul_sig_f32),           3);
    up->q3k_dirb_swz2   = mk4(dev, "v39_q3k_dirb_swz2",   spv_q3k_dirb_swz2,         sizeof(spv_q3k_dirb_swz2),         3);
    up->q4k_i8_dirb     = mk4(dev, "v39_q4k_i8_dirb",     spv_q4k_i8_dirb,           sizeof(spv_q4k_i8_dirb),           3);
    up->q5k_i8_dirb     = mk4(dev, "v39_q5k_i8_dirb",     spv_q5k_i8_dirb,           sizeof(spv_q5k_i8_dirb),           3);
    up->mul_sig_q8_256  = mk4(dev, "v39_mul_sig_q8_256",  spv_mul_sig_q8_256,        sizeof(spv_mul_sig_q8_256),        3);
    up->iq3s_s_dirb_swz2   = mk4(dev, "v39_iq3s_s_dirb_swz2",   spv_iq3s_s_dirb_swz2,   sizeof(spv_iq3s_s_dirb_swz2),   4);
    up->iq3s_up_swiglu_ip  = mk4(dev, "v39_iq3s_up_swiglu_ip",  spv_iq3s_up_swiglu_ip,  sizeof(spv_iq3s_up_swiglu_ip),  4);
    up->iq3s_up_swiglu_sep = mk4(dev, "v39_iq3s_up_swiglu_sep", spv_iq3s_up_swiglu_sep, sizeof(spv_iq3s_up_swiglu_sep), 5);
    up->rms_add_rms_q8_256 = mk6(dev, "v39_rms_add_rms_q8_256", spv_rms_add_rms_q8_256, sizeof(spv_rms_add_rms_q8_256), 6);
    up->rms_mul_q8_256     = mk6(dev, "v39_rms_mul_q8_256",     spv_rms_mul_q8_256,     sizeof(spv_rms_mul_q8_256),     3);
    up->q4k_qg_dirb        = mk4(dev, "v39_q4k_qg_dirb",        spv_q4k_qg_dirb,        sizeof(spv_q4k_qg_dirb),        5);
    up->q5k_qg_dirb        = mk4(dev, "v39_q5k_qg_dirb",        spv_q5k_qg_dirb,        sizeof(spv_q5k_qg_dirb),        5);
    up->q3k_dirb_pf1       = mk4(dev, "v39_q3k_dirb_pf1",       spv_q3k_dirb_pf1,       sizeof(spv_q3k_dirb_pf1),       3);
    up->iq3s_bk128_gate    = mk4(dev, "v39_iq3s_bk128_gate",    spv_iq3s_bk128_gate,    sizeof(spv_iq3s_bk128_gate),    4);
    up->iq3s_bk128_up_ip   = mk4(dev, "v39_iq3s_bk128_up_ip",   spv_iq3s_bk128_up_ip,   sizeof(spv_iq3s_bk128_up_ip),   4);
    up->iq3s_bk128_up_sep  = mk4(dev, "v39_iq3s_bk128_up_sep",  spv_iq3s_bk128_up_sep,  sizeof(spv_iq3s_bk128_up_sep),  5);
    up->q4k_bk128          = mk4(dev, "v39_q4k_bk128",          spv_q4k_bk128,          sizeof(spv_q4k_bk128),          3);
    up->q5k_bk128          = mk4(dev, "v39_q5k_bk128",          spv_q5k_bk128,          sizeof(spv_q5k_bk128),          3);
    up->q3k_bk128          = mk4(dev, "v39_q3k_bk128",          spv_q3k_bk128,          sizeof(spv_q3k_bk128),          3);
    up->iq3s_pair_bk128_gate   = mk4(dev, "v39_iq3s_pair_bk128_gate",   spv_iq3s_pair_bk128_gate,   sizeof(spv_iq3s_pair_bk128_gate),   4);
    up->iq3s_pair_bk128_up_ip  = mk4(dev, "v39_iq3s_pair_bk128_up_ip",  spv_iq3s_pair_bk128_up_ip,  sizeof(spv_iq3s_pair_bk128_up_ip),  4);
    up->iq3s_pair_bk128_up_sep = mk4(dev, "v39_iq3s_pair_bk128_up_sep", spv_iq3s_pair_bk128_up_sep, sizeof(spv_iq3s_pair_bk128_up_sep), 5);
    up->q3k_j2_bk128           = mk4(dev, "v39_q3k_j2_bk128",           spv_q3k_j2_bk128,           sizeof(spv_q3k_j2_bk128),           3);
    up->q4k_nib_bk128          = mk4(dev, "v39_q4k_nib_bk128",          spv_q4k_nib_bk128,          sizeof(spv_q4k_nib_bk128),          3);
    up->q5k_nib_bk128          = mk4(dev, "v39_q5k_nib_bk128",          spv_q5k_nib_bk128,          sizeof(spv_q5k_nib_bk128),          3);
    up->q4k_qg_64_dirb_pp1     = mk4(dev, "v39_q4k_qg_64_dirb_pp1",     spv_q4k_qg_64_dirb_pp1,     sizeof(spv_q4k_qg_64_dirb_pp1),     5);
    up->q5k_qg_64_dirb_pp1     = mk4(dev, "v39_q5k_qg_64_dirb_pp1",     spv_q5k_qg_64_dirb_pp1,     sizeof(spv_q5k_qg_64_dirb_pp1),     5);
    // V4.0/V4.1
    up->iq3s_512_gate          = mk4(dev, "v40_iq3s_512_gate",          spv_iq3s_64x512_gate,       sizeof(spv_iq3s_64x512_gate),       4);
    up->iq3s_512_up_ip         = mk4(dev, "v40_iq3s_512_up_ip",         spv_iq3s_64x512_up_ip,      sizeof(spv_iq3s_64x512_up_ip),      4);
    up->iq3s_512_up_sep        = mk4(dev, "v40_iq3s_512_up_sep",        spv_iq3s_64x512_up_sep,     sizeof(spv_iq3s_64x512_up_sep),     5);
    up->q3k_512                = mk4(dev, "v40_q3k_512",                spv_q3k_64x512_a32,         sizeof(spv_q3k_64x512_a32),         3);
    up->q4k_512                = mk4(dev, "v40_q4k_512",                spv_q4k_64x512,             sizeof(spv_q4k_64x512),             3);
    up->q5k_512                = mk4(dev, "v40_q5k_512",                spv_q5k_64x512,             sizeof(spv_q5k_64x512),             3);
    up->q4k_g_sig_512          = mk4(dev, "v40_q4k_g_sig_512",          spv_q4k_g_sig_64x512,       sizeof(spv_q4k_g_sig_64x512),       3);
    up->q5k_g_sig_512          = mk4(dev, "v40_q5k_g_sig_512",          spv_q5k_g_sig_64x512,       sizeof(spv_q5k_g_sig_64x512),       3);
    up->q4k_qg_s16             = mk4(dev, "v40_q4k_qg_s16",             spv_q4k_qg_64_dirb_pp1_s16, sizeof(spv_q4k_qg_64_dirb_pp1_s16), 5);
    up->q5k_qg_s16             = mk4(dev, "v40_q5k_qg_s16",             spv_q5k_qg_64_dirb_pp1_s16, sizeof(spv_q5k_qg_64_dirb_pp1_s16), 5);
    up->q8_kv_512              = mk4(dev, "v40_q8_kv_512",              spv_q8_kv_i8_32x512,        sizeof(spv_q8_kv_i8_32x512),        5);
    up->mul_sig16_q8_256       = mk4(dev, "v40_mul_sig16_q8_256",       spv_mul_sig16_q8_256,       sizeof(spv_mul_sig16_q8_256),       3);
    up->mul_sig16_f16          = mk4(dev, "v40_mul_sig16_f16",          spv_mul_sig16_f16,          sizeof(spv_mul_sig16_f16),          3);
    up->mul_sig16_f32          = mk4(dev, "v40_mul_sig16_f32",          spv_mul_sig16_f32,          sizeof(spv_mul_sig16_f32),          3);
    up->rms_add_rms_dual       = mk6(dev, "v40_rms_add_rms_dual",       spv_rms_add_rms_f16_q8_256, sizeof(spv_rms_add_rms_f16_q8_256), 7);
    up->rms_mul_dual           = mk6(dev, "v40_rms_mul_dual",           spv_rms_mul_f16_q8_256,     sizeof(spv_rms_mul_f16_q8_256),     4);
    up->kv_i8_bc64             = mk_pc(dev, "v40_kv_i8_bc64",           spv_kv_q4_to_i8_bc64,       sizeof(spv_kv_q4_to_i8_bc64),       6, sizeof(fa_pc_t));
    up->fa_i8_bc64             = mk_pc(dev, "v40_fa_i8_bc64",           spv_fa_i8_d1_bc64_w256_clor,sizeof(spv_fa_i8_d1_bc64_w256_clor),6, sizeof(fa_pc_t));
    up->kv_i8_bc32             = mk_pc(dev, "v40_kv_i8_bc32",           spv_kv_q4_to_i8_bc32,       sizeof(spv_kv_q4_to_i8_bc32),       6, sizeof(fa_pc_t));
    up->fa_i8_bc32             = mk_pc(dev, "v40_fa_i8_bc32",           spv_fa_i8_d1_bc32_w128_sp8, sizeof(spv_fa_i8_d1_bc32_w128_sp8), 6, sizeof(fa_pc_t));
    up->kv_exk_bc64            = mk_pc(dev, "v41_kv_exk_bc64",          spv_v41_kv_exk_bc64,        sizeof(spv_v41_kv_exk_bc64),        7, sizeof(fa_pc_t));
    up->fa_exk_bc64            = mk_pc(dev, "v41_fa_exk_bc64",          spv_v41_fa_exk_bc64,        sizeof(spv_v41_fa_exk_bc64),        7, sizeof(fa_pc_t));
    up->kv_exk_bc32            = mk_pc(dev, "v41_kv_exk_bc32",          spv_v41_kv_exk_bc32,        sizeof(spv_v41_kv_exk_bc32),        7, sizeof(fa_pc_t));
    up->fa_exk_bc32            = mk_pc(dev, "v41_fa_exk_bc32",          spv_v41_fa_exk_bc32,        sizeof(spv_v41_fa_exk_bc32),        7, sizeof(fa_pc_t));
    up->rms_add_rms_reg256     = mk6(dev, "v41_rms_add_rms_reg256",     spv_v41_rms_add_rms_reg256, sizeof(spv_v41_rms_add_rms_reg256), 6);
    // V4.2 new
    up->q3k_512_bf16           = mk4(dev, "v42_q3k_512_bf16",           spv_v42_q3k_512_bf16,           sizeof(spv_v42_q3k_512_bf16),           3);
    up->q4k_512_bf16           = mk4(dev, "v42_q4k_512_bf16",           spv_v42_q4k_512_bf16,           sizeof(spv_v42_q4k_512_bf16),           3);
    up->q5k_512_bf16           = mk4(dev, "v42_q5k_512_bf16",           spv_v42_q5k_512_bf16,           sizeof(spv_v42_q5k_512_bf16),           3);
    up->rms_bf16_q8_256        = mk6(dev, "v42_rms_bf16_q8_256",        spv_v42_rms_add_rms_bf16_q8_256,sizeof(spv_v42_rms_add_rms_bf16_q8_256),7);
    up->iq3s_gate_q8_64        = mk4(dev, "v42_iq3s_gate_q8_64",        spv_v42_iq3s_512_gate_q8_64,    sizeof(spv_v42_iq3s_512_gate_q8_64),    4);
    up->iq3s_up_q8_64_f16      = mk4(dev, "v42_iq3s_up_q8_64_f16",      spv_v42_iq3s_512_up_q8_64_to_f16,  sizeof(spv_v42_iq3s_512_up_q8_64_to_f16),  5);
    up->iq3s_up_q8_64_q8_64    = mk4(dev, "v42_iq3s_up_q8_64_q8_64",    spv_v42_iq3s_512_up_q8_64_to_q8_64,sizeof(spv_v42_iq3s_512_up_q8_64_to_q8_64),5);
    up->q3k_512_q8_64          = mk4(dev, "v42_q3k_512_q8_64",          spv_v42_q3k_512_q8_64,          sizeof(spv_v42_q3k_512_q8_64),          3);
    up->q4k_512_q8_64          = mk4(dev, "v42_q4k_512_q8_64",          spv_v42_q4k_512_q8_64,          sizeof(spv_v42_q4k_512_q8_64),          3);
    up->fa_exk_q32_bc64        = mk_pc(dev, "v42_fa_exk_q32_bc64",      spv_v42_fa_exk_q32_bc64,        sizeof(spv_v42_fa_exk_q32_bc64),        7, sizeof(fa_pc_t));
    up->fa_exk_q32_mulsig16    = mk_pc(dev, "v42_fa_exk_q32_msig16",    spv_v42_fa_exk_q32_mulsig16_q8_256, sizeof(spv_v42_fa_exk_q32_mulsig16_q8_256), 8, sizeof(fa_pc_t));
    up->fa_exk_q32_fwht64_msig16 = mk_pc(dev, "v42_fa_exk_q32_fwht64_msig16", spv_v42_fa_exk_q32_fwht64_msig16, sizeof(spv_v42_fa_exk_q32_fwht64_msig16), 8, sizeof(fa_pc_t));
    up->fa_exk_mulsig16        = mk_pc(dev, "v42_fa_exk_msig16",        spv_v42_fa_exk_mulsig16_q8_256, sizeof(spv_v42_fa_exk_mulsig16_q8_256), 8, sizeof(fa_pc_t));
    up->q3k_128x512            = mk4(dev, "v42_q3k_128x512",            spv_v42_q3k_128x512,            sizeof(spv_v42_q3k_128x512),            3);
    up->q4k_128x512            = mk4(dev, "v42_q4k_128x512",            spv_v42_q4k_128x512,            sizeof(spv_v42_q4k_128x512),            3);
    up->fwht64_mulsig16        = mk4(dev, "v42_fwht64_msig16",          spv_v42_fwht64_mulsig16_q8_256, sizeof(spv_v42_fwht64_mulsig16_q8_256), 3);
    up->iq3s_gu_32x512         = mk4(dev, "v42_iq3s_gu_32x512",         spv_v42_iq3s_gu_32x512_w512,    sizeof(spv_v42_iq3s_gu_32x512_w512),    5);
    up->q4k_qg_32x512          = mk4(dev, "v42_q4k_qg_32x512",          spv_v42_q4k_qg_32x512_w512,     sizeof(spv_v42_q4k_qg_32x512_w512),     5);
    up->q5k_qg_32x512          = mk4(dev, "v42_q5k_qg_32x512",          spv_v42_q5k_qg_32x512_w512,     sizeof(spv_v42_q5k_qg_32x512_w512),     5);
    up->fa_dec_split_q4        = mk_pc(dev, "v42_fa_dec_split_q4",      spv_v42_fa_dec_split_q4_c8,     sizeof(spv_v42_fa_dec_split_q4_c8),     6, sizeof(fa_pc_t));
    if (f_v44_fa_dec() > 0) {
        up->v44d_fa_dec_fp16_t128 = mk_pc(dev, "v44d_fa_dec_fp16_t128", spv_v44d_fa_dec_fp16_t128, sizeof(spv_v44d_fa_dec_fp16_t128), 6, sizeof(fa_pc_t));
        up->v44d_fa_dec_combine2  = mk_pc(dev, "v44d_fa_dec_combine2",  spv_v44d_fa_dec_combine2,  sizeof(spv_v44d_fa_dec_combine2),  3, sizeof(comb_pc_t));
    }
    if (f_v46_fa_dec() > 0) {
        up->v46_fa_dec_f16c_t128 = mk_pc(dev, "v46_fa_dec_f16c_t128", spv_v46_fa_dec_f16c_t128, sizeof(spv_v46_fa_dec_f16c_t128), 6, sizeof(fa_pc_t));
        up->v46_fa_dec_f32_t128  = mk_pc(dev, "v46_fa_dec_f32_t128",  spv_v46_fa_dec_f32_t128,  sizeof(spv_v46_fa_dec_f32_t128),  6, sizeof(fa_pc_t));
        up->v46_fa_dec_df2_wg64  = mk_pc(dev, "v46_fa_dec_df2_wg64",  spv_v46_fa_dec_df2_wg64,  sizeof(spv_v46_fa_dec_df2_wg64),  6, sizeof(fa_pc_t));
        up->v46_fa_dec_combine2  = mk_pc(dev, "v46_fa_dec_combine2",  spv_v46_fa_dec_combine2,  sizeof(spv_v46_fa_dec_combine2),  3, sizeof(comb_pc_t));
    }
    if (f_v46_dec_gemm() > 0) {
        up->v46_iq3s_gu_swiglu_n7_w16_r2    = mk4(dev, "v46_iq3s_gu_swiglu_n7_w16_r2",    spv_v46_iq3s_gu_swiglu_n7_w16_r2,    sizeof(spv_v46_iq3s_gu_swiglu_n7_w16_r2),    5);
        up->v46_q6k_n7_w32_r4_u32           = mk4(dev, "v46_q6k_n7_w32_r4_u32",           spv_v46_q6k_n7_w32_r4_u32,           sizeof(spv_v46_q6k_n7_w32_r4_u32),           3);
        up->v46_q2k_gu_swiglu_n7_w16_r2_bsy = mk4(dev, "v46_q2k_gu_swiglu_n7_w16_r2_bsy", spv_v46_q2k_gu_swiglu_n7_w16_r2_bsy, sizeof(spv_v46_q2k_gu_swiglu_n7_w16_r2_bsy), 4);
        up->v46_q2k_n7_w32_r4_bsy           = mk4(dev, "v46_q2k_n7_w32_r4_bsy",           spv_v46_q2k_n7_w32_r4_bsy,           sizeof(spv_v46_q2k_n7_w32_r4_bsy),           3);
        up->v46_q2k_n7_w64_r4_bsy           = mk4(dev, "v46_q2k_n7_w64_r4_bsy",           spv_v46_q2k_n7_w64_r4_bsy,           sizeof(spv_v46_q2k_n7_w64_r4_bsy),           3);
        up->v46_q8_kv_n7_w32_r2_u32         = mk4(dev, "v46_q8_kv_n7_w32_r2_u32",         spv_v46_q8_kv_n7_w32_r2_u32,         sizeof(spv_v46_q8_kv_n7_w32_r2_u32),         5);
        up->v46_q4k_sig_n7_w64_r2           = mk4(dev, "v46_q4k_sig_n7_w64_r2",           spv_v46_q4k_sig_n7_w64_r2,           sizeof(spv_v46_q4k_sig_n7_w64_r2),           3);
        up->v46_q5k_sig_n7_w64_r2           = mk4(dev, "v46_q5k_sig_n7_w64_r2",           spv_v46_q5k_sig_n7_w64_r2,           sizeof(spv_v46_q5k_sig_n7_w64_r2),           3);
    }
    if (f_v46_rms_dec() > 0) {
        up->v46_rms_add_rms_n7_q8   = mk6(dev, "v46_rms_add_rms_n7_q8",   spv_v46_rms_add_rms_n7_q8,   sizeof(spv_v46_rms_add_rms_n7_q8),   6);
        up->v46_rms_add_rms_n7_q8ds = mk6(dev, "v46_rms_add_rms_n7_q8ds", spv_v46_rms_add_rms_n7_q8ds, sizeof(spv_v46_rms_add_rms_n7_q8ds), 6);
    }
    if (f_v46_fa_pf() > 0) {
        up->v46_fa_i8_1s_bc128_w512_p8           = mk_pc(dev, "v46_fa_i8_1s_bc128_w512_p8",           spv_v46_fa_i8_1s_bc128_w512_p8,           sizeof(spv_v46_fa_i8_1s_bc128_w512_p8),           6, sizeof(fa_pc_t));
        up->v46_fa_i8_1s_bc128_w512_p8_fwht64_pk = mk_pc(dev, "v46_fa_i8_1s_bc128_w512_p8_fwht64_pk", spv_v46_fa_i8_1s_bc128_w512_p8_fwht64_pk, sizeof(spv_v46_fa_i8_1s_bc128_w512_p8_fwht64_pk), 7, sizeof(fa_pc_t));
        up->v46_fa_i8_1s_bc128_w256_p8_fwht64_pk = mk_pc(dev, "v46_fa_i8_1s_bc128_w256_p8_fwht64_pk", spv_v46_fa_i8_1s_bc128_w256_p8_fwht64_pk, sizeof(spv_v46_fa_i8_1s_bc128_w256_p8_fwht64_pk), 7, sizeof(fa_pc_t));
    }
    if (f_v46_kv_mask() > 0) {
        up->v46_kv_i8_1s_bc128_masked = mk_pc(dev, "v46_kv_i8_1s_bc128_masked", spv_v46_kv_i8_1s_bc128_masked, sizeof(spv_v46_kv_i8_1s_bc128_masked), 6, sizeof(fa_pc_t));
        if (env_i("CODER_B390_PREFILL_ROWS", 0) == 1) {
            up->b390_kv_i8_rows = mk_pc(dev, "b390_kv_i8_rows", spv_b390_kv_i8_rows, sizeof(spv_b390_kv_i8_rows), 7, sizeof(fa_pc_t));
        }
    }
    if (f_v47_fa_dec() > 0) {
        up->v47_fa_dec_vmag_t128        = mk_pc(dev, "v47_fa_dec_vmag_t128",        spv_v47_fa_dec_vmag_t128,        sizeof(spv_v47_fa_dec_vmag_t128),        6, sizeof(fa_pc_t));
        up->v47_fa_dec_vmag_skip16_t128 = mk_pc(dev, "v47_fa_dec_vmag_skip16_t128", spv_v47_fa_dec_vmag_skip16_t128, sizeof(spv_v47_fa_dec_vmag_skip16_t128), 6, sizeof(fa_pc_t));
        up->v47_fa_dec_df2_vmag_wg64    = mk_pc(dev, "v47_fa_dec_df2_vmag_wg64",    spv_v47_fa_dec_df2_vmag_wg64,    sizeof(spv_v47_fa_dec_df2_vmag_wg64),    6, sizeof(fa_pc_t));
    }
    if (f_v48_fa_dec() > 0) {
        up->v48_fa_dec_vmag_t128        = mk_pc(dev, "v48_fa_dec_vmag_t128",        spv_v48_fa_dec_vmag_t128,        sizeof(spv_v48_fa_dec_vmag_t128),        6, sizeof(fa_pc_t));
        up->v48_fa_dec_vmag_skip16_t128 = mk_pc(dev, "v48_fa_dec_vmag_skip16_t128", spv_v48_fa_dec_vmag_skip16_t128, sizeof(spv_v48_fa_dec_vmag_skip16_t128), 6, sizeof(fa_pc_t));
        up->v48_fa_dec_df2_vmag_wg64    = mk_pc(dev, "v48_fa_dec_df2_vmag_wg64",    spv_v48_fa_dec_df2_vmag_wg64,    sizeof(spv_v48_fa_dec_df2_vmag_wg64),    6, sizeof(fa_pc_t));
    }
    if (f_v49_fa_dec() > 0) {
        up->v49_fa_dec_i8qk_t128        = mk_pc(dev, "v49_fa_dec_i8qk_t128",        spv_v49_fa_dec_i8qk_t128,        sizeof(spv_v49_fa_dec_i8qk_t128),        6, sizeof(fa_pc_t));
    }
    if (f_v50_fa_pf2k() > 0) {
        if (f_v51_p1()) {
            up->v50_fa_pf_p1_w256_db = mk_pc(dev, "v51_p1_pa_hkv", spv_v51_fa_pf_p1_w256,
                sizeof(spv_v51_fa_pf_p1_w256), 7, sizeof(fa_pc_t));
        } else {
            up->v50_fa_pf_p1_w256_db           = mk_pc(dev, "v50_fa_pf_p1_w256_db",           spv_v50_fa_pf_p1_w256_db,           sizeof(spv_v50_fa_pf_p1_w256_db),           7, sizeof(fa_pc_t));
        }
        up->v50_fa_pf_p2_w256_db_fwht64_pk = mk_pc(dev, "v50_fa_pf_p2_w256_db_fwht64_pk", spv_v50_fa_pf_p2_w256_db_fwht64_pk, sizeof(spv_v50_fa_pf_p2_w256_db_fwht64_pk), 9, sizeof(fa_pc_t));
    }
    if (f_v50_fa_dec() > 0) {
        up->v50_fa_dec_i8qk_t128           = mk_pc(dev, "v50_fa_dec_i8qk_t128",           spv_v50_fa_dec_i8qk_t128,           sizeof(spv_v50_fa_dec_i8qk_t128),           6, sizeof(fa_pc_t));
        const int slots = env_i("CODER_B390_PARALLEL", 0);
        if ((slots == 2 || slots == 4) && env_i("CODER_B390_PREFILL_ROWS") == 1 &&
            !getenv("CODER_B390_NO_BATCH_ATTN")) {
            up->b390_fa_dec_i8qk_t128 = mk_pc(dev, "b390_fa_dec_i8qk_t128", spv_b390_fa_dec_i8qk_t128,
                                               sizeof(spv_b390_fa_dec_i8qk_t128), 6, sizeof(fa_pc_t));
        }
    }
    if (f_v50_rms_opt() > 0) {
        up->v50_rms_add_rms_pk_fq          = mk6(dev, "v50_rms_add_rms_pk_fq",            spv_v50_rms_add_rms_pk_fq,          sizeof(spv_v50_rms_add_rms_pk_fq),          6);
    }
    if (f_v50_rms_opt() >= 2) {
        up->v50_rms_add_rms_f16x_w128_pk   = mk6(dev, "v50_rms_add_rms_f16x_w128_pk",     spv_v50_rms_add_rms_f16x_w128_pk,   sizeof(spv_v50_rms_add_rms_f16x_w128_pk),   6);
        up->v50_q3k_pk_r4c1_pf2_f16x       = mk4(dev, "v50_q3k_pk_r4c1_pf2_f16x",         spv_v50_q3k_pk_r4c1_pf2_f16x,       sizeof(spv_v50_q3k_pk_r4c1_pf2_f16x),       4);
        up->v50_q4k_pk_r4c1_pf2_f16x       = mk4(dev, "v50_q4k_pk_r4c1_pf2_f16x",         spv_v50_q4k_pk_r4c1_pf2_f16x,       sizeof(spv_v50_q4k_pk_r4c1_pf2_f16x),       4);
        up->v50_q5k_pk_r4c1_pf2_f16x       = mk4(dev, "v50_q5k_pk_r4c1_pf2_f16x",         spv_v50_q5k_pk_r4c1_pf2_f16x,       sizeof(spv_v50_q5k_pk_r4c1_pf2_f16x),       4);
    }
    if (f_v48_serp_pf() > 0) {
        up->v48_iq3s_pk_r4c1_pf2_gate   = mk4(dev, "v48_iq3s_pk_r4c1_pf2_gate",   spv_v48_iq3s_pk_r4c1_pf2_gate,   sizeof(spv_v48_iq3s_pk_r4c1_pf2_gate),   5);
        up->v48_iq3s_pk_r4c1_pf2_up_ip  = mk4(dev, "v48_iq3s_pk_r4c1_pf2_up_ip",  spv_v48_iq3s_pk_r4c1_pf2_up_ip,  sizeof(spv_v48_iq3s_pk_r4c1_pf2_up_ip),  5);
        up->v48_iq3s_pk_r4c1_pf2_up_sep = mk4(dev, "v48_iq3s_pk_r4c1_pf2_up_sep", spv_v48_iq3s_pk_r4c1_pf2_up_sep, sizeof(spv_v48_iq3s_pk_r4c1_pf2_up_sep), 6);
        up->v48_q3k_pk_r4c1_pf2         = mk4(dev, "v48_q3k_pk_r4c1_pf2",         spv_v48_q3k_pk_r4c1_pf2,         sizeof(spv_v48_q3k_pk_r4c1_pf2),         4);
        up->v48_q4k_pk_r4c1_pf2         = mk4(dev, "v48_q4k_pk_r4c1_pf2",         spv_v48_q4k_pk_r4c1_pf2,         sizeof(spv_v48_q4k_pk_r4c1_pf2),         4);
        up->v48_q5k_pk_r4c1_pf2         = mk4(dev, "v48_q5k_pk_r4c1_pf2",         spv_v48_q5k_pk_r4c1_pf2,         sizeof(spv_v48_q5k_pk_r4c1_pf2),         4);
        up->v48_q4k_g_sig_pk_r4c1_pf2   = mk4(dev, "v48_q4k_g_sig_pk_r4c1_pf2",   spv_v48_q4k_g_sig_pk_r4c1_pf2,   sizeof(spv_v48_q4k_g_sig_pk_r4c1_pf2),   4);
        up->v48_q5k_g_sig_pk_r4c1_pf2   = mk4(dev, "v48_q5k_g_sig_pk_r4c1_pf2",   spv_v48_q5k_g_sig_pk_r4c1_pf2,   sizeof(spv_v48_q5k_g_sig_pk_r4c1_pf2),   4);
    }
    if (f_v47_fuse_dec() > 0) {
        up->v47_fa_dec_combine2_fwht64      = mk_pc(dev, "v47_fa_dec_combine2_fwht64",      spv_v47_fa_dec_combine2_fwht64,      sizeof(spv_v47_fa_dec_combine2_fwht64),      3, sizeof(comb_pc_t));
        up->v47_mul_q8ds                    = mk4(dev,   "v47_mul_q8ds",                    spv_v47_mul_q8ds,                    sizeof(spv_v47_mul_q8ds),                    3);
        up->v47_fwht64_set_rows_q4          = mk_pc(dev, "v47_fwht64_set_rows_q4",          spv_v47_fwht64_set_rows_q4,          sizeof(spv_v47_fwht64_set_rows_q4),          3, sizeof(sr_pc_t));
        up->v47_fwht128_set_rows_q4         = mk_pc(dev, "v47_fwht128_set_rows_q4",         spv_v47_fwht128_set_rows_q4,         sizeof(spv_v47_fwht128_set_rows_q4),         3, sizeof(sr_pc_t));
        up->v47_rms_mul_fwht128             = mk_pc(dev, "v47_rms_mul_fwht128",             spv_v47_rms_mul_fwht128,             sizeof(spv_v47_rms_mul_fwht128),             5, sizeof(qk_pc_t));
        up->v47_rms_mul_rope_fwht128        = mk_pc(dev, "v47_rms_mul_rope_fwht128",        spv_v47_rms_mul_rope_fwht128,        sizeof(spv_v47_rms_mul_rope_fwht128),        5, sizeof(qk_pc_t));
        up->v47_rms_mul_fwht128_srq4        = mk_pc(dev, "v47_rms_mul_fwht128_srq4",        spv_v47_rms_mul_fwht128_srq4,        sizeof(spv_v47_rms_mul_fwht128_srq4),        5, sizeof(qk_pc_t));
        up->v47_rms_mul_rope_fwht128_srq4   = mk_pc(dev, "v47_rms_mul_rope_fwht128_srq4",   spv_v47_rms_mul_rope_fwht128_srq4,   sizeof(spv_v47_rms_mul_rope_fwht128_srq4),   5, sizeof(qk_pc_t));
    }
    if (f_v47_dec_gemm() > 0) {
        up->v47_iq3s_gu_swiglu_n7_w32_r2_pref = mk4(dev, "v47_iq3s_gu_swiglu_n7_w32_r2_pref", spv_v47_iq3s_gu_swiglu_n7_w32_r2_pref, sizeof(spv_v47_iq3s_gu_swiglu_n7_w32_r2_pref), 5);
        up->v47_q4k_n7_w64_r4_hoist           = mk4(dev, "v47_q4k_n7_w64_r4_hoist",           spv_v47_q4k_n7_w64_r4_hoist,           sizeof(spv_v47_q4k_n7_w64_r4_hoist),           3);
        up->v47_q4k_n7_w64_r2_hoist           = mk4(dev, "v47_q4k_n7_w64_r2_hoist",           spv_v47_q4k_n7_w64_r2_hoist,           sizeof(spv_v47_q4k_n7_w64_r2_hoist),           3);
        up->v47_q2k_gu_swiglu_n7_w16_r2_hoist = mk4(dev, "v47_q2k_gu_swiglu_n7_w16_r2_hoist", spv_v47_q2k_gu_swiglu_n7_w16_r2_hoist, sizeof(spv_v47_q2k_gu_swiglu_n7_w16_r2_hoist), 4);
    }
    if (f_v47_pf_t1024() > 0) {
        up->v47_q4k_pk_r4c1_pf2_t1024       = mk4(dev, "v47_q4k_pk_r4c1_pf2_t1024",       spv_v47_q4k_pk_r4c1_pf2_t1024,       sizeof(spv_v47_q4k_pk_r4c1_pf2_t1024),       4);
        up->v47_q5k_pk_r4c1_pf2_t1024       = mk4(dev, "v47_q5k_pk_r4c1_pf2_t1024",       spv_v47_q5k_pk_r4c1_pf2_t1024,       sizeof(spv_v47_q5k_pk_r4c1_pf2_t1024),       4);
        up->v47_q4k_g_sig_pk_r4c1_pf2_t1024 = mk4(dev, "v47_q4k_g_sig_pk_r4c1_pf2_t1024", spv_v47_q4k_g_sig_pk_r4c1_pf2_t1024, sizeof(spv_v47_q4k_g_sig_pk_r4c1_pf2_t1024), 4);
        up->v47_q5k_g_sig_pk_r4c1_pf2_t1024 = mk4(dev, "v47_q5k_g_sig_pk_r4c1_pf2_t1024", spv_v47_q5k_g_sig_pk_r4c1_pf2_t1024, sizeof(spv_v47_q5k_g_sig_pk_r4c1_pf2_t1024), 4);
    }
    if (f_v47_fa_pf() > 0) {
        up->v47_fa_i8_1s_bc128_w512_ch32           = mk_pc(dev, "v47_fa_i8_1s_bc128_w512_ch32",           spv_v47_fa_i8_1s_bc128_w512_ch32,           sizeof(spv_v47_fa_i8_1s_bc128_w512_ch32),           6, sizeof(fa_pc_t));
        up->v47_fa_i8_1s_bc128_w512_ch32_fwht64_pk = mk_pc(dev, "v47_fa_i8_1s_bc128_w512_ch32_fwht64_pk", spv_v47_fa_i8_1s_bc128_w512_ch32_fwht64_pk, sizeof(spv_v47_fa_i8_1s_bc128_w512_ch32_fwht64_pk), 7, sizeof(fa_pc_t));
        up->v47_fa_i8_1s_bc128_w256_ch32_fwht64_pk = mk_pc(dev, "v47_fa_i8_1s_bc128_w256_ch32_fwht64_pk", spv_v47_fa_i8_1s_bc128_w256_ch32_fwht64_pk, sizeof(spv_v47_fa_i8_1s_bc128_w256_ch32_fwht64_pk), 7, sizeof(fa_pc_t));
    }
    if (f_v47_down_sk() >= 2) {
        up->v47_q3k_pk_r4c1_pf2_sk = mk_pc(dev, "v47_q3k_pk_r4c1_pf2_sk", spv_v47_q3k_pk_r4c1_pf2_sk, sizeof(spv_v47_q3k_pk_r4c1_pf2_sk), 4, sizeof(sk_pc_t));
        up->v47_q4k_pk_r4c1_pf2_sk = mk_pc(dev, "v47_q4k_pk_r4c1_pf2_sk", spv_v47_q4k_pk_r4c1_pf2_sk, sizeof(spv_v47_q4k_pk_r4c1_pf2_sk), 4, sizeof(sk_pc_t));
    }
    if (f_v47_cap7() > 0) {
        up->v47_iq3s_gu_swiglu_n8_w16_r2_pref = mk4(dev, "v47_iq3s_gu_swiglu_n8_w16_r2_pref", spv_v47_iq3s_gu_swiglu_n8_w16_r2_pref, sizeof(spv_v47_iq3s_gu_swiglu_n8_w16_r2_pref), 5);
        up->v47_q4k_sig_n8_w64_r2             = mk4(dev, "v47_q4k_sig_n8_w64_r2",             spv_v47_q4k_sig_n8_w64_r2,             sizeof(spv_v47_q4k_sig_n8_w64_r2),             3);
        up->v47_q5k_sig_n8_w64_r2             = mk4(dev, "v47_q5k_sig_n8_w64_r2",             spv_v47_q5k_sig_n8_w64_r2,             sizeof(spv_v47_q5k_sig_n8_w64_r2),             3);
        up->v47_q2k_gu_swiglu_n8_w16_r2       = mk4(dev, "v47_q2k_gu_swiglu_n8_w16_r2",       spv_v47_q2k_gu_swiglu_n8_w16_r2,       sizeof(spv_v47_q2k_gu_swiglu_n8_w16_r2),       4);
        up->v47_rms_add_rms_n8_q8             = mk6(dev, "v47_rms_add_rms_n8_q8",             spv_v47_rms_add_rms_n8_q8,             sizeof(spv_v47_rms_add_rms_n8_q8),             6);
        up->v47_rms_add_rms_n8_q8ds           = mk6(dev, "v47_rms_add_rms_n8_q8ds",           spv_v47_rms_add_rms_n8_q8ds,           sizeof(spv_v47_rms_add_rms_n8_q8ds),           6);
        up->dec8.iq3s   = nullptr;
        up->dec8.q3k    = mk4(dev, "v47_q3k_n8_w64_r2",       spv_v47_q3k_n8_w64_r2,       sizeof(spv_v47_q3k_n8_w64_r2),       3);
        up->dec8.q4k_r2 = mk4(dev, "v47_q4k_n8_w64_r2",       spv_v47_q4k_n8_w64_r2,       sizeof(spv_v47_q4k_n8_w64_r2),       3);
        up->dec8.q4k_r4 = mk4(dev, "v47_q4k_n8_w64_r4",       spv_v47_q4k_n8_w64_r4,       sizeof(spv_v47_q4k_n8_w64_r4),       3);
        up->dec8.q5k_r2 = mk4(dev, "v47_q5k_n8_w64_r2",       spv_v47_q5k_n8_w64_r2,       sizeof(spv_v47_q5k_n8_w64_r2),       3);
        up->dec8.q6k    = mk4(dev, "v47_q6k_n8_w32_r2_u32",   spv_v47_q6k_n8_w32_r2_u32,   sizeof(spv_v47_q6k_n8_w32_r2_u32),   3);
        up->dec8.q2k_32 = mk4(dev, "v47_q2k_n8_w32_r4",       spv_v47_q2k_n8_w32_r4,       sizeof(spv_v47_q2k_n8_w32_r4),       3);
        up->dec8.q2k_64 = mk4(dev, "v47_q2k_n8_w64_r2",       spv_v47_q2k_n8_w64_r2,       sizeof(spv_v47_q2k_n8_w64_r2),       3);
        up->dec8.q8_kv  = mk4(dev, "v47_q8_kv_n8_w32_r2_u32", spv_v47_q8_kv_n8_w32_r2_u32, sizeof(spv_v47_q8_kv_n8_w32_r2_u32), 5);
    }
    up->fa_dec_combine         = mk_pc(dev, "v42_fa_dec_combine",       spv_v42_fa_dec_combine,         sizeof(spv_v42_fa_dec_combine),         3, sizeof(comb_pc_t));
    // Decode sets
    if (f_v44_iq_dec7() > 0) {
        up->v44_iq3s_v7_w64 = mk4(dev, "v44_iq3s_v7_w64", spv_v44_iq3s_dp4av_7_w64, sizeof(spv_v44_iq3s_dp4av_7_w64), 4);
        up->dec7.iq3s = up->v44_iq3s_v7_w64;
    } else {
        up->dec7.iq3s = mk4(dev, "v41_iq3s_n7_w16_r4", spv_v41_iq3s_n7_w16_r4, sizeof(spv_v41_iq3s_n7_w16_r4), 4);
    }
    up->dec7.q3k    = mk4(dev, "v41_q3k_n7_w128_r4",  spv_v41_q3k_n7_w128_r4,  sizeof(spv_v41_q3k_n7_w128_r4),  3);
    up->dec7.q4k_r2 = mk4(dev, "v40_q4k_w64_r2",      spv_q4k_n7_w64_r2,       sizeof(spv_q4k_n7_w64_r2),       3);
    up->dec7.q4k_r4 = mk4(dev, "v40_q4k_w64_r4",      spv_q4k_n7_w64_r4,       sizeof(spv_q4k_n7_w64_r4),       3);
    up->dec7.q5k_r2 = mk4(dev, "v40_q5k_w64_r2",      spv_q5k_n7_w64_r2,       sizeof(spv_q5k_n7_w64_r2),       3);
    up->dec7.q6k    = mk4(dev, "v40_q6k_w32_r4",      spv_q6k_n7_w32_r4,       sizeof(spv_q6k_n7_w32_r4),       3);
    up->dec7.q2k_32 = mk4(dev, "v40_q2k_w32_r4",      spv_q2k_u32_n7_w32_r4,   sizeof(spv_q2k_u32_n7_w32_r4),   3);
    up->dec7.q2k_64 = mk4(dev, "v40_q2k_w64_r4",      spv_q2k_u32_n7_w64_r4,   sizeof(spv_q2k_u32_n7_w64_r4),   3);
    up->dec7.q8_kv  = mk4(dev, "v41_q8_kv_n7_w16",    spv_v41_q8_kv_n7_w16,    sizeof(spv_v41_q8_kv_n7_w16),    5);
    if (f_v46_dec_gemm() > 0) {
        up->dec7.q6k    = up->v46_q6k_n7_w32_r4_u32;
        up->dec7.q2k_32 = up->v46_q2k_n7_w32_r4_bsy;
        up->dec7.q2k_64 = up->v46_q2k_n7_w64_r4_bsy;
        up->dec7.q8_kv  = up->v46_q8_kv_n7_w32_r2_u32;
    }
    if (f_v47_dec_gemm() > 0) {
        up->dec7.q4k_r4 = up->v47_q4k_n7_w64_r4_hoist;
    }
    auto fill_dec = [&](dec_set_t &ds, const char *tag,
                        const uint32_t *si, size_t bi, const uint32_t *s3, size_t b3,
                        const uint32_t *s42, size_t b42, const uint32_t *s44, size_t b44,
                        const uint32_t *s5, size_t b5, const uint32_t *s6, size_t b6,
                        const uint32_t *s23, size_t b23, const uint32_t *s26, size_t b26,
                        const uint32_t *skv, size_t bkv) {
        std::string t(tag);
        ds.iq3s   = mk4(dev, ("v42_iq3s_"   + t).c_str(), si,  bi,  4);
        ds.q3k    = mk4(dev, ("v42_q3k_"    + t).c_str(), s3,  b3,  3);
        ds.q4k_r2 = mk4(dev, ("v42_q4k_r2_" + t).c_str(), s42, b42, 3);
        ds.q4k_r4 = mk4(dev, ("v42_q4k_r4_" + t).c_str(), s44, b44, 3);
        ds.q5k_r2 = mk4(dev, ("v42_q5k_r2_" + t).c_str(), s5,  b5,  3);
        ds.q6k    = mk4(dev, ("v42_q6k_"    + t).c_str(), s6,  b6,  3);
        ds.q2k_32 = mk4(dev, ("v42_q2k_32_" + t).c_str(), s23, b23, 3);
        ds.q2k_64 = mk4(dev, ("v42_q2k_64_" + t).c_str(), s26, b26, 3);
        ds.q8_kv  = mk4(dev, ("v42_q8_kv_"  + t).c_str(), skv, bkv, 5);
    };
#define FILL_N(DST, N) fill_dec(DST, "n"#N, \
    spv_v42_iq3s_n##N##_w16_r4, sizeof(spv_v42_iq3s_n##N##_w16_r4), \
    spv_v42_q3k_n##N##_w128_r4, sizeof(spv_v42_q3k_n##N##_w128_r4), \
    spv_v42_q4k_n##N##_w64_r2,  sizeof(spv_v42_q4k_n##N##_w64_r2),  \
    spv_v42_q4k_n##N##_w64_r4,  sizeof(spv_v42_q4k_n##N##_w64_r4),  \
    spv_v42_q5k_n##N##_w64_r2,  sizeof(spv_v42_q5k_n##N##_w64_r2),  \
    spv_v42_q6k_n##N##_w32_r4,  sizeof(spv_v42_q6k_n##N##_w32_r4),  \
    spv_v42_q2k_n##N##_w32_r4,  sizeof(spv_v42_q2k_n##N##_w32_r4),  \
    spv_v42_q2k_n##N##_w64_r4,  sizeof(spv_v42_q2k_n##N##_w64_r4),  \
    spv_v42_q8_kv_n##N##_w16,   sizeof(spv_v42_q8_kv_n##N##_w16))
    FILL_N(up->dec5, 5);
    FILL_N(up->dec11, 11);
    FILL_N(up->dec16, 16);
#undef FILL_N
    // V4.3 PACKED_B + r4c1 + FA BC128/SCHR/POLY2/1S (lazy by env flags to keep compile RAM & startup minimal!)
    const int pkb = f_v43_pack_b(), r4b = f_v43_r4c1(), vfa = f_v43_fa_mode(), pf2m = f_v43_pf2_mask(), iqpf = f_v43_iq_pf(), iqt = f_v43_iq_t1024();
    if (pkb != 0) {
        up->v43_pack_b = mk4(dev, "v43_pack_b", spv_v43_pack_b, sizeof(spv_v43_pack_b), 2);
        if (pkb & 1) {
            if (r4b & 1) {
                if (pf2m & 1) {
                    up->v43_iq3s_pk_r4c1_gate   = mk4(dev, "v43c_iq3s_pk_r4c1_pf2_gate",   spv_v43c_iq3s_pk_r4c1_pf2_gate,   sizeof(spv_v43c_iq3s_pk_r4c1_pf2_gate),   5);
                    up->v43_iq3s_pk_r4c1_up_ip  = mk4(dev, "v43c_iq3s_pk_r4c1_pf2_up_ip",  spv_v43c_iq3s_pk_r4c1_pf2_up_ip,  sizeof(spv_v43c_iq3s_pk_r4c1_pf2_up_ip),  5);
                    up->v43_iq3s_pk_r4c1_up_sep = mk4(dev, "v43c_iq3s_pk_r4c1_pf2_up_sep", spv_v43c_iq3s_pk_r4c1_pf2_up_sep, sizeof(spv_v43c_iq3s_pk_r4c1_pf2_up_sep), 6);
                } else {
                    up->v43_iq3s_pk_r4c1_gate   = mk4(dev, "v43_iq3s_pk_r4c1_gate",   spv_v43_iq3s_pk_r4c1_gate,   sizeof(spv_v43_iq3s_pk_r4c1_gate),   5);
                    up->v43_iq3s_pk_r4c1_up_ip  = mk4(dev, "v43_iq3s_pk_r4c1_up_ip",  spv_v43_iq3s_pk_r4c1_up_ip,  sizeof(spv_v43_iq3s_pk_r4c1_up_ip),  5);
                    up->v43_iq3s_pk_r4c1_up_sep = mk4(dev, "v43_iq3s_pk_r4c1_up_sep", spv_v43_iq3s_pk_r4c1_up_sep, sizeof(spv_v43_iq3s_pk_r4c1_up_sep), 6);
                }
            } else {
                if (iqt > 0) {
                    up->v43_iq3s_pk_r2c2_gate   = mk4(dev, "v43c_iq3s_pk_r2c2_t1024_gate",   spv_v43c_iq3s_pk_r2c2_t1024_gate,   sizeof(spv_v43c_iq3s_pk_r2c2_t1024_gate),   5);
                    up->v43_iq3s_pk_r2c2_up_ip  = mk4(dev, "v43c_iq3s_pk_r2c2_t1024_up_ip",  spv_v43c_iq3s_pk_r2c2_t1024_up_ip,  sizeof(spv_v43c_iq3s_pk_r2c2_t1024_up_ip),  5);
                    up->v43_iq3s_pk_r2c2_up_sep = mk4(dev, "v43c_iq3s_pk_r2c2_t1024_up_sep", spv_v43c_iq3s_pk_r2c2_t1024_up_sep, sizeof(spv_v43c_iq3s_pk_r2c2_t1024_up_sep), 6);
                } else if (iqpf == 2 || (pf2m & 1)) {
                    up->v43_iq3s_pk_r2c2_gate   = mk4(dev, "v43c_iq3s_pk_r2c2_pf2_gate",   spv_v43c_iq3s_pk_r2c2_pf2_gate,   sizeof(spv_v43c_iq3s_pk_r2c2_pf2_gate),   5);
                    up->v43_iq3s_pk_r2c2_up_ip  = mk4(dev, "v43c_iq3s_pk_r2c2_pf2_up_ip",  spv_v43c_iq3s_pk_r2c2_pf2_up_ip,  sizeof(spv_v43c_iq3s_pk_r2c2_pf2_up_ip),  5);
                    up->v43_iq3s_pk_r2c2_up_sep = mk4(dev, "v43c_iq3s_pk_r2c2_pf2_up_sep", spv_v43c_iq3s_pk_r2c2_pf2_up_sep, sizeof(spv_v43c_iq3s_pk_r2c2_pf2_up_sep), 6);
                } else if (iqpf == 1) {
                    up->v43_iq3s_pk_r2c2_gate   = mk4(dev, "v43c_iq3s_pk_r2c2_pf1_gate",   spv_v43c_iq3s_pk_r2c2_pf1_gate,   sizeof(spv_v43c_iq3s_pk_r2c2_pf1_gate),   5);
                    up->v43_iq3s_pk_r2c2_up_ip  = mk4(dev, "v43c_iq3s_pk_r2c2_pf1_up_ip",  spv_v43c_iq3s_pk_r2c2_pf1_up_ip,  sizeof(spv_v43c_iq3s_pk_r2c2_pf1_up_ip),  5);
                    up->v43_iq3s_pk_r2c2_up_sep = mk4(dev, "v43c_iq3s_pk_r2c2_pf1_up_sep", spv_v43c_iq3s_pk_r2c2_pf1_up_sep, sizeof(spv_v43c_iq3s_pk_r2c2_pf1_up_sep), 6);
                } else {
                    up->v43_iq3s_pk_r2c2_gate   = mk4(dev, "v43_iq3s_pk_r2c2_gate",   spv_v43_iq3s_pk_r2c2_gate,   sizeof(spv_v43_iq3s_pk_r2c2_gate),   5);
                    up->v43_iq3s_pk_r2c2_up_ip  = mk4(dev, "v43_iq3s_pk_r2c2_up_ip",  spv_v43_iq3s_pk_r2c2_up_ip,  sizeof(spv_v43_iq3s_pk_r2c2_up_ip),  5);
                    up->v43_iq3s_pk_r2c2_up_sep = mk4(dev, "v43_iq3s_pk_r2c2_up_sep", spv_v43_iq3s_pk_r2c2_up_sep, sizeof(spv_v43_iq3s_pk_r2c2_up_sep), 6);
                }
            }
        }
        if (pkb & 2) {
            if (r4b & 2) {
                up->v43_q3k_pk_r4c1      = mk4(dev, "v43_q3k_pk_r4c1",      spv_v43_q3k_pk_r4c1,      sizeof(spv_v43_q3k_pk_r4c1),      4);
                if (pf2m & 2) up->v43c_q3k_pk_r4c1_pf2 = mk4(dev, "v43c_q3k_pk_r4c1_pf2", spv_v43c_q3k_pk_r4c1_pf2, sizeof(spv_v43c_q3k_pk_r4c1_pf2), 4);
            } else {
                up->v43_q3k_pk_r2c2      = mk4(dev, "v43_q3k_pk_r2c2",      spv_v43_q3k_pk_r2c2,      sizeof(spv_v43_q3k_pk_r2c2),      4);
                if (pf2m & 2) up->v43c_q3k_pk_r2c2_pf2 = mk4(dev, "v43c_q3k_pk_r2c2_pf2", spv_v43c_q3k_pk_r2c2_pf2, sizeof(spv_v43c_q3k_pk_r2c2_pf2), 4);
            }
        }
        if (pkb & (4 | 16)) {
            if (r4b & (4 | 16)) {
                up->v43_q4k_pk_r4c1 = mk4(dev, "v43_q4k_pk_r4c1", spv_v43_q4k_pk_r4c1, sizeof(spv_v43_q4k_pk_r4c1), 4);
                up->v43_q5k_pk_r4c1 = mk4(dev, "v43_q5k_pk_r4c1", spv_v43_q5k_pk_r4c1, sizeof(spv_v43_q5k_pk_r4c1), 4);
                if (pf2m & (4 | 16)) {
                    up->v43c_q4k_pk_r4c1_pf2 = mk4(dev, "v43c_q4k_pk_r4c1_pf2", spv_v43c_q4k_pk_r4c1_pf2, sizeof(spv_v43c_q4k_pk_r4c1_pf2), 4);
                    up->v43c_q5k_pk_r4c1_pf2 = mk4(dev, "v43c_q5k_pk_r4c1_pf2", spv_v43c_q5k_pk_r4c1_pf2, sizeof(spv_v43c_q5k_pk_r4c1_pf2), 4);
                }
            }
            if ((pkb & (4 | 16)) & ~(r4b & (4 | 16))) {
                up->v43_q4k_pk_r2c2 = mk4(dev, "v43_q4k_pk_r2c2", spv_v43_q4k_pk_r2c2, sizeof(spv_v43_q4k_pk_r2c2), 4);
                up->v43_q5k_pk_r2c2 = mk4(dev, "v43_q5k_pk_r2c2", spv_v43_q5k_pk_r2c2, sizeof(spv_v43_q5k_pk_r2c2), 4);
                if (pf2m & (4 | 16)) {
                    up->v43c_q4k_pk_r2c2_pf2 = mk4(dev, "v43c_q4k_pk_r2c2_pf2", spv_v43c_q4k_pk_r2c2_pf2, sizeof(spv_v43c_q4k_pk_r2c2_pf2), 4);
                    up->v43c_q5k_pk_r2c2_pf2 = mk4(dev, "v43c_q5k_pk_r2c2_pf2", spv_v43c_q5k_pk_r2c2_pf2, sizeof(spv_v43c_q5k_pk_r2c2_pf2), 4);
                }
            }
        }
        if (pkb & 8) {
            if (r4b & 8) {
                if (!up->v43_q4k_pk_r4c1) up->v43_q4k_pk_r4c1 = mk4(dev, "v43_q4k_pk_r4c1", spv_v43_q4k_pk_r4c1, sizeof(spv_v43_q4k_pk_r4c1), 4);
                if (!up->v43_q5k_pk_r4c1) up->v43_q5k_pk_r4c1 = mk4(dev, "v43_q5k_pk_r4c1", spv_v43_q5k_pk_r4c1, sizeof(spv_v43_q5k_pk_r4c1), 4);
                up->v43_q4k_g_sig_pk_r4c1 = mk4(dev, "v43_q4k_g_sig_pk_r4c1", spv_v43_q4k_g_sig_pk_r4c1, sizeof(spv_v43_q4k_g_sig_pk_r4c1), 4);
                up->v43_q5k_g_sig_pk_r4c1 = mk4(dev, "v43_q5k_g_sig_pk_r4c1", spv_v43_q5k_g_sig_pk_r4c1, sizeof(spv_v43_q5k_g_sig_pk_r4c1), 4);
                if (pf2m & 8) {
                    if (!up->v43c_q4k_pk_r4c1_pf2) up->v43c_q4k_pk_r4c1_pf2 = mk4(dev, "v43c_q4k_pk_r4c1_pf2", spv_v43c_q4k_pk_r4c1_pf2, sizeof(spv_v43c_q4k_pk_r4c1_pf2), 4);
                    if (!up->v43c_q5k_pk_r4c1_pf2) up->v43c_q5k_pk_r4c1_pf2 = mk4(dev, "v43c_q5k_pk_r4c1_pf2", spv_v43c_q5k_pk_r4c1_pf2, sizeof(spv_v43c_q5k_pk_r4c1_pf2), 4);
                    up->v43c_q4k_g_sig_pk_r4c1_pf2 = mk4(dev, "v43c_q4k_g_sig_pk_r4c1_pf2", spv_v43c_q4k_g_sig_pk_r4c1_pf2, sizeof(spv_v43c_q4k_g_sig_pk_r4c1_pf2), 4);
                    up->v43c_q5k_g_sig_pk_r4c1_pf2 = mk4(dev, "v43c_q5k_g_sig_pk_r4c1_pf2", spv_v43c_q5k_g_sig_pk_r4c1_pf2, sizeof(spv_v43c_q5k_g_sig_pk_r4c1_pf2), 4);
                }
            } else {
                if (!up->v43_q4k_pk_r2c2) up->v43_q4k_pk_r2c2 = mk4(dev, "v43_q4k_pk_r2c2", spv_v43_q4k_pk_r2c2, sizeof(spv_v43_q4k_pk_r2c2), 4);
                if (!up->v43_q5k_pk_r2c2) up->v43_q5k_pk_r2c2 = mk4(dev, "v43_q5k_pk_r2c2", spv_v43_q5k_pk_r2c2, sizeof(spv_v43_q5k_pk_r2c2), 4);
                up->v43_q4k_g_sig_pk_r2c2 = mk4(dev, "v43_q4k_g_sig_pk_r2c2", spv_v43_q4k_g_sig_pk_r2c2, sizeof(spv_v43_q4k_g_sig_pk_r2c2), 4);
                up->v43_q5k_g_sig_pk_r2c2 = mk4(dev, "v43_q5k_g_sig_pk_r2c2", spv_v43_q5k_g_sig_pk_r2c2, sizeof(spv_v43_q5k_g_sig_pk_r2c2), 4);
                if (pf2m & 8) {
                    if (!up->v43c_q4k_pk_r2c2_pf2) up->v43c_q4k_pk_r2c2_pf2 = mk4(dev, "v43c_q4k_pk_r2c2_pf2", spv_v43c_q4k_pk_r2c2_pf2, sizeof(spv_v43c_q4k_pk_r2c2_pf2), 4);
                    if (!up->v43c_q5k_pk_r2c2_pf2) up->v43c_q5k_pk_r2c2_pf2 = mk4(dev, "v43c_q5k_pk_r2c2_pf2", spv_v43c_q5k_pk_r2c2_pf2, sizeof(spv_v43c_q5k_pk_r2c2_pf2), 4);
                    up->v43c_q4k_g_sig_pk_r2c2_pf2 = mk4(dev, "v43c_q4k_g_sig_pk_r2c2_pf2", spv_v43c_q4k_g_sig_pk_r2c2_pf2, sizeof(spv_v43c_q4k_g_sig_pk_r2c2_pf2), 4);
                    up->v43c_q5k_g_sig_pk_r2c2_pf2 = mk4(dev, "v43c_q5k_g_sig_pk_r2c2_pf2", spv_v43c_q5k_g_sig_pk_r2c2_pf2, sizeof(spv_v43c_q5k_g_sig_pk_r2c2_pf2), 4);
                }
            }
        }
    }
    if (vfa == 1)      up->v43_fa_exk_bc64_schr     = mk_pc(dev, "v43_fa_exk_bc64_schr",     spv_v43_fa_exk_bc64_schr,     sizeof(spv_v43_fa_exk_bc64_schr),     7, sizeof(fa_pc_t));
    else if (vfa == 2) up->v43_fa_exk_bc64_poly2    = mk_pc(dev, "v43_fa_exk_bc64_poly2",    spv_v43_fa_exk_bc64_poly2,    sizeof(spv_v43_fa_exk_bc64_poly2),    7, sizeof(fa_pc_t));
    else if (vfa >= 3 && vfa <= 5) {
        up->v43_kv_exk_bc128 = mk_pc(dev, "v43_kv_exk_bc128", spv_v43_kv_exk_bc128, sizeof(spv_v43_kv_exk_bc128), 7, sizeof(fa_pc_t));
        if (vfa == 3)      up->v43_fa_exk_bc128_exp   = mk_pc(dev, "v43_fa_exk_bc128_exp",   spv_v43_fa_exk_bc128_exp,   sizeof(spv_v43_fa_exk_bc128_exp),   7, sizeof(fa_pc_t));
        else if (vfa == 4) up->v43_fa_exk_bc128_schr  = mk_pc(dev, "v43_fa_exk_bc128_schr",  spv_v43_fa_exk_bc128_schr,  sizeof(spv_v43_fa_exk_bc128_schr),  7, sizeof(fa_pc_t));
        else               up->v43_fa_exk_bc128_poly2 = mk_pc(dev, "v43_fa_exk_bc128_poly2", spv_v43_fa_exk_bc128_poly2, sizeof(spv_v43_fa_exk_bc128_poly2), 7, sizeof(fa_pc_t));
    } else if (vfa >= 6 && vfa <= 8) {
        up->v43_kv_i8_bc128 = mk_pc(dev, "v43_kv_i8_bc128", spv_v43_kv_i8_bc128, sizeof(spv_v43_kv_i8_bc128), 6, sizeof(fa_pc_t));
        if (vfa == 6)      up->v43_fa_i8_bc128_exp   = mk_pc(dev, "v43_fa_i8_bc128_exp",   spv_v43_fa_i8_bc128_exp,   sizeof(spv_v43_fa_i8_bc128_exp),   6, sizeof(fa_pc_t));
        else if (vfa == 7) up->v43_fa_i8_bc128_schr  = mk_pc(dev, "v43_fa_i8_bc128_schr",  spv_v43_fa_i8_bc128_schr,  sizeof(spv_v43_fa_i8_bc128_schr),  6, sizeof(fa_pc_t));
        else               up->v43_fa_i8_bc128_poly2 = mk_pc(dev, "v43_fa_i8_bc128_poly2", spv_v43_fa_i8_bc128_poly2, sizeof(spv_v43_fa_i8_bc128_poly2), 6, sizeof(fa_pc_t));
    } else if (vfa >= 9 && vfa <= 11) {
        up->v43_kv_i8_1s_bc128 = mk_pc(dev, "v43_kv_i8_1s_bc128", spv_v43_kv_i8_1s_bc128, sizeof(spv_v43_kv_i8_1s_bc128), 6, sizeof(fa_pc_t));
        if (vfa == 9)       up->v43_fa_i8_1s_bc128_exp   = mk_pc(dev, "v43_fa_i8_1s_bc128_exp",   spv_v43_fa_i8_1s_bc128_exp,   sizeof(spv_v43_fa_i8_1s_bc128_exp),   6, sizeof(fa_pc_t));
        else if (vfa == 10) up->v43_fa_i8_1s_bc128_schr  = mk_pc(dev, "v43_fa_i8_1s_bc128_schr",  spv_v43_fa_i8_1s_bc128_schr,  sizeof(spv_v43_fa_i8_1s_bc128_schr),  6, sizeof(fa_pc_t));
        else                up->v43_fa_i8_1s_bc128_poly2 = mk_pc(dev, "v43_fa_i8_1s_bc128_poly2", spv_v43_fa_i8_1s_bc128_poly2, sizeof(spv_v43_fa_i8_1s_bc128_poly2), 6, sizeof(fa_pc_t));
    } else if (vfa == 12 || vfa == 13) {
        up->v43_kv_i8_1s_bc128 = mk_pc(dev, "v43_kv_i8_1s_bc128", spv_v43_kv_i8_1s_bc128, sizeof(spv_v43_kv_i8_1s_bc128), 6, sizeof(fa_pc_t));
        up->v43c_fa_i8_1s_bc128_w512_alias = mk_pc(dev, "v43c_fa_i8_1s_bc128_w512_alias", spv_v43c_fa_i8_1s_bc128_w512_alias, sizeof(spv_v43c_fa_i8_1s_bc128_w512_alias), 6, sizeof(fa_pc_t));
        if (vfa == 13) up->v43c_fa_i8_1s_bc128_w512_alias_fwht64_pk = mk_pc(dev, "v43c_fa_i8_1s_bc128_w512_alias_fwht64_pk", spv_v43c_fa_i8_1s_bc128_w512_alias_fwht64_pk, sizeof(spv_v43c_fa_i8_1s_bc128_w512_alias_fwht64_pk), 7, sizeof(fa_pc_t));
    } else if (vfa == 14 || vfa == 15) {
        up->v43_kv_i8_bc128 = mk_pc(dev, "v43_kv_i8_bc128", spv_v43_kv_i8_bc128, sizeof(spv_v43_kv_i8_bc128), 6, sizeof(fa_pc_t));
        up->v43c_fa_i8_bc128_w512_alias = mk_pc(dev, "v43c_fa_i8_bc128_w512_alias", spv_v43c_fa_i8_bc128_w512_alias, sizeof(spv_v43c_fa_i8_bc128_w512_alias), 6, sizeof(fa_pc_t));
        if (vfa == 15) up->v43c_fa_i8_bc128_w512_alias_fwht64_pk = mk_pc(dev, "v43c_fa_i8_bc128_w512_alias_fwht64_pk", spv_v43c_fa_i8_bc128_w512_alias_fwht64_pk, sizeof(spv_v43c_fa_i8_bc128_w512_alias_fwht64_pk), 7, sizeof(fa_pc_t));
    } else if (vfa == 16) {
        up->v43_kv_i8_1s_bc128 = mk_pc(dev, "v43_kv_i8_1s_bc128", spv_v43_kv_i8_1s_bc128, sizeof(spv_v43_kv_i8_1s_bc128), 6, sizeof(fa_pc_t));
        up->v43_fa_i8_1s_bc128_exp = mk_pc(dev, "v43_fa_i8_1s_bc128_exp", spv_v43_fa_i8_1s_bc128_exp, sizeof(spv_v43_fa_i8_1s_bc128_exp), 6, sizeof(fa_pc_t));
        up->v43c_fa_i8_1s_bc128_w512_alias = mk_pc(dev, "v43c_fa_i8_1s_bc128_w512_alias", spv_v43c_fa_i8_1s_bc128_w512_alias, sizeof(spv_v43c_fa_i8_1s_bc128_w512_alias), 6, sizeof(fa_pc_t));
        up->v43c_fa_i8_1s_bc128_w512_alias_fwht64_pk = mk_pc(dev, "v43c_fa_i8_1s_bc128_w512_alias_fwht64_pk", spv_v43c_fa_i8_1s_bc128_w512_alias_fwht64_pk, sizeof(spv_v43c_fa_i8_1s_bc128_w512_alias_fwht64_pk), 7, sizeof(fa_pc_t));
        up->v43d_fa_i8_1s_bc128_w256_fwht64_pk = mk_pc(dev, "v43d_fa_i8_1s_bc128_w256_fwht64_pk", spv_v43d_fa_i8_1s_bc128_w256_fwht64_pk, sizeof(spv_v43d_fa_i8_1s_bc128_w256_fwht64_pk), 7, sizeof(fa_pc_t));
        if (f_v44_fa_skip() == 1) {
            up->v44_fa_w512_sk85 = mk_pc(dev, "v44_fa_w512_sk85", spv_v44_fa_i8_1s_bc128_w512_alias_fwht64_pk_sk85, sizeof(spv_v44_fa_i8_1s_bc128_w512_alias_fwht64_pk_sk85), 7, sizeof(fa_pc_t));
            up->v44_fa_w256_sk85 = mk_pc(dev, "v44_fa_w256_sk85", spv_v44_fa_i8_1s_bc128_w256_alias_fwht64_pk_sk85, sizeof(spv_v44_fa_i8_1s_bc128_w256_alias_fwht64_pk_sk85), 7, sizeof(fa_pc_t));
        } else if (f_v44_fa_skip() == 2) {
            up->v44_fa_w512_sk100 = mk_pc(dev, "v44_fa_w512_sk100", spv_v44_fa_i8_1s_bc128_w512_alias_fwht64_pk_sk100, sizeof(spv_v44_fa_i8_1s_bc128_w512_alias_fwht64_pk_sk100), 7, sizeof(fa_pc_t));
            up->v44_fa_w256_sk100 = mk_pc(dev, "v44_fa_w256_sk100", spv_v44_fa_i8_1s_bc128_w256_alias_fwht64_pk_sk100, sizeof(spv_v44_fa_i8_1s_bc128_w256_alias_fwht64_pk_sk100), 7, sizeof(fa_pc_t));
        } else if (f_v44_fa_skip() == 3) {
            up->v44b_fa_w512_hkvout = mk_pc(dev, "v44b_fa_w512_hkvout", spv_v44b_fa_w512_hkvout, sizeof(spv_v44b_fa_w512_hkvout), 7, sizeof(fa_pc_t));
        } else if (f_v44_fa_skip() == 4) {
            up->v44b_fa_w512_sgskip85 = mk_pc(dev, "v44b_fa_w512_sgskip85", spv_v44b_fa_w512_sgskip85, sizeof(spv_v44b_fa_w512_sgskip85), 7, sizeof(fa_pc_t));
        } else if (f_v44_fa_skip() >= 5) {
            up->v44b_fa_w512_sgskip100 = mk_pc(dev, "v44b_fa_w512_sgskip100", spv_v44b_fa_w512_sgskip100, sizeof(spv_v44b_fa_w512_sgskip100), 7, sizeof(fa_pc_t));
        }
    }
    const int gu256 = f_v43_iq_gu256();
    if (gu256 == 1)      up->v43d_iq3s_gu256_pk_b256 = mk4(dev, "v43d_iq3s_gu256_pk_b256", spv_v43d_iq3s_gu256_pk_b256, sizeof(spv_v43d_iq3s_gu256_pk_b256), 6);
    else if (gu256 >= 2) up->v43d_iq3s_gu256_pk_b512 = mk4(dev, "v43d_iq3s_gu256_pk_b512", spv_v43d_iq3s_gu256_pk_b512, sizeof(spv_v43d_iq3s_gu256_pk_b512), 6);
    const int fpk = f_v43_fuse_pk(), smb = f_v43_sumb();
    if (fpk != 0) {
        if (smb != 0) {
            up->v43b_fp16_to_pk_sb       = mk4(dev, "v43b_fp16_to_pk_sb",       spv_v43b_fp16_to_pk_sb,       sizeof(spv_v43b_fp16_to_pk_sb),       2);
            up->v43b_rms_add_rms_pk_sb   = mk6(dev, "v43b_rms_add_rms_pk_sb",   spv_v43b_rms_add_rms_pk_sb,   sizeof(spv_v43b_rms_add_rms_pk_sb),   6);
            up->v43b_rms_mul_pk_sb       = mk6(dev, "v43b_rms_mul_pk_sb",       spv_v43b_rms_mul_pk_sb,       sizeof(spv_v43b_rms_mul_pk_sb),       3);
            up->v43b_fwht64_msig16_pk_sb = mk4(dev, "v43b_fwht64_msig16_pk_sb", spv_v43b_fwht64_msig16_pk_sb, sizeof(spv_v43b_fwht64_msig16_pk_sb), 3);
        } else {
            up->v43c_fp16_to_pk          = mk4(dev, "v43c_fp16_to_pk",          spv_v43c_fp16_to_pk,          sizeof(spv_v43c_fp16_to_pk),          2);
            up->v43c_rms_add_rms_pk      = mk6(dev, "v43c_rms_add_rms_pk",      spv_v43c_rms_add_rms_pk,      sizeof(spv_v43c_rms_add_rms_pk),      6);
            if (f_v44_res16() == 1 || f_v44_res16() == 2)
                up->v44_rms_add_rms_bf16r_pk = mk6(dev, "v44_rms_add_rms_bf16r_pk", spv_v44_rms_add_rms_bf16r_pk, sizeof(spv_v44_rms_add_rms_bf16r_pk), 8);
            if (f_v44_res16() >= 3)
                up->v44b_rms_add_rms_fp16r_pk = mk6(dev, "v44b_rms_add_rms_fp16r_pk", spv_v44b_rms_add_rms_fp16r_pk, sizeof(spv_v44b_rms_add_rms_fp16r_pk), 8);
            up->v43c_rms_mul_pk          = mk6(dev, "v43c_rms_mul_pk",          spv_v43c_rms_mul_pk,          sizeof(spv_v43c_rms_mul_pk),          3);
            up->v43c_fwht64_msig16_pk    = mk4(dev, "v43c_fwht64_msig16_pk",    spv_v43c_fwht64_msig16_pk,    sizeof(spv_v43c_fwht64_msig16_pk),    3);
        }
        up->v43b_q8_kv_pk                = mk4(dev, "v43b_q8_kv_pk",            spv_v43b_q8_kv_pk,            sizeof(spv_v43b_q8_kv_pk),            5);
    }
    if (smb != 0 && fpk != 0) {
        if (r4b & (4 | 8 | 16)) {
            up->v43b_q4k_sumb_r4c1       = mk4(dev, "v43b_q4k_sumb_r4c1",       spv_v43b_q4k_sumb_r4c1,       sizeof(spv_v43b_q4k_sumb_r4c1),       4);
            up->v43b_q5k_sumb_r4c1       = mk4(dev, "v43b_q5k_sumb_r4c1",       spv_v43b_q5k_sumb_r4c1,       sizeof(spv_v43b_q5k_sumb_r4c1),       4);
            up->v43b_q4k_g_sig_sumb_r4c1 = mk4(dev, "v43b_q4k_g_sig_sumb_r4c1", spv_v43b_q4k_g_sig_sumb_r4c1, sizeof(spv_v43b_q4k_g_sig_sumb_r4c1), 4);
            up->v43b_q5k_g_sig_sumb_r4c1 = mk4(dev, "v43b_q5k_g_sig_sumb_r4c1", spv_v43b_q5k_g_sig_sumb_r4c1, sizeof(spv_v43b_q5k_g_sig_sumb_r4c1), 4);
        }
        if ((pkb & (4 | 8 | 16)) & ~(r4b & (4 | 8 | 16))) {
            up->v43b_q4k_sumb_r2c2       = mk4(dev, "v43b_q4k_sumb_r2c2",       spv_v43b_q4k_sumb_r2c2,       sizeof(spv_v43b_q4k_sumb_r2c2),       4);
            up->v43b_q5k_sumb_r2c2       = mk4(dev, "v43b_q5k_sumb_r2c2",       spv_v43b_q5k_sumb_r2c2,       sizeof(spv_v43b_q5k_sumb_r2c2),       4);
            up->v43b_q4k_g_sig_sumb_r2c2 = mk4(dev, "v43b_q4k_g_sig_sumb_r2c2", spv_v43b_q4k_g_sig_sumb_r2c2, sizeof(spv_v43b_q4k_g_sig_sumb_r2c2), 4);
            up->v43b_q5k_g_sig_sumb_r2c2 = mk4(dev, "v43b_q5k_g_sig_sumb_r2c2", spv_v43b_q5k_g_sig_sumb_r2c2, sizeof(spv_v43b_q5k_g_sig_sumb_r2c2), 4);
        }
    }
    GGML_LOG_INFO("B390 V5.0 flags: fa_pf2k=%d fa_dec=%d rms_opt=%d\n", f_v50_fa_pf2k(), f_v50_fa_dec(), f_v50_rms_opt());
    GGML_LOG_INFO("B390 V4.9 flags: fa_dec_i8qk=%d\n", f_v49_fa_dec());
    GGML_LOG_INFO("B390 V4.8 flags: serp_pf=%d fa_dec=%d\n", f_v48_serp_pf(), f_v48_fa_dec());
    GGML_LOG_INFO("B390 V4.7 flags: fa_dec=%d skip_pv=%d dec_gemm=%d fuse_dec=%d pf_t1024=%d fa_pf=%d down_sk=%d cap7=%d\n", f_v47_fa_dec(), f_v47_fa_skip_pv(), f_v47_dec_gemm(), f_v47_fuse_dec(), f_v47_pf_t1024(), f_v47_fa_pf(), f_v47_down_sk(), f_v47_cap7());
    GGML_LOG_INFO("B390 V4.6 flags: fa_dec=%d dmin=%d dec_gemm=%d rms_dec=%d fa_pf=%d\n", f_v46_fa_dec(), f_v46_fa_dmin(), f_v46_dec_gemm(), f_v46_rms_dec(), f_v46_fa_pf());
    GGML_LOG_INFO("B390 V4.4 flags: iq_dec7=%d fa_skip=%d fa_hkv=%d res16=%d fa_dec=%d dmin=%d\n", f_v44_iq_dec7(), f_v44_fa_skip(), f_v44_fa_hkv(), f_v44_res16(), f_v44_fa_dec(), f_v44_fa_dmin());
    GGML_LOG_INFO("B390 V4.3c flags: fuse_pk=%d sumb=%d pf2_mask=%d iq_pf=%d iq_t1024=%d\n", fpk, smb, pf2m, iqpf, iqt);
    GGML_LOG_INFO("B390 V4.3 pipelines initialized (pack_b=%d r4c1=%d v43_fa=%d | bf16=%d q8_64=%d fa_q32=%d fa_msig=%d fa_dspl=%d dec_any=%d | mm512=%d qg_i8=%d q8_kv=%d sig16=%d fa_i8=%d dec=%d rms_reg=%d)\n",
                  f_v43_pack_b(), f_v43_r4c1(), f_v43_fa_mode(),
                  f_v42_bf16(), f_v42_q864(), f_v42_fa_q32(), f_v42_fa_msig(), f_v42_fa_dspl(), f_v42_dec_any(),
                  f_v40_mm512(), f_v40_qg_i8(), f_v40_q8_kv(), f_v40_sig16(), f_v40_fa_i8(), f_v40_dec(), f_v41_rms());
    pipes_t &ref = *up;
    all.push_back(std::move(up));
    return ref;
}

struct state_t {
    ggml_backend_vk_context * ctx = nullptr;
    vk_buffer f16_tmp = nullptr;   size_t f16_tmp_sz = 0;
    vk_buffer q8_64_tmp = nullptr; size_t q8_64_tmp_sz = 0;
    vk_buffer q8_buf = nullptr;    size_t q8_buf_sz = 0;
    vk_buffer packed_b = nullptr;  size_t packed_b_sz = 0; bool packed_b_dirty = false;
    vk_buffer sig_tmp = nullptr;   size_t sig_tmp_sz = 0;
    vk_buffer fa_k = nullptr;      size_t fa_k_sz = 0;
    vk_buffer fa_dk = nullptr;     size_t fa_dk_sz = 0;
    vk_buffer fa_v = nullptr;      size_t fa_v_sz = 0;
    vk_buffer fa_sc = nullptr;     size_t fa_sc_sz = 0;
    vk_buffer fad_o = nullptr;     size_t fad_o_sz = 0;
    vk_buffer fad_ml = nullptr;    size_t fad_ml_sz = 0;
    vk_buffer q_fwht_tmp = nullptr; size_t q_fwht_tmp_sz = 0;
    const ggml_tensor *q_redir_src = nullptr, *q_redir_perm = nullptr;
    size_t q_redir_bytes = 0;
    vk_buffer cur_bf16 = nullptr;  size_t cur_bf16_sz = 0;
    vk_buffer res_bf16[2] = {nullptr, nullptr}; size_t res_bf16_sz[2] = {0, 0};
    int res_bf16_slot = 0;
    const ggml_tensor * cur_bf16_src = nullptr; size_t cur_bf16_bytes = 0; bool cur_bf16_dirty = false;
    const ggml_tensor * res_bf16_src = nullptr; size_t res_bf16_bytes = 0; bool res_bf16_dirty = false;
    // V5.0
    vk_buffer fa_oacc = nullptr; size_t fa_oacc_sz = 0;
    vk_buffer fa_ml   = nullptr; size_t fa_ml_sz   = 0;
    vk_buffer res_ip_buf[2] = {nullptr, nullptr}; size_t res_ip_sz[2] = {0, 0}; int res_ip_slot = 0;
    const ggml_tensor * res_ip_src = nullptr; size_t res_ip_bytes = 0; bool res_ip_dirty = false;
    vk_buffer x_f16_buf = nullptr; size_t x_f16_sz = 0;
    const ggml_tensor * x_f16_src = nullptr; size_t x_f16_bytes = 0; bool x_f16_dirty = false;
    const ggml_tensor * sig_active = nullptr;   size_t sig_active_bytes = 0;
    bool sig_dirty = false; bool sig_is_f16 = false;
    const ggml_tensor * q8_src = nullptr;
    uint32_t q8_boff = 0, q8_N = 0, q8_K = 0, q8_kind = 0;
    std::unordered_set<const ggml_tensor *> skip;
    std::unordered_map<const ggml_tensor *, uint8_t> sig_map;
    std::vector<vk_buffer> retired;
    bool q8_dirty = false, f16_dirty = false, q8_64_dirty = false;
};

static state_t & get_state(ggml_backend_vk_context * ctx) {
    static std::mutex mtx;
    static std::vector<std::unique_ptr<state_t>> all;
    std::lock_guard<std::mutex> lock(mtx);
    for (auto &up : all) if (up->ctx == ctx) return *up;
    auto up = std::make_unique<state_t>();
    up->ctx = ctx;
    state_t &ref = *up;
    all.push_back(std::move(up));
    return ref;
}

static void ensure_buf(vk_device &dev, state_t &st, vk_buffer &buf, size_t &cap, size_t need, size_t min_alloc = (1u << 20)) {
    if (buf && cap >= need) return;
    size_t alloc_sz = (need + (1u << 20) - 1u) & ~size_t((1u << 20) - 1u);
    if (alloc_sz < min_alloc) alloc_sz = min_alloc;
    if (buf && alloc_sz < cap * 2u) alloc_sz = cap * 2u;
    if (buf) st.retired.push_back(std::move(buf));
    buf = ggml_vk_create_buffer_device(dev, alloc_sz);
    cap = alloc_sz;
}

static void begin_graph(ggml_backend_vk_context * ctx) {
    state_t &st = get_state(ctx);
    st.skip.clear();
    st.sig_map.clear();
    st.sig_active = nullptr; st.sig_active_bytes = 0; st.sig_dirty = false; st.sig_is_f16 = false;
    st.q8_src = nullptr; st.q8_dirty = false; st.f16_dirty = false; st.q8_64_dirty = false; st.packed_b_dirty = false;
    st.cur_bf16_src = nullptr; st.cur_bf16_dirty = false;
    st.res_bf16_src = nullptr; st.res_bf16_dirty = false; st.res_bf16_slot = 0;
    st.res_ip_src = nullptr; st.res_ip_dirty = false; st.res_ip_slot = 0;
    st.x_f16_src = nullptr; st.x_f16_dirty = false;
    st.q_redir_src = nullptr; st.q_redir_perm = nullptr; st.q_redir_bytes = 0;
}

static bool should_skip(ggml_backend_vk_context * ctx, const ggml_tensor * node) {
    if (!f_iq_fused() && !f_iq_fast() && !f_qg_fuse() && !f_rms_fuse() && !f_v40_qg_i8() && !f_v40_q8_kv() && f_v40_dec() < 2 && !f_v42_fa_msig() && !f_v42_fwht_msig() && !f_v47_fuse_dec() && !f_v47_cap7()) return false;
    state_t &st = get_state(ctx);
    if (!st.skip.empty() && st.skip.count(node) > 0) return true;
    if (st.res_ip_src || st.x_f16_src) {
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (st.res_ip_src && node->src[s] == st.res_ip_src) {
                static int s_ip_dbg = 0;
                if (s_ip_dbg < 12 && node != st.res_ip_src)
                    { ++s_ip_dbg; GGML_LOG_INFO("B390 V5.0 DBG res_ip_src=%s read by op=%s name=%s src=%d\n", st.res_ip_src->name, ggml_op_name(node->op), node->name, s); }
            }
            if (st.x_f16_src && node->src[s] == st.x_f16_src) {
                static int s_x16_dbg = 0;
                if (s_x16_dbg < 12)
                    { ++s_x16_dbg; GGML_LOG_INFO("B390 V5.0 DBG x_f16_src=%s read by op=%s name=%s src=%d\n", st.x_f16_src->name, ggml_op_name(node->op), node->name, s); }
            }
        }
    }
    if (st.res_bf16_src && (f_v42_bf16_m() >= 3 || f_v44_res16() >= 2)) {
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (node->src[s] == st.res_bf16_src) {
                static int s_rb_dbg = 0;
                if (s_rb_dbg < 6 && !(node->op == GGML_OP_ADD && node->ne[0] == 6656)) {
                    ++s_rb_dbg;
                    GGML_LOG_INFO("B390 V4.2 WARNING non-skipped res_bf16_src read by op=%s name=%s src=%d\n", ggml_op_name(node->op), node->name, s);
                }
            }
        }
    }
    return false;
}

static vk_subbuffer pack_b_buf(ggml_backend_vk_context *ctx, vk_context &subctx,
                               pipes_t &ps, state_t &st, vk_subbuffer d_B,
                               uint32_t K, uint32_t N, uint32_t npad16) {
    const size_t pk_bytes = size_t(K) * npad16;
    ensure_buf(ctx->device, st, st.packed_b, st.packed_b_sz, pk_bytes, 12u << 20);
    if (st.packed_b_dirty) ggml_vk_sync_buffers(ctx, subctx);
    vk_subbuffer d_PK = { st.packed_b, 0, pk_bytes };
    ggml_pipeline_request_descriptor_sets(ctx, ps.v43_pack_b, 1);
    iq_v33::push_t pc = { K, N, npad16, 0u };
    ggml_vk_dispatch_pipeline(ctx, subctx, ps.v43_pack_b, { d_B, d_PK }, pc,
        { (npad16 + 15u) / 16u, ((K >> 5u) + 15u) / 16u, 1u });
    ggml_vk_sync_buffers(ctx, subctx);
    st.packed_b_dirty = true;
    static std::atomic_flag s_pkb = ATOMIC_FLAG_INIT;
    if (!s_pkb.test_and_set(std::memory_order_relaxed))
        GGML_LOG_INFO("B390 V4.3 hit v43_pack_b K=%u N=%u npad16=%u\n", K, N, npad16);
    return d_PK;
}

static uint32_t count_consumers(const ggml_cgraph * cgraph, int start_idx, const ggml_tensor * target) {
    uint32_t cnt = 0;
    for (int j = start_idx; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) if (n->src[s] == target) ++cnt;
    }
    return cnt;
}

static inline dec_set_t * pick_dec(pipes_t &ps, uint32_t N) {
    if (N == 7u) return &ps.dec7;
    if (N == 8u && f_v47_cap7() > 0) return &ps.dec8;
    if (f_v42_dec_any() <= 0) return nullptr;
    const int nm = f_v42_dec_nm();
    if (N == 5u  && (nm & 1)) return &ps.dec5;
    if (N == 11u && (nm & 2)) return &ps.dec11;
    if (N == 16u && (nm & 4)) return &ps.dec16;
    return nullptr;
}

// 0. V4.2 Decode & Draft N in {7} (or {5, 7, 11, 16} with CODER_V42_DEC_ANY=1)
static bool dispatch_decode_v40(ggml_backend_vk_context *ctx, vk_context &subctx,
                                const ggml_tensor *src0, const ggml_tensor *src1, ggml_tensor *dst, bool split_m) {
    if (f_v40_dec() <= 0) return false;
    if (ctx->epilogue || ctx->num_additional_fused_ops != 0 || dst->src[2] != nullptr) return false;
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (src1->ne[2] != 1 || src1->ne[3] != 1 || src0->ne[2] != 1 || src0->ne[3] != 1) return false;
    if (!ggml_is_contiguous(src1) || (!split_m && !ggml_is_contiguous(dst))) return false;
    const uint32_t N = (uint32_t)src1->ne[1];
    pipes_t &ps = get_pipes(ctx->device);
    dec_set_t *dset = pick_dec(ps, N);
    if (!dset) return false;
    const ggml_type t = src0->type;
    const uint32_t K = (uint32_t)src0->ne[0], M = (uint32_t)src0->ne[1];
    if ((K & 255u) != 0u) return false;

    const int km = v47_dec_n_ok(N) ? 127 : f_v42_dec_km();
    if (t == GGML_TYPE_Q6_K && (km & 16)) {
        if ((f_v46_dec_gemm() > 0 || f_v47_cap7() > 0) && v47_dec_n_ok(N) && ((ggml_vk_tensor_buffer_offset(ctx, src0) & 3u) || (src0->nb[1] & 3u))) return false;
        const uint32_t stride_d = (uint32_t)(dst->nb[1] / sizeof(float));
        const uint32_t q6_nr = (N == 8u) ? 2u : 4u;
        ggml_pipeline_request_descriptor_sets(ctx, dset->q6k, 1);
        iq_v33::push_t pc = { M, N, K, stride_d };
        ggml_vk_dispatch_pipeline(ctx, subctx, dset->q6k,
            { ggml_vk_tensor_subbuffer(ctx, src0), ggml_vk_tensor_subbuffer(ctx, src1), ggml_vk_tensor_subbuffer(ctx, dst) },
            pc, { (M + q6_nr - 1u) / q6_nr, 1u, 1u });
        static std::atomic_flag s_q6 = ATOMIC_FLAG_INIT;
        if (!s_q6.test_and_set(std::memory_order_relaxed))
            GGML_LOG_INFO("B390 V4.2 hit %s M=%u N=%u K=%u split=%d\n", dset->q6k->name.c_str(), M, N, K, (int)split_m);
        return true;
    }
    if (split_m) return false;

    const bool hit_q2 = (km & 32) && (t == GGML_TYPE_Q2_K) && ((M & 3u) == 0u);
    const bool hit_q4 = (km & 4)  && (t == GGML_TYPE_Q4_K) && (M >= 4096u) && ((M & 3u) == 0u);
    const bool hit_q5 = (km & 8)  && (t == GGML_TYPE_Q5_K) && (M >= 4096u) && ((M & 1u) == 0u);
    const bool hit_iq = (km & 1)  && (f_v40_dec() >= 2) && (t == GGML_TYPE_IQ3_S) && (src0->extra == &iq_runtime::layout) && ((M & 3u) == 0u);
    const bool hit_q3 = (km & 2)  && (f_v40_dec() >= 2) && (t == GGML_TYPE_Q3_K) && ((M & 3u) == 0u);
    if (!hit_q2 && !hit_q4 && !hit_q5 && !hit_iq && !hit_q3) return false;

    iq_v33::pipes_t &ps33 = iq_v33::get_pipes(ctx->device);
    const bool use_ds = (hit_q2 || hit_q4 || hit_q5);
    const uint64_t boff = (uint64_t(K) * N) / 4u;
    const uint64_t y_bytes = uint64_t(K) * N + uint64_t(K / 32u) * N * (use_ds ? 8u : 4u);
    if (ctx->prealloc_size_y < y_bytes) { ctx->prealloc_size_y = y_bytes; ggml_vk_preallocate_buffers(ctx, subctx); }
    vk_subbuffer d_Y = { ctx->prealloc_y, 0, y_bytes };
    vk_pipeline prep = use_ds ? ps33.q8_soa_ds : ps33.q8_soa;
    if (ctx->prealloc_y_last_pipeline_used != prep.get() || ctx->prealloc_y_last_tensor_used != src1 || ctx->prealloc_y_last_k_padded) {
        if (ctx->prealloc_y_need_sync) ggml_vk_sync_buffers(ctx, subctx);
        ggml_pipeline_request_descriptor_sets(ctx, prep, 1);
        iq_v33::push_t qpc = { K, N, (uint32_t)boff, 0u };
        ggml_vk_dispatch_pipeline(ctx, subctx, prep, { ggml_vk_tensor_subbuffer(ctx, src1), d_Y }, qpc, { K / 32u, N, 1u });
        ggml_vk_sync_buffers(ctx, subctx);
        ctx->prealloc_y_last_pipeline_used = prep.get(); ctx->prealloc_y_last_tensor_used = src1; ctx->prealloc_y_last_k_padded = false;
    }
    vk_pipeline p; uint32_t nr = 4u;
    if (hit_iq)      { if (!dset->iq3s) return false; p = dset->iq3s; }
    else if (hit_q3) { p = dset->q3k; nr = (N == 8u) ? 2u : 4u; }
    else if (hit_q2) { bool big = (M >= 16384u); p = big ? dset->q2k_32 : dset->q2k_64; nr = (!big && N == 8u) ? 2u : 4u; }
    else if (hit_q4) {
        if (f_v47_dec_gemm() > 0 && N == 7u && M >= 6656u && K >= 19968u) { p = ps.v47_q4k_n7_w64_r2_hoist; nr = 2u; }
        else if (N == 8u) { bool use_r4 = !(M >= 6656u && K <= 4096u); p = use_r4 ? dset->q4k_r4 : dset->q4k_r2; nr = use_r4 ? 4u : 2u; }
        else { bool use_r4 = (M >= 6656u || N == 16u || (f_v46_q4r4() > 0 && N == 7u)); p = use_r4 ? dset->q4k_r4 : dset->q4k_r2; nr = use_r4 ? 4u : 2u; }
    }
    else             { p = dset->q5k_r2; nr = 2u; }
    ggml_pipeline_request_descriptor_sets(ctx, p, 1);
    iq_v33::push_t pc = { M, N, K, (uint32_t)boff };
    if (hit_iq) {
        vk_subbuffer d_G = { ctx->device->iq_grid_buf, 27648, 2048 };
        ggml_vk_dispatch_pipeline(ctx, subctx, p, { ggml_vk_tensor_subbuffer(ctx, src0), d_Y, ggml_vk_tensor_subbuffer(ctx, dst), d_G }, pc, { M / nr, 1u, 1u });
    } else {
        ggml_vk_dispatch_pipeline(ctx, subctx, p, { ggml_vk_tensor_subbuffer(ctx, src0), d_Y, ggml_vk_tensor_subbuffer(ctx, dst) }, pc, { M / nr, 1u, 1u });
    }
    ctx->prealloc_y_need_sync = true;
    static std::atomic_flag s_iq=ATOMIC_FLAG_INIT, s_q3=ATOMIC_FLAG_INIT, s_q232=ATOMIC_FLAG_INIT, s_q264=ATOMIC_FLAG_INIT, s_q42=ATOMIC_FLAG_INIT, s_q44=ATOMIC_FLAG_INIT, s_q5=ATOMIC_FLAG_INIT;
    auto *fl = hit_iq ? &s_iq : (hit_q3 ? &s_q3 : (hit_q2 ? (M>=16384u?&s_q232:&s_q264) : (hit_q4 ? (M>=6656u?&s_q44:&s_q42) : &s_q5)));
    if (!fl->test_and_set(std::memory_order_relaxed))
        GGML_LOG_INFO("B390 V4.2 hit %s M=%u N=%u K=%u\n", p->name.c_str(), M, N, K);
    return true;
}

// 0a. Fused Q8_0 attn_k + attn_v for N in {7} (or {5, 7, 11, 16})
static bool try_fuse_kv_dec(ggml_backend_vk_context *ctx, vk_context &subctx,
                            const ggml_cgraph *cgraph, int node_idx) {
    if (f_v40_dec() < 2 || ctx->epilogue || ctx->num_additional_fused_ops != 0) return false;
    ggml_tensor *knode = cgraph->nodes[node_idx];
    if (knode->op != GGML_OP_MUL_MAT || knode->src[2] != nullptr) return false;
    const ggml_tensor *wk = knode->src[0], *x = knode->src[1];
    if (!wk || !x || wk->type != GGML_TYPE_Q8_0 || wk->ne[0] != 6656 || wk->ne[1] != 256 || wk->ne[2] != 1 || wk->ne[3] != 1) return false;
    if (!wk->name || !strstr(wk->name, "attn_k.weight")) return false;
    if (x->type != GGML_TYPE_F32 || knode->type != GGML_TYPE_F32 || x->ne[2] != 1 || x->ne[3] != 1) return false;
    const uint32_t N = (uint32_t)x->ne[1];
    if (!v47_dec_n_ok(N) && !(f_v42_dec_km() & 64)) return false;
    pipes_t &ps = get_pipes(ctx->device);
    dec_set_t *dset = pick_dec(ps, N);
    if (!dset) return false;
    if (!ggml_is_contiguous(wk) || !ggml_is_contiguous(x) || !ggml_is_contiguous(knode) || (knode->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
    ggml_tensor *vnode = nullptr;
    for (int j = node_idx + 1; j < cgraph->n_nodes && j < node_idx + 8; ++j) {
        ggml_tensor *n = cgraph->nodes[j];
        if (n->op == GGML_OP_MUL_MAT && n->src[1] == x && n->src[2] == nullptr &&
            n->src[0]->type == GGML_TYPE_Q8_0 && n->src[0]->ne[0] == 6656 && n->src[0]->ne[1] == 256 &&
            n->src[0]->name && strstr(n->src[0]->name, "attn_v.weight") &&
            ggml_is_contiguous(n->src[0]) && ggml_is_contiguous(n) && n->type == GGML_TYPE_F32 &&
            !(n->flags & GGML_TENSOR_FLAG_OUTPUT)) { vnode = n; break; }
    }
    if (!vnode) return false;
    if (ggml_vk_tensors_overlap(knode, x, false) || ggml_vk_tensors_overlap(vnode, x, false) || ggml_vk_tensors_overlap(knode, vnode, false)) return false;
    if ((f_v46_dec_gemm() > 0 || f_v47_cap7() > 0) && v47_dec_n_ok(N) && ((ggml_vk_tensor_buffer_offset(ctx, wk) & 3u) || (ggml_vk_tensor_buffer_offset(ctx, vnode->src[0]) & 3u) ||
        (wk->nb[1] & 3u) || (vnode->src[0]->nb[1] & 3u) || (((wk->ne[1] * (wk->ne[0] >> 5)) & 1) != 0) || (((vnode->src[0]->ne[1] * (vnode->src[0]->ne[0] >> 5)) & 1) != 0))) return false;
    iq_v33::pipes_t &ps33 = iq_v33::get_pipes(ctx->device);
    state_t &st = get_state(ctx);
    const uint32_t K = 6656u, M = 256u;
    const uint64_t boff = (uint64_t(K) * N) / 4u;
    const uint64_t y_bytes = uint64_t(K) * N + uint64_t(K / 32u) * N * 8u;
    if (ctx->prealloc_size_y < y_bytes) { ctx->prealloc_size_y = y_bytes; ggml_vk_preallocate_buffers(ctx, subctx); }
    vk_subbuffer d_Y = { ctx->prealloc_y, 0, y_bytes };
    vk_pipeline prep = ps33.q8_soa_ds;
    if (ctx->prealloc_y_last_pipeline_used != prep.get() || ctx->prealloc_y_last_tensor_used != x || ctx->prealloc_y_last_k_padded) {
        if (ctx->prealloc_y_need_sync) ggml_vk_sync_buffers(ctx, subctx);
        ggml_pipeline_request_descriptor_sets(ctx, prep, 1);
        iq_v33::push_t qpc = { K, N, (uint32_t)boff, 0u };
        ggml_vk_dispatch_pipeline(ctx, subctx, prep, { ggml_vk_tensor_subbuffer(ctx, x), d_Y }, qpc, { K / 32u, N, 1u });
        ggml_vk_sync_buffers(ctx, subctx);
        ctx->prealloc_y_last_pipeline_used = prep.get(); ctx->prealloc_y_last_tensor_used = x; ctx->prealloc_y_last_k_padded = false;
    }
    ggml_pipeline_request_descriptor_sets(ctx, dset->q8_kv, 1);
    iq_v33::push_t pc = { M, N, K, (uint32_t)boff };
    ggml_vk_dispatch_pipeline(ctx, subctx, dset->q8_kv,
        { ggml_vk_tensor_subbuffer(ctx, wk), ggml_vk_tensor_subbuffer(ctx, vnode->src[0]),
          d_Y, ggml_vk_tensor_subbuffer(ctx, knode), ggml_vk_tensor_subbuffer(ctx, vnode) },
        pc, { ((f_v46_dec_gemm() > 0 || f_v47_cap7() > 0) && v47_dec_n_ok(N)) ? M : (2u * M), 1u, 1u });
    ctx->prealloc_y_need_sync = true;
    st.skip.insert(vnode);
    static std::atomic_flag s_kvd = ATOMIC_FLAG_INIT;
    if (!s_kvd.test_and_set(std::memory_order_relaxed))
        GGML_LOG_INFO("B390 V4.2 hit %s N=%u\n", dset->q8_kv->name.c_str(), N);
    return true;
}

// 0b. V4.2 Split-K exact FP32 Q4_0 Flash-Decoding (fixes 128K decode +65 ms/round -> ~6 ms/round!)
// With a unified KV cache the same sequence can occupy multiple, disjoint
// sub-ranges of a tile. The four corners no longer characterize the mask.
// Mask mode 2 requires a per-element lookup on the multi-slot paths below.
static bool b390_disjoint_mask() {
    static const bool enabled = env_i("CODER_B390_PARALLEL", 1) > 1;
    return enabled;
}

static bool try_fa_dec_split_cg(ggml_backend_vk_context *ctx, vk_context &subctx,
                                const ggml_cgraph *cgraph, int node_idx,
                                const ggml_tensor *q, const ggml_tensor *k, const ggml_tensor *v,
                                const ggml_tensor *mask, const ggml_tensor *sinks, ggml_tensor *dst) {
    const int v46_fd = f_v46_fa_dec();
    const bool use_v46 = (v46_fd > 0);
    const bool use_v44d = use_v46 || (f_v44_fa_dec() > 0);
    if ((!use_v44d && f_v42_fa_dspl() <= 0) || sinks != nullptr || dst->src[5] != nullptr) return false;
    if (k->type != GGML_TYPE_Q4_0 || v->type != GGML_TYPE_Q4_0 || q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (mask != nullptr && (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->ne[3] != 1)) return false;
    const bool kv2 = (k->ne[2] == 2 && v->ne[2] == 2);
    const bool kv8 = (use_v46 && k->ne[2] == 8 && v->ne[2] == 8);
    if (q->ne[0] != 128 || k->ne[0] != 128 || v->ne[0] != 128 || q->ne[2] != 32 || (!kv2 && !kv8) || q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1) return false;
    const uint32_t N_q = (uint32_t)q->ne[1], KV = (uint32_t)k->ne[1];
    if (kv8 && KV > 4096u) return false;
    const uint32_t dmin = (uint32_t)(use_v46 ? f_v46_fa_dmin() : (use_v44d ? f_v44_fa_dmin() : f_v42_fa_dmin()));
    const bool disjoint = mask && b390_disjoint_mask();
    if (disjoint && (!use_v46 || f_v47_fa_skip_pv() != 0 || f_v48_fa_dec() <= 0 || f_v50_fa_dec() <= 0)) return false;
    // Only the V5.0 target shader indexes z as an eight-query block.
    static const int wide_limit = std::clamp(env_i("CODER_B390_PAR_QMAX", 16), 8, 32);
    const uint32_t q_limit = disjoint && kv2 ? uint32_t(wide_limit) : (use_v44d ? 8u : 16u);
    if (N_q == 0u || N_q > q_limit || KV < dmin) return false;
    if (use_v44d && ((ggml_vk_tensor_buffer_offset(ctx, k) & 3u) || (ggml_vk_tensor_buffer_offset(ctx, v) & 3u) ||
                     (k->nb[1] & 3u) || (k->nb[2] & 3u) || (v->nb[1] & 3u) || (v->nb[2] & 3u))) return false;
    if (mask && (mask->ne[0] < KV || mask->ne[1] < N_q)) return false;
    if (ggml_get_op_params_f32(dst, 1) != 0.0f || ggml_get_op_params_f32(dst, 2) != 0.0f) return false;
    if (q->nb[0] != 4 || (mask && mask->nb[0] != 2) || k->nb[0] != 18 || v->nb[0] != 18) return false;
    if (dst->nb[0] != 4 || dst->nb[1] != 512 || dst->nb[2] != 16384 || dst->ne[0] != 128 || dst->ne[1] != 32 || dst->ne[2] != N_q || dst->ne[3] != 1) return false;
    if ((ggml_vk_tensor_buffer_offset(ctx, q) & 15u) || (ggml_vk_tensor_buffer_offset(ctx, dst) & 15u) ||
        (q->nb[1] & 15u) || (q->nb[2] & 15u) || (k->nb[1] & 1u) || (k->nb[2] & 1u) || (v->nb[1] & 1u) || (v->nb[2] & 1u)) return false;
    if (mask && (mask->nb[1] & 1u)) return false;

    const uint32_t H_q = 32u, H_kv = (uint32_t)k->ne[2], gqa = H_q / H_kv;
    const uint32_t n_splits = kv8 ? 5u : (use_v46 ? ((KV >= 8192u) ? 12u : 10u) : (use_v44d ? ((KV >= 8192u) ? 12u : 6u) : ((KV >= 32768u) ? 64u : 32u)));
    const size_t o_bytes  = size_t(N_q) * H_q * n_splits * 128u * 4u;
    const size_t ml_bytes = size_t(N_q) * H_q * n_splits * 8u;
    pipes_t &ps = get_pipes(ctx->device);
    state_t &st = get_state(ctx);
    ensure_buf(ctx->device, st, st.fad_o,  st.fad_o_sz,  o_bytes,  4u << 20);
    ensure_buf(ctx->device, st, st.fad_ml, st.fad_ml_sz, ml_bytes, 1u << 20);
    vk_subbuffer d_Q = (st.q_redir_bytes > 0 && (q == st.q_redir_perm || q == st.q_redir_src))
        ? vk_subbuffer{ st.q_fwht_tmp, 0, st.q_redir_bytes }
        : ggml_vk_tensor_subbuffer(ctx, q);
    if (st.q_redir_bytes > 0 && (q == st.q_redir_perm || q == st.q_redir_src)) {
        st.q_redir_src = nullptr; st.q_redir_perm = nullptr; st.q_redir_bytes = 0;
    }
    vk_subbuffer d_K = ggml_vk_tensor_subbuffer(ctx, k);
    vk_subbuffer d_V = ggml_vk_tensor_subbuffer(ctx, v);
    vk_subbuffer d_M = mask ? ggml_vk_tensor_subbuffer(ctx, mask) : d_Q;
    vk_subbuffer d_O = ggml_vk_tensor_subbuffer(ctx, dst);
    vk_subbuffer d_OP = { st.fad_o, 0, o_bytes };
    vk_subbuffer d_ML = { st.fad_ml, 0, ml_bytes };
    const uint32_t gz = (N_q + 7u) / 8u;
    fa_pc_t pc = {
        N_q, KV, H_q, H_kv,
        gqa, (uint32_t)(q->nb[1] / 16u), (uint32_t)(q->nb[2] / 16u), mask ? (uint32_t)(mask->nb[1] / 2u) : 0u,
        (uint32_t)(k->nb[1] / 2u), (uint32_t)(k->nb[2] / 2u), (uint32_t)(v->nb[1] / 2u), (uint32_t)(v->nb[2] / 2u),
        ggml_get_op_params_f32(dst, 0), disjoint ? 2u : mask ? 1u : 0u, n_splits, 0u
    };
    const bool use_v47_fa = (use_v46 && (f_v47_fa_dec() > 0 || f_v48_fa_dec() > 0 || f_v49_fa_dec() > 0));
    const bool use_v48_fa = (use_v46 && (f_v48_fa_dec() > 0 || f_v49_fa_dec() > 0));
    const bool use_v49_fa = (use_v46 && (f_v49_fa_dec() > 0 || f_v50_fa_dec() > 0) && (ps.v49_fa_dec_i8qk_t128 || ps.v50_fa_dec_i8qk_t128) && f_v47_fa_skip_pv() == 0);
    const bool use_v50_fa = (use_v49_fa && f_v50_fa_dec() > 0 && ps.v50_fa_dec_i8qk_t128);
    vk_pipeline pfad = kv8 ? (use_v48_fa ? ps.v48_fa_dec_df2_vmag_wg64 : (use_v47_fa ? ps.v47_fa_dec_df2_vmag_wg64 : ps.v46_fa_dec_df2_wg64))
                     : use_v50_fa ? ps.v50_fa_dec_i8qk_t128
                     : use_v49_fa ? ps.v49_fa_dec_i8qk_t128
                     : use_v48_fa ? ((f_v47_fa_skip_pv() > 0) ? ps.v48_fa_dec_vmag_skip16_t128 : ps.v48_fa_dec_vmag_t128)
                     : use_v47_fa ? ((f_v47_fa_skip_pv() > 0) ? ps.v47_fa_dec_vmag_skip16_t128 : ps.v47_fa_dec_vmag_t128)
                     : use_v46 ? ((v46_fd >= 2) ? ps.v46_fa_dec_f32_t128 : ps.v46_fa_dec_f16c_t128)
                     : use_v44d ? ps.v44d_fa_dec_fp16_t128 : ps.fa_dec_split_q4;
    // Avoid the extra classification work where the per-split plan cannot be used.
    if (disjoint && !kv8 && use_v50_fa && KV >= 4096u && KV <= 96u * 128u * n_splits &&
        ps.b390_fa_dec_i8qk_t128) {
        pfad = ps.b390_fa_dec_i8qk_t128;
        static std::atomic_flag seen = ATOMIC_FLAG_INIT;
        if (!seen.test_and_set(std::memory_order_relaxed)) {
            GGML_LOG_INFO("B390 batch attention n=%u kv=%u\n", N_q, KV);
        }
    }
    ggml_pipeline_request_descriptor_sets(ctx, pfad, 1);
    ggml_vk_dispatch_pipeline(ctx, subctx, pfad, { d_Q, d_K, d_V, d_M, d_OP, d_ML }, pc, use_v47_fa ? std::array<uint32_t, 3>{ H_kv, n_splits, gz } : std::array<uint32_t, 3>{ n_splits, H_kv, gz });
    ggml_vk_sync_buffers(ctx, subctx);
    // V4.7 peek forward: RESHAPE* -> MUL_MAT(HADAMARD, 64) fused directly into combine2_fwht64!
    ggml_tensor *fwht_dst = nullptr;
    std::vector<const ggml_tensor *> cf_skip;
    if ((f_v47_fuse_mask() & 1) && f_v47_fuse_dec() > 0 && cgraph != nullptr && node_idx >= 0 && !(dst->flags & GGML_TENSOR_FLAG_OUTPUT) &&
        count_consumers(cgraph, node_idx + 1, dst) == 1u) {
        const ggml_tensor *cur = dst;
        for (int j = node_idx + 1; j < cgraph->n_nodes && j < node_idx + 12; ++j) {
            ggml_tensor *cn = cgraph->nodes[j];
            if (st.skip.count(cn)) continue;
            if (cn->op == GGML_OP_RESHAPE && cn->src[0] == cur && !(cn->flags & GGML_TENSOR_FLAG_OUTPUT) && count_consumers(cgraph, j + 1, cn) == 1u) {
                cf_skip.push_back(cn); cur = cn; continue;
            }
            if (cn->op == GGML_OP_MUL_MAT && cn->src[1] == cur && cn->src[2] == nullptr &&
                ggml_get_op_params_i32(cn, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
                cn->src[0] && cn->src[0]->ne[0] == 64 && cn->ne[0] == 64 && cn->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(cn) && (uint64_t)ggml_nelements(cn) == uint64_t(N_q) * H_q * 128u &&
                (ggml_vk_tensor_buffer_offset(ctx, cn) & 15u) == 0u) {
                fwht_dst = cn; cf_skip.push_back(cn); break;
            }
            break;
        }
    }
    comb_pc_t cpc = { N_q, H_q, n_splits, 0u };
    if (fwht_dst) {
        vk_pipeline pcbd = ps.v47_fa_dec_combine2_fwht64;
        ggml_pipeline_request_descriptor_sets(ctx, pcbd, 1);
        ggml_vk_dispatch_pipeline(ctx, subctx, pcbd, { d_OP, d_ML, ggml_vk_tensor_subbuffer(ctx, fwht_dst) }, cpc, { 2u * H_q, N_q, 1u });
        ggml_vk_sync_buffers(ctx, subctx);
        for (const ggml_tensor *sn : cf_skip) st.skip.insert(sn);
        static std::atomic_flag s_cf = ATOMIC_FLAG_INIT;
        if (!s_cf.test_and_set(std::memory_order_relaxed))
            GGML_LOG_INFO("B390 V4.7 hit v47_fa_dec_combine2_fwht64 N_q=%u KV=%u H_kv=%u skip=%zu\n", N_q, KV, H_kv, cf_skip.size());
    } else {
        vk_pipeline pcbd = use_v46 ? ps.v46_fa_dec_combine2 : (use_v44d ? ps.v44d_fa_dec_combine2 : ps.fa_dec_combine);
        ggml_pipeline_request_descriptor_sets(ctx, pcbd, 1);
        ggml_vk_dispatch_pipeline(ctx, subctx, pcbd, { d_OP, d_ML, d_O }, cpc, { H_q, N_q, 1u });
        ggml_vk_sync_buffers(ctx, subctx);
    }
    static std::atomic_flag s_fds = ATOMIC_FLAG_INIT, s_fds_df = ATOMIC_FLAG_INIT;
    auto *fl_fd = kv8 ? &s_fds_df : &s_fds;
    if (!fl_fd->test_and_set(std::memory_order_relaxed))
        GGML_LOG_INFO("B390 %s hit %s N_q=%u KV=%u H_kv=%u splits=%u gz=%u\n", use_v47_fa ? "V4.7" : "V4.6", pfad->name.c_str(), N_q, KV, H_kv, n_splits, gz);
    return true;
}
static bool try_fa_dec_split(ggml_backend_vk_context *ctx, vk_context &subctx,
                             const ggml_tensor *q, const ggml_tensor *k, const ggml_tensor *v,
                             const ggml_tensor *mask, const ggml_tensor *sinks, ggml_tensor *dst) {
    return try_fa_dec_split_cg(ctx, subctx, nullptr, -1, q, k, v, mask, sinks, dst);
}

// 0c. V4.0/V4.2 Two-Stage INT8 Flash Attention (shared helper for standalone & fused mul_sig16!)
static bool try_fa_i8_impl(ggml_backend_vk_context *ctx, vk_context &subctx,
                           const ggml_tensor *q, const ggml_tensor *k, const ggml_tensor *v,
                           const ggml_tensor *mask, const ggml_tensor *sinks, ggml_tensor *dst,
                           bool fuse_sig, const ggml_tensor *snode, ggml_tensor *mul_node,
                           bool fuse_fwht64 = false, const std::vector<const ggml_tensor *> *extra_skip = nullptr) {
    const int mode = f_v40_fa_i8();
    const int v43_fa = f_v43_fa_mode();
    // Mixed batches must keep the original Q4_0 scales. Only quantize a
    // compact, sorted list that the graph proved belongs to one sequence.
    const ggml_tensor * rows = dst->src[5];
    if (b390_disjoint_mask()) {
        if (!rows || dst->op_params[b390_prefill::param] != b390_prefill::single_owner ||
            v43_fa != 16 || f_v46_kv_mask() <= 0 || f_v47_fa_pf() <= 0 || f_v44_fa_skip() != 0 || !mask ||
            rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(rows) || ggml_nrows(rows) != 1 ||
            rows->ne[0] <= 0 || rows->ne[0] > k->ne[1] || k->ne[1] != v->ne[1] ||
            rows->ne[0] != mask->ne[0] || q->ne[1] != mask->ne[1] ||
            q->ne[1] < 257 || q->ne[1] > 512 || (ggml_vk_tensor_buffer_offset(ctx, rows) & 3u)) return false;
    } else if (rows) {
        return false;
    }
    if ((mode <= 0 && v43_fa <= 0) || sinks != nullptr) return false;
    if (k->type != GGML_TYPE_Q4_0 || v->type != GGML_TYPE_Q4_0 || q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (mask != nullptr && (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->ne[3] != 1)) return false;
    if (q->ne[0] != 128 || k->ne[0] != 128 || v->ne[0] != 128 || q->ne[2] != 32 || k->ne[2] != 2 || v->ne[2] != 2 || q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1) return false;
    const uint32_t N_q = (uint32_t)q->ne[1], KV = (uint32_t)(rows ? rows->ne[0] : k->ne[1]);
    if (N_q < 64u || KV == 0u || (mask && (mask->ne[0] < KV || mask->ne[1] < N_q))) return false;
    if (ggml_get_op_params_f32(dst, 1) != 0.0f || ggml_get_op_params_f32(dst, 2) != 0.0f) return false;
    if (q->nb[0] != 4 || (mask && mask->nb[0] != 2) || k->nb[0] != 18 || v->nb[0] != 18) return false;
    if (dst->nb[0] != 4 || dst->nb[1] != 512 || dst->nb[2] != 16384 || dst->ne[0] != 128 || dst->ne[1] != 32 || dst->ne[2] != N_q || dst->ne[3] != 1) return false;
    if ((ggml_vk_tensor_buffer_offset(ctx, q) & 15u) || (ggml_vk_tensor_buffer_offset(ctx, dst) & 15u) ||
        (q->nb[1] & 15u) || (q->nb[2] & 15u) || (k->nb[1] & 1u) || (k->nb[2] & 1u) || (v->nb[1] & 1u) || (v->nb[2] & 1u)) return false;
    if (mask && (mask->nb[1] & 1u)) return false;

    const bool use_v43_fa = (v43_fa > 0 && (!fuse_sig || v43_fa == 13 || v43_fa == 15 || v43_fa == 16));
    if (fuse_sig && !use_v43_fa && v43_fa > 0) return false;
    const bool use_v43_fa_fwht = use_v43_fa && (v43_fa == 13 || v43_fa == 15 || v43_fa == 16);
    const bool exk = use_v43_fa ? (v43_fa <= 5) : (mode == 3 || mode == 4);
    const bool is_bc32 = use_v43_fa ? false : (mode == 2 || mode == 4);
    const bool is_bc128 = use_v43_fa && (v43_fa >= 3);
    const bool is_w512 = use_v43_fa && ((v43_fa >= 12 && v43_fa <= 15) || (v43_fa == 16 && KV > 8192u));
    if (fuse_sig && !use_v43_fa_fwht && !(exk && !is_bc32)) return false;
    if (fuse_sig && use_v43_fa_fwht && !(fuse_fwht64 && N_q > 256u && N_q <= 512u && (f_v43_pack_b() & 16) != 0)) return false;
    const uint32_t BC = is_bc128 ? 128u : (is_bc32 ? 32u : 64u);
    const uint32_t WG = is_w512 ? 512u : (is_bc32 ? 128u : 256u);
    const uint32_t n_tiles = (KV + BC - 1u) / BC;
    const uint32_t H_kv = 2u, H_q = 32u, gqa = 16u;
    const size_t k_bytes = size_t(H_kv) * n_tiles * BC * 128u;
    const size_t dk_bytes = size_t(H_kv) * n_tiles * 4u * BC * 4u;
    const size_t v_bytes = k_bytes;
    const size_t sc_bytes = size_t(H_kv) * n_tiles * 8u * 4u;
    pipes_t &ps = get_pipes(ctx->device);
    if (rows && (!ps.b390_kv_i8_rows || !ps.v47_fa_i8_1s_bc128_w512_ch32 ||
        !ps.v47_fa_i8_1s_bc128_w512_ch32_fwht64_pk || !ps.v47_fa_i8_1s_bc128_w256_ch32_fwht64_pk)) return false;
    state_t &st = get_state(ctx);
    ensure_buf(ctx->device, st, st.fa_k,  st.fa_k_sz,  k_bytes,  4u << 20);
    if (exk) ensure_buf(ctx->device, st, st.fa_dk, st.fa_dk_sz, dk_bytes, 4u << 20);
    ensure_buf(ctx->device, st, st.fa_v,  st.fa_v_sz,  v_bytes,  4u << 20);
    ensure_buf(ctx->device, st, st.fa_sc, st.fa_sc_sz, sc_bytes, 1u << 20);

    vk_subbuffer d_Q = ggml_vk_tensor_subbuffer(ctx, q);
    vk_subbuffer d_K = ggml_vk_tensor_subbuffer(ctx, k);
    vk_subbuffer d_V = ggml_vk_tensor_subbuffer(ctx, v);
    vk_subbuffer d_M = mask ? ggml_vk_tensor_subbuffer(ctx, mask) : d_Q;
    vk_subbuffer d_KI8 = { st.fa_k,  0, k_bytes };
    vk_subbuffer d_VI8 = { st.fa_v,  0, v_bytes };
    vk_subbuffer d_SC  = { st.fa_sc, 0, sc_bytes };

    const uint32_t K_out = 4096u;
    const uint32_t npad16 = (N_q > 256u) ? pad16(N_q) : N_q;
    const uint32_t qboff = fuse_sig ? (uint32_t)((uint64_t(K_out) * npad16) / 4u) : 0u;
    fa_pc_t pc = {
        N_q, KV, H_q, H_kv,
        gqa, (uint32_t)(q->nb[1] / 16u), (uint32_t)(q->nb[2] / 16u), mask ? (uint32_t)(mask->nb[1] / 2u) : 0u,
        (uint32_t)(k->nb[1] / 2u), (uint32_t)(k->nb[2] / 2u), (uint32_t)(v->nb[1] / 2u), (uint32_t)(v->nb[2] / 2u),
        ggml_get_op_params_f32(dst, 0), rows ? 3u : mask ? 1u : 0u, qboff, use_v43_fa_fwht ? (npad16 | ((f_v44_fa_skip() > 0 && f_v44_fa_hkv() > 0 && KV <= 32768u) ? 0x80000000u : 0u)) : 0u
    };
    const uint32_t toks_per_wg = (WG / 16u) / 2u;
    const uint32_t gx2 = (N_q + toks_per_wg - 1u) / toks_per_wg;
    if (exk) {
        vk_subbuffer d_DK = { st.fa_dk, 0, dk_bytes };
        vk_pipeline p1 = is_bc128 ? ps.v43_kv_exk_bc128 : (is_bc32 ? ps.kv_exk_bc32 : ps.kv_exk_bc64);
        ggml_pipeline_request_descriptor_sets(ctx, p1, 1);
        ggml_vk_dispatch_pipeline(ctx, subctx, p1, { d_K, d_V, d_M, d_KI8, d_DK, d_VI8, d_SC }, pc, { n_tiles, H_kv, 1u });
        ggml_vk_sync_buffers(ctx, subctx);
        if (fuse_sig) {
            v35_rt::pipes_t &ps35 = v35_rt::get_pipes(ctx->device);
            const uint64_t y_bytes = uint64_t(K_out) * npad16 + uint64_t(K_out / 256u) * npad16 * 4u;
            if (ctx->prealloc_size_y < y_bytes) { ctx->prealloc_size_y = y_bytes; ggml_vk_preallocate_buffers(ctx, subctx); }
            if (ctx->prealloc_y_need_sync) ggml_vk_sync_buffers(ctx, subctx);
            vk_subbuffer d_S = { st.sig_tmp, 0, st.sig_active_bytes };
            vk_subbuffer d_Y = { ctx->prealloc_y, 0, y_bytes };
            vk_pipeline p2 = fuse_fwht64 ? ps.fa_exk_q32_fwht64_msig16 : ((f_v42_fa_q32() > 0) ? ps.fa_exk_q32_mulsig16 : ps.fa_exk_mulsig16);
            ggml_pipeline_request_descriptor_sets(ctx, p2, 1);
            ggml_vk_dispatch_pipeline(ctx, subctx, p2, { d_Q, d_KI8, d_DK, d_VI8, d_SC, d_M, d_S, d_Y }, pc, { gx2, H_kv, 1u });
            ggml_vk_sync_buffers(ctx, subctx);
            ctx->prealloc_y_last_pipeline_used = ps35.q8_256.get();
            ctx->prealloc_y_last_tensor_used = mul_node;
            ctx->prealloc_y_last_k_padded = false;
            st.sig_map.erase(snode); st.sig_active = nullptr; st.sig_dirty = false; st.sig_is_f16 = false;
            st.skip.insert(mul_node);
            if (extra_skip) for (const ggml_tensor *es : *extra_skip) st.skip.insert(es);
            static std::atomic_flag s_fms = ATOMIC_FLAG_INIT;
            if (!s_fms.test_and_set(std::memory_order_relaxed))
                GGML_LOG_INFO("B390 V4.2 hit %s N_q=%u KV=%u fwht64=%d\n", p2->name.c_str(), N_q, KV, (int)fuse_fwht64);
            return true;
        }
        vk_subbuffer d_O = ggml_vk_tensor_subbuffer(ctx, dst);
        vk_pipeline p2 = use_v43_fa
            ? (v43_fa == 1 ? ps.v43_fa_exk_bc64_schr  :
               v43_fa == 2 ? ps.v43_fa_exk_bc64_poly2 :
               v43_fa == 3 ? ps.v43_fa_exk_bc128_exp  :
               v43_fa == 4 ? ps.v43_fa_exk_bc128_schr :
                             ps.v43_fa_exk_bc128_poly2)
            : (is_bc32 ? ps.fa_exk_bc32 : ((f_v42_fa_q32() > 0) ? ps.fa_exk_q32_bc64 : ps.fa_exk_bc64));
        ggml_pipeline_request_descriptor_sets(ctx, p2, 1);
        ggml_vk_dispatch_pipeline(ctx, subctx, p2, { d_Q, d_KI8, d_DK, d_VI8, d_SC, d_M, d_O }, pc, { gx2, H_kv, 1u });
        ggml_vk_sync_buffers(ctx, subctx);
        static std::atomic_flag s_fa = ATOMIC_FLAG_INIT;
        if (!s_fa.test_and_set(std::memory_order_relaxed))
            GGML_LOG_INFO("B390 V4.3 hit %s N_q=%u KV=%u mask=%d\n", p2->name.c_str(), N_q, KV, (int)(mask != nullptr));
    } else {
        const bool is_1s = use_v43_fa && ((v43_fa >= 9 && v43_fa <= 13) || v43_fa == 16);
        vk_pipeline p1 = use_v43_fa
            ? (is_1s ? ((f_v46_kv_mask() > 0 && ps.v46_kv_i8_1s_bc128_masked) ? ps.v46_kv_i8_1s_bc128_masked : ps.v43_kv_i8_1s_bc128) : ps.v43_kv_i8_bc128)
            : (is_bc32 ? ps.kv_i8_bc32 : ps.kv_i8_bc64);
        if (rows) {
            const auto d_R = ggml_vk_tensor_subbuffer(ctx, rows);
            auto pack = pc;
            pack.pad0 = (uint32_t)k->ne[1];
            ggml_pipeline_request_descriptor_sets(ctx, ps.b390_kv_i8_rows, 1);
            ggml_vk_dispatch_pipeline(ctx, subctx, ps.b390_kv_i8_rows, { d_K, d_V, d_M, d_KI8, d_VI8, d_SC, d_R }, pack, { n_tiles, H_kv, 1u });
            static std::atomic_flag seen = ATOMIC_FLAG_INIT;
            if (!seen.test_and_set(std::memory_order_relaxed))
                GGML_LOG_INFO("B390 compact prefill N_q=%u rows=%u cache=%u\n", N_q, KV, pack.pad0);
        } else {
            ggml_pipeline_request_descriptor_sets(ctx, p1, 1);
            ggml_vk_dispatch_pipeline(ctx, subctx, p1, { d_K, d_V, d_M, d_KI8, d_VI8, d_SC }, pc, { n_tiles, H_kv, 1u });
        }
        ggml_vk_sync_buffers(ctx, subctx);
        if (fuse_sig && use_v43_fa_fwht) {
            const uint64_t y_bytes = uint64_t(K_out) * npad16 + uint64_t(K_out / 256u) * npad16 * 4u;
            if (ctx->prealloc_size_y < y_bytes) { ctx->prealloc_size_y = y_bytes; ggml_vk_preallocate_buffers(ctx, subctx); }
            if (ctx->prealloc_y_need_sync) ggml_vk_sync_buffers(ctx, subctx);
            vk_subbuffer d_S = { st.sig_tmp, 0, st.sig_active_bytes };
            vk_subbuffer d_Y = { ctx->prealloc_y, 0, y_bytes };
            if (f_v50_fa_pf2k() > 0 && v43_fa == 16 && f_v44_fa_skip() == 0 && KV > 4096u && KV > N_q && N_q <= 512u && mask != nullptr && ps.v50_fa_pf_p1_w256_db && ps.v50_fa_pf_p2_w256_db_fwht64_pk) {
                const size_t oacc_bytes = size_t(N_q) * H_q * 128u * 4u;
                const size_t ml_bytes   = size_t(N_q) * H_q * 8u;
                ensure_buf(ctx->device, st, st.fa_oacc, st.fa_oacc_sz, oacc_bytes, 8u << 20);
                ensure_buf(ctx->device, st, st.fa_ml,   st.fa_ml_sz,   ml_bytes,   1u << 20);
                vk_subbuffer d_OACC = { st.fa_oacc, 0, oacc_bytes };
                vk_subbuffer d_ML   = { st.fa_ml,   0, ml_bytes };
                const uint32_t gx256 = (N_q + 7u) / 8u;
                ggml_pipeline_request_descriptor_sets(ctx, ps.v50_fa_pf_p1_w256_db, 1);
                ggml_vk_dispatch_pipeline(ctx, subctx, ps.v50_fa_pf_p1_w256_db, { d_Q, d_KI8, d_VI8, d_SC, d_M, d_OACC, d_ML }, pc, { gx256, H_kv, 1u });
                ggml_vk_sync_buffers(ctx, subctx);
                ggml_pipeline_request_descriptor_sets(ctx, ps.v50_fa_pf_p2_w256_db_fwht64_pk, 1);
                ggml_vk_dispatch_pipeline(ctx, subctx, ps.v50_fa_pf_p2_w256_db_fwht64_pk, { d_Q, d_KI8, d_VI8, d_SC, d_M, d_S, d_Y, d_OACC, d_ML }, pc, { gx256, H_kv, 1u });
                ggml_vk_sync_buffers(ctx, subctx);
                ctx->prealloc_y_last_pipeline_used = ps.v50_fa_pf_p2_w256_db_fwht64_pk.get();
                ctx->prealloc_y_last_tensor_used = mul_node;
                ctx->prealloc_y_last_k_padded = false;
                st.sig_map.erase(snode); st.sig_active = nullptr; st.sig_dirty = false; st.sig_is_f16 = false;
                st.skip.insert(mul_node);
                if (extra_skip) for (const ggml_tensor *es : *extra_skip) st.skip.insert(es);
                static std::atomic_flag s_fa50 = ATOMIC_FLAG_INIT;
                if (!s_fa50.test_and_set(std::memory_order_relaxed))
                    GGML_LOG_INFO("B390 %s N_q=%u KV=%u mask=1\n", f_v51_p1() ? "V5.1 hit v51_p1_pa_hkv" : "V5.0 hit v50_fa_pf_2k_w256_db", N_q, KV);
                return true;
            }
            const int sk = (v43_fa == 16) ? f_v44_fa_skip() : 0;
            vk_pipeline p2 = (sk == 1 && !is_w512 && ps.v44_fa_w256_sk85)  ? ps.v44_fa_w256_sk85
                           : (sk == 2 && !is_w512 && ps.v44_fa_w256_sk100) ? ps.v44_fa_w256_sk100
                           : (sk == 1 && is_w512  && ps.v44_fa_w512_sk85)  ? ps.v44_fa_w512_sk85
                           : (sk == 2 && is_w512  && ps.v44_fa_w512_sk100) ? ps.v44_fa_w512_sk100
                           : (sk == 3 && is_w512  && ps.v44b_fa_w512_hkvout)   ? ps.v44b_fa_w512_hkvout
                           : (sk == 4 && is_w512  && ps.v44b_fa_w512_sgskip85) ? ps.v44b_fa_w512_sgskip85
                           : (sk >= 5 && is_w512  && ps.v44b_fa_w512_sgskip100)? ps.v44b_fa_w512_sgskip100
                           : (f_v47_fa_pf() > 0 && v43_fa == 16 && !is_w512 && ps.v47_fa_i8_1s_bc128_w256_ch32_fwht64_pk) ? ps.v47_fa_i8_1s_bc128_w256_ch32_fwht64_pk
                           : (f_v47_fa_pf() > 0 && (v43_fa == 13 || v43_fa == 16) && is_w512 && ps.v47_fa_i8_1s_bc128_w512_ch32_fwht64_pk) ? ps.v47_fa_i8_1s_bc128_w512_ch32_fwht64_pk
                           : (f_v46_fa_pf() > 0 && v43_fa == 16 && !is_w512 && ps.v46_fa_i8_1s_bc128_w256_p8_fwht64_pk) ? ps.v46_fa_i8_1s_bc128_w256_p8_fwht64_pk
                           : (f_v46_fa_pf() > 0 && (v43_fa == 13 || v43_fa == 16) && is_w512 && ps.v46_fa_i8_1s_bc128_w512_p8_fwht64_pk) ? ps.v46_fa_i8_1s_bc128_w512_p8_fwht64_pk
                           : (v43_fa == 16 && !is_w512) ? ps.v43d_fa_i8_1s_bc128_w256_fwht64_pk
                           : (v43_fa == 13 || v43_fa == 16) ? ps.v43c_fa_i8_1s_bc128_w512_alias_fwht64_pk
                                                            : ps.v43c_fa_i8_bc128_w512_alias_fwht64_pk;
            ggml_pipeline_request_descriptor_sets(ctx, p2, 1);
            ggml_vk_dispatch_pipeline(ctx, subctx, p2, { d_Q, d_KI8, d_VI8, d_SC, d_M, d_S, d_Y }, pc, { gx2, H_kv, 1u });
            ggml_vk_sync_buffers(ctx, subctx);
            ctx->prealloc_y_last_pipeline_used = p2.get();
            ctx->prealloc_y_last_tensor_used = mul_node;
            ctx->prealloc_y_last_k_padded = false;
            st.sig_map.erase(snode); st.sig_active = nullptr; st.sig_dirty = false; st.sig_is_f16 = false;
            st.skip.insert(mul_node);
            if (extra_skip) for (const ggml_tensor *es : *extra_skip) st.skip.insert(es);
            static std::atomic_flag s_fa43f=ATOMIC_FLAG_INIT, s_fa43f2=ATOMIC_FLAG_INIT;
            auto *fl = is_w512 ? &s_fa43f : &s_fa43f2;
            if (!fl->test_and_set(std::memory_order_relaxed))
                GGML_LOG_INFO("B390 %s hit %s N_q=%u KV=%u mask=%d\n", (f_v47_fa_pf() > 0) ? "V4.7" : "V4.3d", p2->name.c_str(), N_q, KV, (int)(mask != nullptr));
            return true;
        }
        vk_subbuffer d_O = ggml_vk_tensor_subbuffer(ctx, dst);
        vk_pipeline p2 = use_v43_fa
            ? (v43_fa == 6  ? ps.v43_fa_i8_bc128_exp    :
               v43_fa == 7  ? ps.v43_fa_i8_bc128_schr   :
               v43_fa == 8  ? ps.v43_fa_i8_bc128_poly2  :
               v43_fa == 9  ? ps.v43_fa_i8_1s_bc128_exp :
               v43_fa == 10 ? ps.v43_fa_i8_1s_bc128_schr:
               v43_fa == 11 ? ps.v43_fa_i8_1s_bc128_poly2:
               (v43_fa == 16 && !is_w512) ? ps.v43_fa_i8_1s_bc128_exp :
               (f_v47_fa_pf() > 0 && is_w512 && (v43_fa == 12 || v43_fa == 13 || v43_fa == 16) && ps.v47_fa_i8_1s_bc128_w512_ch32) ? ps.v47_fa_i8_1s_bc128_w512_ch32 :
               (f_v46_fa_pf() > 0 && is_w512 && (v43_fa == 12 || v43_fa == 13 || v43_fa == 16) && ps.v46_fa_i8_1s_bc128_w512_p8) ? ps.v46_fa_i8_1s_bc128_w512_p8 :
               (v43_fa == 12 || v43_fa == 13 || v43_fa == 16) ? ps.v43c_fa_i8_1s_bc128_w512_alias :
                              ps.v43c_fa_i8_bc128_w512_alias)
            : (is_bc32 ? ps.fa_i8_bc32 : ps.fa_i8_bc64);
        ggml_pipeline_request_descriptor_sets(ctx, p2, 1);
        ggml_vk_dispatch_pipeline(ctx, subctx, p2, { d_Q, d_KI8, d_VI8, d_SC, d_M, d_O }, pc, { gx2, H_kv, 1u });
        ggml_vk_sync_buffers(ctx, subctx);
        if (use_v43_fa) {
            static std::atomic_flag s_fai = ATOMIC_FLAG_INIT;
            if (!s_fai.test_and_set(std::memory_order_relaxed))
                GGML_LOG_INFO("B390 %s hit %s N_q=%u KV=%u mask=%d\n", (f_v47_fa_pf() > 0 && is_w512) ? "V4.7" : "V4.3c", p2->name.c_str(), N_q, KV, (int)(mask != nullptr));
        }
    }
    return true;
}

static bool try_fa_i8(ggml_backend_vk_context *ctx, vk_context &subctx,
                      const ggml_tensor *q, const ggml_tensor *k, const ggml_tensor *v,
                      const ggml_tensor *mask, const ggml_tensor *sinks, ggml_tensor *dst) {
    return try_fa_i8_impl(ctx, subctx, q, k, v, mask, sinks, dst, false, nullptr, nullptr);
}

static bool try_fa_fused_sig(ggml_backend_vk_context *ctx, vk_context &subctx,
                             const ggml_cgraph *cgraph, int node_idx,
                             const ggml_tensor *q, const ggml_tensor *k, const ggml_tensor *v,
                             const ggml_tensor *mask, const ggml_tensor *sinks, ggml_tensor *node) {
    if (f_v47_fuse_dec() > 0 && try_fa_dec_split_cg(ctx, subctx, cgraph, node_idx, q, k, v, mask, sinks, node)) return true;
    const bool fa43_fwht = (f_v43_fa_mode() == 13 || f_v43_fa_mode() == 15 || f_v43_fa_mode() == 16);
    if (!fa43_fwht && (f_v42_fa_msig() <= 0 || f_v40_fa_i8() != 3 || f_v43_fa_mode() > 0)) return false;
    state_t &st = get_state(ctx);
    static int s_ms_dbg = 0;
    const bool dbg = (q->ne[1] >= 129 && s_ms_dbg < 3);
    if (!st.sig_active || !st.sig_is_f16) {
        if (dbg) { ++s_ms_dbg; GGML_LOG_INFO("B390 V4.2 msig skip: sig_active=%p f16=%d N=%lld\n", (const void*)st.sig_active, (int)st.sig_is_f16, (long long)q->ne[1]); }
        return false;
    }
    const ggml_tensor *cur_alias = node;
    std::vector<const ggml_tensor *> ex_skip;
    bool fuse_fwht64 = false;
    int m_idx = -1, n_idx = -1;
    // Match: FLASH_ATTN_EXT -> RESHAPE* -> [RESHAPE(64,*) -> MUL_MAT(HADAMARD,64) -> RESHAPE(4096,N)] -> MUL(sig_active) -> MUL_MAT(wo)
    for (int j = node_idx + 1; j < cgraph->n_nodes && j < node_idx + 24; ++j) {
        ggml_tensor *cn = cgraph->nodes[j];
        if (st.skip.count(cn)) continue;
        if (cn->op == GGML_OP_RESHAPE && cn->src[0] == cur_alias) {
            if (count_consumers(cgraph, j + 1, cn) != 1u || (cn->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
            ex_skip.push_back(cn); cur_alias = cn; continue;
        }
        if (!fuse_fwht64 && cn->op == GGML_OP_MUL_MAT && cn->src[1] == cur_alias && cn->src[2] == nullptr &&
            ggml_get_op_params_i32(cn, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
            cn->src[0] && cn->src[0]->ne[0] == 64 && cn->ne[0] == 64 && cn->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(cn) && !(cn->flags & GGML_TENSOR_FLAG_OUTPUT) &&
            count_consumers(cgraph, j + 1, cn) == 1u) {
            fuse_fwht64 = true; ex_skip.push_back(cn); cur_alias = cn; continue;
        }
        if (cn->src[0] == cur_alias || cn->src[1] == cur_alias) { m_idx = j; break; }
        return false; // bail if any unexpected op sits in between
    }
    if (m_idx >= 0) {
        ggml_tensor *mt = cgraph->nodes[m_idx];
        for (int j = m_idx + 1; j < cgraph->n_nodes && j < m_idx + 8; ++j) {
            const ggml_tensor *cn = cgraph->nodes[j];
            if (st.skip.count(cn)) continue;
            if (cn->src[0] == mt || cn->src[1] == mt) { n_idx = j; break; }
            return false;
        }
    }
    if (m_idx < 0 || n_idx < 0) return false;
    ggml_tensor *mul = cgraph->nodes[m_idx];
    const ggml_tensor *next = cgraph->nodes[n_idx];
    if (mul->op != GGML_OP_MUL || (mul->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
    const bool ok_ops = (mul->src[0] == cur_alias && mul->src[1] == st.sig_active) || (mul->src[1] == cur_alias && mul->src[0] == st.sig_active);
    if (!ok_ops || !ggml_is_contiguous(mul) || mul->type != GGML_TYPE_F32 || mul->ne[0] != 4096 || mul->ne[2] != 1 || mul->ne[3] != 1) return false;
    if (next->op != GGML_OP_MUL_MAT || next->src[1] != mul || next->src[2] != nullptr) return false;
    const uint32_t N = (uint32_t)mul->ne[1];
    if (N < 129u || N > 512u || (N <= 256u && (N & 15u) != 0u) || !q45_i8_hit(next->src[0]->type, (uint32_t)next->src[0]->ne[1], 4096u)) return false;
    if (count_consumers(cgraph, node_idx + 1, node) != 1u || count_consumers(cgraph, m_idx + 1, mul) != 1u) return false;
    return try_fa_i8_impl(ctx, subctx, q, k, v, mask, sinks, node, true, st.sig_active, mul, fuse_fwht64, &ex_skip);
}

// 0d. V4.2 BF16 matmul -> RMS shadow path (attn_o & ffn_down N in 257..512 -> st.cur_bf16!)
static bool try_mm_to_bf16(ggml_backend_vk_context *ctx, vk_context &subctx,
                           const ggml_cgraph *cgraph, int node_idx) {
    if (f_v50_rms_opt() >= 2 && f_v40_mm512() > 0 && f_rms_fuse() > 0 && f_v42_bf16() <= 0 &&
        !ctx->epilogue && ctx->num_additional_fused_ops == 0 && node_idx + 5 < cgraph->n_nodes) {
        ggml_tensor *mm = cgraph->nodes[node_idx];
        const ggml_tensor *w = mm->src[0], *x = mm->src[1];
        if (mm->op == GGML_OP_MUL_MAT && mm->src[2] == nullptr && !(mm->flags & GGML_TENSOR_FLAG_OUTPUT) &&
            w && x && x->type == GGML_TYPE_F32 && mm->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(w) && ggml_is_contiguous(x) && ggml_is_contiguous(mm) &&
            w->ne[1] == 6656 && (w->ne[0] == 4096 || w->ne[0] == 19968) && x->ne[1] > 256 && x->ne[1] <= 512) {
            const ggml_type t = w->type;
            const bool is_q3 = (t == GGML_TYPE_Q3_K && v35_rt::f_q3k() > 0 && f_q3k_dirb() > 0);
            const bool is_q4 = (t == GGML_TYPE_Q4_K && q45_i8_hit(t, 6656u, (uint32_t)w->ne[0]));
            const bool is_q5 = (t == GGML_TYPE_Q5_K && q45_i8_hit(t, 6656u, (uint32_t)w->ne[0]));
            const uint32_t K = (uint32_t)w->ne[0], M = 6656u, N = (uint32_t)x->ne[1];
            const int pk_bit = is_q3 ? 2 : (K == 4096u ? 16 : 4);
            const bool pk_ok = ((f_v43_pack_b() & pk_bit) != 0) && ((f_v43_r4c1() & pk_bit) != 0) && ((f_v43_pf2_mask() & pk_bit) != 0);
            const ggml_tensor *rms = cgraph->nodes[node_idx+1], *mul = cgraph->nodes[node_idx+2], *add = cgraph->nodes[node_idx+3];
            const ggml_tensor *n_rms = cgraph->nodes[node_idx+4], *n_mul = cgraph->nodes[node_idx+5];
            bool chain_ok = (is_q3 || is_q4 || is_q5) && pk_ok && f_v48_serp_pf() > 0 && f_v43_fuse_pk() != 0 && f_v43_sumb() <= 0 && f_v44_res16() <= 0 &&
                            rms->op == GGML_OP_RMS_NORM && rms->src[0] == mm && mul->op == GGML_OP_MUL && add->op == GGML_OP_ADD &&
                            n_rms->op == GGML_OP_RMS_NORM && n_rms->src[0] == add && n_mul->op == GGML_OP_MUL &&
                            !(rms->flags & GGML_TENSOR_FLAG_OUTPUT) && !(mul->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                            !(n_rms->flags & GGML_TENSOR_FLAG_OUTPUT) && !(n_mul->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                            count_consumers(cgraph, node_idx+1, mm) == 1u &&
                            count_consumers(cgraph, node_idx+2, rms) == 1u &&
                            count_consumers(cgraph, node_idx+3, mul) == 1u &&
                            count_consumers(cgraph, node_idx+5, n_rms) == 1u &&
                            (mul->src[0] == rms || mul->src[1] == rms) && (add->src[0] == mul || add->src[1] == mul) &&
                            (n_mul->src[0] == n_rms || n_mul->src[1] == n_rms) &&
                            add->type == GGML_TYPE_F32 && ggml_is_contiguous(add);
            if (chain_ok) {
                const ggml_tensor *res_in = (add->src[0] == mul) ? add->src[1] : add->src[0];
                chain_ok = res_in && res_in->type == GGML_TYPE_F32 && ggml_is_contiguous(res_in) && (add->data == res_in->data || !ggml_vk_tensors_overlap(add, res_in, false));
            }
            bool ok_tgt = false;
            if (chain_ok) {
                uint32_t nc = 0u;
                for (int j = node_idx + 6; j < cgraph->n_nodes; ++j) {
                    const ggml_tensor *cn = cgraph->nodes[j];
                    for (int sl = 0; sl < GGML_MAX_SRC; ++sl) if (cn->src[sl] == n_mul) {
                        if (cn->op != GGML_OP_MUL_MAT || sl != 1 || cn->src[2] != nullptr) { ok_tgt = false; j = cgraph->n_nodes; break; }
                        const ggml_type wt = cn->src[0]->type;
                        if (wt == GGML_TYPE_IQ3_S && cn->src[0]->extra == &iq_runtime::layout && cn->src[0]->ne[0] == 6656 && cn->src[0]->ne[1] == 19968) { ok_tgt = true; ++nc; }
                        else if (f_v40_qg_i8() > 0 && f_qg_fuse() > 0 && (wt == GGML_TYPE_Q4_K || wt == GGML_TYPE_Q5_K || wt == GGML_TYPE_Q8_0)) { ok_tgt = true; ++nc; }
                        else { ok_tgt = false; j = cgraph->n_nodes; break; }
                    }
                }
                ok_tgt = ok_tgt && nc >= 2u;
            }
            if (chain_ok && ok_tgt) {
                pipes_t &ps = get_pipes(ctx->device);
                vk_pipeline p16 = is_q3 ? ps.v50_q3k_pk_r4c1_pf2_f16x : (is_q5 ? ps.v50_q5k_pk_r4c1_pf2_f16x : ps.v50_q4k_pk_r4c1_pf2_f16x);
                if (p16) {
                    v35_rt::pipes_t &ps35 = v35_rt::get_pipes(ctx->device);
                    state_t &st = get_state(ctx);
                    const uint32_t npad16 = pad16(N);
                    const uint64_t boff = (uint64_t(K) * npad16) / 4u;
                    const uint64_t y_bytes = uint64_t(K) * npad16 + uint64_t(K / 256u) * npad16 * 4u;
                    const bool y_has_pk_clean = (ctx->prealloc_y_last_tensor_used == x && !ctx->prealloc_y_last_k_padded &&
                        ((ps.v43c_fp16_to_pk && ctx->prealloc_y_last_pipeline_used == ps.v43c_fp16_to_pk.get()) ||
                         (ps.v43c_fwht64_msig16_pk && ctx->prealloc_y_last_pipeline_used == ps.v43c_fwht64_msig16_pk.get()) ||
                         (ps.v50_fa_pf_p2_w256_db_fwht64_pk && ctx->prealloc_y_last_pipeline_used == ps.v50_fa_pf_p2_w256_db_fwht64_pk.get()) ||
                         (ps.v47_fa_i8_1s_bc128_w512_ch32_fwht64_pk && ctx->prealloc_y_last_pipeline_used == ps.v47_fa_i8_1s_bc128_w512_ch32_fwht64_pk.get()) ||
                         (ps.v47_fa_i8_1s_bc128_w256_ch32_fwht64_pk && ctx->prealloc_y_last_pipeline_used == ps.v47_fa_i8_1s_bc128_w256_ch32_fwht64_pk.get()) ||
                         (ps.v46_fa_i8_1s_bc128_w512_p8_fwht64_pk && ctx->prealloc_y_last_pipeline_used == ps.v46_fa_i8_1s_bc128_w512_p8_fwht64_pk.get()) ||
                         (ps.v46_fa_i8_1s_bc128_w256_p8_fwht64_pk && ctx->prealloc_y_last_pipeline_used == ps.v46_fa_i8_1s_bc128_w256_p8_fwht64_pk.get())));
                    if (ctx->prealloc_size_y < y_bytes) { ctx->prealloc_size_y = y_bytes; ggml_vk_preallocate_buffers(ctx, subctx); }
                    vk_subbuffer d_Y = { ctx->prealloc_y, 0, y_bytes };
                    if (!y_has_pk_clean && (ctx->prealloc_y_last_pipeline_used != ps35.q8_256.get() || ctx->prealloc_y_last_tensor_used != x || ctx->prealloc_y_last_k_padded)) {
                        if (ctx->prealloc_y_need_sync) ggml_vk_sync_buffers(ctx, subctx);
                        ggml_pipeline_request_descriptor_sets(ctx, ps35.q8_256, 1);
                        iq_v33::push_t qpc = { K, N, (uint32_t)boff, 0u };
                        ggml_vk_dispatch_pipeline(ctx, subctx, ps35.q8_256, { ggml_vk_tensor_subbuffer(ctx, x), d_Y }, qpc, { K / 256u, N, 1u });
                        ggml_vk_sync_buffers(ctx, subctx);
                        ctx->prealloc_y_last_pipeline_used = ps35.q8_256.get(); ctx->prealloc_y_last_tensor_used = x; ctx->prealloc_y_last_k_padded = false;
                    }
                    vk_subbuffer d_PK = y_has_pk_clean ? d_Y : pack_b_buf(ctx, subctx, ps, st, d_Y, K, N, npad16);
                    const size_t x16_bytes = size_t(M) * N * 2u;
                    ensure_buf(ctx->device, st, st.x_f16_buf, st.x_f16_sz, x16_bytes, 8u << 20);
                    if (st.x_f16_dirty) ggml_vk_sync_buffers(ctx, subctx);
                    vk_subbuffer d_X16 = { st.x_f16_buf, 0, x16_bytes };
                    iq_v33::push_t pc = { M, N, K, (uint32_t)boff };
                    ggml_pipeline_request_descriptor_sets(ctx, p16, 1);
                    ggml_vk_dispatch_pipeline(ctx, subctx, p16, { ggml_vk_tensor_subbuffer(ctx, w), d_Y, d_X16, d_PK }, pc, { 1u, M / 64u, 1u });
                    ctx->prealloc_y_need_sync = true;
                    st.x_f16_src = mm; st.x_f16_bytes = x16_bytes; st.x_f16_dirty = true;
                    static std::atomic_flag s_f16q3=ATOMIC_FLAG_INIT, s_f16q4=ATOMIC_FLAG_INIT, s_f16q5=ATOMIC_FLAG_INIT;
                    auto *fl = is_q3 ? &s_f16q3 : (is_q5 ? &s_f16q5 : &s_f16q4);
                    if (!fl->test_and_set(std::memory_order_relaxed))
                        GGML_LOG_INFO("B390 V5.0 hit %s M=%u N=%u K=%u\n", p16->name.c_str(), M, N, K);
                    return true;
                }
            }
        }
    }
    if (f_v42_bf16() <= 0 || f_v40_mm512() <= 0 || f_rms_fuse() <= 0) return false;
    if (ctx->epilogue || ctx->num_additional_fused_ops != 0) return false;
    if (node_idx + 5 >= cgraph->n_nodes) return false;
    ggml_tensor *mm = cgraph->nodes[node_idx];
    if (mm->op != GGML_OP_MUL_MAT || mm->src[2] != nullptr || (mm->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
    const ggml_tensor *w = mm->src[0], *x = mm->src[1];
    if (!w || !x || x->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(mm)) return false;
    const uint32_t K = (uint32_t)w->ne[0], M = (uint32_t)w->ne[1], N = (uint32_t)x->ne[1];
    if (M != 6656u || N <= 256u || N > 512u || (K != 4096u && K != 19968u)) return false;
    const ggml_type t = w->type;
    const bool is_q3 = (t == GGML_TYPE_Q3_K && v35_rt::f_q3k() > 0 && f_q3k_dirb() > 0);
    const bool is_q45 = q45_i8_hit(t, M, K);
    if (!is_q3 && !is_q45) return false;
    if (f_v42_q864() >= 2 && K == 19968u && (t == GGML_TYPE_Q3_K || t == GGML_TYPE_Q4_K)) return false; // handled by q8_64 path
    // Verify next 5 nodes exactly match try_fuse_rms(is_post_add) with q8_256 target!
    const ggml_tensor *rms = cgraph->nodes[node_idx + 1], *mul = cgraph->nodes[node_idx + 2], *add = cgraph->nodes[node_idx + 3];
    const ggml_tensor *n_rms = cgraph->nodes[node_idx + 4], *n_mul = cgraph->nodes[node_idx + 5];
    if (rms->op != GGML_OP_RMS_NORM || rms->src[0] != mm || mul->op != GGML_OP_MUL || add->op != GGML_OP_ADD) return false;
    if (n_rms->op != GGML_OP_RMS_NORM || n_rms->src[0] != add || n_mul->op != GGML_OP_MUL) return false;
    if (count_consumers(cgraph, node_idx + 1, mm) != 1u) return false;
    if (count_consumers(cgraph, node_idx + 2, rms) != 1u || (rms->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
    if (count_consumers(cgraph, node_idx + 3, mul) != 1u || (mul->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
    if (count_consumers(cgraph, node_idx + 5, n_rms) != 1u || (n_rms->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
    if (n_mul->flags & GGML_TENSOR_FLAG_OUTPUT) return false;
    // Confirm n_mul feeds IQ3_S or (QG_I8 attn_q+g)
    bool ok_target = false;
    for (int j = node_idx + 6; j < cgraph->n_nodes; ++j) {
        const ggml_tensor *c = cgraph->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) if (c->src[s] == n_mul) {
            if (c->op != GGML_OP_MUL_MAT || s != 1 || c->src[2] != nullptr) return false;
            const ggml_type wt = c->src[0]->type;
            if (wt == GGML_TYPE_IQ3_S && c->src[0]->extra == &iq_runtime::layout && c->src[0]->ne[0] == 6656 && c->src[0]->ne[1] == 19968) ok_target = true;
            else if (f_v40_qg_i8() > 0 && f_qg_fuse() > 0 && (wt == GGML_TYPE_Q4_K || wt == GGML_TYPE_Q5_K || wt == GGML_TYPE_Q8_0)) ok_target = true;
            else return false;
        }
    }
    if (!ok_target) return false;

    pipes_t &ps = get_pipes(ctx->device);
    v35_rt::pipes_t &ps35 = v35_rt::get_pipes(ctx->device);
    state_t &st = get_state(ctx);
    const uint32_t npad16 = pad16(N);
    const uint64_t boff = (uint64_t(K) * npad16) / 4u;
    const uint64_t y_bytes = uint64_t(K) * npad16 + uint64_t(K / 256u) * npad16 * 4u;
    if (ctx->prealloc_size_y < y_bytes) { ctx->prealloc_size_y = y_bytes; ggml_vk_preallocate_buffers(ctx, subctx); }
    vk_subbuffer d_Y = { ctx->prealloc_y, 0, y_bytes };
    if (ctx->prealloc_y_last_pipeline_used != ps35.q8_256.get() || ctx->prealloc_y_last_tensor_used != x || ctx->prealloc_y_last_k_padded) {
        if (ctx->prealloc_y_need_sync) ggml_vk_sync_buffers(ctx, subctx);
        ggml_pipeline_request_descriptor_sets(ctx, ps35.q8_256, 1);
        iq_v33::push_t qpc = { K, N, (uint32_t)boff, 0u };
        ggml_vk_dispatch_pipeline(ctx, subctx, ps35.q8_256, { ggml_vk_tensor_subbuffer(ctx, x), d_Y }, qpc, { K / 256u, N, 1u });
        ggml_vk_sync_buffers(ctx, subctx);
        ctx->prealloc_y_last_pipeline_used = ps35.q8_256.get(); ctx->prealloc_y_last_tensor_used = x; ctx->prealloc_y_last_k_padded = false;
    }
    const size_t bf_bytes = size_t(M) * N * 2u;
    ensure_buf(ctx->device, st, st.cur_bf16, st.cur_bf16_sz, bf_bytes, 8u << 20);
    if (st.cur_bf16_dirty) ggml_vk_sync_buffers(ctx, subctx);
    vk_subbuffer d_BF = { st.cur_bf16, 0, bf_bytes };
    vk_pipeline p = is_q3 ? ps.q3k_512_bf16 : ((t == GGML_TYPE_Q5_K) ? ps.q5k_512_bf16 : ps.q4k_512_bf16);
    ggml_pipeline_request_descriptor_sets(ctx, p, 1);
    iq_v33::push_t pc = { M, N, K, (uint32_t)boff };
    ggml_vk_dispatch_pipeline(ctx, subctx, p, { ggml_vk_tensor_subbuffer(ctx, w), d_Y, d_BF }, pc, { 1u, M / 64u, 1u });
    ctx->prealloc_y_need_sync = true;
    st.cur_bf16_src = mm; st.cur_bf16_bytes = bf_bytes; st.cur_bf16_dirty = true;
    static std::atomic_flag s_bf = ATOMIC_FLAG_INIT;
    if (!s_bf.test_and_set(std::memory_order_relaxed))
        GGML_LOG_INFO("B390 V4.2 hit %s M=%u N=%u K=%u\n", p->name.c_str(), M, N, K);
    return true;
}

// 1. RMS_NORM_MUL_ADD (+ next RMS_NORM_MUL) OR standalone RMS_NORM_MUL

static bool try_fuse_rms_dec(ggml_backend_vk_context * ctx, vk_context & subctx,
                             const ggml_cgraph * cgraph, int node_idx) {
    if (f_v46_rms_dec() <= 0 || ctx->num_additional_fused_ops != 2) return false;
    if (node_idx + 4 >= cgraph->n_nodes) return false;
    const ggml_tensor * rms = cgraph->nodes[node_idx];
    const ggml_tensor * mul = cgraph->nodes[node_idx + 1];
    ggml_tensor * add       = cgraph->nodes[node_idx + 2];
    const ggml_tensor * n_rms = cgraph->nodes[node_idx + 3];
    ggml_tensor * n_mul       = cgraph->nodes[node_idx + 4];
    if (mul->op != GGML_OP_MUL || add->op != GGML_OP_ADD || n_rms->op != GGML_OP_RMS_NORM || n_mul->op != GGML_OP_MUL) return false;
    if (mul->src[0] != rms && mul->src[1] != rms) return false;
    if (add->src[0] != mul && add->src[1] != mul) return false;
    if (n_rms->src[0] != add || (n_mul->src[0] != n_rms && n_mul->src[1] != n_rms)) return false;
    const ggml_tensor * x = rms->src[0];
    if (!x || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[0] != 6656 || !v47_dec_n_ok((uint32_t)x->ne[1]) || x->ne[2] != 1 || x->ne[3] != 1) return false;
    const uint32_t dec_n = (uint32_t)x->ne[1];
    const ggml_tensor * w_post = (mul->src[0] == rms) ? mul->src[1] : mul->src[0];
    const ggml_tensor * res_in = (add->src[0] == mul) ? add->src[1] : add->src[0];
    const ggml_tensor * w_pre  = (n_mul->src[0] == n_rms) ? n_mul->src[1] : n_mul->src[0];
    if (!w_post || !res_in || !w_pre || w_post->type != GGML_TYPE_F32 || res_in->type != GGML_TYPE_F32 || w_pre->type != GGML_TYPE_F32) return false;
    if (w_post->ne[0] != 6656 || w_pre->ne[0] != 6656 || res_in->ne[0] != 6656 || res_in->ne[1] != (int64_t)dec_n || add->ne[0] != 6656 || add->ne[1] != (int64_t)dec_n || n_mul->ne[0] != 6656 || n_mul->ne[1] != (int64_t)dec_n) return false;
    if (!ggml_is_contiguous(w_post) || !ggml_is_contiguous(res_in) || !ggml_is_contiguous(w_pre) || !ggml_is_contiguous(add) || !ggml_is_contiguous(n_mul)) return false;
    if (add->data != x->data && ggml_vk_tensors_overlap(add, x, false)) return false;
    if (add->data != res_in->data && ggml_vk_tensors_overlap(add, res_in, false)) return false;
    if ((rms->flags | mul->flags | n_rms->flags | n_mul->flags) & GGML_TENSOR_FLAG_OUTPUT) return false;
    if (count_consumers(cgraph, node_idx + 1, rms) != 1u || count_consumers(cgraph, node_idx + 2, mul) != 1u || count_consumers(cgraph, node_idx + 4, n_rms) != 1u) return false;
    int kind = 0; uint32_t n_cons = 0; int last_c = node_idx + 4;
    for (int j = node_idx + 5; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * c = cgraph->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) if (c->src[s] == n_mul) {
            if (c->op != GGML_OP_MUL_MAT || s != 1 || c->src[2] != nullptr || c->type != GGML_TYPE_F32 || !ggml_is_contiguous(c)) return false;
            const ggml_type wt = c->src[0]->type;
            int tk = 0;
            if (wt == GGML_TYPE_IQ3_S && c->src[0]->extra == &iq_runtime::layout && c->src[0]->ne[0] == 6656 && c->src[0]->ne[1] == 19968) tk = 1;
            else if (f_v46_dec_gemm() > 0 && (((wt == GGML_TYPE_Q4_K || wt == GGML_TYPE_Q5_K) && c->src[0]->ne[0] == 6656 && c->src[0]->ne[1] >= 4096) ||
                     (wt == GGML_TYPE_Q8_0 && c->src[0]->ne[0] == 6656 && c->src[0]->ne[1] == 256))) tk = 2;
            else return false;
            if (kind != 0 && kind != tk) return false;
            kind = tk; ++n_cons; if (j > last_c) last_c = j;
        }
    }
    if (kind == 0 || n_cons < 2u || last_c > node_idx + 40) {
        static std::atomic_flag s_rej1 = ATOMIC_FLAG_INIT;
        if (!s_rej1.test_and_set(std::memory_order_relaxed))
            GGML_LOG_INFO("B390 V4.6 rms_dec rejectA kind=%d n_cons=%u dist=%d\n", kind, n_cons, last_c - node_idx);
        return false;
    }
    // Ensure no intervening node before last_c touches prealloc_y!
    for (int j = node_idx + 5; j < last_c; ++j) {
        const ggml_tensor * c = cgraph->nodes[j];
        bool is_cons = (c->op == GGML_OP_MUL_MAT && c->src[1] == n_mul);
        bool safe_small = ((c->op == GGML_OP_RMS_NORM || c->op == GGML_OP_MUL || c->op == GGML_OP_ADD) && c->ne[0] == 128);
        bool safe_f32_mm = (c->op == GGML_OP_MUL_MAT && c->src[0] && c->src[1] && c->src[2] == nullptr &&
                            c->src[0]->type == GGML_TYPE_F32 && c->src[0]->ne[0] <= 128 && c->src[1]->type == GGML_TYPE_F32 && c->type == GGML_TYPE_F32);
        bool safe_op = (c->op == GGML_OP_SET_ROWS || c->op == GGML_OP_RESHAPE || c->op == GGML_OP_VIEW ||
                        c->op == GGML_OP_TRANSPOSE || c->op == GGML_OP_PERMUTE || c->op == GGML_OP_CONT ||
                        c->op == GGML_OP_ROPE || c->op == GGML_OP_UNARY || safe_small || safe_f32_mm);
        if (!is_cons && !safe_op) {
            static std::atomic_flag s_rej2 = ATOMIC_FLAG_INIT;
            if (kind == 2 && !s_rej2.test_and_set(std::memory_order_relaxed))
                GGML_LOG_INFO("B390 V4.6 rms_dec rejectB op=%d (%s) ne0=%lld j=%d dist=%d\n", (int)c->op, ggml_op_name(c->op), (long long)c->ne[0], j - node_idx, last_c - node_idx);
            return false;
        }
    }
    const bool use_ds = (kind == 2);
    const uint32_t K = 6656u, N = dec_n;
    const uint32_t boff = (K * N) / 4u;
    const uint64_t y_bytes = uint64_t(K) * N + uint64_t(K / 32u) * N * (use_ds ? 8u : 4u);
    if (ctx->prealloc_size_y < y_bytes) { ctx->prealloc_size_y = y_bytes; ggml_vk_preallocate_buffers(ctx, subctx); }
    if (ctx->prealloc_y_need_sync) ggml_vk_sync_buffers(ctx, subctx);
    pipes_t &ps = get_pipes(ctx->device);
    iq_v33::pipes_t &ps33 = iq_v33::get_pipes(ctx->device);
    state_t &st = get_state(ctx);
    vk_subbuffer d_Y = { ctx->prealloc_y, 0, y_bytes };
    vk_pipeline p = (N == 8u) ? (use_ds ? ps.v47_rms_add_rms_n8_q8ds : ps.v47_rms_add_rms_n8_q8)
                              : (use_ds ? ps.v46_rms_add_rms_n7_q8ds : ps.v46_rms_add_rms_n7_q8);
    push6_t pc = { K, N, boff, *(const float *)rms->op_params, *(const float *)n_rms->op_params, 0u };
    ggml_pipeline_request_descriptor_sets(ctx, p, 1);
    ggml_vk_dispatch_pipeline(ctx, subctx, p,
        { ggml_vk_tensor_subbuffer(ctx, x), ggml_vk_tensor_subbuffer(ctx, w_post),
          ggml_vk_tensor_subbuffer(ctx, res_in), ggml_vk_tensor_subbuffer(ctx, w_pre),
          ggml_vk_tensor_subbuffer(ctx, add), d_Y }, pc, { N, 1u, 1u });
    ggml_vk_sync_buffers(ctx, subctx);
    ctx->do_add_rms_partials = false; ctx->do_add_rms_partials_offset_calculation = false;
    ctx->prealloc_y_last_pipeline_used = (use_ds ? ps33.q8_soa_ds : ps33.q8_soa).get();
    ctx->prealloc_y_last_tensor_used = n_mul;
    ctx->prealloc_y_last_k_padded = false;
    st.skip.insert(cgraph->nodes[node_idx + 3]); st.skip.insert(cgraph->nodes[node_idx + 4]);
    static std::atomic_flag s_r7a = ATOMIC_FLAG_INIT, s_r7b = ATOMIC_FLAG_INIT;
    auto *fl = use_ds ? &s_r7b : &s_r7a;
    if (!fl->test_and_set(std::memory_order_relaxed))
        GGML_LOG_INFO("B390 V4.6 hit %s n_cons=%u\n", p->name.c_str(), n_cons);
    return true;
}


static bool v47_parse_sr_q4(ggml_backend_vk_context *ctx, const ggml_tensor *sr, uint32_t H, uint32_t N_q,
                            uint32_t &idx_stride, uint32_t &d_nb1_u16, uint32_t &d_nb2_u16) {
    if (!sr || sr->op != GGML_OP_SET_ROWS || sr->type != GGML_TYPE_Q4_0 || !sr->src[1]) return false;
    const ggml_tensor *idx = sr->src[1];
    if ((idx->type != GGML_TYPE_I64 && idx->type != GGML_TYPE_I32) || !ggml_is_contiguous(idx) || idx->ne[0] != N_q) return false;
    if (sr->nb[0] != 18 || (sr->nb[1] & 1u) != 0u || (sr->nb[2] & 1u) != 0u) return false;
    if ((ggml_vk_tensor_buffer_offset(ctx, sr) & 1u) != 0u || (ggml_vk_tensor_buffer_offset(ctx, idx) & 3u) != 0u) return false;
    if (sr->ne[0] == (int64_t)(128u * H) && sr->ne[2] == 1 && sr->ne[3] == 1) {
        d_nb1_u16 = (uint32_t)(sr->nb[1] / 2u);
        d_nb2_u16 = 36u;
    } else if (sr->ne[0] == 128 && sr->ne[2] == (int64_t)H && sr->ne[3] == 1) {
        d_nb1_u16 = (uint32_t)(sr->nb[1] / 2u);
        d_nb2_u16 = (uint32_t)(sr->nb[2] / 2u);
    } else {
        return false;
    }
    idx_stride = (idx->type == GGML_TYPE_I64) ? 2u : 1u;
    return true;
}

static bool try_fuse_qk_fwht_dec(ggml_backend_vk_context *ctx, vk_context &subctx,
                                 const ggml_cgraph *cgraph, int node_idx) {
    if (f_v47_fuse_dec() <= 0 || !(f_v47_fuse_mask() & (8|16|32|64))) return false;
    const ggml_tensor *rms = cgraph->nodes[node_idx];
    if (rms->op != GGML_OP_RMS_NORM || !rms->src[0] || rms->src[0]->ne[0] != 128 || rms->src[0]->ne[3] != 1) return false;
    const uint32_t H = (uint32_t)rms->src[0]->ne[1], N_q = (uint32_t)rms->src[0]->ne[2];
    if (!v47_dec_n_ok(N_q) || (H != 2u && H != 8u && H != 32u)) return false;
    const bool has_rope = (ctx->num_additional_fused_ops == 2);
    if (!has_rope && ctx->num_additional_fused_ops != 1) return false;
    if (node_idx + ctx->num_additional_fused_ops >= cgraph->n_nodes) return false;
    const ggml_tensor *x = rms->src[0];
    const ggml_tensor *mul = cgraph->nodes[node_idx + 1];
    if (x->type != GGML_TYPE_F32 || x->nb[0] != 4 || (x->nb[1] & 15u) || (x->nb[2] & 15u) || (ggml_vk_tensor_buffer_offset(ctx, x) & 15u)) return false;
    if (mul->op != GGML_OP_MUL || (mul->src[0] != rms && mul->src[1] != rms) || (rms->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
    const ggml_tensor *nw = (mul->src[0] == rms) ? mul->src[1] : mul->src[0];
    if (!nw || nw->type != GGML_TYPE_F32 || nw->ne[0] != 128 || !ggml_is_contiguous(nw) || (ggml_vk_tensor_buffer_offset(ctx, nw) & 15u)) return false;
    if (count_consumers(cgraph, node_idx + 1, rms) != 1u) return false;
    const ggml_tensor *tail = mul;
    const ggml_tensor *rope = nullptr, *pos = nullptr;
    float theta_scale = 0.0f, freq_scale = 1.0f, attn_factor = 1.0f;
    if (has_rope) {
        rope = cgraph->nodes[node_idx + 2];
        if (rope->op != GGML_OP_ROPE || rope->src[0] != mul || !rope->src[1] || rope->src[2] != nullptr) return false;
        if ((mul->flags & GGML_TENSOR_FLAG_OUTPUT) || count_consumers(cgraph, node_idx + 2, mul) != 1u) return false;
        const int32_t *rp = (const int32_t *)rope->op_params;
        const float   *rf = (const float   *)rope->op_params;
        if (rp[1] != 128 || rp[2] != 0 || rp[15] != 0 || rf[7] != 0.0f) return false;
        pos = rope->src[1];
        if (pos->type != GGML_TYPE_I32 || !ggml_is_contiguous(pos) || pos->ne[0] < (int64_t)N_q || (ggml_vk_tensor_buffer_offset(ctx, pos) & 3u)) return false;
        theta_scale = powf(rf[5], -2.0f / float(rp[1]));
        freq_scale  = rf[6];
        attn_factor = rf[8];
        tail = rope;
    }
    if ((tail->flags & GGML_TENSOR_FLAG_OUTPUT) || count_consumers(cgraph, node_idx + ctx->num_additional_fused_ops + 1, tail) != 1u) return false;

    auto is_view_op = [](ggml_op op) {
        return op == GGML_OP_RESHAPE || op == GGML_OP_VIEW || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
    };
    auto uses_t = [](const ggml_tensor *n, const ggml_tensor *t) {
        for (int s = 0; s < GGML_MAX_SRC; ++s) if (n->src[s] == t) return true;
        return false;
    };
    auto is_alias_op = [](const ggml_tensor *cn, const ggml_tensor *cur) {
        if (cn->op == GGML_OP_RESHAPE) return true;
        if (cn->op == GGML_OP_VIEW && ggml_is_contiguous(cn) && ggml_nelements(cn) == ggml_nelements(cur) && cn->view_offs == 0) return true;
        return false;
    };
    state_t &st = get_state(ctx);
    const ggml_tensor *cur = tail;
    ggml_tensor *fwht = nullptr;
    int fwht_idx = -1;
    std::vector<const ggml_tensor *> ex_skip;
    const int add_n = ctx->num_additional_fused_ops;
    for (int j = node_idx + add_n + 1; j < cgraph->n_nodes && j < node_idx + 48; ++j) {
        ggml_tensor *cn = cgraph->nodes[j];
        if (st.skip.count(cn)) continue;
        if (!uses_t(cn, cur)) continue;
        if (is_alias_op(cn, cur) && cn->src[0] == cur && !(cn->flags & GGML_TENSOR_FLAG_OUTPUT) && count_consumers(cgraph, j + 1, cn) == 1u) {
            ex_skip.push_back(cn); cur = cn; continue;
        }
        if (cn->op == GGML_OP_MUL_MAT && cn->src[1] == cur && cn->src[2] == nullptr &&
            ggml_get_op_params_i32(cn, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
            cn->src[0] && cn->src[0]->ne[0] == 128 && cn->ne[0] == 128 && cn->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(cn) && (uint64_t)ggml_nelements(cn) == uint64_t(H) * N_q * 128u) {
            fwht = cn; fwht_idx = j; ex_skip.push_back(cn); break;
        }
        static std::atomic_flag s_rjk = ATOMIC_FLAG_INIT, s_rjk2 = ATOMIC_FLAG_INIT;
        auto *fr = has_rope ? &s_rjk2 : &s_rjk;
        if (!fr->test_and_set(std::memory_order_relaxed))
            GGML_LOG_INFO("B390 V4.7 qk_fwht rejectA H=%u N=%u rope=%d next=%s ne=(%lld,%lld,%lld) offs=%zu hint=%d\n",
                          H, N_q, (int)has_rope, ggml_op_name(cn->op), (long long)cn->ne[0], (long long)cn->ne[1], (long long)cn->ne[2],
                          cn->view_offs, cn->op == GGML_OP_MUL_MAT ? ggml_get_op_params_i32(cn, 1) : -1);
        return false;
    }
    if (!fwht) {
        static std::atomic_flag s_rjn = ATOMIC_FLAG_INIT;
        if (has_rope && !s_rjn.test_and_set(std::memory_order_relaxed))
            GGML_LOG_INFO("B390 V4.7 qk_fwht reject_nofwht H=%u N=%u\n", H, N_q);
        return false;
    }
    for (int j = node_idx + add_n + 1; j < fwht_idx; ++j) {
        const ggml_tensor *cn = cgraph->nodes[j];
        if (!st.skip.count(cn) && !is_view_op(cn->op) && ggml_vk_tensors_overlap(cn, fwht, false)) return false;
    }

    // Optionally absorb RESHAPE/VIEW* -> SET_ROWS(Q4_0) for K!
    ggml_tensor *sr = nullptr;
    int sr_idx = -1;
    uint32_t idx_stride = 0, d_nb1_u16 = 0, d_nb2_u16 = 0;
    if (!(fwht->flags & GGML_TENSOR_FLAG_OUTPUT) && count_consumers(cgraph, fwht_idx + 1, fwht) == 1u) {
        const ggml_tensor *c2 = fwht;
        std::vector<const ggml_tensor *> sr_skip;
        for (int j = fwht_idx + 1; j < cgraph->n_nodes && j < fwht_idx + 32; ++j) {
            ggml_tensor *cn = cgraph->nodes[j];
            if (st.skip.count(cn)) continue;
            if (!uses_t(cn, c2)) continue;
            if (is_alias_op(cn, c2) && cn->src[0] == c2 && !(cn->flags & GGML_TENSOR_FLAG_OUTPUT) && count_consumers(cgraph, j + 1, cn) == 1u) {
                sr_skip.push_back(cn); c2 = cn; continue;
            }
            if (cn->op == GGML_OP_SET_ROWS && cn->src[0] == c2) {
                if (v47_parse_sr_q4(ctx, cn, H, N_q, idx_stride, d_nb1_u16, d_nb2_u16)) {
                    bool safe_sr = true;
                    for (int k = node_idx + add_n + 1; k < j; ++k) {
                        const ggml_tensor *iw = cgraph->nodes[k];
                        if (!st.skip.count(iw) && (iw == cn->src[1] || (!is_view_op(iw->op) && ggml_vk_tensors_overlap(iw, cn, false)))) {
                            safe_sr = false; break;
                        }
                    }
                    if (safe_sr) {
                        sr = cn; sr_idx = j;
                        for (const ggml_tensor *s : sr_skip) ex_skip.push_back(s);
                        ex_skip.push_back(sr);
                    }
                } else {
                    static std::atomic_flag s_rjsr = ATOMIC_FLAG_INIT;
                    if (!s_rjsr.test_and_set(std::memory_order_relaxed))
                        GGML_LOG_INFO("B390 V4.7 qk_sr reject H=%u sr_t=%d ne=(%lld,%lld,%lld) nb=(%zu,%zu,%zu) idx_t=%d\n",
                                      H, (int)cn->type, (long long)cn->ne[0], (long long)cn->ne[1], (long long)cn->ne[2],
                                      cn->nb[0], cn->nb[1], cn->nb[2], cn->src[1] ? (int)cn->src[1]->type : -1);
                }
            } else if (H != 32u) {
                static std::atomic_flag s_rjs2 = ATOMIC_FLAG_INIT;
                if (!s_rjs2.test_and_set(std::memory_order_relaxed))
                    GGML_LOG_INFO("B390 V4.7 k_sr reject_op H=%u next=%s ne=(%lld,%lld,%lld) offs=%zu\n",
                                  H, ggml_op_name(cn->op), (long long)cn->ne[0], (long long)cn->ne[1], (long long)cn->ne[2], cn->view_offs);
            }
            break;
        }
    }
    (void)sr_idx;
    const int fmask = f_v47_fuse_mask();
    if (sr && !(fmask & (has_rope ? 16 : 64))) return false;
    if (!sr && !(fmask & (has_rope ? 8 : 32))) return false;
    if (!sr && (ggml_vk_tensor_buffer_offset(ctx, fwht) & 15u) != 0u) return false;
    const ggml_tensor *q_perm = nullptr;
    size_t q_tmp_bytes = 0;
    if (!sr && ggml_vk_tensors_overlap(x, fwht, false)) {
        // Q's x and fwht overlap in-place! Redirect Q into st.q_fwht_tmp (zero-copy into try_fa_dec_split_cg!)
        if (st.q_redir_bytes > 0 || (fwht->flags & GGML_TENSOR_FLAG_OUTPUT) || count_consumers(cgraph, fwht_idx + 1, fwht) != 1u) return false;
        const ggml_tensor *c2 = fwht;
        const ggml_tensor *perm = nullptr;
        const ggml_tensor *fa = nullptr;
        for (int j = fwht_idx + 1; j < cgraph->n_nodes && j < fwht_idx + 32; ++j) {
            const ggml_tensor *cn = cgraph->nodes[j];
            if (st.skip.count(cn)) continue;
            if (!uses_t(cn, c2)) continue;
            if (!perm && is_alias_op(cn, c2) && cn->src[0] == c2 && !(cn->flags & GGML_TENSOR_FLAG_OUTPUT) && count_consumers(cgraph, j + 1, cn) == 1u) {
                c2 = cn; continue;
            }
            if (!perm && cn->op == GGML_OP_PERMUTE && cn->src[0] == c2 && !(cn->flags & GGML_TENSOR_FLAG_OUTPUT) && count_consumers(cgraph, j + 1, cn) == 1u) {
                perm = cn; c2 = cn; continue;
            }
            // A row-indexed operation can fall back to upstream attention.
            // It must always find Q in its original tensor in that case.
            if (cn->op == GGML_OP_FLASH_ATTN_EXT && cn->src[0] == c2 && cn->src[1] && cn->src[2] && !cn->src[5] &&
                cn->src[1]->type == GGML_TYPE_Q4_0 && cn->src[2]->type == GGML_TYPE_Q4_0 &&
                (uint32_t)cn->src[1]->ne[1] >= (uint32_t)f_v46_fa_dmin() &&
                !(cn->src[1]->ne[2] == 8 && cn->src[1]->ne[1] > 4096)) {
                fa = cn; break;
            }
            return false;
        }
        if (!fa || !perm) return false;
        q_perm = perm;
        q_tmp_bytes = size_t(H) * N_q * 128u * sizeof(float);
        ensure_buf(ctx->device, st, st.q_fwht_tmp, st.q_fwht_tmp_sz, q_tmp_bytes, 1u << 20);
    }
    pipes_t &ps = get_pipes(ctx->device);
    vk_pipeline p = has_rope ? (sr ? ps.v47_rms_mul_rope_fwht128_srq4 : ps.v47_rms_mul_rope_fwht128)
                             : (sr ? ps.v47_rms_mul_fwht128_srq4      : ps.v47_rms_mul_fwht128);
    vk_subbuffer d_X   = ggml_vk_tensor_subbuffer(ctx, x);
    vk_subbuffer d_NW  = ggml_vk_tensor_subbuffer(ctx, nw);
    vk_subbuffer d_POS = has_rope ? ggml_vk_tensor_subbuffer(ctx, pos) : d_X;
    vk_subbuffer d_IDX = sr ? ggml_vk_tensor_subbuffer(ctx, sr->src[1]) : d_X;
    vk_subbuffer d_DST = sr ? ggml_vk_tensor_subbuffer(ctx, sr)
                            : (q_perm ? vk_subbuffer{ st.q_fwht_tmp, 0, q_tmp_bytes } : ggml_vk_tensor_subbuffer(ctx, fwht));
    qk_pc_t pc = {
        H, N_q, (uint32_t)(x->nb[1] / 16u), (uint32_t)(x->nb[2] / 16u),
        sr ? d_nb1_u16 : 32u, sr ? d_nb2_u16 : (H * 32u), 0u, 0u,
        idx_stride, 0u, 0u, 0u,
        *(const float *)rms->op_params, theta_scale, freq_scale, attn_factor
    };
    ggml_pipeline_request_descriptor_sets(ctx, p, 1);
    ggml_vk_dispatch_pipeline(ctx, subctx, p, { d_X, d_NW, d_POS, d_IDX, d_DST }, pc, { H, N_q, 1u });
    ggml_vk_sync_buffers(ctx, subctx);
    ctx->do_add_rms_partials = false; ctx->do_add_rms_partials_offset_calculation = false;
    if (q_perm) { st.q_redir_src = fwht; st.q_redir_perm = q_perm; st.q_redir_bytes = q_tmp_bytes; }
    for (const ggml_tensor *s : ex_skip) st.skip.insert(s);
    static std::atomic_flag s_qk[4] = {ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT};
    int fi = (has_rope ? 2 : 0) + (sr ? 1 : 0);
    if (!s_qk[fi].test_and_set(std::memory_order_relaxed))
        GGML_LOG_INFO("B390 V4.7 hit %s H=%u N=%u redir=%d sr_nb=(%u,%u)\n",
                      p->name.c_str(), H, N_q, (int)(q_perm != nullptr), d_nb1_u16, d_nb2_u16);
    return true;
}

static bool try_fuse_v_fwht_srq4(ggml_backend_vk_context *ctx, vk_context &subctx,
                                 const ggml_cgraph *cgraph, int node_idx) {
    if (f_v47_fuse_dec() <= 0 || !(f_v47_fuse_mask() & 4) || ctx->epilogue || ctx->num_additional_fused_ops != 0) return false;
    const ggml_tensor *rot = cgraph->nodes[node_idx];
    if (rot->op != GGML_OP_MUL_MAT || rot->src[2] != nullptr || (rot->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
    if (ggml_get_op_params_i32(rot, 1) != GGML_HINT_SRC0_IS_HADAMARD || !rot->src[0] || !rot->src[1]) return false;
    const int64_t hd = rot->src[0]->ne[0];
    if ((hd != 64 && hd != 128) || rot->ne[0] != hd) return false;
    if (rot->type != GGML_TYPE_F32 || rot->src[1]->type != GGML_TYPE_F32 || !ggml_is_contiguous(rot->src[1]) || !ggml_is_contiguous(rot)) return false;
    if ((ggml_vk_tensor_buffer_offset(ctx, rot->src[1]) & 15u) != 0u) return false;
    const uint64_t tot = (uint64_t)ggml_nelements(rot);
    if (count_consumers(cgraph, node_idx + 1, rot) != 1u) return false;
    auto is_view_op = [](ggml_op op) {
        return op == GGML_OP_RESHAPE || op == GGML_OP_VIEW || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
    };
    auto uses_t = [](const ggml_tensor *n, const ggml_tensor *t) {
        for (int s = 0; s < GGML_MAX_SRC; ++s) if (n->src[s] == t) return true;
        return false;
    };
    auto is_alias_op = [](const ggml_tensor *cn, const ggml_tensor *cur) {
        if (cn->op == GGML_OP_RESHAPE) return true;
        if (cn->op == GGML_OP_VIEW && ggml_is_contiguous(cn) && ggml_nelements(cn) == ggml_nelements(cur) && cn->view_offs == 0) return true;
        return false;
    };
    state_t &st = get_state(ctx);
    const ggml_tensor *cur = rot;
    ggml_tensor *sr = nullptr;
    int sr_idx = -1;
    std::vector<const ggml_tensor *> ex_skip;
    for (int j = node_idx + 1; j < cgraph->n_nodes && j < node_idx + 32; ++j) {
        ggml_tensor *cn = cgraph->nodes[j];
        if (st.skip.count(cn)) continue;
        if (!uses_t(cn, cur)) continue;
        if (is_alias_op(cn, cur) && cn->src[0] == cur && !(cn->flags & GGML_TENSOR_FLAG_OUTPUT) && count_consumers(cgraph, j + 1, cn) == 1u) {
            ex_skip.push_back(cn); cur = cn; continue;
        }
        if (cn->op == GGML_OP_SET_ROWS && cn->src[0] == cur) { sr = cn; sr_idx = j; break; }
        static std::atomic_flag s_rjv = ATOMIC_FLAG_INIT;
        if ((tot == 7u*256u || tot == 7u*1024u || tot == 8u*256u || tot == 8u*1024u) && !s_rjv.test_and_set(std::memory_order_relaxed))
            GGML_LOG_INFO("B390 V4.7 v_fwht_sr rejectA hd=%lld tot=%llu next=%s ne=(%lld,%lld,%lld) offs=%zu\n",
                          (long long)hd, (unsigned long long)tot, ggml_op_name(cn->op), (long long)cn->ne[0], (long long)cn->ne[1], (long long)cn->ne[2], cn->view_offs);
        return false;
    }
    if (!sr || !sr->src[1]) return false;
    for (int j = node_idx + 1; j < sr_idx; ++j) {
        const ggml_tensor *iw = cgraph->nodes[j];
        if (!st.skip.count(iw) && (iw == sr->src[1] || (!is_view_op(iw->op) && ggml_vk_tensors_overlap(iw, sr, false)))) return false;
    }
    const uint32_t N_q = (uint32_t)sr->src[1]->ne[0];
    if (!v47_dec_n_ok(N_q) || (tot % (uint64_t(N_q) * 128u)) != 0u) return false;
    const uint32_t H_kv = (uint32_t)(tot / (uint64_t(N_q) * 128u));
    if (H_kv != 2u && H_kv != 8u) return false;
    uint32_t idx_stride = 0, d_nb1_u16 = 0, d_nb2_u16 = 0;
    if (!v47_parse_sr_q4(ctx, sr, H_kv, N_q, idx_stride, d_nb1_u16, d_nb2_u16)) return false;
    pipes_t &ps = get_pipes(ctx->device);
    vk_pipeline p = (hd == 128) ? ps.v47_fwht128_set_rows_q4 : ps.v47_fwht64_set_rows_q4;
    sr_pc_t pc = { H_kv, N_q, idx_stride, 0u, d_nb1_u16, d_nb2_u16, 0u, 0u };
    ggml_pipeline_request_descriptor_sets(ctx, p, 1);
    ggml_vk_dispatch_pipeline(ctx, subctx, p,
        { ggml_vk_tensor_subbuffer(ctx, rot->src[1]), ggml_vk_tensor_subbuffer(ctx, sr->src[1]), ggml_vk_tensor_subbuffer(ctx, sr) },
        pc, { H_kv, N_q, 1u });
    ggml_vk_sync_buffers(ctx, subctx);
    for (const ggml_tensor *s : ex_skip) st.skip.insert(s);
    st.skip.insert(sr);
    static std::atomic_flag s_vf[2] = {ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT};
    if (!s_vf[hd == 128 ? 1 : 0].test_and_set(std::memory_order_relaxed))
        GGML_LOG_INFO("B390 V4.7 hit %s H_kv=%u N=%u sr_nb=(%u,%u)\n", p->name.c_str(), H_kv, N_q, d_nb1_u16, d_nb2_u16);
    return true;
}

static bool try_fuse_mul_q8ds(ggml_backend_vk_context *ctx, vk_context &subctx,
                              const ggml_cgraph *cgraph, int node_idx,
                              const ggml_tensor *src0, const ggml_tensor *src1, ggml_tensor *node) {
    if (f_v47_fuse_dec() <= 0 || !(f_v47_fuse_mask() & 2) || ctx->epilogue || ctx->num_additional_fused_ops != 0) return false;
    if (!src0 || !src1 || node->type != GGML_TYPE_F32 || src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32) return false;
    if (node->ne[0] != 4096 || node->ne[2] != 1 || node->ne[3] != 1 || (node->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
    const uint32_t N = (uint32_t)node->ne[1], K = 4096u;
    if (!v47_dec_n_ok(N)) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(node)) return false;
    if (src0->ne[0] != 4096 || src0->ne[1] != (int64_t)N || src1->ne[0] != 4096 || src1->ne[1] != (int64_t)N) return false;
    if (node_idx + 1 >= cgraph->n_nodes) return false;
    const ggml_tensor *next = cgraph->nodes[node_idx + 1];
    if (next->op != GGML_OP_MUL_MAT || next->src[1] != node || next->src[2] != nullptr || !next->src[0]) return false;
    const ggml_type wt = next->src[0]->type;
    if ((wt != GGML_TYPE_Q4_K && wt != GGML_TYPE_Q5_K) || next->src[0]->ne[0] != 4096 || next->src[0]->ne[1] < 4096) return false;
    if (count_consumers(cgraph, node_idx + 1, node) != 1u) return false;
    if ((ggml_vk_tensor_buffer_offset(ctx, src0) & 15u) || (ggml_vk_tensor_buffer_offset(ctx, src1) & 15u)) return false;

    const uint64_t boff = (uint64_t(K) * N) / 4u;
    const uint64_t y_bytes = uint64_t(K) * N + uint64_t(K / 32u) * N * 8u;
    if (ctx->prealloc_size_y < y_bytes) { ctx->prealloc_size_y = y_bytes; ggml_vk_preallocate_buffers(ctx, subctx); }
    if (ctx->prealloc_y_need_sync) ggml_vk_sync_buffers(ctx, subctx);
    pipes_t &ps = get_pipes(ctx->device);
    iq_v33::pipes_t &ps33 = iq_v33::get_pipes(ctx->device);
    vk_subbuffer d_Y = { ctx->prealloc_y, 0, y_bytes };
    iq_v33::push_t pc = { K, N, (uint32_t)boff, 0u };
    ggml_pipeline_request_descriptor_sets(ctx, ps.v47_mul_q8ds, 1);
    ggml_vk_dispatch_pipeline(ctx, subctx, ps.v47_mul_q8ds,
        { ggml_vk_tensor_subbuffer(ctx, src0), ggml_vk_tensor_subbuffer(ctx, src1), d_Y }, pc, { N, 1u, 1u });
    ggml_vk_sync_buffers(ctx, subctx);
    ctx->prealloc_y_last_pipeline_used = ps33.q8_soa_ds.get();
    ctx->prealloc_y_last_tensor_used = node;
    ctx->prealloc_y_last_k_padded = false;
    static std::atomic_flag s_mq = ATOMIC_FLAG_INIT;
    if (!s_mq.test_and_set(std::memory_order_relaxed))
        GGML_LOG_INFO("B390 V4.7 hit v47_mul_q8ds K=%u N=%u next_M=%lld\n", K, N, (long long)next->src[0]->ne[1]);
    return true;
}

static bool try_fuse_rms(ggml_backend_vk_context * ctx, vk_context & subctx,
                         const ggml_cgraph * cgraph, int node_idx) {
    if (try_fuse_qk_fwht_dec(ctx, subctx, cgraph, node_idx)) return true;
    if (try_fuse_rms_dec(ctx, subctx, cgraph, node_idx)) return true;
    if (f_rms_fuse() <= 0) return false;
    const ggml_tensor * rms = cgraph->nodes[node_idx];
    const ggml_tensor * x = rms->src[0];
    const bool is_post_add = (ctx->num_additional_fused_ops == 2 && node_idx + 2 < cgraph->n_nodes &&
                              cgraph->nodes[node_idx + 1]->op == GGML_OP_MUL &&
                              cgraph->nodes[node_idx + 2]->op == GGML_OP_ADD &&
                              (cgraph->nodes[node_idx + 1]->src[0] == rms || cgraph->nodes[node_idx + 1]->src[1] == rms) &&
                              (cgraph->nodes[node_idx + 2]->src[0] == cgraph->nodes[node_idx + 1] || cgraph->nodes[node_idx + 2]->src[1] == cgraph->nodes[node_idx + 1]));
    const bool is_pre_mul  = (ctx->num_additional_fused_ops == 1 && node_idx + 1 < cgraph->n_nodes &&
                              cgraph->nodes[node_idx + 1]->op == GGML_OP_MUL &&
                              (cgraph->nodes[node_idx + 1]->src[0] == rms || cgraph->nodes[node_idx + 1]->src[1] == rms));
    if (!is_post_add && !is_pre_mul) return false;
    if (!x || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[0] != 6656 || x->ne[2] != 1 || x->ne[3] != 1) return false;
    const uint32_t K = 6656u, N = (uint32_t)x->ne[1];
    const uint32_t max_n = f_ub512() >= 2 ? 1024u : (f_ub512() > 0 ? 512u : 256u);
    if (N < 129u || N > max_n) return false;
    if (is_post_add && (count_consumers(cgraph, node_idx + 2, cgraph->nodes[node_idx + 1]) != 1u ||
                        (cgraph->nodes[node_idx + 1]->flags & GGML_TENSOR_FLAG_OUTPUT))) return false;
    if (count_consumers(cgraph, node_idx + 1, rms) != 1u || (rms->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;

    const ggml_tensor * w_post = nullptr, * res_in = nullptr;
    ggml_tensor * res_out = nullptr, * normed = nullptr;
    float eps_post = 0.0f, eps_pre = 0.0f;
    int pre_idx = -1;
    const ggml_tensor * w_pre = nullptr;
    if (is_post_add) {
        const ggml_tensor * mul = cgraph->nodes[node_idx + 1];
        ggml_tensor * add = cgraph->nodes[node_idx + 2];
        w_post = (mul->src[0] == rms) ? mul->src[1] : mul->src[0];
        res_in = (add->src[0] == mul) ? add->src[1] : add->src[0];
        res_out = add;
        if (!w_post || w_post->type != GGML_TYPE_F32 || !ggml_is_contiguous(w_post)) return false;
        if (!res_in || res_in->type != GGML_TYPE_F32 || !ggml_is_contiguous(res_in) || !ggml_is_contiguous(res_out)) return false;
        if (res_out->data != x->data && ggml_vk_tensors_overlap(res_out, x, false)) return false;
        if (res_out->data != res_in->data && ggml_vk_tensors_overlap(res_out, res_in, false)) return false;
        eps_post = *(const float *)rms->op_params;
        if (node_idx + 4 >= cgraph->n_nodes) return false;
        const ggml_tensor * n_rms = cgraph->nodes[node_idx + 3];
        ggml_tensor * n_mul = cgraph->nodes[node_idx + 4];
        if (n_rms->op != GGML_OP_RMS_NORM || n_rms->src[0] != res_out || n_mul->op != GGML_OP_MUL) return false;
        if (n_mul->src[0] != n_rms && n_mul->src[1] != n_rms) return false;
        w_pre = (n_mul->src[0] == n_rms) ? n_mul->src[1] : n_mul->src[0];
        if (!w_pre || w_pre->type != GGML_TYPE_F32 || !ggml_is_contiguous(w_pre) || !ggml_is_contiguous(n_mul)) return false;
        if (count_consumers(cgraph, node_idx + 4, n_rms) != 1u || (n_rms->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
        normed = n_mul; eps_pre = *(const float *)n_rms->op_params; pre_idx = node_idx + 4;
    } else {
        const ggml_tensor * mul = cgraph->nodes[node_idx + 1];
        w_pre = (mul->src[0] == rms) ? mul->src[1] : mul->src[0];
        if (!w_pre || w_pre->type != GGML_TYPE_F32 || !ggml_is_contiguous(w_pre) || !ggml_is_contiguous(mul)) return false;
        normed = const_cast<ggml_tensor *>(mul); eps_pre = *(const float *)rms->op_params; pre_idx = node_idx + 1;
    }
    if (normed->flags & GGML_TENSOR_FLAG_OUTPUT || normed->type != GGML_TYPE_F32) return false;

    int target_kind = 0; bool is_attn_norm = false; uint32_t n_cons = 0;
    for (int j = pre_idx + 1; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * c = cgraph->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (c->src[s] == normed) {
                if (c->op != GGML_OP_MUL_MAT || s != 1 || c->src[2] != nullptr) return false;
                const ggml_type wt = c->src[0]->type;
                if (wt == GGML_TYPE_IQ3_S && c->src[0]->extra == &iq_runtime::layout &&
                    c->src[0]->ne[0] == K && c->src[0]->ne[1] == 19968) {
                    const int tk = (f_iq_fast() > 0 && (N > 256u || (N & 15u) == 0u)) ? 3 : ((f_iq_fused() > 0) ? 1 : 2);
                    if (target_kind != 0 && target_kind != tk) return false;
                    target_kind = tk;
                } else if (wt == GGML_TYPE_Q4_K || wt == GGML_TYPE_Q5_K || wt == GGML_TYPE_Q8_0) {
                    if (target_kind == 1) return false;
                    target_kind = 2; is_attn_norm = true;
                } else return false;
                ++n_cons;
            }
        }
    }
    if (target_kind == 0 || n_cons < 2u) return false;
    if (target_kind == 2 && is_attn_norm && f_qg_fuse() <= 0) return false;
    if (is_attn_norm && N > 256u && N <= 512u && f_v40_mm512() > 0) {
        if (f_v40_qg_i8() > 0) target_kind = 3;
        else if (f_v40_q8_kv() > 0) target_kind = 4;
    }

    pipes_t &ps = get_pipes(ctx->device);
    state_t &st = get_state(ctx);
    vk_subbuffer d_Wpre = ggml_vk_tensor_subbuffer(ctx, w_pre);

    if (target_kind == 1 || target_kind == 3) {
        const bool is_q256 = (target_kind == 3);
        const bool use_fpk = is_q256 && f_v43_fuse_pk() > 0 && f_v40_mm512() > 0 && N > 256u && N <= 512u && !f_v42_bf16();
        const bool use_fpk_sb = use_fpk && (f_v43_sumb() > 0);
        const uint32_t npad16 = (is_q256 && N > 256u) ? pad16(N) : N;
        const uint32_t boff = (uint32_t)((uint64_t(K) * npad16) / 4u);
        const size_t q8_bytes = size_t(K) * npad16 + size_t(is_q256 ? (K / 256u) : (K / 32u)) * npad16 * 4u
                              + (use_fpk_sb ? (size_t(K / 32u) * npad16 * 4u) : 0u);
        ensure_buf(ctx->device, st, st.q8_buf, st.q8_buf_sz, q8_bytes);
        if (st.q8_dirty) ggml_vk_sync_buffers(ctx, subctx);
        vk_subbuffer d_Q8 = { st.q8_buf, 0, q8_bytes };
        if (is_post_add) {
            const int bfm = f_v42_bf16_m();
            const bool in_x_bf = (f_v42_bf16() > 0 && is_q256 && st.cur_bf16_src == x);
            const bool in_r_bf = (f_v42_bf16() > 0 && bfm >= 2 && is_q256 && st.res_bf16_src == res_in);
            bool out_r_bf = false, skip_f32 = false;
            if (f_v42_bf16() > 0 && bfm >= 2 && is_q256 && N > 256u && N <= 512u && !(res_out->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                // Only keep res_out strictly in BF16 if its single remaining consumer is a post-norm ADD of a future try_fuse_rms!
                uint32_t rc = 0; int cj = -1;
                for (int j = node_idx + 5; j < cgraph->n_nodes; ++j) {
                    const ggml_tensor *cn = cgraph->nodes[j];
                    for (int s = 0; s < GGML_MAX_SRC; ++s) if (cn->src[s] == res_out) { ++rc; cj = j; }
                }
                if (rc == 1u && cj >= node_idx + 7 && cj < node_idx + 45 &&
                    cgraph->nodes[cj]->op == GGML_OP_ADD &&
                    cgraph->nodes[cj]->ne[0] == 6656 && cgraph->nodes[cj]->ne[1] == N &&
                    cgraph->nodes[cj - 2]->op == GGML_OP_RMS_NORM &&
                    cgraph->nodes[cj - 1]->op == GGML_OP_MUL &&
                    cj + 2 < cgraph->n_nodes &&
                    cgraph->nodes[cj + 1]->op == GGML_OP_RMS_NORM && cgraph->nodes[cj + 1]->src[0] == cgraph->nodes[cj] &&
                    cgraph->nodes[cj + 2]->op == GGML_OP_MUL &&
                    !(cgraph->nodes[cj]->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    !(cgraph->nodes[cj + 2]->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    cj + 3 < cgraph->n_nodes && cgraph->nodes[cj + 3]->op == GGML_OP_MUL_MAT) {
                    out_r_bf = true;
                    skip_f32 = (bfm >= 3);
                }
            }
            if (in_x_bf || in_r_bf || out_r_bf) {
                const size_t bf_bytes = size_t(K) * N * 2u;
                int in_slot = st.res_bf16_slot;
                int out_slot = in_r_bf ? (in_slot ^ 1) : in_slot;
                ensure_buf(ctx->device, st, st.res_bf16[out_slot], st.res_bf16_sz[out_slot], bf_bytes, 8u << 20);
                if (in_x_bf && st.cur_bf16_dirty) ggml_vk_sync_buffers(ctx, subctx);
                if (in_r_bf && st.res_bf16_dirty) ggml_vk_sync_buffers(ctx, subctx);
                vk_subbuffer d_X   = in_x_bf ? vk_subbuffer{ st.cur_bf16, 0, st.cur_bf16_bytes } : ggml_vk_tensor_subbuffer(ctx, x);
                vk_subbuffer d_RIN = in_r_bf ? vk_subbuffer{ st.res_bf16[in_slot], 0, st.res_bf16_bytes } : ggml_vk_tensor_subbuffer(ctx, res_in);
                vk_subbuffer d_RB  = { st.res_bf16[out_slot], 0, bf_bytes };
                uint32_t flags = (in_x_bf ? 1u : 0u) | (in_r_bf ? 2u : 0u) | (out_r_bf ? 4u : 0u) | (skip_f32 ? 8u : 0u);
                push6_t pc = { K, N, boff, eps_post, eps_pre, flags };
                ggml_pipeline_request_descriptor_sets(ctx, ps.rms_bf16_q8_256, 1);
                ggml_vk_dispatch_pipeline(ctx, subctx, ps.rms_bf16_q8_256,
                    { d_X, ggml_vk_tensor_subbuffer(ctx, w_post), d_RIN, d_Wpre,
                      ggml_vk_tensor_subbuffer(ctx, res_out), d_RB, d_Q8 }, pc, { N, 1u, 1u });
                st.cur_bf16_src = nullptr; st.cur_bf16_dirty = false;
                if (out_r_bf) { st.res_bf16_slot = out_slot; st.res_bf16_src = res_out; st.res_bf16_bytes = bf_bytes; st.res_bf16_dirty = true; }
                else { st.res_bf16_src = nullptr; st.res_bf16_dirty = false; }
                st.skip.insert(cgraph->nodes[node_idx + 3]); st.skip.insert(cgraph->nodes[node_idx + 4]);
                static std::atomic_flag s_rb = ATOMIC_FLAG_INIT;
                if (!s_rb.test_and_set(std::memory_order_relaxed))
                    GGML_LOG_INFO("B390 V4.2 hit rms_bf16_q8_256 flags=%u N=%u\n", flags, N);
            } else if (use_fpk && !use_fpk_sb && f_v44_res16() > 0 && ((f_v44_res16() >= 3) ? (bool)ps.v44b_rms_add_rms_fp16r_pk : (bool)ps.v44_rms_add_rms_bf16r_pk) && K == 6656u && N > 256u && N <= 512u) {
                const bool in_r = (st.res_bf16_src == res_in);
                bool out_r = false;
                if (!(res_out->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                    uint32_t rc = 0; int cj = -1;
                    for (int j = node_idx + 5; j < cgraph->n_nodes; ++j) {
                        const ggml_tensor *cn = cgraph->nodes[j];
                        for (int s = 0; s < GGML_MAX_SRC; ++s) if (cn->src[s] == res_out) { ++rc; cj = j; }
                    }
                    if (rc == 1u && cj >= node_idx + 7 && cj < node_idx + 45 &&
                        cgraph->nodes[cj]->op == GGML_OP_ADD &&
                        cgraph->nodes[cj]->ne[0] == 6656 && cgraph->nodes[cj]->ne[1] == N &&
                        cgraph->nodes[cj - 2]->op == GGML_OP_RMS_NORM &&
                        cgraph->nodes[cj - 1]->op == GGML_OP_MUL &&
                        cj + 2 < cgraph->n_nodes &&
                        cgraph->nodes[cj + 1]->op == GGML_OP_RMS_NORM && cgraph->nodes[cj + 1]->src[0] == cgraph->nodes[cj] &&
                        cgraph->nodes[cj + 2]->op == GGML_OP_MUL &&
                        !(cgraph->nodes[cj]->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                        !(cgraph->nodes[cj + 2]->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                        cj + 3 < cgraph->n_nodes && cgraph->nodes[cj + 3]->op == GGML_OP_MUL_MAT) {
                        out_r = true;
                    }
                }
                const bool skip_f32 = out_r && (f_v44_res16() == 2 || f_v44_res16() >= 4);
                const size_t bf_bytes = size_t(K) * N * 2u;
                int in_slot = st.res_bf16_slot;
                int out_slot = in_r ? (in_slot ^ 1) : in_slot;
                ensure_buf(ctx->device, st, st.res_bf16[out_slot], st.res_bf16_sz[out_slot], bf_bytes, 8u << 20);
                if (in_r && st.res_bf16_dirty) ggml_vk_sync_buffers(ctx, subctx);
                vk_subbuffer d_X    = ggml_vk_tensor_subbuffer(ctx, x);
                vk_subbuffer d_RINF = ggml_vk_tensor_subbuffer(ctx, res_in);
                vk_subbuffer d_RINB = in_r ? vk_subbuffer{ st.res_bf16[in_slot], 0, st.res_bf16_bytes } : vk_subbuffer{ st.res_bf16[out_slot], 0, bf_bytes };
                vk_subbuffer d_ROF  = ggml_vk_tensor_subbuffer(ctx, res_out);
                vk_subbuffer d_ROB  = { st.res_bf16[out_slot], 0, bf_bytes };
                uint32_t flags = (in_r ? 1u : 0u) | (out_r ? 2u : 0u) | (skip_f32 ? 4u : 0u);
                push6_t pc = { K, N, boff, eps_post, eps_pre, flags };
                vk_pipeline pr = (f_v44_res16() >= 3) ? ps.v44b_rms_add_rms_fp16r_pk : ps.v44_rms_add_rms_bf16r_pk;
                ggml_pipeline_request_descriptor_sets(ctx, pr, 1);
                ggml_vk_dispatch_pipeline(ctx, subctx, pr,
                    { d_X, ggml_vk_tensor_subbuffer(ctx, w_post), d_RINF, d_RINB, d_Wpre, d_ROF, d_ROB, d_Q8 }, pc, { N, 1u, 1u });
                if (out_r) { st.res_bf16_slot = out_slot; st.res_bf16_src = res_out; st.res_bf16_bytes = bf_bytes; st.res_bf16_dirty = true; }
                else { st.res_bf16_src = nullptr; st.res_bf16_dirty = false; }
                st.skip.insert(cgraph->nodes[node_idx + 3]); st.skip.insert(cgraph->nodes[node_idx + 4]);
                static std::atomic_flag s_r16 = ATOMIC_FLAG_INIT;
                if (!s_r16.test_and_set(std::memory_order_relaxed))
                    GGML_LOG_INFO("B390 V4.4 hit %s flags=%u N=%u\n", pr->name.c_str(), flags, N);
            } else if (f_v50_rms_opt() > 0 && use_fpk && !use_fpk_sb && f_v44_res16() <= 0 && K == 6656u && N > 256u && N <= 512u && ps.v50_rms_add_rms_pk_fq) {
                const bool in_ip = (f_v50_rms_noip() != 1 && st.res_ip_src == res_in);
                const bool in_x16 = (f_v50_rms_opt() >= 2 && st.x_f16_src == x && ps.v50_rms_add_rms_f16x_w128_pk);
                bool out_ip = false;
                if (f_v50_rms_noip() != 1 && node_idx < f_v50_ip_max() && !(res_out->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                    uint32_t rc = 0u; int cj = -1;
                    for (int j = node_idx + 5; j < cgraph->n_nodes; ++j) {
                        const ggml_tensor *cn = cgraph->nodes[j];
                        for (int sl = 0; sl < GGML_MAX_SRC; ++sl) if (cn->src[sl] == res_out) { ++rc; cj = j; }
                    }
                    if (rc == 1u && cj >= node_idx + 7 && cj < node_idx + 45 &&
                        cgraph->nodes[cj]->op == GGML_OP_ADD && cgraph->nodes[cj]->ne[0] == 6656 && cgraph->nodes[cj]->ne[1] == N &&
                        cgraph->nodes[cj]->type == GGML_TYPE_F32 && ggml_is_contiguous(cgraph->nodes[cj]) &&
                        !(cgraph->nodes[cj]->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                        cgraph->nodes[cj - 2]->op == GGML_OP_RMS_NORM && cgraph->nodes[cj - 1]->op == GGML_OP_MUL &&
                        (cgraph->nodes[cj - 1]->src[0] == cgraph->nodes[cj - 2] || cgraph->nodes[cj - 1]->src[1] == cgraph->nodes[cj - 2]) &&
                        (cgraph->nodes[cj]->src[0] == cgraph->nodes[cj - 1] || cgraph->nodes[cj]->src[1] == cgraph->nodes[cj - 1]) &&
                        !(cgraph->nodes[cj - 2]->flags & GGML_TENSOR_FLAG_OUTPUT) && !(cgraph->nodes[cj - 1]->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                        count_consumers(cgraph, cj - 1, cgraph->nodes[cj - 2]) == 1u &&
                        count_consumers(cgraph, cj, cgraph->nodes[cj - 1]) == 1u &&
                        cgraph->nodes[cj - 2]->src[0] && cgraph->nodes[cj - 2]->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(cgraph->nodes[cj - 2]->src[0]) &&
                        cgraph->nodes[cj - 2]->src[0]->ne[0] == 6656 && cgraph->nodes[cj - 2]->src[0]->ne[1] == N &&
                        cj + 3 < cgraph->n_nodes && cgraph->nodes[cj + 1]->op == GGML_OP_RMS_NORM && cgraph->nodes[cj + 1]->src[0] == cgraph->nodes[cj] &&
                        cgraph->nodes[cj + 2]->op == GGML_OP_MUL && (cgraph->nodes[cj + 2]->src[0] == cgraph->nodes[cj + 1] || cgraph->nodes[cj + 2]->src[1] == cgraph->nodes[cj + 1]) &&
                        !(cgraph->nodes[cj + 1]->flags & GGML_TENSOR_FLAG_OUTPUT) && !(cgraph->nodes[cj + 2]->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                        count_consumers(cgraph, cj + 2, cgraph->nodes[cj + 1]) == 1u &&
                        cgraph->nodes[cj + 3]->op == GGML_OP_MUL_MAT && cgraph->nodes[cj + 3]->src[1] == cgraph->nodes[cj + 2]) {
                        bool all_mm = true; uint32_t nc_m = 0u;
                        for (int jj = cj + 3; jj < cgraph->n_nodes; ++jj) {
                            const ggml_tensor *cn = cgraph->nodes[jj];
                            for (int sl = 0; sl < GGML_MAX_SRC; ++sl) if (cn->src[sl] == cgraph->nodes[cj + 2]) {
                                if (cn->op != GGML_OP_MUL_MAT || sl != 1 || cn->src[2] != nullptr || !cn->src[0] || cn->src[0]->ne[0] != 6656 ||
                                    !(cn->src[0]->type == GGML_TYPE_IQ3_S || cn->src[0]->type == GGML_TYPE_Q4_K ||
                                      cn->src[0]->type == GGML_TYPE_Q5_K || cn->src[0]->type == GGML_TYPE_Q8_0)) { all_mm = false; break; }
                                ++nc_m;
                            }
                            if (!all_mm) break;
                        }
                        if (all_mm && nc_m >= 2u) out_ip = true;
                    }
                }
                const size_t res_bytes = size_t(K) * N * 4u;
                const bool use_pp = (f_v50_rms_noip() == 2);
                int in_slot = st.res_ip_slot, out_slot = (use_pp && in_ip) ? (in_slot ^ 1) : in_slot;
                if (in_ip || out_ip) ensure_buf(ctx->device, st, st.res_ip_buf[out_slot], st.res_ip_sz[out_slot], res_bytes, 16u << 20);
                if ((in_ip && st.res_ip_dirty) || (in_x16 && st.x_f16_dirty)) ggml_vk_sync_buffers(ctx, subctx);
                vk_subbuffer d_X    = in_x16 ? vk_subbuffer{ st.x_f16_buf, 0, st.x_f16_bytes } : ggml_vk_tensor_subbuffer(ctx, x);
                vk_subbuffer d_RIN  = in_ip  ? vk_subbuffer{ st.res_ip_buf[in_slot], 0, st.res_ip_bytes } : ggml_vk_tensor_subbuffer(ctx, res_in);
                vk_subbuffer d_ROUT = out_ip ? vk_subbuffer{ st.res_ip_buf[out_slot], 0, res_bytes } : ggml_vk_tensor_subbuffer(ctx, res_out);
                vk_pipeline pr = in_x16 ? ps.v50_rms_add_rms_f16x_w128_pk : ps.v50_rms_add_rms_pk_fq;
                push6_t pc = { K, N, boff, eps_post, eps_pre, 0u };
                ggml_pipeline_request_descriptor_sets(ctx, pr, 1);
                ggml_vk_dispatch_pipeline(ctx, subctx, pr, { d_X, ggml_vk_tensor_subbuffer(ctx, w_post), d_RIN, d_Wpre, d_ROUT, d_Q8 }, pc, { N, 1u, 1u });
                if (st.res_ip_src && !in_ip) GGML_LOG_INFO("B390 V5.0 DBG STALE res_ip_src=%s at idx=%d res_in=%s\n", st.res_ip_src->name, node_idx, res_in->name);
                if (out_ip) { st.res_ip_slot = out_slot; st.res_ip_src = res_out; st.res_ip_bytes = res_bytes; st.res_ip_dirty = true; }
                else        { st.res_ip_src = nullptr; st.res_ip_dirty = false; }
                if (in_x16) { st.x_f16_src = nullptr; st.x_f16_dirty = false; }
                st.skip.insert(cgraph->nodes[node_idx + 3]); st.skip.insert(cgraph->nodes[node_idx + 4]);
                static int s_r50_cnt = 0;
                if (s_r50_cnt < 2 || (node_idx >= 2700 && s_r50_cnt < 8)) {
                    ++s_r50_cnt;
                    GGML_LOG_INFO("B390 V5.0 hit %s idx=%d in=%s(%d) out=%s(%d) x16=%d N=%u rb=%zu\n", pr->name.c_str(), node_idx, res_in->name, (int)in_ip, res_out->name, (int)out_ip, (int)in_x16, N, res_bytes);
                }
            } else {
                vk_subbuffer d_X = ggml_vk_tensor_subbuffer(ctx, x);
                push6_t pc = { K, N, boff, eps_post, eps_pre, 0u };
                vk_pipeline p = use_fpk_sb ? ps.v43b_rms_add_rms_pk_sb
                              : use_fpk    ? ps.v43c_rms_add_rms_pk
                              : (is_q256 ? (f_v41_rms() > 0 ? ps.rms_add_rms_reg256 : ps.rms_add_rms_q8_256) : ps.rms_add_rms_q8);
                ggml_pipeline_request_descriptor_sets(ctx, p, 1);
                ggml_vk_dispatch_pipeline(ctx, subctx, p,
                    { d_X, ggml_vk_tensor_subbuffer(ctx, w_post), ggml_vk_tensor_subbuffer(ctx, res_in),
                      d_Wpre, ggml_vk_tensor_subbuffer(ctx, res_out), d_Q8 }, pc, { N, 1u, 1u });
                st.skip.insert(cgraph->nodes[node_idx + 3]); st.skip.insert(cgraph->nodes[node_idx + 4]);
            }
        } else {
            vk_subbuffer d_X = ggml_vk_tensor_subbuffer(ctx, x);
            push6_t pc = { K, N, boff, eps_post, eps_pre, 0u };
            vk_pipeline p = use_fpk_sb ? ps.v43b_rms_mul_pk_sb
                          : use_fpk    ? ps.v43c_rms_mul_pk
                          : (is_q256 ? ps.rms_mul_q8_256 : ps.rms_mul_q8);
            ggml_pipeline_request_descriptor_sets(ctx, p, 1);
            ggml_vk_dispatch_pipeline(ctx, subctx, p, { d_X, d_Wpre, d_Q8 }, pc, { N, 1u, 1u });
        }
        ggml_vk_sync_buffers(ctx, subctx);
        ctx->do_add_rms_partials = false; ctx->do_add_rms_partials_offset_calculation = false;
        st.q8_src = normed; st.q8_boff = boff; st.q8_N = N; st.q8_K = K; st.q8_kind = use_fpk_sb ? 2561u : (use_fpk ? 2562u : (is_q256 ? 256u : 32u)); st.q8_dirty = true;
        return true;
    } else if (target_kind == 4) {
        vk_subbuffer d_X = ggml_vk_tensor_subbuffer(ctx, x);
        const uint32_t npad = (N + 255u) & ~255u;
        const uint64_t y_bytes = uint64_t(K) * npad * 2u;
        if (ctx->prealloc_size_y < y_bytes) { ctx->prealloc_size_y = y_bytes; ggml_vk_preallocate_buffers(ctx, subctx); }
        if (ctx->prealloc_y_need_sync) ggml_vk_sync_buffers(ctx, subctx);
        const uint32_t npad16 = pad16(N);
        const uint32_t boff = (uint32_t)((uint64_t(K) * npad16) / 4u);
        const size_t q8_bytes = size_t(K) * npad16 + size_t(K / 256u) * npad16 * 4u;
        ensure_buf(ctx->device, st, st.q8_buf, st.q8_buf_sz, q8_bytes);
        if (st.q8_dirty) ggml_vk_sync_buffers(ctx, subctx);
        vk_subbuffer d_Y = { ctx->prealloc_y, 0, y_bytes }, d_Q8 = { st.q8_buf, 0, q8_bytes };
        push6_t pc = { K, N, boff, eps_post, eps_pre, 0u };
        if (is_post_add) {
            ggml_pipeline_request_descriptor_sets(ctx, ps.rms_add_rms_dual, 1);
            ggml_vk_dispatch_pipeline(ctx, subctx, ps.rms_add_rms_dual,
                { d_X, ggml_vk_tensor_subbuffer(ctx, w_post), ggml_vk_tensor_subbuffer(ctx, res_in),
                  d_Wpre, ggml_vk_tensor_subbuffer(ctx, res_out), d_Y, d_Q8 }, pc, { N, 1u, 1u });
            st.skip.insert(cgraph->nodes[node_idx + 3]); st.skip.insert(cgraph->nodes[node_idx + 4]);
        } else {
            ggml_pipeline_request_descriptor_sets(ctx, ps.rms_mul_dual, 1);
            ggml_vk_dispatch_pipeline(ctx, subctx, ps.rms_mul_dual, { d_X, d_Wpre, d_Y, d_Q8 }, pc, { N, 1u, 1u });
        }
        ggml_vk_sync_buffers(ctx, subctx);
        ctx->do_add_rms_partials = false; ctx->do_add_rms_partials_offset_calculation = false;
        ctx->prealloc_y_last_pipeline_used = ggml_vk_get_cpy_pipeline(ctx, normed, nullptr, GGML_TYPE_F16).get();
        ctx->prealloc_y_last_tensor_used = normed; ctx->prealloc_y_last_k_padded = false;
        st.q8_src = normed; st.q8_boff = boff; st.q8_N = N; st.q8_K = K; st.q8_kind = 256u; st.q8_dirty = true;
        return true;
    } else {
        vk_subbuffer d_X = ggml_vk_tensor_subbuffer(ctx, x);
        const uint32_t npad = (N + 255u) & ~255u;
        const uint64_t y_bytes = uint64_t(K) * npad * 2u;
        if (ctx->prealloc_size_y < y_bytes) { ctx->prealloc_size_y = y_bytes; ggml_vk_preallocate_buffers(ctx, subctx); }
        if (ctx->prealloc_y_need_sync) ggml_vk_sync_buffers(ctx, subctx);
        vk_subbuffer d_Y = { ctx->prealloc_y, 0, y_bytes };
        push6_t pc = { K, N, 0u, eps_post, eps_pre, 0u };
        if (is_post_add) {
            ggml_pipeline_request_descriptor_sets(ctx, ps.rms_add_rms_f16, 1);
            ggml_vk_dispatch_pipeline(ctx, subctx, ps.rms_add_rms_f16,
                { d_X, ggml_vk_tensor_subbuffer(ctx, w_post), ggml_vk_tensor_subbuffer(ctx, res_in),
                  d_Wpre, ggml_vk_tensor_subbuffer(ctx, res_out), d_Y }, pc, { N, 1u, 1u });
            st.skip.insert(cgraph->nodes[node_idx + 3]); st.skip.insert(cgraph->nodes[node_idx + 4]);
        } else {
            ggml_pipeline_request_descriptor_sets(ctx, ps.rms_mul_f16, 1);
            ggml_vk_dispatch_pipeline(ctx, subctx, ps.rms_mul_f16, { d_X, d_Wpre, d_Y }, pc, { N, 1u, 1u });
        }
        ggml_vk_sync_buffers(ctx, subctx);
        ctx->do_add_rms_partials = false; ctx->do_add_rms_partials_offset_calculation = false;
        ctx->prealloc_y_last_pipeline_used = ggml_vk_get_cpy_pipeline(ctx, normed, nullptr, GGML_TYPE_F16).get();
        ctx->prealloc_y_last_tensor_used = normed; ctx->prealloc_y_last_k_padded = false;
        return true;
    }
}

// 2. IQ3_S ffn_gate + ffn_up + SwiGLU -> FP16 (+ fp16_to_q8_256) OR V4.2 q8_64 (mode 1 or 2)!

static bool try_fuse_gu_swiglu_dec(ggml_backend_vk_context * ctx, vk_context & subctx,
                                   const ggml_cgraph * cgraph, int node_idx) {
    if (f_v46_dec_gemm() <= 0 || ctx->epilogue || ctx->num_additional_fused_ops != 0) return false;
    if (node_idx + 2 >= cgraph->n_nodes) return false;
    const ggml_tensor * gnode = cgraph->nodes[node_idx];
    const ggml_tensor * unode = cgraph->nodes[node_idx + 1];
    ggml_tensor * glu         = cgraph->nodes[node_idx + 2];
    if (gnode->op != GGML_OP_MUL_MAT || unode->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU) return false;
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU) return false;
    if (gnode->src[1] != unode->src[1] || gnode->src[2] != nullptr || unode->src[2] != nullptr) return false;
    const ggml_tensor * wg = gnode->src[0], * wu = unode->src[0], * x = gnode->src[1];
    if (!wg || !wu || !x || wg->type != wu->type || x->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32) return false;
    const uint32_t N = (uint32_t)x->ne[1];
    if (!v47_dec_n_ok(N) || x->ne[2] != 1 || x->ne[3] != 1 || !ggml_is_contiguous(x) || !ggml_is_contiguous(glu)) return false;
    if (wg->ne[0] != 6656 || wg->ne[1] != 19968 || wu->ne[0] != 6656 || wu->ne[1] != 19968) return false;
    const bool is_iq = (wg->type == GGML_TYPE_IQ3_S && wg->extra == &iq_runtime::layout && wu->extra == &iq_runtime::layout);
    const bool is_q2 = (f_v46_q2gu() > 0 && wg->type == GGML_TYPE_Q2_K && ggml_is_contiguous(wg) && ggml_is_contiguous(wu));
    if (!is_iq && !is_q2) return false;
    const bool sw_order = (glu->src[0] == gnode && glu->src[1] == unode);
    const bool rv_order = (glu->src[0] == unode && glu->src[1] == gnode);
    if (!sw_order && !rv_order) return false;
    if ((gnode->flags | unode->flags | glu->flags) & GGML_TENSOR_FLAG_OUTPUT) return false;
    if (count_consumers(cgraph, node_idx + 2, gnode) != 1u || count_consumers(cgraph, node_idx + 2, unode) != 1u) return false;
    if (ggml_vk_tensors_overlap(glu, x, false)) return false;
    const ggml_tensor * a_gate = sw_order ? wg : wu;
    const ggml_tensor * a_up   = sw_order ? wu : wg;

    pipes_t &ps = get_pipes(ctx->device);
    iq_v33::pipes_t &ps33 = iq_v33::get_pipes(ctx->device);
    state_t &st = get_state(ctx);
    const uint32_t K = 6656u, M = 19968u;
    const bool use_ds = is_q2;
    const uint64_t boff = (uint64_t(K) * N) / 4u;
    const uint64_t y_bytes = uint64_t(K) * N + uint64_t(K / 32u) * N * (use_ds ? 8u : 4u);
    if (ctx->prealloc_size_y < y_bytes) { ctx->prealloc_size_y = y_bytes; ggml_vk_preallocate_buffers(ctx, subctx); }
    vk_subbuffer d_Y = { ctx->prealloc_y, 0, y_bytes };
    vk_pipeline prep = use_ds ? ps33.q8_soa_ds : ps33.q8_soa;
    if (ctx->prealloc_y_last_pipeline_used != prep.get() || ctx->prealloc_y_last_tensor_used != x || ctx->prealloc_y_last_k_padded) {
        if (ctx->prealloc_y_need_sync) ggml_vk_sync_buffers(ctx, subctx);
        ggml_pipeline_request_descriptor_sets(ctx, prep, 1);
        iq_v33::push_t qpc = { K, N, (uint32_t)boff, 0u };
        ggml_vk_dispatch_pipeline(ctx, subctx, prep, { ggml_vk_tensor_subbuffer(ctx, x), d_Y }, qpc, { K / 32u, N, 1u });
        ggml_vk_sync_buffers(ctx, subctx);
        ctx->prealloc_y_last_pipeline_used = prep.get(); ctx->prealloc_y_last_tensor_used = x; ctx->prealloc_y_last_k_padded = false;
    }
    iq_v33::push_t pc = { M, N, K, (uint32_t)boff };
    vk_pipeline p = (N == 8u) ? (is_iq ? ps.v47_iq3s_gu_swiglu_n8_w16_r2_pref : ps.v47_q2k_gu_swiglu_n8_w16_r2)
                  : (f_v47_dec_gemm() > 0) ? (is_iq ? ps.v47_iq3s_gu_swiglu_n7_w32_r2_pref : ps.v47_q2k_gu_swiglu_n7_w16_r2_hoist)
                  : (is_iq ? ps.v46_iq3s_gu_swiglu_n7_w16_r2 : ps.v46_q2k_gu_swiglu_n7_w16_r2_bsy);
    ggml_pipeline_request_descriptor_sets(ctx, p, 1);
    if (is_iq) {
        vk_subbuffer d_G = { ctx->device->iq_grid_buf, 27648, 2048 };
        ggml_vk_dispatch_pipeline(ctx, subctx, p, { ggml_vk_tensor_subbuffer(ctx, a_gate), ggml_vk_tensor_subbuffer(ctx, a_up), d_Y, ggml_vk_tensor_subbuffer(ctx, glu), d_G }, pc, { M / 2u, 1u, 1u });
    } else {
        ggml_vk_dispatch_pipeline(ctx, subctx, p, { ggml_vk_tensor_subbuffer(ctx, a_gate), ggml_vk_tensor_subbuffer(ctx, a_up), d_Y, ggml_vk_tensor_subbuffer(ctx, glu) }, pc, { M / 2u, 1u, 1u });
    }
    ctx->prealloc_y_need_sync = true;
    st.skip.insert(unode); st.skip.insert(glu);
    static std::atomic_flag s_gui = ATOMIC_FLAG_INIT, s_guq = ATOMIC_FLAG_INIT;
    auto *fl = is_iq ? &s_gui : &s_guq;
    if (!fl->test_and_set(std::memory_order_relaxed))
        GGML_LOG_INFO("B390 V4.6 hit %s M=%u N=%u K=%u\n", p->name.c_str(), M, N, K);
    return true;
}

static bool try_fuse_iq_swiglu(ggml_backend_vk_context * ctx, vk_context & subctx,
                               const ggml_cgraph * cgraph, int node_idx) {
    if (try_fuse_gu_swiglu_dec(ctx, subctx, cgraph, node_idx)) return true;
    const bool use_fast = (f_iq_fast() > 0);
    if ((!use_fast && f_iq_fused() <= 0) || ctx->epilogue || ctx->num_additional_fused_ops != 0) return false;
    if (node_idx + 3 >= cgraph->n_nodes) return false;
    const ggml_tensor * gnode = cgraph->nodes[node_idx], * unode = cgraph->nodes[node_idx + 1];
    const ggml_tensor * glu   = cgraph->nodes[node_idx + 2], * down  = cgraph->nodes[node_idx + 3];
    if (gnode->op != GGML_OP_MUL_MAT || unode->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU || down->op != GGML_OP_MUL_MAT) return false;
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU) return false;
    if (gnode->src[1] != unode->src[1] || gnode->src[2] != nullptr || unode->src[2] != nullptr) return false;
    const ggml_tensor * wg = gnode->src[0], * wu = unode->src[0], * x = gnode->src[1];
    if (!wg || !wu || !x || wg->type != GGML_TYPE_IQ3_S || wu->type != GGML_TYPE_IQ3_S) return false;
    if (wg->extra != &iq_runtime::layout || wu->extra != &iq_runtime::layout) return false;
    if (wg->ne[0] != 6656 || wg->ne[1] != 19968 || wu->ne[0] != 6656 || wu->ne[1] != 19968) return false;
    if (x->type != GGML_TYPE_F32 || x->ne[2] != 1 || x->ne[3] != 1 || !ggml_is_contiguous(x)) return false;
    const uint32_t K = 6656u, M = 19968u, N = (uint32_t)x->ne[1];
    const uint32_t max_n = f_ub512() >= 2 ? 1024u : (f_ub512() > 0 ? 512u : 256u);
    if (N < 129u || N > max_n || (use_fast && N <= 256u && (N & 15u) != 0u)) return false;
    const bool sw_order = (glu->src[0] == gnode && glu->src[1] == unode);
    const bool rv_order = (glu->src[0] == unode && glu->src[1] == gnode);
    if (!sw_order && !rv_order) return false;
    const ggml_tensor * a_gate = sw_order ? wg : wu, * a_up = sw_order ? wu : wg;
    if (down->src[1] != glu || down->src[2] != nullptr) return false;
    const ggml_type dt = down->src[0]->type;
    const bool to_q3k = (dt == GGML_TYPE_Q3_K && v35_rt::f_q3k() > 0) ||
                        (dt == GGML_TYPE_Q4_K && q45_i8_hit(dt, (uint32_t)down->src[0]->ne[1], M) && (N > 256u || (N & 15u) == 0u));
    const bool to_f16 = (dt == GGML_TYPE_Q4_K || (dt == GGML_TYPE_Q3_K && !to_q3k) || dt == GGML_TYPE_Q5_K);
    if (!to_q3k && !to_f16) return false;
    if ((gnode->flags | unode->flags | glu->flags) & GGML_TENSOR_FLAG_OUTPUT) return false;
    if (count_consumers(cgraph, node_idx + 2, gnode) != 1u || count_consumers(cgraph, node_idx + 2, unode) != 1u) return false;
    if (count_consumers(cgraph, node_idx + 3, glu) != 1u) return false;

    pipes_t &ps = get_pipes(ctx->device);
    iq_v33::pipes_t &ps33 = iq_v33::get_pipes(ctx->device);
    v35_rt::pipes_t &ps35 = v35_rt::get_pipes(ctx->device);
    state_t &st = get_state(ctx);
    const uint32_t need_kind = use_fast ? 256u : 32u;
    const uint32_t npad16 = (N > 256u) ? pad16(N) : N;
    const uint32_t boff = (uint32_t)((uint64_t(K) * npad16) / 4u);
    const bool q8_has_pk = (st.q8_src == x && st.q8_N == N && st.q8_K == K && (st.q8_kind == 2561u || st.q8_kind == 2562u));
    const bool q8_has_sb = (q8_has_pk && st.q8_kind == 2561u);
    const size_t q8_bytes = size_t(K) * npad16 + size_t(use_fast ? (K / 256u) : (K / 32u)) * npad16 * 4u
                          + (q8_has_sb ? (size_t(K / 32u) * npad16 * 4u) : 0u);
    ensure_buf(ctx->device, st, st.q8_buf, st.q8_buf_sz, q8_bytes);
    if (!q8_has_pk && (st.q8_src != x || st.q8_N != N || st.q8_K != K || st.q8_kind != need_kind)) {
        if (st.q8_dirty) ggml_vk_sync_buffers(ctx, subctx);
        iq_v33::push_t qpc = { K, N, boff, 0u };
        vk_subbuffer d_Q8_tmp = { st.q8_buf, 0, q8_bytes };
        vk_pipeline qp = use_fast ? ps35.q8_256 : ps33.q8_soa;
        ggml_pipeline_request_descriptor_sets(ctx, qp, 1);
        ggml_vk_dispatch_pipeline(ctx, subctx, qp, { ggml_vk_tensor_subbuffer(ctx, x), d_Q8_tmp }, qpc,
            { use_fast ? (K / 256u) : (K / 32u), N, 1u });
        ggml_vk_sync_buffers(ctx, subctx);
        st.q8_src = x; st.q8_boff = boff; st.q8_N = N; st.q8_K = K; st.q8_kind = need_kind; st.q8_dirty = true;
    }
    const uint32_t npad = (N + 255u) & ~255u;
    const uint64_t f16_bytes = uint64_t(M) * npad * 2u;
    const size_t q8_64_bytes = size_t(M) * npad16 + size_t(M / 64u) * npad16 * 4u;
    const bool use_512 = use_fast && f_v40_mm512() > 0 && N > 256u && N <= 512u;
    const int q864_m = (use_512 && to_q3k) ? f_v42_q864() : 0;

    vk_subbuffer d_AG = ggml_vk_tensor_subbuffer(ctx, a_gate);
    vk_subbuffer d_AU = ggml_vk_tensor_subbuffer(ctx, a_up);
    vk_subbuffer d_BQ = { st.q8_buf, 0, q8_bytes };
    vk_subbuffer d_G  = { ctx->device->iq_grid_buf, 27648, 2048 };
    iq_v33::push_t pc = { M, N, K, boff };
    uint32_t gx = use_512 ? 1u : ((N + 255u) / 256u), gy = M / (use_fast ? 64u : 128u);

    if (q864_m >= 2) {
        // V4.2 Q8_64 mode 2: ZERO f16_tmp, ZERO fp16_to_q8_256!
        ensure_buf(ctx->device, st, st.q8_64_tmp, st.q8_64_tmp_sz, q8_64_bytes, 12u << 20);
        if (st.q8_64_dirty) ggml_vk_sync_buffers(ctx, subctx);
        if (ctx->prealloc_size_y < q8_64_bytes) { ctx->prealloc_size_y = q8_64_bytes; ggml_vk_preallocate_buffers(ctx, subctx); }
        if (ctx->prealloc_y_need_sync) ggml_vk_sync_buffers(ctx, subctx);
        vk_subbuffer d_GQ = { st.q8_64_tmp, 0, q8_64_bytes };
        vk_subbuffer d_Y  = { ctx->prealloc_y, 0, q8_64_bytes };
        ggml_pipeline_request_descriptor_sets(ctx, ps.iq3s_gate_q8_64, 1);
        ggml_vk_dispatch_pipeline(ctx, subctx, ps.iq3s_gate_q8_64, { d_AG, d_BQ, d_GQ, d_G }, pc, { 1u, gy, 1u });
        ggml_vk_sync_buffers(ctx, subctx);
        ggml_pipeline_request_descriptor_sets(ctx, ps.iq3s_up_q8_64_q8_64, 1);
        ggml_vk_dispatch_pipeline(ctx, subctx, ps.iq3s_up_q8_64_q8_64, { d_AU, d_BQ, d_GQ, d_G, d_Y }, pc, { 1u, gy, 1u });
        ggml_vk_sync_buffers(ctx, subctx);
        st.q8_64_dirty = true;
        ctx->prealloc_y_last_pipeline_used = ps.iq3s_up_q8_64_q8_64.get();
        ctx->prealloc_y_last_tensor_used = glu;
        ctx->prealloc_y_last_k_padded = false;
        st.skip.insert(unode); st.skip.insert(glu);
        static std::atomic_flag s_q864 = ATOMIC_FLAG_INIT;
        if (!s_q864.test_and_set(std::memory_order_relaxed))
            GGML_LOG_INFO("B390 V4.2 hit iq3s_q8_64_full -> %s N=%u\n", ggml_type_name(dt), N);
        return true;
    }
    const bool use_fp16_pk = use_512 && to_q3k && f_v43_fuse_pk() > 0;
    const bool use_fp16_pk_sb = use_fp16_pk && (f_v43_sumb() > 0);
    const uint64_t y_need = to_q3k ? (uint64_t(M) * npad16 + uint64_t(M / 256u) * npad16 * 4u + (use_fp16_pk_sb ? (uint64_t(M / 32u) * npad16 * 4u) : 0u)) : f16_bytes;
    if (ctx->prealloc_size_y < y_need) { ctx->prealloc_size_y = y_need; ggml_vk_preallocate_buffers(ctx, subctx); }
    if (ctx->prealloc_y_need_sync) ggml_vk_sync_buffers(ctx, subctx);
    if (q864_m == 1) {
        // V4.2 Q8_64 mode 1: gate writes q8_64 (10.9 MB vs 20.5 MB!), up writes f16_tmp -> fp16_to_q8_256
        ensure_buf(ctx->device, st, st.q8_64_tmp, st.q8_64_tmp_sz, q8_64_bytes, 12u << 20);
        ensure_buf(ctx->device, st, st.f16_tmp, st.f16_tmp_sz, f16_bytes);
        if (st.q8_64_dirty || st.f16_dirty) ggml_vk_sync_buffers(ctx, subctx);
        vk_subbuffer d_GQ = { st.q8_64_tmp, 0, q8_64_bytes };
        vk_subbuffer d_F16 = { st.f16_tmp, 0, f16_bytes };
        vk_subbuffer d_Y = { ctx->prealloc_y, 0, y_need };
        ggml_pipeline_request_descriptor_sets(ctx, ps.iq3s_gate_q8_64, 1);
        ggml_vk_dispatch_pipeline(ctx, subctx, ps.iq3s_gate_q8_64, { d_AG, d_BQ, d_GQ, d_G }, pc, { 1u, gy, 1u });
        ggml_vk_sync_buffers(ctx, subctx);
        ggml_pipeline_request_descriptor_sets(ctx, ps.iq3s_up_q8_64_f16, 1);
        ggml_vk_dispatch_pipeline(ctx, subctx, ps.iq3s_up_q8_64_f16, { d_AU, d_BQ, d_GQ, d_G, d_F16 }, pc, { 1u, gy, 1u });
        ggml_vk_sync_buffers(ctx, subctx);
        const uint32_t qboff = (uint32_t)((uint64_t(M) * npad16) / 4u);
        ggml_pipeline_request_descriptor_sets(ctx, ps.fp16_to_q8_256, 1);
        iq_v33::push_t qpc2 = { M, N, qboff, 0u };
        ggml_vk_dispatch_pipeline(ctx, subctx, ps.fp16_to_q8_256, { d_F16, d_Y }, qpc2, { M / 256u, N, 1u });
        ggml_vk_sync_buffers(ctx, subctx);
        st.q8_64_dirty = true; st.f16_dirty = true;
        ctx->prealloc_y_last_pipeline_used = ps35.q8_256.get();
        ctx->prealloc_y_last_tensor_used = glu; ctx->prealloc_y_last_k_padded = false;
        st.skip.insert(unode); st.skip.insert(glu);
        static std::atomic_flag s_q864g = ATOMIC_FLAG_INIT;
        if (!s_q864g.test_and_set(std::memory_order_relaxed))
            GGML_LOG_INFO("B390 V4.2 hit iq3s_q8_64_gate -> %s N=%u\n", ggml_type_name(dt), N);
        return true;
    }

    if (f_v42_iq_gu() > 0 && use_512 && q864_m == 0 && (M & 31u) == 0u) {
        ensure_buf(ctx->device, st, st.f16_tmp, st.f16_tmp_sz, f16_bytes);
        if (st.f16_dirty) ggml_vk_sync_buffers(ctx, subctx);
        vk_subbuffer d_F16 = { st.f16_tmp, 0, f16_bytes };
        vk_subbuffer d_Y   = { ctx->prealloc_y, 0, y_need };
        ggml_pipeline_request_descriptor_sets(ctx, ps.iq3s_gu_32x512, 1);
        ggml_vk_dispatch_pipeline(ctx, subctx, ps.iq3s_gu_32x512, { d_AG, d_AU, d_BQ, to_q3k ? d_F16 : d_Y, d_G }, pc, { 1u, M / 32u, 1u });
        ggml_vk_sync_buffers(ctx, subctx);
        if (to_q3k) {
            const uint32_t qboff = (uint32_t)((uint64_t(M) * npad16) / 4u);
            ggml_pipeline_request_descriptor_sets(ctx, ps.fp16_to_q8_256, 1);
            iq_v33::push_t qpc2 = { M, N, qboff, 0u };
            ggml_vk_dispatch_pipeline(ctx, subctx, ps.fp16_to_q8_256, { d_F16, d_Y }, qpc2, { M / 256u, N, 1u });
            ggml_vk_sync_buffers(ctx, subctx);
            st.f16_dirty = true; ctx->prealloc_y_last_pipeline_used = ps35.q8_256.get();
        } else {
            ctx->prealloc_y_last_pipeline_used = ggml_vk_get_cpy_pipeline(ctx, glu, nullptr, GGML_TYPE_F16).get();
        }
        ctx->prealloc_y_last_tensor_used = glu; ctx->prealloc_y_last_k_padded = false;
        st.skip.insert(unode); st.skip.insert(glu);
        static std::atomic_flag s_iqgu = ATOMIC_FLAG_INIT;
        if (!s_iqgu.test_and_set(std::memory_order_relaxed))
            GGML_LOG_INFO("B390 V4.2 hit v42_iq3s_gu_32x512 -> %s N=%u\n", ggml_type_name(dt), N);
        return true;
    }

    if (use_fast) {
        ensure_buf(ctx->device, st, st.f16_tmp, st.f16_tmp_sz, f16_bytes);
        if (st.f16_dirty) ggml_vk_sync_buffers(ctx, subctx);
        vk_subbuffer d_F16 = { st.f16_tmp, 0, f16_bytes };
        vk_subbuffer d_Y   = { ctx->prealloc_y, 0, y_need };
        const int gu256 = f_v43_iq_gu256();
        if (gu256 > 0 && use_512 && to_q3k && q8_has_pk && !use_fp16_pk_sb && ((f_v43_pack_b() & 1) != 0) && (M & 255u) == 0u) {
            const bool b512 = (gu256 >= 2);
            vk_pipeline pg2 = b512 ? ps.v43d_iq3s_gu256_pk_b512 : ps.v43d_iq3s_gu256_pk_b256;
            ggml_pipeline_request_descriptor_sets(ctx, pg2, 1);
            ggml_vk_dispatch_pipeline(ctx, subctx, pg2, { d_AG, d_AU, d_BQ, d_F16, d_G, d_Y }, pc, { b512 ? 1u : 2u, M / 256u, 1u });
            ggml_vk_sync_buffers(ctx, subctx);
            st.f16_dirty = true;
            ctx->prealloc_y_last_pipeline_used = pg2.get();
            ctx->prealloc_y_last_tensor_used = glu;
            ctx->prealloc_y_last_k_padded = false;
            st.skip.insert(unode); st.skip.insert(glu);
            static std::atomic_flag s_gu256 = ATOMIC_FLAG_INIT;
            if (!s_gu256.test_and_set(std::memory_order_relaxed))
                GGML_LOG_INFO("B390 V4.3d hit %s -> %s N=%u\n", pg2->name.c_str(), ggml_type_name(dt), N);
            return true;
        }
        const bool use_iq_pk = use_512 && ((f_v43_pack_b() & 1) != 0);
        const bool iq_r4 = ((f_v43_r4c1() & 1) != 0);
        const bool iq_pair = (f_iq_fast() >= 3), iq_b128 = (f_iq_fast() == 2);
        const bool iq_v48 = use_iq_pk && iq_r4 && ((f_v43_pf2_mask() & 1) != 0) && f_v48_serp_pf() > 0 && ps.v48_iq3s_pk_r4c1_pf2_gate;
        vk_pipeline pg = use_iq_pk ? (iq_v48 ? ps.v48_iq3s_pk_r4c1_pf2_gate : (iq_r4 ? ps.v43_iq3s_pk_r4c1_gate : ps.v43_iq3s_pk_r2c2_gate))
                       : (use_512 ? ps.iq3s_512_gate : (iq_pair ? ps.iq3s_pair_bk128_gate : (iq_b128 ? ps.iq3s_bk128_gate : ps.iq3s_s_dirb_swz2)));
        vk_pipeline pu_ip = use_iq_pk ? (iq_v48 ? ps.v48_iq3s_pk_r4c1_pf2_up_ip : (iq_r4 ? ps.v43_iq3s_pk_r4c1_up_ip : ps.v43_iq3s_pk_r2c2_up_ip))
                          : (use_512 ? ps.iq3s_512_up_ip : (iq_pair ? ps.iq3s_pair_bk128_up_ip : (iq_b128 ? ps.iq3s_bk128_up_ip : ps.iq3s_up_swiglu_ip)));
        vk_pipeline pu_sep = use_iq_pk ? (iq_v48 ? ps.v48_iq3s_pk_r4c1_pf2_up_sep : (iq_r4 ? ps.v43_iq3s_pk_r4c1_up_sep : ps.v43_iq3s_pk_r2c2_up_sep))
                           : (use_512 ? ps.iq3s_512_up_sep : (iq_pair ? ps.iq3s_pair_bk128_up_sep : (iq_b128 ? ps.iq3s_bk128_up_sep : ps.iq3s_up_swiglu_sep)));
        if (use_iq_pk) {
            vk_subbuffer d_PK = q8_has_pk ? d_BQ : pack_b_buf(ctx, subctx, ps, st, d_BQ, K, N, npad16);
            ggml_pipeline_request_descriptor_sets(ctx, pg, 1);
            ggml_vk_dispatch_pipeline(ctx, subctx, pg, { d_AG, d_BQ, d_F16, d_G, d_PK }, pc, { gx, gy, 1u });
            ggml_vk_sync_buffers(ctx, subctx);
            if (to_q3k) {
                ggml_pipeline_request_descriptor_sets(ctx, pu_ip, 1);
                ggml_vk_dispatch_pipeline(ctx, subctx, pu_ip, { d_AU, d_BQ, d_F16, d_G, d_PK }, pc, { gx, gy, 1u });
                ggml_vk_sync_buffers(ctx, subctx);
                const uint32_t qboff = (uint32_t)((uint64_t(M) * npad16) / 4u);
                vk_pipeline fp_p = use_fp16_pk_sb ? ps.v43b_fp16_to_pk_sb : (use_fp16_pk ? ps.v43c_fp16_to_pk : ps.fp16_to_q8_256);
                ggml_pipeline_request_descriptor_sets(ctx, fp_p, 1);
                iq_v33::push_t qpc2 = { M, N, qboff, 0u };
                ggml_vk_dispatch_pipeline(ctx, subctx, fp_p, { d_F16, d_Y }, qpc2, { M / 256u, N, 1u });
                ggml_vk_sync_buffers(ctx, subctx);
                st.f16_dirty = true; ctx->prealloc_y_last_pipeline_used = use_fp16_pk ? fp_p.get() : ps35.q8_256.get();
                if (use_fp16_pk) {
                    static std::atomic_flag s_fpk = ATOMIC_FLAG_INIT;
                    if (!s_fpk.test_and_set(std::memory_order_relaxed))
                        GGML_LOG_INFO("B390 V4.3c hit %s M=%u N=%u (q8_has_pk=%d)\n", fp_p->name.c_str(), M, N, (int)q8_has_pk);
                }
            } else {
                ggml_pipeline_request_descriptor_sets(ctx, pu_sep, 1);
                ggml_vk_dispatch_pipeline(ctx, subctx, pu_sep, { d_AU, d_BQ, d_F16, d_G, d_Y, d_PK }, pc, { gx, gy, 1u });
                ggml_vk_sync_buffers(ctx, subctx);
                st.f16_dirty = true; ctx->prealloc_y_last_pipeline_used = ggml_vk_get_cpy_pipeline(ctx, glu, nullptr, GGML_TYPE_F16).get();
            }
        } else {
            ggml_pipeline_request_descriptor_sets(ctx, pg, 1);
            ggml_vk_dispatch_pipeline(ctx, subctx, pg, { d_AG, d_BQ, d_F16, d_G }, pc, { gx, gy, 1u });
            ggml_vk_sync_buffers(ctx, subctx);
            if (to_q3k) {
                ggml_pipeline_request_descriptor_sets(ctx, pu_ip, 1);
                ggml_vk_dispatch_pipeline(ctx, subctx, pu_ip, { d_AU, d_BQ, d_F16, d_G }, pc, { gx, gy, 1u });
                ggml_vk_sync_buffers(ctx, subctx);
                const uint32_t qboff = (uint32_t)((uint64_t(M) * npad16) / 4u);
                ggml_pipeline_request_descriptor_sets(ctx, ps.fp16_to_q8_256, 1);
                iq_v33::push_t qpc2 = { M, N, qboff, 0u };
                ggml_vk_dispatch_pipeline(ctx, subctx, ps.fp16_to_q8_256, { d_F16, d_Y }, qpc2, { M / 256u, N, 1u });
                ggml_vk_sync_buffers(ctx, subctx);
                st.f16_dirty = true; ctx->prealloc_y_last_pipeline_used = ps35.q8_256.get();
            } else {
                ggml_pipeline_request_descriptor_sets(ctx, pu_sep, 1);
                ggml_vk_dispatch_pipeline(ctx, subctx, pu_sep, { d_AU, d_BQ, d_F16, d_G, d_Y }, pc, { gx, gy, 1u });
                ggml_vk_sync_buffers(ctx, subctx);
                st.f16_dirty = true; ctx->prealloc_y_last_pipeline_used = ggml_vk_get_cpy_pipeline(ctx, glu, nullptr, GGML_TYPE_F16).get();
            }
        }
        ctx->prealloc_y_last_tensor_used = glu; ctx->prealloc_y_last_k_padded = false;
        st.skip.insert(unode); st.skip.insert(glu);
        static std::atomic_flag s_iqfa = ATOMIC_FLAG_INIT;
        if (!s_iqfa.test_and_set(std::memory_order_relaxed))
            GGML_LOG_INFO("B390 V4.2 hit %s -> %s N=%u\n", pg->name.c_str(), ggml_type_name(dt), N);
        return true;
    }
    if (to_q3k) {
        ensure_buf(ctx->device, st, st.f16_tmp, st.f16_tmp_sz, f16_bytes);
        if (st.f16_dirty) ggml_vk_sync_buffers(ctx, subctx);
        vk_subbuffer d_F16 = { st.f16_tmp, 0, f16_bytes };
        vk_subbuffer d_Y   = { ctx->prealloc_y, 0, y_need };
        ggml_pipeline_request_descriptor_sets(ctx, ps.iq3s_fused, 1);
        ggml_vk_dispatch_pipeline(ctx, subctx, ps.iq3s_fused, { d_AG, d_AU, d_BQ, d_F16, d_G }, pc, { gx, gy, 1u });
        ggml_vk_sync_buffers(ctx, subctx);
        const uint32_t qboff = (uint32_t)((uint64_t(M) * npad16) / 4u);
        ggml_pipeline_request_descriptor_sets(ctx, ps.fp16_to_q8_256, 1);
        iq_v33::push_t qpc2 = { M, N, qboff, 0u };
        ggml_vk_dispatch_pipeline(ctx, subctx, ps.fp16_to_q8_256, { d_F16, d_Y }, qpc2, { M / 256u, N, 1u });
        ggml_vk_sync_buffers(ctx, subctx);
        st.f16_dirty = true; ctx->prealloc_y_last_pipeline_used = ps35.q8_256.get();
    } else {
        vk_subbuffer d_Y = { ctx->prealloc_y, 0, f16_bytes };
        ggml_pipeline_request_descriptor_sets(ctx, ps.iq3s_fused, 1);
        ggml_vk_dispatch_pipeline(ctx, subctx, ps.iq3s_fused, { d_AG, d_AU, d_BQ, d_Y, d_G }, pc, { gx, gy, 1u });
        ggml_vk_sync_buffers(ctx, subctx);
        ctx->prealloc_y_last_pipeline_used = ggml_vk_get_cpy_pipeline(ctx, glu, nullptr, GGML_TYPE_F16).get();
    }
    ctx->prealloc_y_last_tensor_used = glu; ctx->prealloc_y_last_k_padded = false;
    st.skip.insert(unode); st.skip.insert(glu);
    return true;
}

// 3. attn_q + (optional attn_k + attn_v fused Q8_0!) + attn_gate + SIGMOID!

static bool try_fuse_qg_dec(ggml_backend_vk_context * ctx, vk_context & subctx,
                            const ggml_cgraph * cgraph, int node_idx) {
    if (f_v46_dec_gemm() <= 0 || ctx->num_additional_fused_ops != 1) {
        static std::atomic_flag s_r0 = ATOMIC_FLAG_INIT;
        const ggml_tensor *nn = cgraph->nodes[node_idx];
        if (nn->op == GGML_OP_MUL_MAT && nn->src[0] && nn->src[0]->name && strstr(nn->src[0]->name, "attn_gate") && nn->src[1] && nn->src[1]->ne[1] == 7 && !s_r0.test_and_set(std::memory_order_relaxed))
            GGML_LOG_INFO("B390 V4.6 sig_rej0 add=%d ep=%d\n", ctx->num_additional_fused_ops, ctx->epilogue ? 1 : 0);
        return false;
    }
    if (ctx->epilogue && (ctx->epilogue->branches.size() > 1u || (ctx->epilogue->branches.size() == 1u && ctx->epilogue->branches[0].out_node != 1u))) {
        static std::atomic_flag s_r1 = ATOMIC_FLAG_INIT;
        if (!s_r1.test_and_set(std::memory_order_relaxed))
            GGML_LOG_INFO("B390 V4.6 sig_rej1 branches=%zu\n", ctx->epilogue->branches.size());
        return false;
    }
    if (node_idx + 1 >= cgraph->n_nodes) return false;
    const ggml_tensor *n0 = cgraph->nodes[node_idx];
    ggml_tensor *nsig = cgraph->nodes[node_idx + 1];
    if (n0->op != GGML_OP_MUL_MAT || n0->src[2] != nullptr) return false;
    if (nsig->op != GGML_OP_UNARY || ggml_get_unary_op(nsig) != GGML_UNARY_OP_SIGMOID || nsig->src[0] != n0) {
        static std::atomic_flag s_r2 = ATOMIC_FLAG_INIT;
        if (n0->src[0] && n0->src[0]->name && strstr(n0->src[0]->name, "attn_gate") && n0->src[1] && n0->src[1]->ne[1] == 7 && !s_r2.test_and_set(std::memory_order_relaxed))
            GGML_LOG_INFO("B390 V4.6 sig_rej2 nsig_op=%s uop=%d\n", ggml_op_name(nsig->op), nsig->op==GGML_OP_UNARY?(int)ggml_get_unary_op(nsig):-1);
        return false;
    }
    const ggml_tensor *w0 = n0->src[0], *x = n0->src[1];
    if (!w0 || !x || x->type != GGML_TYPE_F32 || n0->type != GGML_TYPE_F32 || nsig->type != GGML_TYPE_F32) return false;
    const uint32_t N = (uint32_t)x->ne[1];
    if (!v47_dec_n_ok(N) || x->ne[2] != 1 || x->ne[3] != 1 || !ggml_is_contiguous(x) || !ggml_is_contiguous(nsig)) return false;
    if ((w0->type != GGML_TYPE_Q4_K && w0->type != GGML_TYPE_Q5_K) || !ggml_is_contiguous(w0)) return false;
    if (w0->ne[0] != 6656 || (w0->ne[1] & 1) != 0 || w0->ne[1] < 4096 || w0->ne[2] != 1 || w0->ne[3] != 1) return false;
    if ((n0->flags & GGML_TENSOR_FLAG_OUTPUT) || count_consumers(cgraph, node_idx + 1, n0) != 1u) {
        static std::atomic_flag s_r3 = ATOMIC_FLAG_INIT;
        if (strstr(w0->name, "attn_gate") && !s_r3.test_and_set(std::memory_order_relaxed))
            GGML_LOG_INFO("B390 V4.6 sig_rej3 flags=%u cons=%u\n", (unsigned)n0->flags, count_consumers(cgraph, node_idx + 1, n0));
        return false;
    }
    if (ggml_vk_tensors_overlap(nsig, x, false)) return false;
    pipes_t &ps = get_pipes(ctx->device);
    iq_v33::pipes_t &ps33 = iq_v33::get_pipes(ctx->device);
    state_t &st = get_state(ctx);
    const uint32_t K = 6656u, M = (uint32_t)w0->ne[1];
    const uint64_t boff = (uint64_t(K) * N) / 4u;
    const uint64_t y_bytes = uint64_t(K) * N + uint64_t(K / 32u) * N * 8u;
    if (ctx->prealloc_size_y < y_bytes) { ctx->prealloc_size_y = y_bytes; ggml_vk_preallocate_buffers(ctx, subctx); }
    vk_subbuffer d_Y = { ctx->prealloc_y, 0, y_bytes };
    vk_pipeline prep = ps33.q8_soa_ds;
    if (ctx->prealloc_y_last_pipeline_used != prep.get() || ctx->prealloc_y_last_tensor_used != x || ctx->prealloc_y_last_k_padded) {
        if (ctx->prealloc_y_need_sync) ggml_vk_sync_buffers(ctx, subctx);
        ggml_pipeline_request_descriptor_sets(ctx, prep, 1);
        iq_v33::push_t qpc = { K, N, (uint32_t)boff, 0u };
        ggml_vk_dispatch_pipeline(ctx, subctx, prep, { ggml_vk_tensor_subbuffer(ctx, x), d_Y }, qpc, { K / 32u, N, 1u });
        ggml_vk_sync_buffers(ctx, subctx);
        ctx->prealloc_y_last_pipeline_used = prep.get(); ctx->prealloc_y_last_tensor_used = x; ctx->prealloc_y_last_k_padded = false;
    }
    vk_pipeline p = (N == 8u) ? ((w0->type == GGML_TYPE_Q5_K) ? ps.v47_q5k_sig_n8_w64_r2 : ps.v47_q4k_sig_n8_w64_r2)
                              : ((w0->type == GGML_TYPE_Q5_K) ? ps.v46_q5k_sig_n7_w64_r2 : ps.v46_q4k_sig_n7_w64_r2);
    ggml_pipeline_request_descriptor_sets(ctx, p, 1);
    iq_v33::push_t pc = { M, N, K, (uint32_t)boff };
    ggml_vk_dispatch_pipeline(ctx, subctx, p,
        { ggml_vk_tensor_subbuffer(ctx, w0), d_Y, ggml_vk_tensor_subbuffer(ctx, nsig) }, pc, { M / 2u, 1u, 1u });
    ctx->prealloc_y_need_sync = true;
    st.skip.insert(nsig);
    static std::atomic_flag s_sg4 = ATOMIC_FLAG_INIT, s_sg5 = ATOMIC_FLAG_INIT;
    auto *fl = (w0->type == GGML_TYPE_Q5_K) ? &s_sg5 : &s_sg4;
    if (!fl->test_and_set(std::memory_order_relaxed))
        GGML_LOG_INFO("B390 V4.6 hit %s M=%u N=%u K=%u\n", p->name.c_str(), M, N, K);
    return true;
}

static bool try_fuse_qg_sig(ggml_backend_vk_context * ctx, vk_context & subctx,
                            const ggml_cgraph * cgraph, int node_idx) {
    if (try_fuse_qg_dec(ctx, subctx, cgraph, node_idx)) return true;
    if (f_qg_fuse() <= 0 || ctx->epilogue || ctx->num_additional_fused_ops != 0) return false;
    ggml_tensor * qnode = cgraph->nodes[node_idx];
    if (qnode->op != GGML_OP_MUL_MAT || qnode->src[2] != nullptr) return false;
    const ggml_tensor * wq = qnode->src[0], * x = qnode->src[1];
    if (!wq || !x || wq->ne[0] != 6656 || wq->ne[1] != 4096 || wq->ne[2] != 1 || wq->ne[3] != 1) return false;
    if (wq->type != GGML_TYPE_Q4_K && wq->type != GGML_TYPE_Q5_K) return false;
    if (x->type != GGML_TYPE_F32 || qnode->type != GGML_TYPE_F32 || x->ne[2] != 1 || x->ne[3] != 1) return false;
    if (!ggml_is_contiguous(x) || !ggml_is_contiguous(qnode) || !ggml_is_contiguous(wq)) return false;
    const uint32_t K = 6656u, M = 4096u, N = (uint32_t)x->ne[1];
    const uint32_t max_n = f_ub512() >= 2 ? 1024u : (f_ub512() > 0 ? 512u : 256u);
    if (N < 129u || N > max_n) return false;
    if (!wq->name || !strstr(wq->name, "attn_q.weight")) return false;

    ggml_tensor * gnode = nullptr, * snode = nullptr, * knode = nullptr, * vnode = nullptr;
    // Match the gate by its exact input, not its distance from the query.
    // A split attention graph puts sigmoid at offset 40. A missed match
    // would leave the packed activation without its intended consumer.
    for (int j = node_idx + 1; j < cgraph->n_nodes; ++j) {
        ggml_tensor * n = cgraph->nodes[j];
        if (!knode && n->op == GGML_OP_MUL_MAT && n->src[1] == x && n->src[2] == nullptr &&
            n->src[0]->type == GGML_TYPE_Q8_0 && n->src[0]->ne[0] == K && n->src[0]->ne[1] == 256 &&
            n->src[0]->name && strstr(n->src[0]->name, "attn_k.weight") &&
            ggml_is_contiguous(n->src[0]) && ggml_is_contiguous(n) && n->type == GGML_TYPE_F32 &&
            !(n->flags & GGML_TENSOR_FLAG_OUTPUT)) knode = n;
        else if (!vnode && n->op == GGML_OP_MUL_MAT && n->src[1] == x && n->src[2] == nullptr &&
                 n->src[0]->type == GGML_TYPE_Q8_0 && n->src[0]->ne[0] == K && n->src[0]->ne[1] == 256 &&
                 n->src[0]->name && strstr(n->src[0]->name, "attn_v.weight") &&
                 ggml_is_contiguous(n->src[0]) && ggml_is_contiguous(n) && n->type == GGML_TYPE_F32 &&
                 !(n->flags & GGML_TENSOR_FLAG_OUTPUT)) vnode = n;
        else if (!gnode && n->op == GGML_OP_MUL_MAT && n->src[1] == x && n->src[2] == nullptr &&
                 n->src[0]->type == wq->type && n->src[0]->ne[0] == K && n->src[0]->ne[1] == M &&
                 n->src[0]->name && strstr(n->src[0]->name, "attn_gate.weight") &&
                 ggml_is_contiguous(n->src[0]) && ggml_is_contiguous(n) && n->type == GGML_TYPE_F32 &&
                 !(n->flags & GGML_TENSOR_FLAG_OUTPUT)) gnode = n;
        else if (gnode && !snode && n->op == GGML_OP_UNARY && ggml_get_unary_op(n) == GGML_UNARY_OP_SIGMOID &&
                 n->src[0] == gnode && ggml_is_contiguous(n) && n->type == GGML_TYPE_F32) {
            snode = n; break;
        }
    }
    if (!gnode || !snode) return false;
    if (count_consumers(cgraph, node_idx + 1, gnode) != 1u) return false;
    if (count_consumers(cgraph, node_idx + 1, snode) != 1u || (snode->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
    if (ggml_vk_tensors_overlap(qnode, x, false)) return false;

    pipes_t &ps = get_pipes(ctx->device);
    v35_rt::pipes_t &ps35 = v35_rt::get_pipes(ctx->device);
    state_t &st = get_state(ctx);
    const bool use_qg_i8 = (f_v40_qg_i8() > 0 && f_v40_mm512() > 0 && N > 256u && N <= 512u);
    const bool use_sig16 = (f_v40_sig16() > 0) || use_qg_i8;
    const bool use_q8_kv = (f_v40_q8_kv() > 0 && f_v40_mm512() > 0 && N > 256u && N <= 512u &&
                            knode != nullptr && vnode != nullptr &&
                            !ggml_vk_tensors_overlap(knode, x, false) && !ggml_vk_tensors_overlap(vnode, x, false) &&
                            !ggml_vk_tensors_overlap(knode, qnode, false) && !ggml_vk_tensors_overlap(vnode, qnode, false) &&
                            !ggml_vk_tensors_overlap(knode, vnode, false));
    uint32_t npad16 = pad16(N);
    uint32_t boff = (uint32_t)((uint64_t(K) * npad16) / 4u);
    const bool q8_has_pk = (st.q8_src == x && st.q8_N == N && st.q8_K == K && (st.q8_kind == 2561u || st.q8_kind == 2562u));
    const bool q8_has_sb = (q8_has_pk && st.q8_kind == 2561u);
    size_t q8_bytes = size_t(K) * npad16 + size_t(K / 256u) * npad16 * 4u + (q8_has_sb ? (size_t(K / 32u) * npad16 * 4u) : 0u);
    if (use_qg_i8 || use_q8_kv) {
        ensure_buf(ctx->device, st, st.q8_buf, st.q8_buf_sz, q8_bytes);
        if (!q8_has_pk && (st.q8_src != x || st.q8_N != N || st.q8_K != K || st.q8_kind != 256u)) {
            if (st.q8_dirty) ggml_vk_sync_buffers(ctx, subctx);
            iq_v33::push_t qpc = { K, N, boff, 0u };
            vk_subbuffer d_Q8 = { st.q8_buf, 0, q8_bytes };
            ggml_pipeline_request_descriptor_sets(ctx, ps35.q8_256, 1);
            ggml_vk_dispatch_pipeline(ctx, subctx, ps35.q8_256, { ggml_vk_tensor_subbuffer(ctx, x), d_Q8 }, qpc, { K / 256u, N, 1u });
            ggml_vk_sync_buffers(ctx, subctx);
            st.q8_src = x; st.q8_boff = boff; st.q8_N = N; st.q8_K = K; st.q8_kind = 256u; st.q8_dirty = true;
        }
    }
    const size_t sig_bytes = size_t(M) * N * (use_sig16 ? 2u : 4u);
    ensure_buf(ctx->device, st, st.sig_tmp, st.sig_tmp_sz, sig_bytes);
    if (st.sig_dirty) ggml_vk_sync_buffers(ctx, subctx);
    vk_subbuffer d_SIG = { st.sig_tmp, 0, sig_bytes };

    if (use_qg_i8) {
        vk_subbuffer d_BQ = { st.q8_buf, 0, q8_bytes };
        iq_v33::push_t pc = { M, N, K, boff };
        if (f_v42_qg512() > 0 && (M & 31u) == 0u) {
            vk_pipeline pqg = (wq->type == GGML_TYPE_Q5_K) ? ps.q5k_qg_32x512 : ps.q4k_qg_32x512;
            ggml_pipeline_request_descriptor_sets(ctx, pqg, 1);
            ggml_vk_dispatch_pipeline(ctx, subctx, pqg,
                { ggml_vk_tensor_subbuffer(ctx, wq), ggml_vk_tensor_subbuffer(ctx, gnode->src[0]),
                  d_BQ, ggml_vk_tensor_subbuffer(ctx, qnode), d_SIG }, pc, { 1u, M / 32u, 1u });
            static std::atomic_flag s_qg5 = ATOMIC_FLAG_INIT;
            if (!s_qg5.test_and_set(std::memory_order_relaxed))
                GGML_LOG_INFO("B390 V4.2 hit %s N=%u\n", pqg->name.c_str(), N);
        } else if ((f_v43_pack_b() & 8) != 0) {
            const bool r4 = ((f_v43_r4c1() & 8) != 0);
            const bool use_pf2 = ((f_v43_pf2_mask() & 8) != 0);
            const bool use_sb = (q8_has_sb && f_v43_sumb() > 0 && f_v43_fuse_pk() > 0);
            vk_subbuffer d_PK = q8_has_pk ? d_BQ : pack_b_buf(ctx, subctx, ps, st, d_BQ, K, N, npad16);
            const bool qg_v48_ok = (f_v48_serp_pf() > 0 && !use_sb && use_pf2 && r4);
            const bool qg_v48_v4 = qg_v48_ok && ((M & 3u) == 0u) && ((ggml_vk_tensor_buffer_offset(ctx, qnode) & 15u) == 0u);
            vk_pipeline pq = use_sb
                ? ((wq->type == GGML_TYPE_Q5_K) ? (r4 ? ps.v43b_q5k_sumb_r4c1 : ps.v43b_q5k_sumb_r2c2)
                                                : (r4 ? ps.v43b_q4k_sumb_r4c1 : ps.v43b_q4k_sumb_r2c2))
                : use_pf2
                ? ((wq->type == GGML_TYPE_Q5_K) ? (r4 ? ((qg_v48_v4 && ps.v48_q5k_pk_r4c1_pf2) ? ps.v48_q5k_pk_r4c1_pf2 : ((f_v47_pf_t1024() > 0 && ps.v47_q5k_pk_r4c1_pf2_t1024) ? ps.v47_q5k_pk_r4c1_pf2_t1024 : ps.v43c_q5k_pk_r4c1_pf2)) : ps.v43c_q5k_pk_r2c2_pf2)
                                                : (r4 ? ((qg_v48_v4 && ps.v48_q4k_pk_r4c1_pf2) ? ps.v48_q4k_pk_r4c1_pf2 : ((f_v47_pf_t1024() > 0 && ps.v47_q4k_pk_r4c1_pf2_t1024) ? ps.v47_q4k_pk_r4c1_pf2_t1024 : ps.v43c_q4k_pk_r4c1_pf2)) : ps.v43c_q4k_pk_r2c2_pf2))
                : ((wq->type == GGML_TYPE_Q5_K) ? (r4 ? ps.v43_q5k_pk_r4c1 : ps.v43_q5k_pk_r2c2)
                                                : (r4 ? ps.v43_q4k_pk_r4c1 : ps.v43_q4k_pk_r2c2));
            vk_pipeline pg = use_sb
                ? ((wq->type == GGML_TYPE_Q5_K) ? (r4 ? ps.v43b_q5k_g_sig_sumb_r4c1 : ps.v43b_q5k_g_sig_sumb_r2c2)
                                                : (r4 ? ps.v43b_q4k_g_sig_sumb_r4c1 : ps.v43b_q4k_g_sig_sumb_r2c2))
                : use_pf2
                ? ((wq->type == GGML_TYPE_Q5_K) ? (r4 ? ((qg_v48_ok && ps.v48_q5k_g_sig_pk_r4c1_pf2) ? ps.v48_q5k_g_sig_pk_r4c1_pf2 : ((f_v47_pf_t1024() > 0 && ps.v47_q5k_g_sig_pk_r4c1_pf2_t1024) ? ps.v47_q5k_g_sig_pk_r4c1_pf2_t1024 : ps.v43c_q5k_g_sig_pk_r4c1_pf2)) : ps.v43c_q5k_g_sig_pk_r2c2_pf2)
                                                : (r4 ? ((qg_v48_ok && ps.v48_q4k_g_sig_pk_r4c1_pf2) ? ps.v48_q4k_g_sig_pk_r4c1_pf2 : ((f_v47_pf_t1024() > 0 && ps.v47_q4k_g_sig_pk_r4c1_pf2_t1024) ? ps.v47_q4k_g_sig_pk_r4c1_pf2_t1024 : ps.v43c_q4k_g_sig_pk_r4c1_pf2)) : ps.v43c_q4k_g_sig_pk_r2c2_pf2))
                : ((wq->type == GGML_TYPE_Q5_K) ? (r4 ? ps.v43_q5k_g_sig_pk_r4c1 : ps.v43_q5k_g_sig_pk_r2c2)
                                                : (r4 ? ps.v43_q4k_g_sig_pk_r4c1 : ps.v43_q4k_g_sig_pk_r2c2));
            ggml_pipeline_request_descriptor_sets(ctx, pq, 1);
            ggml_vk_dispatch_pipeline(ctx, subctx, pq, { ggml_vk_tensor_subbuffer(ctx, wq), d_BQ, ggml_vk_tensor_subbuffer(ctx, qnode), d_PK }, pc, { 1u, M / 64u, 1u });
            ggml_pipeline_request_descriptor_sets(ctx, pg, 1);
            ggml_vk_dispatch_pipeline(ctx, subctx, pg, { ggml_vk_tensor_subbuffer(ctx, gnode->src[0]), d_BQ, d_SIG, d_PK }, pc, { 1u, M / 64u, 1u });
            static std::atomic_flag s_qgpk = ATOMIC_FLAG_INIT;
            if (!s_qgpk.test_and_set(std::memory_order_relaxed))
                GGML_LOG_INFO("B390 %s hit %s (g=%s) N=%u\n", qg_v48_ok ? "V4.8" : "V4.3", pq->name.c_str(), pg->name.c_str(), N);
        } else {
            vk_pipeline pq = (wq->type == GGML_TYPE_Q5_K) ? ps.q5k_512 : ps.q4k_512;
            vk_pipeline pg = (wq->type == GGML_TYPE_Q5_K) ? ps.q5k_g_sig_512 : ps.q4k_g_sig_512;
            ggml_pipeline_request_descriptor_sets(ctx, pq, 1);
            ggml_vk_dispatch_pipeline(ctx, subctx, pq, { ggml_vk_tensor_subbuffer(ctx, wq), d_BQ, ggml_vk_tensor_subbuffer(ctx, qnode) }, pc, { 1u, M / 64u, 1u });
            ggml_pipeline_request_descriptor_sets(ctx, pg, 1);
            ggml_vk_dispatch_pipeline(ctx, subctx, pg, { ggml_vk_tensor_subbuffer(ctx, gnode->src[0]), d_BQ, d_SIG }, pc, { 1u, M / 64u, 1u });
        }
    } else {
        const uint32_t npad = (N + 255u) & ~255u;
        const uint64_t y_bytes = uint64_t(K) * npad * 2u;
        if (ctx->prealloc_size_y < y_bytes) { ctx->prealloc_size_y = y_bytes; ggml_vk_preallocate_buffers(ctx, subctx); }
        vk_pipeline cpy_pipe = ggml_vk_get_cpy_pipeline(ctx, x, nullptr, GGML_TYPE_F16);
        if (ctx->prealloc_y_last_pipeline_used != cpy_pipe.get() || ctx->prealloc_y_last_tensor_used != x || ctx->prealloc_y_last_k_padded) {
            if (ctx->prealloc_y_need_sync) ggml_vk_sync_buffers(ctx, subctx);
            ggml_pipeline_request_descriptor_sets(ctx, cpy_pipe, 1);
            vk_subbuffer d_Y_qg = { ctx->prealloc_y, 0, y_bytes };
            ggml_vk_cpy_to_contiguous(ctx, subctx, cpy_pipe, x, ggml_vk_tensor_subbuffer(ctx, x), d_Y_qg);
            ggml_vk_sync_buffers(ctx, subctx);
            ctx->prealloc_y_last_pipeline_used = cpy_pipe.get(); ctx->prealloc_y_last_tensor_used = x; ctx->prealloc_y_last_k_padded = false;
        }
        const int qgd = f_qg_dirb();
        vk_pipeline p = use_sig16
            ? ((wq->type == GGML_TYPE_Q5_K) ? ps.q5k_qg_s16 : ps.q4k_qg_s16)
            : ((wq->type == GGML_TYPE_Q5_K) ? (qgd >= 2 ? ps.q5k_qg_64_dirb_pp1 : (qgd == 1 ? ps.q5k_qg_dirb : ps.q5k_qg))
                                            : (qgd >= 2 ? ps.q4k_qg_64_dirb_pp1 : (qgd == 1 ? ps.q4k_qg_dirb : ps.q4k_qg)));
        const uint32_t qg_bm = (use_sig16 || qgd >= 2) ? 64u : 128u;
        ggml_pipeline_request_descriptor_sets(ctx, p, 1);
        iq_v33::push_t pc = { M, N, K, 0u };
        vk_subbuffer d_Y_qg2 = { ctx->prealloc_y, 0, y_bytes };
        ggml_vk_dispatch_pipeline(ctx, subctx, p,
            { ggml_vk_tensor_subbuffer(ctx, wq), ggml_vk_tensor_subbuffer(ctx, gnode->src[0]),
              d_Y_qg2, ggml_vk_tensor_subbuffer(ctx, qnode), d_SIG },
            pc, { (N + 255u) / 256u, M / qg_bm, 1u });
        ctx->prealloc_y_need_sync = true;
    }
    if (use_q8_kv) {
        vk_subbuffer d_BQ = { st.q8_buf, 0, q8_bytes };
        iq_v33::push_t kpc = { 256u, N, K, boff };
        vk_pipeline pkv = q8_has_pk ? ps.v43b_q8_kv_pk : ps.q8_kv_512;
        ggml_pipeline_request_descriptor_sets(ctx, pkv, 1);
        ggml_vk_dispatch_pipeline(ctx, subctx, pkv,
            { ggml_vk_tensor_subbuffer(ctx, knode->src[0]), ggml_vk_tensor_subbuffer(ctx, vnode->src[0]),
              d_BQ, ggml_vk_tensor_subbuffer(ctx, knode), ggml_vk_tensor_subbuffer(ctx, vnode) },
            kpc, { 1u, 16u, 1u });
        st.skip.insert(knode); st.skip.insert(vnode);
    }
    st.sig_dirty = true; st.sig_is_f16 = use_sig16; st.sig_active = snode; st.sig_active_bytes = sig_bytes;
    st.sig_map[snode] = 1u;
    st.skip.insert(gnode); st.skip.insert(snode);
    return true;
}

// 3a. Standalone lossless FWHT(64) + MUL(sig16) + q8_256 (for FA_I8=0! Eliminates 33.6 MB/layer!)
static bool try_fuse_fwht64_sig(ggml_backend_vk_context *ctx, vk_context &subctx,
                                const ggml_cgraph *cgraph, int node_idx) {
    if (try_fuse_v_fwht_srq4(ctx, subctx, cgraph, node_idx)) return true;
    if (f_v42_fwht_msig() <= 0 || ctx->epilogue || ctx->num_additional_fused_ops != 0) return false;
    state_t &st = get_state(ctx);
    if (!st.sig_active || !st.sig_is_f16) return false;
    const ggml_tensor *rot = cgraph->nodes[node_idx];
    if (rot->op != GGML_OP_MUL_MAT || rot->src[2] != nullptr || (rot->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
    if (ggml_get_op_params_i32(rot, 1) != GGML_HINT_SRC0_IS_HADAMARD || !rot->src[0] || rot->src[0]->ne[0] != 64 || rot->ne[0] != 64) return false;
    if (rot->type != GGML_TYPE_F32 || !rot->src[1] || rot->src[1]->type != GGML_TYPE_F32 || !ggml_is_contiguous(rot->src[1]) || !ggml_is_contiguous(rot)) return false;
    if (count_consumers(cgraph, node_idx + 1, rot) != 1u) return false;
    const ggml_tensor *cur_alias = rot;
    std::vector<const ggml_tensor *> ex_skip;
    int m_idx = -1, n_idx = -1;
    for (int j = node_idx + 1; j < cgraph->n_nodes && j < node_idx + 12; ++j) {
        ggml_tensor *cn = cgraph->nodes[j];
        if (st.skip.count(cn)) continue;
        if (cn->op == GGML_OP_RESHAPE && cn->src[0] == cur_alias) {
            if (count_consumers(cgraph, j + 1, cn) != 1u || (cn->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
            ex_skip.push_back(cn); cur_alias = cn; continue;
        }
        if (cn->src[0] == cur_alias || cn->src[1] == cur_alias) { m_idx = j; break; }
        return false;
    }
    if (m_idx < 0 || m_idx + 1 >= cgraph->n_nodes) return false;
    ggml_tensor *mul = cgraph->nodes[m_idx];
    for (int j = m_idx + 1; j < cgraph->n_nodes && j < m_idx + 6; ++j) {
        const ggml_tensor *cn = cgraph->nodes[j];
        if (st.skip.count(cn)) continue;
        if (cn->src[0] == mul || cn->src[1] == mul) { n_idx = j; break; }
        return false;
    }
    if (n_idx < 0) return false;
    const ggml_tensor *next = cgraph->nodes[n_idx];
    if (mul->op != GGML_OP_MUL || (mul->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
    const bool ok_ops = (mul->src[0] == cur_alias && mul->src[1] == st.sig_active) || (mul->src[1] == cur_alias && mul->src[0] == st.sig_active);
    if (!ok_ops || !ggml_is_contiguous(mul) || mul->type != GGML_TYPE_F32 || mul->ne[0] != 4096 || mul->ne[2] != 1 || mul->ne[3] != 1) return false;
    if (next->op != GGML_OP_MUL_MAT || next->src[1] != mul || next->src[2] != nullptr) return false;
    const uint32_t K = 4096u, N = (uint32_t)mul->ne[1];
    if (N < 129u || N > 512u || (N <= 256u && (N & 15u) != 0u) || !q45_i8_hit(next->src[0]->type, (uint32_t)next->src[0]->ne[1], K)) return false;
    if (count_consumers(cgraph, m_idx + 1, mul) != 1u) return false;

    pipes_t &ps = get_pipes(ctx->device);
    v35_rt::pipes_t &ps35 = v35_rt::get_pipes(ctx->device);
    const bool use_fw_pk = (f_v43_fuse_pk() > 0 && f_v40_mm512() > 0 && N > 256u && N <= 512u);
    const bool use_fw_pk_sb = use_fw_pk && (f_v43_sumb() > 0);
    const uint32_t npad16 = (N > 256u) ? pad16(N) : N;
    const uint32_t qboff = (uint32_t)((uint64_t(K) * npad16) / 4u);
    const uint64_t y_bytes = uint64_t(K) * npad16 + uint64_t(K / 256u) * npad16 * 4u + (use_fw_pk_sb ? (uint64_t(K / 32u) * npad16 * 4u) : 0u);
    if (ctx->prealloc_size_y < y_bytes) { ctx->prealloc_size_y = y_bytes; ggml_vk_preallocate_buffers(ctx, subctx); }
    if (ctx->prealloc_y_need_sync) ggml_vk_sync_buffers(ctx, subctx);
    vk_subbuffer d_A = ggml_vk_tensor_subbuffer(ctx, rot->src[1]);
    vk_subbuffer d_S = { st.sig_tmp, 0, st.sig_active_bytes };
    vk_subbuffer d_Y = { ctx->prealloc_y, 0, y_bytes };
    vk_pipeline fp_fw = use_fw_pk_sb ? ps.v43b_fwht64_msig16_pk_sb : (use_fw_pk ? ps.v43c_fwht64_msig16_pk : ps.fwht64_mulsig16);
    ggml_pipeline_request_descriptor_sets(ctx, fp_fw, 1);
    iq_v33::push_t pc = { K, N, qboff, 0u };
    ggml_vk_dispatch_pipeline(ctx, subctx, fp_fw, { d_A, d_S, d_Y }, pc, { K / 256u, N, 1u });
    ggml_vk_sync_buffers(ctx, subctx);
    ctx->prealloc_y_last_pipeline_used = use_fw_pk ? fp_fw.get() : ps35.q8_256.get();
    ctx->prealloc_y_last_tensor_used = mul; ctx->prealloc_y_last_k_padded = false;
    const ggml_tensor *snode = st.sig_active;
    st.sig_map.erase(snode); st.sig_active = nullptr; st.sig_dirty = false; st.sig_is_f16 = false;
    for (const ggml_tensor *es : ex_skip) st.skip.insert(es);
    st.skip.insert(mul);
    static std::atomic_flag s_fm = ATOMIC_FLAG_INIT;
    if (!s_fm.test_and_set(std::memory_order_relaxed))
        GGML_LOG_INFO("B390 V4.3c hit %s N=%u\n", fp_fw->name.c_str(), N);
    return true;
}

// 3b. Consume st.sig_tmp (FP16 or FP32!) in MUL(attn_out, snode)
static bool try_consume_sig_mul(ggml_backend_vk_context * ctx, vk_context & subctx,
                                const ggml_cgraph * cgraph, int node_idx,
                                const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * node) {
    if (try_fuse_mul_q8ds(ctx, subctx, cgraph, node_idx, src0, src1, node)) return true;
    if (f_qg_fuse() <= 0) return false;
    state_t &st = get_state(ctx);
    if (st.sig_map.empty()) return false;
    const bool s0 = (st.sig_map.count(src0) > 0), s1 = (st.sig_map.count(src1) > 0);
    if (!s0 && !s1) return false;
    const ggml_tensor * snode = s0 ? src0 : src1, * aout = s0 ? src1 : src0;
    GGML_ASSERT(st.sig_active == snode);
    const uint32_t ne = (uint32_t)ggml_nelements(node), n4 = ne >> 2u;
    const uint32_t K = (uint32_t)node->ne[0], N = (uint32_t)node->ne[1];
    pipes_t &ps = get_pipes(ctx->device);
    vk_subbuffer d_A = ggml_vk_tensor_subbuffer(ctx, aout);
    vk_subbuffer d_S = { st.sig_tmp, 0, st.sig_active_bytes };
    const bool is16 = st.sig_is_f16;

    bool fused_f16 = false;
    if (!ctx->epilogue && ctx->num_additional_fused_ops == 0 && !(node->flags & GGML_TENSOR_FLAG_OUTPUT) &&
        node->type == GGML_TYPE_F32 && node->ne[2] == 1 && node->ne[3] == 1 &&
        ggml_is_contiguous(aout) && ggml_is_contiguous(node) && (ne & 3u) == 0u && node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * next = cgraph->nodes[node_idx + 1];
        if (next->op == GGML_OP_MUL_MAT && next->src[1] == node && next->src[2] == nullptr &&
            (next->src[0]->type == GGML_TYPE_Q4_K || next->src[0]->type == GGML_TYPE_Q5_K) &&
            count_consumers(cgraph, node_idx + 2, node) == 0u) fused_f16 = true;
    }

    if (fused_f16 && q45_i8_hit(cgraph->nodes[node_idx + 1]->src[0]->type, (uint32_t)cgraph->nodes[node_idx + 1]->src[0]->ne[1], K) &&
        (K & 255u) == 0u && N >= 129u && N <= (f_ub512() >= 2 ? 1024u : (f_ub512() > 0 ? 512u : 256u)) && (N > 256u || (N & 15u) == 0u)) {
        v35_rt::pipes_t &ps35 = v35_rt::get_pipes(ctx->device);
        const uint32_t npad16 = (N > 256u) ? pad16(N) : N;
        const uint32_t qboff = (uint32_t)((uint64_t(K) * npad16) / 4u);
        const uint64_t y_bytes = uint64_t(K) * npad16 + uint64_t(K / 256u) * npad16 * 4u;
        if (ctx->prealloc_size_y < y_bytes) { ctx->prealloc_size_y = y_bytes; ggml_vk_preallocate_buffers(ctx, subctx); }
        if (ctx->prealloc_y_need_sync) ggml_vk_sync_buffers(ctx, subctx);
        vk_subbuffer d_Y = { ctx->prealloc_y, 0, y_bytes };
        vk_pipeline p = is16 ? ps.mul_sig16_q8_256 : ps.mul_sig_q8_256;
        ggml_pipeline_request_descriptor_sets(ctx, p, 1);
        iq_v33::push_t pc = { K, N, qboff, 0u };
        ggml_vk_dispatch_pipeline(ctx, subctx, p, { d_A, d_S, d_Y }, pc, { K / 256u, N, 1u });
        ggml_vk_sync_buffers(ctx, subctx);
        ctx->prealloc_y_last_pipeline_used = ps35.q8_256.get();
        ctx->prealloc_y_last_tensor_used = node; ctx->prealloc_y_last_k_padded = false;
    } else if (fused_f16) {
        const uint32_t npad = (N + 255u) & ~255u;
        const uint64_t y_bytes = uint64_t(K) * npad * 2u;
        if (ctx->prealloc_size_y < y_bytes) { ctx->prealloc_size_y = y_bytes; ggml_vk_preallocate_buffers(ctx, subctx); }
        if (ctx->prealloc_y_need_sync) ggml_vk_sync_buffers(ctx, subctx);
        vk_subbuffer d_Y = { ctx->prealloc_y, 0, y_bytes };
        vk_pipeline p = is16 ? ps.mul_sig16_f16 : ps.mul_sig_f16;
        ggml_pipeline_request_descriptor_sets(ctx, p, 1);
        iq_v33::push_t pc = { n4, 0u, 0u, 0u };
        ggml_vk_dispatch_pipeline(ctx, subctx, p, { d_A, d_S, d_Y }, pc, { (n4 + 255u) / 256u, 1u, 1u });
        ggml_vk_sync_buffers(ctx, subctx);
        ctx->prealloc_y_last_pipeline_used = ggml_vk_get_cpy_pipeline(ctx, node, nullptr, GGML_TYPE_F16).get();
        ctx->prealloc_y_last_tensor_used = node; ctx->prealloc_y_last_k_padded = false;
    } else {
        vk_pipeline p = is16 ? ps.mul_sig16_f32 : ps.mul_sig_f32;
        ggml_pipeline_request_descriptor_sets(ctx, p, 1);
        iq_v33::push_t pc = { n4, 0u, 0u, 0u };
        ggml_vk_dispatch_pipeline(ctx, subctx, p, { d_A, d_S, ggml_vk_tensor_subbuffer(ctx, node) }, pc, { (n4 + 255u) / 256u, 1u, 1u });
        ggml_vk_sync_buffers(ctx, subctx);
    }
    st.sig_map.erase(snode); st.sig_active = nullptr; st.sig_dirty = false; st.sig_is_f16 = false;
    return true;
}

// 3c. SwiGLU -> q8_256 / to_fp16
static bool dispatch_glu_fused_ub512(ggml_backend_vk_context *ctx, vk_context &subctx,
                                     const ggml_cgraph *cgraph, int node_idx,
                                     const ggml_tensor *src0, const ggml_tensor *src1, ggml_tensor *node) {
    if (v35_rt::f_fuse() <= 0) return false;
    if (!src0 || !src1 || ctx->epilogue || ctx->num_additional_fused_ops != 0) return false;
    if (ggml_get_glu_op(node) != GGML_GLU_OP_SWIGLU) return false;
    if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32) return false;
    if (node->ne[2] != 1 || node->ne[3] != 1 || src0->ne[2] != 1 || src1->ne[2] != 1) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(node)) return false;
    const uint32_t K = (uint32_t)node->ne[0], N = (uint32_t)node->ne[1];
    if ((K & 255u) != 0u || N < 129u || N > (f_ub512() >= 2 ? 1024u : (f_ub512() > 0 ? 512u : 256u))) return false;
    if (node->flags & GGML_TENSOR_FLAG_OUTPUT) return false;
    if (node_idx + 1 >= cgraph->n_nodes) return false;
    const ggml_tensor *next = cgraph->nodes[node_idx + 1];
    if (next->op != GGML_OP_MUL_MAT || next->src[1] != node || next->src[2] != nullptr) return false;
    const ggml_tensor *w = next->src[0];
    if (!w || w->ne[2] != 1 || w->ne[3] != 1 || next->type != GGML_TYPE_F32 || !ggml_is_contiguous(next)) return false;
    if ((uint32_t)w->ne[0] != K || (uint32_t)next->ne[1] != N) return false;
    const ggml_type wt = w->type;
    const uint32_t M = (uint32_t)w->ne[1];
    const bool q4_i8_hit = q45_i8_hit(wt, M, K) && ((M & 63u) == 0u) && (N > 256u || (N & 15u) == 0u);
    if (N <= 256u && !q4_i8_hit) return false;
    const bool q3_hit = (N > 256u) && v35_rt::f_q3k() > 0 && wt == GGML_TYPE_Q3_K && ((M & 63u) == 0u);
    const bool f16_hit = (N > 256u) && !q3_hit && !q4_i8_hit && v35_rt::f_fuse() >= 2 && w->ne[1] <= 65535 &&
                         (wt == GGML_TYPE_Q4_K || (wt == GGML_TYPE_Q3_K && v35_rt::f_q3k() == 0) || wt == GGML_TYPE_Q5_K);
    if (!q3_hit && !q4_i8_hit && !f16_hit) return false;
    if (count_consumers(cgraph, node_idx + 2, node) != 0u) return false;

    v35_rt::pipes_t &ps35 = v35_rt::get_pipes(ctx->device);
    const uint32_t npad = f16_hit ? ((N + 255u) & ~255u) : N;
    const uint32_t npad16 = (N > 256u) ? pad16(N) : N;
    const uint64_t y_bytes = (q3_hit || q4_i8_hit) ? (uint64_t(K) * npad16 + uint64_t(K / 256u) * npad16 * 4u)
                                                   : (uint64_t(K) * npad * 2u);
    if (ctx->prealloc_size_y < y_bytes) { ctx->prealloc_size_y = y_bytes; ggml_vk_preallocate_buffers(ctx, subctx); }
    if (ctx->prealloc_y_need_sync) ggml_vk_sync_buffers(ctx, subctx);
    vk_subbuffer d_Gate = ggml_vk_tensor_subbuffer(ctx, src0), d_Up = ggml_vk_tensor_subbuffer(ctx, src1);
    vk_subbuffer d_Y = { ctx->prealloc_y, 0, y_bytes };
    if (q3_hit || q4_i8_hit) {
        const uint32_t bscale_off_u32 = (uint32_t)((uint64_t(K) * npad16) / 4u);
        ggml_pipeline_request_descriptor_sets(ctx, ps35.swiglu_q8_256, 1);
        iq_v33::push_t pc = { K, N, bscale_off_u32, 0u };
        ggml_vk_dispatch_pipeline(ctx, subctx, ps35.swiglu_q8_256, { d_Gate, d_Up, d_Y }, pc, { K / 256u, N, 1u });
        ggml_vk_sync_buffers(ctx, subctx);
        ctx->prealloc_y_last_pipeline_used = ps35.q8_256.get();
    } else {
        const uint32_t n4 = (uint32_t)((uint64_t(K) * N) / 4u);
        ggml_pipeline_request_descriptor_sets(ctx, ps35.swiglu_to_fp16, 1);
        iq_v33::push_t pc = { n4, 0u, 0u, 0u };
        ggml_vk_dispatch_pipeline(ctx, subctx, ps35.swiglu_to_fp16, { d_Gate, d_Up, d_Y }, pc, { (n4 + 255u) / 256u, 1u, 1u });
        ggml_vk_sync_buffers(ctx, subctx);
        ctx->prealloc_y_last_pipeline_used = ggml_vk_get_cpy_pipeline(ctx, node, nullptr, GGML_TYPE_F16).get();
    }
    ctx->prealloc_y_last_tensor_used = node; ctx->prealloc_y_last_k_padded = false;
    return true;
}

// 4. Q3_K / Q4_K / Q5_K INT8 (routes q8_64 straight from iq3s_up_q8_64_q8_64!)
static bool dispatch_q3k_ub512(ggml_backend_vk_context * ctx, vk_context & subctx,
                               const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (ctx->epilogue || ctx->num_additional_fused_ops != 0 || dst->src[2] != nullptr) return false;
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    const ggml_type t = src0->type;
    const uint32_t K = (uint32_t)src0->ne[0], M = (uint32_t)src0->ne[1], N = (uint32_t)src1->ne[1];
    if ((K & 255u) != 0u || (M & 63u) != 0u || !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;

    pipes_t &ps = get_pipes(ctx->device);
    // V4.2 Q8_64 direct handoff from IQ3_S up -> Q3_K/Q4_K ffn_down!
    if (f_v42_q864() >= 2 && N > 256u && N <= 512u && K == 19968u && M == 6656u &&
        (t == GGML_TYPE_Q3_K || t == GGML_TYPE_Q4_K) &&
        ctx->prealloc_y_last_pipeline_used == ps.iq3s_up_q8_64_q8_64.get() &&
        ctx->prealloc_y_last_tensor_used == src1 && !ctx->prealloc_y_last_k_padded) {
        const uint32_t npad16 = pad16(N);
        const uint64_t boff = (uint64_t(K) * npad16) / 4u;
        const uint64_t y_bytes = uint64_t(K) * npad16 + uint64_t(K / 64u) * npad16 * 4u;
        vk_subbuffer d_Y = { ctx->prealloc_y, 0, y_bytes };
        vk_pipeline p = (t == GGML_TYPE_Q3_K) ? ps.q3k_512_q8_64 : ps.q4k_512_q8_64;
        ggml_pipeline_request_descriptor_sets(ctx, p, 1);
        iq_v33::push_t pc = { M, N, K, (uint32_t)boff };
        ggml_vk_dispatch_pipeline(ctx, subctx, p, { ggml_vk_tensor_subbuffer(ctx, src0), d_Y, ggml_vk_tensor_subbuffer(ctx, dst) }, pc, { 1u, M / 64u, 1u });
        ctx->prealloc_y_need_sync = true;
        static std::atomic_flag s_qd64 = ATOMIC_FLAG_INIT;
        if (!s_qd64.test_and_set(std::memory_order_relaxed))
            GGML_LOG_INFO("B390 V4.2 hit %s M=%u N=%u K=%u\n", p->name.c_str(), M, N, K);
        return true;
    }

    const bool is_q3 = (t == GGML_TYPE_Q3_K && v35_rt::f_q3k() > 0);
    const uint32_t max_n = f_ub512() >= 2 ? 1024u : (f_ub512() > 0 ? 512u : 256u);
    const bool q3_dirb = is_q3 && f_q3k_dirb() > 0 && N >= 129u && N <= max_n && (N > 256u || (N & 15u) == 0u);
    const bool q3_ub512 = is_q3 && !q3_dirb && f_ub512() > 0 && N > 256u && N <= max_n;
    const bool is_q5 = (t == GGML_TYPE_Q5_K);
    const bool q45_hit = q45_i8_hit(t, M, K) && N >= 129u && N <= max_n && (N > 256u || (N & 15u) == 0u) &&
                         !(f_qg_fuse() > 0 && M == 4096u && K == 6656u && src0->name && strstr(src0->name, "attn_q.weight"));
    if (!q3_dirb && !q3_ub512 && !q45_hit) return false;

    v35_rt::pipes_t &ps35 = v35_rt::get_pipes(ctx->device);
    const uint32_t npad16 = (N > 256u) ? pad16(N) : N;
    const uint64_t boff = (uint64_t(K) * npad16) / 4u;
    const bool y_has_pk_sb = (ctx->prealloc_y_last_tensor_used == src1 && !ctx->prealloc_y_last_k_padded &&
                              ((ps.v43b_fp16_to_pk_sb && ctx->prealloc_y_last_pipeline_used == ps.v43b_fp16_to_pk_sb.get()) ||
                               (ps.v43b_fwht64_msig16_pk_sb && ctx->prealloc_y_last_pipeline_used == ps.v43b_fwht64_msig16_pk_sb.get())));
    const bool y_has_pk_clean = (ctx->prealloc_y_last_tensor_used == src1 && !ctx->prealloc_y_last_k_padded &&
                                 ((ps.v43c_fp16_to_pk && ctx->prealloc_y_last_pipeline_used == ps.v43c_fp16_to_pk.get()) ||
                                  (ps.v43c_fwht64_msig16_pk && ctx->prealloc_y_last_pipeline_used == ps.v43c_fwht64_msig16_pk.get()) ||
                                  (ps.v43c_fa_i8_1s_bc128_w512_alias_fwht64_pk && ctx->prealloc_y_last_pipeline_used == ps.v43c_fa_i8_1s_bc128_w512_alias_fwht64_pk.get()) ||
                                  (ps.v43c_fa_i8_bc128_w512_alias_fwht64_pk && ctx->prealloc_y_last_pipeline_used == ps.v43c_fa_i8_bc128_w512_alias_fwht64_pk.get()) ||
                                  (ps.v43d_fa_i8_1s_bc128_w256_fwht64_pk && ctx->prealloc_y_last_pipeline_used == ps.v43d_fa_i8_1s_bc128_w256_fwht64_pk.get()) ||
                                  (ps.v50_fa_pf_p2_w256_db_fwht64_pk && ctx->prealloc_y_last_pipeline_used == ps.v50_fa_pf_p2_w256_db_fwht64_pk.get()) ||
                                  (ps.v47_fa_i8_1s_bc128_w512_ch32_fwht64_pk && ctx->prealloc_y_last_pipeline_used == ps.v47_fa_i8_1s_bc128_w512_ch32_fwht64_pk.get()) ||
                                  (ps.v47_fa_i8_1s_bc128_w256_ch32_fwht64_pk && ctx->prealloc_y_last_pipeline_used == ps.v47_fa_i8_1s_bc128_w256_ch32_fwht64_pk.get()) ||
                                  (ps.v46_fa_i8_1s_bc128_w512_p8_fwht64_pk && ctx->prealloc_y_last_pipeline_used == ps.v46_fa_i8_1s_bc128_w512_p8_fwht64_pk.get()) ||
                                  (ps.v46_fa_i8_1s_bc128_w256_p8_fwht64_pk && ctx->prealloc_y_last_pipeline_used == ps.v46_fa_i8_1s_bc128_w256_p8_fwht64_pk.get()) ||
                                  (ps.v44_fa_w512_sk85 && ctx->prealloc_y_last_pipeline_used == ps.v44_fa_w512_sk85.get()) ||
                                  (ps.v44_fa_w512_sk100 && ctx->prealloc_y_last_pipeline_used == ps.v44_fa_w512_sk100.get()) ||
                                  (ps.v44_fa_w256_sk85 && ctx->prealloc_y_last_pipeline_used == ps.v44_fa_w256_sk85.get()) ||
                                  (ps.v44_fa_w256_sk100 && ctx->prealloc_y_last_pipeline_used == ps.v44_fa_w256_sk100.get()) ||
                                  (ps.v44b_fa_w512_hkvout && ctx->prealloc_y_last_pipeline_used == ps.v44b_fa_w512_hkvout.get()) ||
                                  (ps.v44b_fa_w512_sgskip85 && ctx->prealloc_y_last_pipeline_used == ps.v44b_fa_w512_sgskip85.get()) ||
                                  (ps.v44b_fa_w512_sgskip100 && ctx->prealloc_y_last_pipeline_used == ps.v44b_fa_w512_sgskip100.get()) ||
                                  (ps.v43d_iq3s_gu256_pk_b256 && ctx->prealloc_y_last_pipeline_used == ps.v43d_iq3s_gu256_pk_b256.get()) ||
                                  (ps.v43d_iq3s_gu256_pk_b512 && ctx->prealloc_y_last_pipeline_used == ps.v43d_iq3s_gu256_pk_b512.get())));
    const bool y_has_pk = y_has_pk_sb || y_has_pk_clean;
    const uint64_t y_bytes = uint64_t(K) * npad16 + uint64_t(K / 256u) * npad16 * 4u + (y_has_pk_sb ? (uint64_t(K / 32u) * npad16 * 4u) : 0u);
    if (ctx->prealloc_size_y < y_bytes) { ctx->prealloc_size_y = y_bytes; ggml_vk_preallocate_buffers(ctx, subctx); }
    vk_subbuffer d_Y = { ctx->prealloc_y, 0, y_bytes };
    if (!y_has_pk && (ctx->prealloc_y_last_pipeline_used != ps35.q8_256.get() || ctx->prealloc_y_last_tensor_used != src1 || ctx->prealloc_y_last_k_padded)) {
        if (ctx->prealloc_y_need_sync) ggml_vk_sync_buffers(ctx, subctx);
        ggml_pipeline_request_descriptor_sets(ctx, ps35.q8_256, 1);
        iq_v33::push_t qpc = { K, N, (uint32_t)boff, 0u };
        ggml_vk_dispatch_pipeline(ctx, subctx, ps35.q8_256, { ggml_vk_tensor_subbuffer(ctx, src1), d_Y }, qpc, { K / 256u, N, 1u });
        ggml_vk_sync_buffers(ctx, subctx);
        ctx->prealloc_y_last_pipeline_used = ps35.q8_256.get();
        ctx->prealloc_y_last_tensor_used = src1; ctx->prealloc_y_last_k_padded = false;
    }
    iq_v33::push_t pc = { M, N, K, (uint32_t)boff };
    if (q3_dirb || q45_hit) {
        const bool use_512 = f_v40_mm512() > 0 && N > 256u && N <= 512u;
        const bool use_bm128 = use_512 && f_v42_bm128() > 0 && M == 6656u && K == 19968u && (q3_dirb || t == GGML_TYPE_Q4_K);
        const int pk_bit = q3_dirb ? 2 : ((M == 6656u && K == 4096u) ? 16 : ((M == 4096u && K == 6656u) ? 8 : 4));
        const bool use_pk = use_512 && !use_bm128 && ((f_v43_pack_b() & pk_bit) != 0);
        if (use_pk) {
            const bool r4 = ((f_v43_r4c1() & pk_bit) != 0);
            const bool use_pf2 = ((f_v43_pf2_mask() & pk_bit) != 0);
            const bool use_sb = (y_has_pk_sb && !q3_dirb && f_v43_sumb() > 0 && f_v43_fuse_pk() > 0);
            state_t &st = get_state(ctx);
            vk_subbuffer d_PK = y_has_pk ? d_Y : pack_b_buf(ctx, subctx, ps, st, d_Y, K, N, npad16);
            const int dsk = f_v47_down_sk();
            if (dsk >= 2 && r4 && use_pf2 && !use_sb && M == 6656u && K == 19968u && (q3_dirb || t == GGML_TYPE_Q4_K)) {
                vk_pipeline psk = q3_dirb ? ps.v47_q3k_pk_r4c1_pf2_sk : ps.v47_q4k_pk_r4c1_pf2_sk;
                if (psk) {
                    const uint32_t nb_k = K >> 8u, splits = (uint32_t)std::min(dsk, 4);
                    for (uint32_t si = 0u; si < splits; ++si) {
                        uint32_t s = splits - 1u - si;
                        if (si > 0u) ggml_vk_sync_buffers(ctx, subctx);
                        sk_pc_t spc = { M, N, K, (uint32_t)boff, (nb_k * s) / splits, (nb_k * (s + 1u)) / splits, si > 0u ? 1u : 0u, 0u };
                        ggml_pipeline_request_descriptor_sets(ctx, psk, 1);
                        ggml_vk_dispatch_pipeline(ctx, subctx, psk,
                            { ggml_vk_tensor_subbuffer(ctx, src0), d_Y, ggml_vk_tensor_subbuffer(ctx, dst), d_PK },
                            spc, { 1u, M / 64u, 1u });
                    }
                    ctx->prealloc_y_need_sync = true;
                    static std::atomic_flag s_skq3=ATOMIC_FLAG_INIT, s_skq4=ATOMIC_FLAG_INIT;
                    auto *fl = q3_dirb ? &s_skq3 : &s_skq4;
                    if (!fl->test_and_set(std::memory_order_relaxed))
                        GGML_LOG_INFO("B390 V4.7 hit %s M=%u N=%u K=%u splits=%u\n", psk->name.c_str(), M, N, K, splits);
                    return true;
                }
            }
            const bool kq_v48_v4 = (f_v48_serp_pf() > 0 && !use_sb && use_pf2 && r4 && ((M & 3u) == 0u) && ((ggml_vk_tensor_buffer_offset(ctx, dst) & 15u) == 0u));
            vk_pipeline p = q3_dirb ? (use_pf2 ? (r4 ? ((kq_v48_v4 && ps.v48_q3k_pk_r4c1_pf2) ? ps.v48_q3k_pk_r4c1_pf2 : ps.v43c_q3k_pk_r4c1_pf2) : ps.v43c_q3k_pk_r2c2_pf2)
                                               : (r4 ? ps.v43_q3k_pk_r4c1      : ps.v43_q3k_pk_r2c2))
                          : use_sb  ? (is_q5   ? (r4 ? ps.v43b_q5k_sumb_r4c1   : ps.v43b_q5k_sumb_r2c2)
                                               : (r4 ? ps.v43b_q4k_sumb_r4c1   : ps.v43b_q4k_sumb_r2c2))
                          : use_pf2 ? (is_q5   ? (r4 ? ((kq_v48_v4 && ps.v48_q5k_pk_r4c1_pf2) ? ps.v48_q5k_pk_r4c1_pf2 : ((f_v47_pf_t1024() > 0 && ps.v47_q5k_pk_r4c1_pf2_t1024) ? ps.v47_q5k_pk_r4c1_pf2_t1024 : ps.v43c_q5k_pk_r4c1_pf2)) : ps.v43c_q5k_pk_r2c2_pf2)
                                               : (r4 ? ((kq_v48_v4 && ps.v48_q4k_pk_r4c1_pf2) ? ps.v48_q4k_pk_r4c1_pf2 : ((f_v47_pf_t1024() > 0 && ps.v47_q4k_pk_r4c1_pf2_t1024) ? ps.v47_q4k_pk_r4c1_pf2_t1024 : ps.v43c_q4k_pk_r4c1_pf2)) : ps.v43c_q4k_pk_r2c2_pf2))
                          : (is_q5  ? (r4 ? ps.v43_q5k_pk_r4c1 : ps.v43_q5k_pk_r2c2)
                                    : (r4 ? ps.v43_q4k_pk_r4c1 : ps.v43_q4k_pk_r2c2));
            ggml_pipeline_request_descriptor_sets(ctx, p, 1);
            ggml_vk_dispatch_pipeline(ctx, subctx, p,
                { ggml_vk_tensor_subbuffer(ctx, src0), d_Y, ggml_vk_tensor_subbuffer(ctx, dst), d_PK },
                pc, { 1u, M / 64u, 1u });
            ctx->prealloc_y_need_sync = true;
            static std::atomic_flag s_pkq3=ATOMIC_FLAG_INIT, s_pkq4d=ATOMIC_FLAG_INIT, s_pkq4o=ATOMIC_FLAG_INIT, s_pkq4q=ATOMIC_FLAG_INIT;
            auto *fl = q3_dirb ? &s_pkq3 : (pk_bit==16 ? &s_pkq4o : (pk_bit==8 ? &s_pkq4q : &s_pkq4d));
            if (!fl->test_and_set(std::memory_order_relaxed))
                GGML_LOG_INFO("B390 %s hit %s M=%u N=%u K=%u\n", kq_v48_v4 ? "V4.8" : ((f_v47_pf_t1024() > 0 && !q3_dirb) ? "V4.7" : "V4.3"), p->name.c_str(), M, N, K);
            return true;
        }
        const int b128 = f_bk128();
        vk_pipeline p = use_bm128
            ? (q3_dirb ? ps.q3k_128x512 : ps.q4k_128x512)
            : (q3_dirb
                ? (use_512 ? ps.q3k_512 : (b128 >= 2 ? ps.q3k_j2_bk128 : (b128 == 1 ? ps.q3k_bk128 : (f_q3k_dirb() >= 2 ? ps.q3k_dirb_pf1 : ps.q3k_dirb_swz2))))
                : (is_q5 ? (use_512 ? ps.q5k_512 : (b128 >= 2 ? ps.q5k_nib_bk128 : (b128 == 1 ? ps.q5k_bk128 : ps.q5k_i8_dirb)))
                         : (use_512 ? ps.q4k_512 : (b128 >= 2 ? ps.q4k_nib_bk128 : (b128 == 1 ? ps.q4k_bk128 : ps.q4k_i8_dirb)))));
        ggml_pipeline_request_descriptor_sets(ctx, p, 1);
        ggml_vk_dispatch_pipeline(ctx, subctx, p,
            { ggml_vk_tensor_subbuffer(ctx, src0), d_Y, ggml_vk_tensor_subbuffer(ctx, dst) },
            pc, { use_512 ? 1u : ((N + 255u) / 256u), M / (use_bm128 ? 128u : 64u), 1u });
        ctx->prealloc_y_need_sync = true;
        if (use_bm128) {
            static std::atomic_flag s_b128q3=ATOMIC_FLAG_INIT, s_b128q4=ATOMIC_FLAG_INIT;
            auto *fl = q3_dirb ? &s_b128q3 : &s_b128q4;
            if (!fl->test_and_set(std::memory_order_relaxed))
                GGML_LOG_INFO("B390 V4.2 hit %s M=%u N=%u K=%u\n", p->name.c_str(), M, N, K);
        }
    } else {
        ggml_pipeline_request_descriptor_sets(ctx, ps.q3k_pp2_gxn, 1);
        vk_subbuffer d_G_q3 = { ctx->device->iq_grid_buf, 27648, 2048 };
        ggml_vk_dispatch_pipeline(ctx, subctx, ps.q3k_pp2_gxn,
            { ggml_vk_tensor_subbuffer(ctx, src0), d_Y, ggml_vk_tensor_subbuffer(ctx, dst), d_G_q3 },
            pc, { (N + 255u) / 256u, M / 64u, 1u });
        ctx->prealloc_y_need_sync = true;
    }
    return true;
}

} // namespace v39_rt
