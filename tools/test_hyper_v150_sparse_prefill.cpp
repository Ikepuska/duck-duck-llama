// SR950 Hyper v15.0 — Zero-Copy Indexed Two-Segment Sparse Prefill FA_GQA Verification & 15-Core Silicon A/B
// Compares full Hyper v14.9 dense prefill attention (comp_k cont + k_all concat + TOP_K_MASK + kq_mask concat + FA_GQA_SPARSE)
// against Hyper v15.0 zero-copy indexed two-segment prefill FA_GQA (dsv41_filter_sort_topk + ggml_flash_attn_ext_two_seg_idx).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

static void filter_sort_topk_cb(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(userdata);
    const ggml_tensor * top_k = dst->src[0];
    const ggml_tensor * mask  = dst->src[1];
    const int64_t k_sel  = top_k->ne[0];
    const int64_t nt     = top_k->ne[1];
    const int64_t n_comp = mask->ne[0];

    for (int64_t iq = ith; iq < nt; iq += nth) {
        const int32_t  * in  = (const int32_t  *)((const char *) top_k->data + iq * top_k->nb[1]);
        const uint16_t * mr  = (const uint16_t *)((const char *) mask->data  + iq * mask->nb[1]);
        int32_t        * out = (int32_t        *)((char *)       dst->data   + iq * dst->nb[1]);
        int64_t nv = 0;
        for (int64_t k = 0; k < k_sel; ++k) {
            const int32_t idx = in[k];
            if (idx >= 0 && idx < n_comp && mr[idx] != 0xFC00u) {
                out[nv++] = idx;
            }
        }
        std::sort(out, out + nv);
        for (int64_t k = nv; k < k_sel; ++k) {
            out[k] = -1;
        }
    }
}

static bool test_case(ggml_backend_t backend, ggml_backend_buffer_type_t buft,
                      int64_t DK, int64_t IDX_D, int64_t NH, int64_t N_RAW, int64_t N_COMP,
                      int64_t K_SEL, int64_t NT, bool bench) {
    std::mt19937 rng((uint32_t)(N_COMP * 31 + NT * 7 + NH));
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    std::vector<float> q_v((size_t) DK * NH * NT);
    for (float & x : q_v) x = dist(rng);

    std::vector<ggml_fp16_t> raw_k_v((size_t) DK * N_RAW);
    for (auto & x : raw_k_v) x = ggml_fp32_to_fp16(dist(rng));

    // Strided comp_all [DK + IDX_D, 1, N_COMP, 1] exactly like DeepSeek-V4.1-Flash-1214 (512 + 128 = 640!)
    std::vector<ggml_fp16_t> comp_all_v((size_t)(DK + IDX_D) * N_COMP);
    for (auto & x : comp_all_v) x = ggml_fp32_to_fp16(dist(rng));

    std::vector<float> sinks_v((size_t) NH);
    for (float & x : sinks_v) x = dist(rng) * 2.0f;

    const ggml_fp16_t f16_zero = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t f16_ninf = (ggml_fp16_t) 0xFC00u;

    // Sliding window mask [N_RAW, NT]: window = 128 around position (N_RAW - NT + iq)
    std::vector<ggml_fp16_t> raw_mask_v((size_t) N_RAW * NT, f16_ninf);
    for (int64_t iq = 0; iq < NT; ++iq) {
        const int64_t pos = (N_RAW - NT) + iq;
        const int64_t lo  = std::max<int64_t>(0, pos - 127);
        const int64_t hi  = std::min<int64_t>(N_RAW, pos + 1);
        for (int64_t c = lo; c < hi; ++c) {
            raw_mask_v[(size_t) iq * N_RAW + c] = f16_zero;
        }
    }

    // Compressed causal mask [N_COMP, NT] & realistic random top-K indices (including partially-masked early rows!)
    std::vector<ggml_fp16_t> ci_mask_v((size_t) N_COMP * NT, f16_ninf);
    std::vector<int32_t> topk_v((size_t) K_SEL * NT);
    for (int64_t iq = 0; iq < NT; ++iq) {
        // Make first 4 queries have fewer than K_SEL visible compressed rows to test partial-mask edge case!
        const int64_t n_vis = (iq < 4) ? std::min<int64_t>(N_COMP, 50 + iq * 80)
                                       : std::min<int64_t>(N_COMP, N_COMP - NT + iq + 1);
        for (int64_t c = 0; c < n_vis; ++c) {
            ci_mask_v[(size_t) iq * N_COMP + c] = f16_zero;
        }
        // Pick K_SEL distinct indices: mix of visible and (for early rows) masked indices, unsorted!
        std::vector<int32_t> pool;
        pool.reserve((size_t) K_SEL);
        std::uniform_int_distribution<int32_t> d_all(0, (int32_t)(N_COMP - 1));
        std::vector<uint8_t> seen((size_t) N_COMP, 0);
        // Half from local region + half scattered across full context (realistic DSA attention pattern)
        const int64_t n_local = std::min<int64_t>(K_SEL / 2, n_vis / 2);
        for (int64_t k = 0; k < K_SEL; ++k) {
            int32_t idx;
            do {
                if (k < n_local && n_vis > 16) {
                    const int64_t lo = std::max<int64_t>(0, n_vis - 2048);
                    idx = (int32_t)(lo + (rng() % (uint64_t)(n_vis - lo)));
                } else {
                    idx = d_all(rng);
                }
            } while (seen[idx]);
            seen[idx] = 1;
            topk_v[(size_t) iq * K_SEL + k] = idx;
        }
    }

    const float scale = 1.0f / std::sqrt((float) DK);

    // Allocate shared inputs
    ggml_init_params p{ 64 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * t_q     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, DK, NH, NT);
    ggml_tensor * t_rawk  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DK, 1, N_RAW, 1);
    ggml_tensor * t_compa = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DK + IDX_D, 1, N_COMP, 1);
    ggml_tensor * t_rawm  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, N_RAW, NT, 1, 1);
    ggml_tensor * t_cim   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, N_COMP, NT, 1, 1);
    ggml_tensor * t_topk  = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, K_SEL, NT, 1, 1);
    ggml_tensor * t_sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, NH);

    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ggml_backend_tensor_set(t_q,     q_v.data(),        0, q_v.size() * sizeof(float));
    ggml_backend_tensor_set(t_rawk,  raw_k_v.data(),    0, raw_k_v.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(t_compa, comp_all_v.data(), 0, comp_all_v.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(t_rawm,  raw_mask_v.data(), 0, raw_mask_v.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(t_cim,   ci_mask_v.data(),  0, ci_mask_v.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(t_topk,  topk_v.data(),     0, topk_v.size() * sizeof(int32_t));
    ggml_backend_tensor_set(t_sinks, sinks_v.data(),    0, sinks_v.size() * sizeof(float));

    // --- Graph A (OLD v14.9 dense prefill pipeline: comp_k cont + k_all concat + TOP_K_MASK + kq_mask concat + FA_GQA) ---
    std::vector<float> out_old((size_t) DK * NH * NT);
    double ms_old = 0.0;
    {
        ggml_init_params gp{ 64 * 1024 * 1024, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * comp_k   = ggml_cont(gctx, ggml_view_4d(gctx, t_compa, DK, 1, N_COMP, 1, t_compa->nb[1], t_compa->nb[2], t_compa->nb[3], 0));
        ggml_tensor * k_all    = ggml_concat(gctx, t_rawk, comp_k, 2);
        ggml_tensor * sel_mask = ggml_top_k_mask(gctx, t_cim, t_topk, nullptr, nullptr, nullptr);
        ggml_tensor * kq_mask  = ggml_concat(gctx, t_rawm, sel_mask, 0);
        ggml_tensor * qp       = ggml_permute(gctx, t_q, 0, 2, 1, 3);
        ggml_tensor * kp       = ggml_permute(gctx, k_all, 0, 2, 1, 3);
        ggml_tensor * fa       = ggml_flash_attn_ext(gctx, qp, kp, kp, kq_mask, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_sinks(fa, t_sinks);
        ggml_prec_set_acc(fa, GGML_PREC_F32);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, fa);
        ggml_gallocr_t allocr = ggml_gallocr_new(buft);
        ggml_gallocr_alloc_graph(allocr, gf);

        ggml_backend_graph_compute(backend, gf);
        ggml_backend_tensor_get(fa, out_old.data(), 0, out_old.size() * sizeof(float));

        if (bench) {
            const int reps = 5;
            double best = 1e9;
            for (int r = 0; r < reps; ++r) {
                auto t0 = std::chrono::steady_clock::now();
                ggml_backend_graph_compute(backend, gf);
                auto t1 = std::chrono::steady_clock::now();
                best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            ms_old = best;
        }
        ggml_gallocr_free(allocr);
        ggml_free(gctx);
    }

    // --- Graph B (NEW v15.0 zero-copy indexed two-segment prefill FA_GQA) ---
    std::vector<float> out_new((size_t) DK * NH * NT);
    double ms_new = 0.0;
    {
        ggml_init_params gp{ 64 * 1024 * 1024, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * fargs[2]    = { t_topk, t_cim };
        ggml_tensor * prefill_idx = ggml_custom_4d(gctx, GGML_TYPE_I32, K_SEL, NT, 1, 1, fargs, 2, filter_sort_topk_cb, GGML_N_TASKS_MAX, nullptr);
        ggml_tensor * comp_k_view = ggml_view_4d(gctx, t_compa, DK, 1, N_COMP, 1, t_compa->nb[1], t_compa->nb[2], t_compa->nb[3], 0);
        ggml_tensor * qp          = ggml_permute(gctx, t_q, 0, 2, 1, 3);
        ggml_tensor * k0p         = ggml_permute(gctx, t_rawk, 0, 2, 1, 3);
        ggml_tensor * k1p         = ggml_permute(gctx, comp_k_view, 0, 2, 1, 3);
        ggml_tensor * fa          = ggml_flash_attn_ext_two_seg_idx(gctx, qp, k0p, k1p, t_rawm, prefill_idx, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_sinks(fa, t_sinks);
        ggml_prec_set_acc(fa, GGML_PREC_F32);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, fa);
        ggml_gallocr_t allocr = ggml_gallocr_new(buft);
        ggml_gallocr_alloc_graph(allocr, gf);

        ggml_backend_graph_compute(backend, gf);
        ggml_backend_tensor_get(fa, out_new.data(), 0, out_new.size() * sizeof(float));

        if (bench) {
            const int reps = 5;
            double best = 1e9;
            for (int r = 0; r < reps; ++r) {
                auto t0 = std::chrono::steady_clock::now();
                ggml_backend_graph_compute(backend, gf);
                auto t1 = std::chrono::steady_clock::now();
                best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            ms_new = best;
        }
        ggml_gallocr_free(allocr);
        ggml_free(gctx);
    }

    double max_diff = 0.0, max_abs = 0.0;
    size_t nz = 0;
    for (size_t i = 0; i < out_old.size(); ++i) {
        const double a = out_new[i], b = out_old[i];
        max_diff = std::max(max_diff, std::fabs(a - b));
        max_abs  = std::max(max_abs,  std::fabs(b));
        if (std::fabs(b) > 1e-6) ++nz;
    }

    if (bench) {
        std::printf("[BENCH NT=%4lld N_COMP=%5lld NH=%2lld] old=%.2f ms  new=%.2f ms  speedup=%.2fx | nz=%zu/%zu max_abs=%.4f max_diff=%.3e\n",
                    (long long) NT, (long long) N_COMP, (long long) NH,
                    ms_old, ms_new, ms_old / ms_new, nz, out_old.size(), max_abs, max_diff);
    } else {
        std::printf("[CHECK NT=%4lld N_COMP=%5lld NH=%2lld] nz=%zu/%zu max_abs=%.4f max_diff=%.3e\n",
                    (long long) NT, (long long) N_COMP, (long long) NH, nz, out_old.size(), max_abs, max_diff);
    }
    std::fflush(stdout);

    ggml_backend_buffer_free(wbuf);
    ggml_free(ctx);

    return nz > (out_old.size() * 99 / 100) && max_abs > 0.01 && max_diff < 5e-5;
}

int main() {
    ggml_cpu_init();
    setenv("GGML_CPU_FA_GQA", "2", 1);
    setenv("GGML_CPU_FA_GQA_SPARSE", "1", 1);
    setenv("GGML_CPU_FA_GQA_KBLOCK", "1", 1);
    setenv("GGML_CPU_FA_GQA_FUSED", "3", 1);

    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_t backend = ggml_backend_dev_init(cpu, nullptr);
    ggml_backend_cpu_set_n_threads(backend, 15);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(cpu);

    bool ok = true;
    // Correctness checks across varying shapes (including non-multiple-of-6 heads, small/large contexts)
    ok = test_case(backend, buft, 512, 128, 16, 1152,  2048, 512,   64, false) && ok;
    ok = test_case(backend, buft, 512, 128, 13,  512,  4096, 512,   77, false) && ok;
    ok = test_case(backend, buft, 512, 128, 16, 1152, 16384, 512, 1024, true)  && ok;
    ok = test_case(backend, buft, 512, 128, 16, 1152, 32768, 512, 1024, true)  && ok;

    ggml_backend_free(backend);
    if (!ok) {
        std::printf("FAILED!\n");
        return 1;
    }
    std::printf("ALL ZERO-COPY TWO-SEG-IDX PREFILL CHECKS PASSED!\n");
    return 0;
}
