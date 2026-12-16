// SR950 Hyper v15.0 — 4-Socket Head-Sharded LIGHTNING_INDEXER + Candidate-Block Pre-Mask Verification & Silicon A/B
// Verifies exact numerical parity across 4 real CPU-NUMA devices (n_idx_head=32 -> 8/socket, both unchunked & chunked)
// and measures 4-socket A/B speedup vs mirrored v14.9 LIGHTNING_INDEXER at 32K prefill & 32K decode.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <immintrin.h>

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

static void cand_mask_f16_cb(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    const ggml_tensor * src_mask = dst->src[0];
    const ggml_tensor * cand_sel = dst->src[1];
    const int64_t bs       = (int64_t)(intptr_t) userdata;
    const int64_t n_comp   = dst->ne[0];
    const int64_t n_tok    = dst->ne[1];
    const int64_t n_stream = dst->ne[3];
    const int64_t k_b      = cand_sel->ne[0];
    const int64_t total    = n_tok * n_stream;
    const uint16_t ninf16  = 0xFC00u;

    for (int64_t row = ith; row < total; row += nth) {
        const int64_t s = row / n_tok;
        const int64_t t = row % n_tok;
        const uint16_t * sm = (const uint16_t *)((const char *) src_mask->data + t * src_mask->nb[1] + s * src_mask->nb[3]);
        const int32_t  * bi = (const int32_t  *)((const char *) cand_sel->data + t * cand_sel->nb[1] + s * cand_sel->nb[3]);
        uint16_t       * dm = (uint16_t       *)((char *)       dst->data      + t * dst->nb[1]      + s * dst->nb[3]);
        int64_t c = 0;
        const __m512i vninf = _mm512_set1_epi16((short) ninf16);
        for (; c + 32 <= n_comp; c += 32) {
            _mm512_storeu_si512((void *)(dm + c), vninf);
        }
        for (; c < n_comp; ++c) dm[c] = ninf16;
        for (int64_t k = 0; k < k_b; ++k) {
            const int64_t b = bi[k];
            if (b < 0) continue;
            const int64_t c0 = b * bs;
            const int64_t c1 = std::min(c0 + bs, n_comp);
            for (int64_t j = c0; j < c1; ++j) dm[j] = sm[j];
        }
    }
}

struct SplitCfg {
    size_t n_devs;
    bool   head_shard;
};

static ggml_backend_meta_split_state test_split(const ggml_tensor * t, void * ud) {
    auto * cfg = (const SplitCfg *) ud;
    ggml_backend_meta_split_state ss{};
    ss.n_segments = 1;
    ss.nr[0] = 1;
    if (cfg->head_shard && std::strcmp(t->name, "iq_in") == 0) {
        ss.axis = GGML_BACKEND_SPLIT_AXIS_1;
        const int64_t per = t->ne[1] / (int64_t) cfg->n_devs;
        for (size_t j = 0; j < cfg->n_devs; j++) ss.ne[j] = per;
        return ss;
    }
    if (cfg->head_shard && std::strcmp(t->name, "iw_in") == 0) {
        ss.axis = GGML_BACKEND_SPLIT_AXIS_0;
        const int64_t per = t->ne[0] / (int64_t) cfg->n_devs;
        for (size_t j = 0; j < cfg->n_devs; j++) ss.ne[j] = per;
        return ss;
    }
    ss.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    return ss;
}

static std::vector<float> run_indexer(ggml_backend_dev_t dev, bool use_premask, int64_t chunk,
                                      int64_t D, int64_t H, int64_t NT, int64_t N_COMP, int64_t BS, int64_t KB,
                                      const std::vector<float> & iq_v,
                                      const std::vector<ggml_fp16_t> & ik_v,
                                      const std::vector<float> & iw_v,
                                      const std::vector<ggml_fp16_t> & mask_v,
                                      const std::vector<int32_t> & cand_v,
                                      double * out_ms) {
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);

    ggml_init_params p{ 64 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(p);

    ggml_tensor * t_iq   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, NT, 1);         ggml_set_name(t_iq, "iq_in");
    ggml_tensor * t_ik   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, 1, N_COMP, 1);     ggml_set_name(t_ik, "ik_in");
    ggml_tensor * t_iw   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, H, NT, 1, 1);         ggml_set_name(t_iw, "iw_in");
    ggml_tensor * t_m    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, N_COMP, NT, 1, 1);    ggml_set_name(t_m, "mask_in");
    ggml_tensor * t_cand = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, KB, NT, 1, 1);        ggml_set_name(t_cand, "cand_in");

    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ggml_backend_tensor_set(t_iq,   iq_v.data(),   0, iq_v.size() * sizeof(float));
    ggml_backend_tensor_set(t_ik,   ik_v.data(),   0, ik_v.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(t_iw,   iw_v.data(),   0, iw_v.size() * sizeof(float));
    ggml_backend_tensor_set(t_m,    mask_v.data(), 0, mask_v.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(t_cand, cand_v.data(), 0, cand_v.size() * sizeof(int32_t));

    ggml_init_params gp{ 64 * 1024 * 1024, nullptr, true };
    ggml_context * gctx = ggml_init(gp);
    ggml_cgraph * gf = ggml_new_graph_custom(gctx, 2048, false);

    ggml_tensor * idx_mask = t_m;
    if (use_premask) {
        ggml_tensor * cargs[2] = { t_m, t_cand };
        idx_mask = ggml_custom_4d(gctx, GGML_TYPE_F16, N_COMP, NT, 1, 1, cargs, 2, cand_mask_f16_cb, GGML_N_TASKS_MAX, (void *)(intptr_t) BS);
        ggml_build_forward_expand(gf, idx_mask);
    }

    std::vector<ggml_tensor *> parts;
    for (int64_t t0 = 0; t0 < NT; t0 += chunk) {
        const int64_t nc = std::min(chunk, NT - t0);
        ggml_tensor * score = nullptr;
        if (t0 == 0 && nc == NT) {
            score = ggml_lightning_indexer(gctx, t_iq, t_ik, t_iw, idx_mask);
        } else {
            ggml_tensor * iqc = ggml_view_4d(gctx, t_iq, D, H, nc, 1, t_iq->nb[1], t_iq->nb[2], t_iq->nb[3], t0 * t_iq->nb[2]);
            ggml_tensor * iwc = ggml_view_4d(gctx, t_iw, H, nc, 1, 1, t_iw->nb[1], t_iw->nb[2], t_iw->nb[3], t0 * t_iw->nb[1]);
            ggml_tensor * mc  = ggml_view_4d(gctx, idx_mask, N_COMP, nc, 1, 1, idx_mask->nb[1], idx_mask->nb[2], idx_mask->nb[3], t0 * idx_mask->nb[1]);
            score = ggml_lightning_indexer(gctx, iqc, t_ik, iwc, mc);
        }
        if (!use_premask) {
            const int64_t n_blk = N_COMP / BS;
            ggml_tensor * bsel = ggml_cont(gctx, ggml_view_4d(gctx, t_cand, KB, nc, 1, 1, t_cand->nb[1], t_cand->nb[2], t_cand->nb[3], t0 * t_cand->nb[1]));
            ggml_tensor * zeros = ggml_fill(gctx, ggml_new_tensor_4d(gctx, GGML_TYPE_F32, 1, KB, nc, 1), 0.0f);
            ggml_tensor * bm = ggml_cont(gctx, ggml_view_3d(gctx, score, 1, n_blk, nc, BS * sizeof(float), score->nb[1], 0));
            bm = ggml_fill(gctx, bm, -INFINITY);
            bm = ggml_set_rows(gctx, bm, zeros, ggml_reshape_3d(gctx, bsel, KB, nc, 1));
            bm = ggml_reshape_4d(gctx, bm, 1, n_blk, nc, 1);
            score = ggml_add(gctx, ggml_reshape_4d(gctx, score, BS, n_blk, nc, 1), bm);
            score = ggml_reshape_4d(gctx, score, N_COMP, nc, 1, 1);
        }
        parts.push_back(score);
    }
    ggml_tensor * out = parts[0];
    for (size_t i = 1; i < parts.size(); ++i) {
        out = ggml_concat(gctx, out, parts[i], 1);
    }
    ggml_build_forward_expand(gf, out);

    ggml_gallocr_t allocr = ggml_gallocr_new(buft);
    ggml_gallocr_alloc_graph(allocr, gf);
    ggml_backend_graph_compute(backend, gf);

    std::vector<float> res((size_t) N_COMP * NT);
    ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));

    if (out_ms) {
        double best = 1e9;
        for (int r = 0; r < 3; ++r) {
            auto t0 = std::chrono::steady_clock::now();
            ggml_backend_graph_compute(backend, gf);
            auto t1 = std::chrono::steady_clock::now();
            best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        *out_ms = best;
    }

    ggml_gallocr_free(allocr);
    ggml_free(gctx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return res;
}

int main() {
    ggml_cpu_init();
    setenv("GGML_CPU_NUMA_DEVICES", "1", 1);
    setenv("GGML_CPU_NUMA_THREADS", "15", 1);
    setenv("GGML_CPU_NUMA_FUSED_REDUCE", "1", 1);
    setenv("GGML_CPU_NUMA_DIRECT_ALLREDUCE", "1", 1);
    setenv("GGML_META_REDUCE_NT", "1", 1);

    std::vector<ggml_backend_dev_t> numa_devs;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (std::strncmp(ggml_backend_dev_name(d), "CPU-NUMA", 8) == 0) numa_devs.push_back(d);
    }
    if (numa_devs.size() < 2) {
        std::printf("Need >=2 CPU-NUMA devices\n");
        return 1;
    }
    std::printf("Testing 4-socket Head-Sharded LIGHTNING_INDEXER + Cand Pre-Mask on %zu NUMA devices\n", numa_devs.size());

    SplitCfg cfg_old{ numa_devs.size(), false };
    SplitCfg cfg_new{ numa_devs.size(), true  };
    ggml_backend_dev_t meta_old = ggml_backend_meta_device(numa_devs.data(), numa_devs.size(), test_split, &cfg_old);
    ggml_backend_dev_t meta_new = ggml_backend_meta_device(numa_devs.data(), numa_devs.size(), test_split, &cfg_new);

    auto run_suite = [&](int64_t NT, int64_t N_COMP, int64_t chunk_new) -> bool {
        const int64_t D = 128, H = 32, BS = 8, KB = std::min<int64_t>(2048, N_COMP / BS / 2);
        std::mt19937 rng((uint32_t)(NT * 17 + N_COMP));
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

        std::vector<float> iq_v((size_t) D * H * NT);
        for (float & x : iq_v) x = dist(rng);
        std::vector<ggml_fp16_t> ik_v((size_t) D * N_COMP);
        for (auto & x : ik_v) x = ggml_fp32_to_fp16(dist(rng));
        std::vector<float> iw_v((size_t) H * NT);
        for (float & x : iw_v) x = std::fabs(dist(rng)) + 0.05f;

        const ggml_fp16_t f16_zero = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t f16_ninf = (ggml_fp16_t) 0xFC00u;
        std::vector<ggml_fp16_t> mask_v((size_t) N_COMP * NT, f16_ninf);
        for (int64_t t = 0; t < NT; ++t) {
            const int64_t nv = N_COMP - NT + t + 1;
            for (int64_t c = 0; c < nv; ++c) mask_v[(size_t) t * N_COMP + c] = f16_zero;
        }
        const int64_t n_blk = N_COMP / BS;
        std::vector<int32_t> cand_v((size_t) KB * NT);
        for (int64_t t = 0; t < NT; ++t) {
            for (int64_t k = 0; k < KB; ++k) {
                cand_v[(size_t) t * KB + k] = (int32_t)((k * 2 + (t & 1)) % n_blk);
            }
        }

        double ms_old = 0, ms_new = 0;
        auto ref = run_indexer(meta_old, false, NT,        D, H, NT, N_COMP, BS, KB, iq_v, ik_v, iw_v, mask_v, cand_v, &ms_old);
        auto got = run_indexer(meta_new, true,  chunk_new, D, H, NT, N_COMP, BS, KB, iq_v, ik_v, iw_v, mask_v, cand_v, &ms_new);

        double max_diff = 0.0, max_abs = 0.0;
        size_t n_fin = 0, n_inf = 0, n_mis = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const bool a_inf = (got[i] == -INFINITY);
            const bool b_inf = (ref[i] == -INFINITY);
            if (a_inf != b_inf) {
                ++n_mis;
            } else if (b_inf) {
                ++n_inf;
            } else {
                ++n_fin;
                max_diff = std::max(max_diff, (double) std::fabs(got[i] - ref[i]));
                max_abs  = std::max(max_abs,  (double) std::fabs(ref[i]));
            }
        }
        std::printf("[4-SOCK INDEXER NT=%4lld N_COMP=%5lld chunk=%3lld] old=%.2f ms  new=%.2f ms  speedup=%.2fx | fin=%zu inf=%zu mis=%zu max_abs=%.4f max_diff=%.3e\n",
                    (long long) NT, (long long) N_COMP, (long long) chunk_new,
                    ms_old, ms_new, ms_old / ms_new, n_fin, n_inf, n_mis, max_abs, max_diff);
        return n_mis == 0 && n_fin > 0 && n_inf > 0 && max_abs > 1.0 && max_diff < 1e-4;
    };

    bool ok = true;
    ok = run_suite(  10, 32768,  10) && ok; // 32K long-context decode (unchunked)
    ok = run_suite( 256, 32768, 128) && ok; // 32K chunked prefill (2 chunks -> verifies view_offs scaling!)
    ok = run_suite(1024, 32768, 128) && ok; // Full 1024-tok 32K prefill (8 chunks!)

    if (!ok) {
        std::printf("FAILED!\n");
        return 1;
    }
    std::printf("ALL 4-SOCKET HEAD-SHARDED INDEXER + CAND PRE-MASK CHECKS PASSED!\n");
    return 0;
}
