// SR950 Hyper v15.4 Silicon Correctness + Microbenchmark Suite
// Verifies fused MUL_MAT_ID(ffn_down_exps) + CUSTOM(moe_weighted_sum / ffn_moe_out) on real repacked x16 weights:
//   - DeepSeek-V4.1 MXFP4_x16 [576, 5120, 384] K=6: decode nt=1, decode nt=5, prefill nt=1024 (637 MiB DRAM-streaming!)
//   - Q6_K_x16 & Q2_K_x16 edge cases: pruned -1 expert IDs, w==0.0f weights, all--1 masked experts, 2D & 3D weight layouts
//
// Initializes ggml_cpu_init(), uses a persistent poll=100 threadpool, asserts nonzero/finite outputs,
// and compares GGML_CPU_FUSED_MOE_DOWN=0 vs =1 cleanly via fork().

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include "repack.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <chrono>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

static float next_rng(uint32_t & rng) {
    rng = rng * 1664525u + 1013904223u;
    return ((float) (int32_t) (rng >> 8) / 8388608.0f) - 1.0f;
}

static bool write_all(int fd, const void * buf, size_t n) {
    const uint8_t * p = (const uint8_t *) buf;
    while (n > 0) {
        ssize_t w = write(fd, p, n);
        if (w <= 0) return false;
        p += w;
        n -= (size_t) w;
    }
    return true;
}

static bool read_all(int fd, void * buf, size_t n) {
    uint8_t * p = (uint8_t *) buf;
    while (n > 0) {
        ssize_t r = read(fd, p, n);
        if (r <= 0) return false;
        p += r;
        n -= (size_t) r;
    }
    return true;
}

// Reference moe_weighted_sum_op identical to src/llama-graph.cpp (used when GGML_CPU_FUSED_MOE_DOWN=0)
static void ref_moe_weighted_sum_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(userdata);
    const ggml_tensor * exp_t = dst->src[0];
    const ggml_tensor * w_t   = dst->src[1];
    const int64_t n_embd = exp_t->ne[0];
    const int64_t K      = exp_t->ne[1];
    const int64_t N      = exp_t->ne[2];
    const bool w_is_3d   = (w_t->ne[0] == 1 && w_t->ne[1] == K && w_t->ne[2] == N);
    const size_t w_k_nb  = w_is_3d ? w_t->nb[1] : w_t->nb[0];
    const size_t w_t_nb  = w_is_3d ? w_t->nb[2] : w_t->nb[1];

    constexpr int64_t TILE = 256;
    const int64_t n_tiles = (n_embd + TILE - 1) / TILE;
    const int64_t total   = N * n_tiles;
    const int64_t item0   = (total * ith) / nth;
    const int64_t item1   = (total * (ith + 1)) / nth;
    const bool use_nt     = ((size_t) N * (size_t) n_embd * sizeof(float) >= (8ull << 20));

    for (int64_t item = item0; item < item1; ++item) {
        const int64_t t  = item / n_tiles;
        const int64_t ti = item % n_tiles;
        const int64_t i0 = ti * TILE;
        const int64_t i1 = std::min(i0 + TILE, n_embd);
        const char  * exp_tok = (const char *) exp_t->data + t * exp_t->nb[2];
        const float * w_tok   = (const float *) ((const char *) w_t->data + t * w_t_nb);
        float       * out_t   = (float *) ((char *) dst->data + t * dst->nb[1]);
#if defined(__AVX512F__)
        if (i1 - i0 == 256) {
            __m512 acc[16];
            bool init = false;
            for (int64_t k = 0; k < K; ++k) {
                const float w = *(const float *) ((const char *) w_tok + k * w_k_nb);
                if (w == 0.0f) continue;
                const float * ex = (const float *) (exp_tok + k * exp_t->nb[1]) + i0;
                const __m512 vw = _mm512_set1_ps(w);
                if (!init) {
                    for (int v = 0; v < 16; ++v) acc[v] = _mm512_mul_ps(_mm512_loadu_ps(ex + v * 16), vw);
                    init = true;
                } else {
                    for (int v = 0; v < 16; ++v) acc[v] = _mm512_fmadd_ps(_mm512_loadu_ps(ex + v * 16), vw, acc[v]);
                }
            }
            if (!init) for (int v = 0; v < 16; ++v) acc[v] = _mm512_setzero_ps();
            float * op = out_t + i0;
            if (use_nt && (((uintptr_t) op & 63u) == 0)) {
                for (int v = 0; v < 16; ++v) _mm512_stream_ps(op + v * 16, acc[v]);
            } else {
                for (int v = 0; v < 16; ++v) _mm512_storeu_ps(op + v * 16, acc[v]);
            }
            continue;
        }
#endif
        memset(out_t + i0, 0, (size_t) (i1 - i0) * sizeof(float));
        for (int64_t k = 0; k < K; ++k) {
            const float w = *(const float *) ((const char *) w_tok + k * w_k_nb);
            if (w == 0.0f) continue;
            const float * ex = (const float *) (exp_tok + k * exp_t->nb[1]);
            for (int64_t i = i0; i < i1; ++i) out_t[i] += ex[i] * w;
        }
    }
#if defined(__AVX512F__)
    if (use_nt && item0 < item1) _mm_sfence();
#endif
}

struct CaseSpec {
    const char * name;
    ggml_type w_type;
    int64_t k;
    int64_t nr0;
    int64_t n_as;
    int64_t n_used;
    int64_t n_tok;
    bool w_3d;
    bool with_pruned;
    bool with_zero_w;
    bool all_masked;
    int reps;
};

struct RunOut {
    std::vector<float> out;
    double med_ms = 0.0;
    double best_ms = 0.0;
};

static RunOut run_case_local(const CaseSpec & cs, int nth) {
    ggml_cpu_init();
    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_threadpool_params tpp = ggml_threadpool_params_default(nth);
    tpp.poll = 100;
    ggml_threadpool_t tp = ggml_threadpool_new(&tpp);
    ggml_backend_cpu_set_threadpool(backend, tp);
    ggml_backend_cpu_set_n_threads(backend, nth);

    // 1. Allocate weight tensor in CPU_REPACK buffer (x16 repacked!)
    ggml_backend_buffer_type_t repack_buft = ggml_backend_cpu_repack_buffer_type();
    struct ggml_init_params wip = { ggml_tensor_overhead() * 4 + 4096, nullptr, true };
    ggml_context * wctx = ggml_init(wip);
    ggml_tensor * w = ggml_new_tensor_3d(wctx, cs.w_type, cs.k, cs.nr0, cs.n_as);
    ggml_set_name(w, "blk.0.ffn_down_exps.weight");
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, repack_buft);
    GGML_ASSERT(wbuf != nullptr && w->extra != nullptr);

    // Quantize deterministic synthetic weights into raw format, then ggml_backend_tensor_set triggers x16 repack!
    const size_t raw_row = ggml_row_size(cs.w_type, cs.k);
    const size_t exp_bytes = raw_row * (size_t) cs.nr0;
    std::vector<uint8_t> raw_w(exp_bytes * (size_t) cs.n_as);
    std::vector<float> f32_exp((size_t) cs.k * (size_t) cs.nr0);
    // Generate 8 distinct base patterns and tile across experts with subtle variation so 637 MiB init is <1s!
    uint32_t rng = 0x13572468u ^ (uint32_t) (cs.k + cs.nr0 * 7 + cs.n_as * 13);
    const int n_pat = std::min<int>((int) cs.n_as, 16);
    for (int e = 0; e < n_pat; ++e) {
        for (size_t i = 0; i < f32_exp.size(); ++i) f32_exp[i] = next_rng(rng) * 0.25f;
        ggml_quantize_chunk(cs.w_type, f32_exp.data(), raw_w.data() + (size_t) e * exp_bytes, 0, cs.nr0, cs.k, nullptr);
    }
    for (int64_t e = n_pat; e < cs.n_as; ++e) {
        memcpy(raw_w.data() + (size_t) e * exp_bytes, raw_w.data() + (size_t) (e % n_pat) * exp_bytes, exp_bytes);
    }
    ggml_backend_tensor_set(w, raw_w.data(), 0, raw_w.size());
    raw_w.clear(); raw_w.shrink_to_fit();

    // 2. Build activation/ids/weights/graph tensors
    struct ggml_init_params gip = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
    ggml_context * gctx = ggml_init(gip);
    ggml_tensor * src1 = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, cs.k, cs.n_used, cs.n_tok);
    ggml_tensor * ids  = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, cs.n_used, cs.n_tok);
    ggml_tensor * rw   = cs.w_3d
        ? ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 1, cs.n_used, cs.n_tok)
        : ggml_new_tensor_2d(gctx, GGML_TYPE_F32, cs.n_used, cs.n_tok);

    ggml_tensor * mm = ggml_mul_mat_id(gctx, w, src1, ids);
    ggml_set_name(mm, "ffn_moe_down-0");
    ggml_tensor * sum_srcs[2] = { mm, rw };
    ggml_tensor * out = ggml_custom_4d(gctx, GGML_TYPE_F32, cs.nr0, cs.n_tok, 1, 1,
            sum_srcs, 2, ref_moe_weighted_sum_op, GGML_N_TASKS_MAX, nullptr);
    ggml_set_name(out, "ffn_moe_out-0");

    ggml_cgraph * gf = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf, out);

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    ggml_backend_buffer_t in_buf = ggml_backend_alloc_ctx_tensors(gctx, backend);
    // Note: in_buf allocates src1/ids/rw + mm/out on CPU backend!
    GGML_ASSERT(in_buf != nullptr);

    // Fill inputs deterministically
    std::vector<float> s1_data((size_t) ggml_nelements(src1));
    for (float & v : s1_data) v = next_rng(rng) * 0.5f;
    ggml_backend_tensor_set(src1, s1_data.data(), 0, s1_data.size() * sizeof(float));

    std::vector<int32_t> id_data((size_t) cs.n_used * (size_t) cs.n_tok);
    std::vector<float> rw_data((size_t) cs.n_used * (size_t) cs.n_tok);
    for (int64_t t = 0; t < cs.n_tok; ++t) {
        // Distinct experts per token mimicking uniform MoE routing
        for (int64_t s = 0; s < cs.n_used; ++s) {
            int32_t e = (int32_t) ((t * 17 + s * 61 + (t / 7) * 13) % cs.n_as);
            float wv = 0.08f + 0.12f * std::fabs(next_rng(rng));
            if (cs.all_masked) {
                e = -1;
            } else {
                if (cs.with_pruned && ((t + s) % 5 == 0)) e = -1;
                if (cs.with_zero_w && ((t * 3 + s) % 7 == 0)) wv = 0.0f;
            }
            id_data[t * cs.n_used + s] = e;
            rw_data[t * cs.n_used + s] = wv;
        }
    }
    ggml_backend_tensor_set(ids, id_data.data(), 0, id_data.size() * sizeof(int32_t));
    ggml_backend_tensor_set(rw,  rw_data.data(), 0, rw_data.size() * sizeof(float));

    // Warmup + timed runs
    for (int it = 0; it < 2; ++it) {
        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    }
    std::vector<double> ts;
    for (int it = 0; it < cs.reps; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(ts.begin(), ts.end());

    RunOut res;
    res.med_ms = ts[ts.size() / 2];
    res.best_ms = ts[0];
    res.out.resize((size_t) ggml_nelements(out));
    ggml_backend_tensor_get(out, res.out.data(), 0, res.out.size() * sizeof(float));

    ggml_gallocr_free(allocr);
    ggml_backend_buffer_free(in_buf);
    ggml_free(gctx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(backend);
    ggml_threadpool_free(tp);
    return res;
}

static RunOut run_case_fork(const CaseSpec & cs, int nth, const char * fused_val, const char * tile_val = nullptr, const char * nt_val = nullptr) {
    int pfd[2];
    if (pipe(pfd) != 0) { perror("pipe"); std::exit(1); }
    pid_t pid = fork();
    if (pid < 0) { perror("fork"); std::exit(1); }
    if (pid == 0) {
        close(pfd[0]);
        setenv("GGML_CPU_X16_MXFP4", "1", 1);
        setenv("GGML_CPU_X16_Q6_K",  "1", 1);
        setenv("GGML_CPU_X16_Q2_K",  "1", 1);
        setenv("GGML_CPU_X16_GEMM",  "1", 1);
        setenv("GGML_CPU_X16_MOE_TILE_BATCH", "512", 1);
        setenv("GGML_CPU_FUSED_MOE_DOWN", fused_val, 1);
        if (tile_val) setenv("GGML_CPU_FUSED_MOE_DOWN_TILE", tile_val, 1);
        if (nt_val)   setenv("GGML_CPU_FUSED_MOE_DOWN_NT",   nt_val,   1);
        RunOut r = run_case_local(cs, nth);
        uint64_t n = (uint64_t) r.out.size();
        bool ok = write_all(pfd[1], &r.med_ms, sizeof(double))
               && write_all(pfd[1], &r.best_ms, sizeof(double))
               && write_all(pfd[1], &n, sizeof(uint64_t))
               && (n == 0 || write_all(pfd[1], r.out.data(), n * sizeof(float)));
        close(pfd[1]);
        _exit(ok ? 0 : 2);
    }
    close(pfd[1]);
    RunOut r;
    uint64_t n = 0;
    bool ok = read_all(pfd[0], &r.med_ms, sizeof(double))
           && read_all(pfd[0], &r.best_ms, sizeof(double))
           && read_all(pfd[0], &n, sizeof(uint64_t));
    r.out.resize((size_t) n);
    if (ok && n > 0) ok = read_all(pfd[0], r.out.data(), (size_t) n * sizeof(float));
    close(pfd[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    if (!ok || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
        fprintf(stderr, "FAIL %s (fused=%s): child failed status=%d\n", cs.name, fused_val, st);
        std::exit(1);
    }
    return r;
}

static void verify_pair(const CaseSpec & cs, const RunOut & ref, const RunOut & opt, const char * tag = "") {
    if (ref.out.size() != opt.out.size() || ref.out.empty()) {
        fprintf(stderr, "FAIL %s: size mismatch\n", cs.name);
        std::exit(1);
    }
    size_t nz = 0;
    double max_abs = 0.0;
    for (size_t i = 0; i < opt.out.size(); ++i) {
        if (!std::isfinite(opt.out[i]) || !std::isfinite(ref.out[i])) {
            fprintf(stderr, "FAIL %s: non-finite at %zu\n", cs.name, i);
            std::exit(1);
        }
        if (std::fabs(opt.out[i]) > 1e-6f) nz++;
        max_abs = std::max(max_abs, std::fabs((double) opt.out[i] - (double) ref.out[i]));
    }
    if (cs.all_masked) {
        if (nz != 0 || max_abs != 0.0) {
            fprintf(stderr, "FAIL %s: expected all zero, got nz=%zu max_abs=%.3e\n", cs.name, nz, max_abs);
            std::exit(1);
        }
    } else {
        if (nz < opt.out.size() / 4 || max_abs > 1e-4) {
            fprintf(stderr, "FAIL %s: nz=%zu/%zu max_abs=%.3e\n", cs.name, nz, opt.out.size(), max_abs);
            std::exit(1);
        }
    }
    printf("%-28s %-8s | n=%7zu nz=%7zu | max_abs=%.2e | ref=%7.3f ms opt=%7.3f ms (%5.2fx) | PASS\n",
           cs.name, tag, opt.out.size(), nz, max_abs, ref.med_ms, opt.med_ms, ref.med_ms / std::max(opt.med_ms, 1e-9));
    fflush(stdout);
}

int main(int argc, char ** argv) {
    const int nth = (argc > 1) ? std::max(1, atoi(argv[1])) : 15;
    const bool sweep = (argc > 2 && strcmp(argv[2], "--sweep") == 0);
    printf("=== SR950 Hyper v15.4 Fused MUL_MAT_ID(down) + moe_weighted_sum Suite (nth=%d, poll=100) ===\n", nth);

    const CaseSpec cases[] = {
        { "DSV41_MXFP4_dec_nt1",      GGML_TYPE_MXFP4, 576, 5120, 384,  6,    1, true,  false, false, false, 31 },
        { "DSV41_MXFP4_dec_nt5",      GGML_TYPE_MXFP4, 576, 5120, 384,  6,    5, true,  false, false, false, 21 },
        { "DSV41_MXFP4_pre_nt1024",   GGML_TYPE_MXFP4, 576, 5120, 384,  6, 1024, true,  false, false, false,  5 },
        { "Edge_MXFP4_pruned_zero2D", GGML_TYPE_MXFP4, 576, 5120,  64,  6,   37, false, true,  true,  false,  7 },
        { "Edge_MXFP4_all_masked",    GGML_TYPE_MXFP4, 576, 5120,  32,  6,   17, true,  false, false, true,   5 },
        { "Edge_Q6_K_dec_nt5",        GGML_TYPE_Q6_K,  512, 2048,  64,  8,    5, true,  true,  false, false, 15 },
        { "Edge_Q2_K_pre_nt128",      GGML_TYPE_Q2_K,  512, 2048,  64, 16,  128, false, true,  true,  false,  5 },
    };

    for (const auto & cs : cases) {
        RunOut ref = run_case_fork(cs, nth, "0");
        RunOut opt = run_case_fork(cs, nth, "1");
        verify_pair(cs, ref, opt, "default");
        if (sweep && strcmp(cs.name, "DSV41_MXFP4_pre_nt1024") == 0) {
            for (const char * tv : { "-2", "-1", "128", "192" }) {
                char tag[16]; snprintf(tag, sizeof(tag), "t=%s", tv);
                RunOut sw = run_case_fork(cs, nth, "1", tv, "1");
                verify_pair(cs, ref, sw, tag);
            }
        }
    }

    printf("\nOVERALL: ALL_PASS\n");
    return 0;
}
