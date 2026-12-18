// SR950 Hyper v15.5 Silicon Correctness + Microbenchmark Suite
// Verifies strictly lossless v15.5 CPU optimizations on AVX-512 silicon:
//   1. Prefill AVX-512 512-bucket + CompressStore + 8-bit fine radix exact TOP_K (25K/52K causal + edge cases)
//   2. Fused MUL_MAT + PERMUTE(0,2,1,3) + CONT_2D (attn_output_a decode & 1,024-tok prefill, bit-exact)
//   3. Adaptive L2-optimal prefill row chunking (attn_output_a, attn_q_b, attn_output_b, ffn_down_shexp, attn_q_a, bit-exact)
//
// Initializes ggml_cpu_init(), uses a persistent poll=100 threadpool, asserts nonzero/finite outputs,
// and compares baseline vs optimized paths cleanly via fork().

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

static float next_rng(uint32_t & rng) {
    rng = rng * 1664525u + 1013904223u;
    return ((float) (int32_t) (rng >> 8) / 8388608.0f) - 1.0f;
}

static bool write_all(int fd, const void * buf, size_t n) {
    const uint8_t * p = (const uint8_t *) buf;
    while (n > 0) {
        ssize_t w = write(fd, p, n);
        if (w <= 0) return false;
        p += w; n -= (size_t) w;
    }
    return true;
}

static bool read_all(int fd, void * buf, size_t n) {
    uint8_t * p = (uint8_t *) buf;
    while (n > 0) {
        ssize_t r = read(fd, p, n);
        if (r <= 0) return false;
        p += r; n -= (size_t) r;
    }
    return true;
}

struct BenchOut {
    double med_ms = 0.0;
    std::vector<uint8_t> bytes;
};

template <typename Fn>
static BenchOut run_forked(const std::vector<std::pair<const char *, const char *>> & envs, Fn fn) {
    int pfd[2];
    if (pipe(pfd) != 0) { perror("pipe"); std::exit(1); }
    pid_t pid = fork();
    if (pid < 0) { perror("fork"); std::exit(1); }
    if (pid == 0) {
        close(pfd[0]);
        for (const auto & kv : envs) setenv(kv.first, kv.second, 1);
        BenchOut r = fn();
        uint64_t n = (uint64_t) r.bytes.size();
        bool ok = write_all(pfd[1], &r.med_ms, sizeof(double))
               && write_all(pfd[1], &n, sizeof(uint64_t))
               && (n == 0 || write_all(pfd[1], r.bytes.data(), n));
        close(pfd[1]);
        _exit(ok ? 0 : 2);
    }
    close(pfd[1]);
    BenchOut r;
    uint64_t n = 0;
    bool ok = read_all(pfd[0], &r.med_ms, sizeof(double))
           && read_all(pfd[0], &n, sizeof(uint64_t));
    r.bytes.resize((size_t) n);
    if (ok && n > 0) ok = read_all(pfd[0], r.bytes.data(), (size_t) n);
    close(pfd[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    if (!ok || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
        fprintf(stderr, "FAIL: forked child failed status=%d\n", st);
        std::exit(1);
    }
    return r;
}

static ggml_threadpool_t make_tp(int nth) {
    ggml_threadpool_params tpp = ggml_threadpool_params_default(nth);
    tpp.poll = 100;
    return ggml_threadpool_new(&tpp);
}

static void check_f32_exact(const char * name, const BenchOut & ref, const BenchOut & opt, double tol = 0.0) {
    GGML_ASSERT(ref.bytes.size() == opt.bytes.size() && !ref.bytes.empty());
    const size_t n = ref.bytes.size() / sizeof(float);
    const float * a = (const float *) ref.bytes.data();
    const float * b = (const float *) opt.bytes.data();
    size_t nz = 0, bdiff = 0;
    double max_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            fprintf(stderr, "FAIL %s: non-finite at %zu\n", name, i);
            std::exit(1);
        }
        if (std::fabs(b[i]) > 1e-6f) nz++;
        if (memcmp(&a[i], &b[i], 4) != 0) bdiff++;
        max_abs = std::max(max_abs, std::fabs((double) a[i] - (double) b[i]));
    }
    if (nz < n / 4 || max_abs > tol) {
        fprintf(stderr, "FAIL %s: nz=%zu/%zu bdiff=%zu max_abs=%.3e tol=%.3e\n", name, nz, n, bdiff, max_abs, tol);
        std::exit(1);
    }
    printf("%-36s | n=%7zu nz=%7zu | bdiff=%6zu max_abs=%.2e | ref=%7.3f ms opt=%7.3f ms (%5.2fx) | PASS\n",
           name, n, nz, bdiff, max_abs, ref.med_ms, opt.med_ms, ref.med_ms / std::max(opt.med_ms, 1e-9));
    fflush(stdout);
}

// 1. Prefill TOP_K benchmark + exact top-k set verification
static void test_prefill_topk(int nth, const char * name, int64_t ne00, int64_t nr, int k, bool causal, bool ties, int reps) {
    auto runner = [&]() -> BenchOut {
        ggml_cpu_init();
        ggml_backend_t backend = ggml_backend_cpu_init();
        ggml_threadpool_t tp = make_tp(nth);
        ggml_backend_cpu_set_n_threads(backend, nth);
        ggml_backend_cpu_set_threadpool(backend, tp);

        ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne00, nr);
        ggml_tensor * out = ggml_top_k(ctx, src, k);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);

        ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        GGML_ASSERT(ggml_gallocr_alloc_graph(allocr, gf));

        std::vector<float> h_src((size_t) ne00 * (size_t) nr);
        uint32_t rng = 0x13579BDFu ^ (uint32_t) ne00;
        for (int64_t r = 0; r < nr; ++r) {
            const int64_t lim = causal ? (ne00 - nr + r + 1) : ne00;
            for (int64_t j = 0; j < ne00; ++j) {
                if (j >= lim) {
                    h_src[(size_t) r * (size_t) ne00 + (size_t) j] = -INFINITY;
                } else if (ties && (j % 7 == 0)) {
                    h_src[(size_t) r * (size_t) ne00 + (size_t) j] = 0.5f;
                } else {
                    h_src[(size_t) r * (size_t) ne00 + (size_t) j] = next_rng(rng) * 10.0f;
                }
            }
        }
        ggml_backend_tensor_set(src, h_src.data(), 0, h_src.size() * sizeof(float));

        for (int w = 0; w < 2; ++w) GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        std::vector<double> ts;
        for (int it = 0; it < reps; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(ts.begin(), ts.end());

        std::vector<int32_t> idx((size_t) k * (size_t) nr);
        ggml_backend_tensor_get(out, idx.data(), 0, idx.size() * sizeof(int32_t));
        // Store sorted selected VALUES per row for exact multiset comparison (order among top-k is unspecified)
        std::vector<float> vals((size_t) k * (size_t) nr);
        for (int64_t r = 0; r < nr; ++r) {
            for (int q = 0; q < k; ++q) {
                int32_t id = idx[(size_t) r * (size_t) k + (size_t) q];
                GGML_ASSERT(id >= 0 && id < ne00);
                vals[(size_t) r * (size_t) k + (size_t) q] = h_src[(size_t) r * (size_t) ne00 + (size_t) id];
            }
            std::sort(vals.begin() + (size_t) r * (size_t) k, vals.begin() + (size_t) (r + 1) * (size_t) k);
        }
        BenchOut res;
        res.med_ms = ts[ts.size() / 2];
        res.bytes.resize(vals.size() * sizeof(float));
        memcpy(res.bytes.data(), vals.data(), res.bytes.size());

        ggml_gallocr_free(allocr); ggml_free(ctx); ggml_backend_free(backend); ggml_threadpool_free(tp);
        return res;
    };

    BenchOut ref = run_forked({{"GGML_CPU_TOPK_FAST", "0"}}, runner);
    BenchOut opt = run_forked({{"GGML_CPU_TOPK_FAST", "1"}}, runner);
    check_f32_exact(name, ref, opt, 0.0);
}

// 2 & 3. Dense NF4-prepk MUL_MAT (+ optional PERMUTE(0,2,1,3)+CONT_2D) benchmark
static void test_dense_mm(int nth, const char * name, const char * wname, int64_t k, int64_t nr0, int64_t ne02, int64_t nt, bool perm_cont, int reps) {
    auto runner = [&]() -> BenchOut {
        ggml_cpu_init();
        ggml_backend_t backend = ggml_backend_cpu_init();
        ggml_threadpool_t tp = make_tp(nth);
        ggml_backend_cpu_set_n_threads(backend, nth);
        ggml_backend_cpu_set_threadpool(backend, tp);

        ggml_init_params wip = { ggml_tensor_overhead() * 8, nullptr, true };
        ggml_context * wctx = ggml_init(wip);
        ggml_tensor * w = (ne02 > 1)
            ? ggml_new_tensor_3d(wctx, GGML_TYPE_F32, k, nr0, ne02)
            : ggml_new_tensor_2d(wctx, GGML_TYPE_F32, k, nr0);
        ggml_set_name(w, wname);
        ggml_backend_buffer_type_t rbuft = ggml_backend_cpu_repack_buffer_type();
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, rbuft);
        GGML_ASSERT(wbuf != nullptr && w->extra != nullptr);
        std::vector<float> h_w((size_t) k * (size_t) nr0 * (size_t) ne02);
        uint32_t rng = 0x2468ACE1u ^ (uint32_t) nr0;
        for (float & v : h_w) v = next_rng(rng) * 0.1f;
        ggml_backend_tensor_set(w, h_w.data(), 0, h_w.size() * sizeof(float));

        ggml_init_params gip = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
        ggml_context * gctx = ggml_init(gip);
        ggml_tensor * x_in = (ne02 > 1)
            ? ggml_new_tensor_3d(gctx, GGML_TYPE_F32, k, ne02, nt)
            : ggml_new_tensor_2d(gctx, GGML_TYPE_F32, k, nt);
        ggml_backend_buffer_t xbuf = ggml_backend_alloc_ctx_tensors(gctx, backend);
        std::vector<float> h_x((size_t) ggml_nelements(x_in));
        for (float & v : h_x) v = next_rng(rng) * 0.5f;
        ggml_backend_tensor_set(x_in, h_x.data(), 0, h_x.size() * sizeof(float));

        ggml_tensor * x = (ne02 > 1) ? ggml_permute(gctx, x_in, 0, 2, 1, 3) : x_in;
        ggml_tensor * mm = ggml_mul_mat(gctx, w, x);
        ggml_tensor * out = mm;
        if (perm_cont) {
            ggml_tensor * p = ggml_permute(gctx, mm, 0, 2, 1, 3);
            out = ggml_cont_2d(gctx, p, nr0 * ne02, nt);
        }
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, out);

        ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        GGML_ASSERT(ggml_gallocr_alloc_graph(allocr, gf));

        for (int ww = 0; ww < 2; ++ww) GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        std::vector<double> ts;
        for (int it = 0; it < reps; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(ts.begin(), ts.end());

        BenchOut res;
        res.med_ms = ts[ts.size() / 2];
        res.bytes.resize(ggml_nbytes(out));
        ggml_backend_tensor_get(out, res.bytes.data(), 0, res.bytes.size());

        ggml_gallocr_free(allocr); ggml_backend_buffer_free(xbuf); ggml_free(gctx);
        ggml_backend_buffer_free(wbuf); ggml_free(wctx); ggml_backend_free(backend); ggml_threadpool_free(tp);
        return res;
    };

    std::vector<std::pair<const char *, const char *>> base_env = {
        {"GGML_CPU_NF_TRUNK", "nf4"}, {"GGML_CPU_NF_PREPK", "1"}, {"GGML_CPU_NF_PREPK_3D", "1"},
        {"GGML_CPU_X16_ATTN3D", "1"}, {"GGML_CPU_X16_GEMM", "1"},
        {"GGML_CPU_X16_CHUNK_MAX", "32"}, {"GGML_CPU_X16_CHUNK_MAX_BATCH", "64"},
        {"GGML_CPU_X16_PREFILL_2D", "1"},
        {"GGML_CPU_X16_PREFILL_CHUNK_OPT", "0"}, {"GGML_CPU_MM_PERM_CONT_FUSION", "0"},
    };
    auto opt_env = base_env;
    opt_env[opt_env.size() - 2].second = "1";
    opt_env[opt_env.size() - 1].second = "1";

    BenchOut ref = run_forked(base_env, runner);
    BenchOut opt = run_forked(opt_env, runner);
    check_f32_exact(name, ref, opt, 0.0);
}

int main(int argc, char ** argv) {
    const int nth = (argc > 1) ? std::max(1, atoi(argv[1])) : 15;
    printf("=== SR950 Hyper v15.5 Silicon Verification + Microbenchmark Suite (nth=%d, poll=100) ===\n", nth);

    // 1. Prefill TOP_K
    test_prefill_topk(nth, "TOP_K_pre [25856,128] causal", 25856, 128, 512, true,  false, 9);
    test_prefill_topk(nth, "TOP_K_pre [51712,128] causal", 51712, 128, 512, true,  false, 5);
    test_prefill_topk(nth, "TOP_K_pre [16384, 64] ties",   16384,  64, 512, false, true,  7);
    test_prefill_topk(nth, "TOP_K_pre [ 2048, 64] small",   2048,  64, 512, true,  false, 11);

    // 2 & 3. Dense prefill chunking + fused MUL_MAT + PERMUTE(0,2,1,3) + CONT_2D
    test_dense_mm(nth, "attn_wo_a+perm+cont dec nt=5",    "blk.0.attn_output_a.weight",  4096, 1024, 2,    5, true,  21);
    test_dense_mm(nth, "attn_wo_a+perm+cont pre nt=1024", "blk.0.attn_output_a.weight",  4096, 1024, 2, 1024, true,   7);
    test_dense_mm(nth, "attn_q_b            pre nt=1024", "blk.0.attn_q_b.weight",       1280, 8192, 1, 1024, false,  7);
    test_dense_mm(nth, "attn_output_b       pre nt=1024", "blk.0.attn_output_b.weight",  2048, 5120, 1, 1024, false,  7);
    test_dense_mm(nth, "ffn_down_shexp      pre nt=1024", "blk.0.ffn_down_shexp.weight",  576, 5120, 1, 1024, false,  7);
    test_dense_mm(nth, "attn_q_a            pre nt=1024", "blk.0.attn_q_a.weight",       1280, 1280, 1, 1024, false,  7);

    printf("\nOVERALL: ALL_PASS\n");
    return 0;
}
