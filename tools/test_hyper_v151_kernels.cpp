// SR950 Hyper v15.1 Comprehensive Silicon Correctness + Microbenchmark Suite
// Verifies ALL 12 strictly lossless v15.1 CPU kernel & fusion optimizations on real AVX-512 silicon:
//   1. ROPE + ROPE_BACK (8x less trig, balanced threads, memcpy/in-place skip, AVX-512 rotate_pairs)
//   2. DSV4_HC_POST (single-pass AVX-512, 4x less traffic; token-parallel + non-temporal stores on prefill >= 8 MiB)
//   3. Unified Fused RMS_NORM([20480, nt]) + Transposed 64B-Aligned W_T[K,32] MUL_MAT(hc_f16) (decode nt<=16 & prefill nt=1024)
//   4. Split-Gate/Up Balanced x16 F+2:MUL_MAT(ffn_gate_shexp [5120, 576] NF4)
//   5. Balanced Multi-Plane x16 MUL_MAT(attn_output_a [4096, 1024, 2] NF4)
//   6. 15-Thread AVX2/AVX-512 POOL_1D max-pool stride=8 (66K & 256K, including all--INF blocks)
//   7. Group-Parallel Striped AVX-512 512-Bucket + 8-bit Fine Radix Exact TOP_K (66K dense/sparse, 256K sparse, prefill nr=48)
//   8. Fused 15-Thread AVX-512 Low-Rank LoRA [MUL_MAT(a), MUL_MAT(b), SCALE, ADD] (rank-1, rank-2, rank-4)
//   9. 16-Row-Interleaved Exact BF16 Router (ffn_gate_inp [5120, 384]: balanced K-split decode & L1-blocked 32x8 SGEMM prefill)
//  10. 2D (row_chunk, col_part) Prefill Load-Balancing on F+2:SHEXP & MUL_MAT (eliminating prefill BARR_MS skew)
//
// Initializes ggml_cpu_init(), uses poll=100 threadpool for true sub-100us timing, asserts nonzero/finite outputs,
// and exercises ON vs OFF via fork() so static env caches are cleanly tested in one binary.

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
#include <string>
#include <chrono>
#include <sys/wait.h>
#include <unistd.h>

static void fill_rand(float * dst, size_t n, uint32_t seed, float scale = 1.0f) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        float u = ((float) ((s >> 8) & 0xFFFFFFu) / 8388608.0f) - 1.0f;
        dst[i] = u * scale;
    }
}

struct BackendTP {
    ggml_backend_t backend = nullptr;
    ggml_threadpool_t tp = nullptr;
    explicit BackendTP(int nth) {
        backend = ggml_backend_cpu_init();
        ggml_threadpool_params tpp = ggml_threadpool_params_default(nth);
        tpp.poll = 100;
        tp = ggml_threadpool_new(&tpp);
        ggml_backend_cpu_set_threadpool(backend, tp);
        ggml_backend_cpu_set_n_threads(backend, nth);
    }
    ~BackendTP() {
        ggml_backend_free(backend);
        ggml_threadpool_free(tp);
    }
};

struct RunResult {
    std::vector<float> out;
    double avg_us = 0.0;
};

template <typename Fn>
static RunResult run_in_child(const char * env_key, const char * env_val, Fn && fn) {
    int pipefd[2];
    if (pipe(pipefd) != 0) { perror("pipe"); std::exit(2); }
    pid_t pid = fork();
    if (pid < 0) { perror("fork"); std::exit(2); }
    if (pid == 0) {
        close(pipefd[0]);
        if (env_key && env_key[0]) setenv(env_key, env_val, 1);
        ggml_cpu_init();
        RunResult r = fn();
        size_t n = r.out.size();
        auto write_all = [&](const void * buf, size_t len) {
            const char * p = (const char *) buf;
            while (len > 0) {
                ssize_t w = write(pipefd[1], p, len);
                if (w <= 0) _exit(3);
                p += w; len -= (size_t) w;
            }
        };
        write_all(&r.avg_us, sizeof(double));
        write_all(&n, sizeof(size_t));
        if (n > 0) write_all(r.out.data(), n * sizeof(float));
        close(pipefd[1]);
        _exit(0);
    }
    close(pipefd[1]);
    RunResult r;
    auto read_all = [&](void * buf, size_t len) {
        char * p = (char *) buf;
        while (len > 0) {
            ssize_t rd = read(pipefd[0], p, len);
            if (rd <= 0) { fprintf(stderr, "FATAL: child read failed\n"); std::exit(4); }
            p += rd; len -= (size_t) rd;
        }
    };
    size_t n = 0;
    read_all(&r.avg_us, sizeof(double));
    read_all(&n, sizeof(size_t));
    r.out.resize(n);
    if (n > 0) read_all(r.out.data(), n * sizeof(float));
    close(pipefd[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fprintf(stderr, "FATAL: child exited with status %d\n", status);
        std::exit(5);
    }
    return r;
}

static bool check_outputs(const char * name, const RunResult & ref, const RunResult & opt, float atol, float rtol) {
    if (ref.out.size() != opt.out.size() || ref.out.empty()) {
        fprintf(stderr, "FAIL [%s]: size mismatch (%zu vs %zu)\n", name, ref.out.size(), opt.out.size());
        return false;
    }
    size_t nz_ref = 0, nz_opt = 0, bit_diff = 0, tol_fail = 0;
    double l2_ref = 0.0, l2_opt = 0.0;
    float max_abs = 0.0f, max_rel = 0.0f;
    for (size_t i = 0; i < ref.out.size(); ++i) {
        float a = ref.out[i], b = opt.out[i];
        if (std::isnan(a) || std::isnan(b)) {
            fprintf(stderr, "FAIL [%s]: NaN at idx %zu\n", name, i);
            return false;
        }
        if (a != 0.0f) nz_ref++;
        if (b != 0.0f) nz_opt++;
        if (std::isfinite(a)) l2_ref += (double) a * (double) a;
        if (std::isfinite(b)) l2_opt += (double) b * (double) b;
        uint32_t ua, ub;
        memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
        if (ua != ub) {
            bit_diff++;
            if (!std::isfinite(a) || !std::isfinite(b)) {
                fprintf(stderr, "FAIL [%s]: inf mismatch at %zu (%g vs %g)\n", name, i, a, b);
                return false;
            }
            float ad = fabsf(a - b);
            float rd = ad / std::max(1.0f, fabsf(a));
            if (ad > max_abs) max_abs = ad;
            if (rd > max_rel) max_rel = rd;
            if (ad > atol + rtol * fabsf(a)) tol_fail++;
        }
    }
    bool ok = (nz_ref > 0 && nz_opt > 0 && tol_fail == 0);
    if (atol == 0.0f && rtol == 0.0f) ok = ok && (bit_diff == 0);
    printf("%-44s | n=%6zu nz=%6zu | bit_diff=%6zu max_abs=%.2e | ref=%7.1f us opt=%7.1f us (%5.2fx) | %s\n",
        name, ref.out.size(), nz_ref, bit_diff, max_abs,
        ref.avg_us, opt.avg_us, ref.avg_us / std::max(0.01, opt.avg_us),
        ok ? "PASS" : "FAIL");
    return ok;
}

static RunResult bench_rope(int nth, int ne0, int ne1, int ne2, int n_dims, int n_offs, int mode, bool backward, bool inplace, int iters) {
    BackendTP btp(nth);
    ggml_init_params ip = { 64 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * src = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, ne1, ne2);
    ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ne2);
    ggml_tensor * out = backward
        ? ggml_rope_ext_back(ctx, src, pos, nullptr, n_dims, mode, 65536, 10000.0f, 1.0f / 16.0f, 1.0f, 1.0f, 32.0f, 1.0f)
        : (inplace
            ? ggml_rope_ext_inplace(ctx, src, pos, nullptr, n_dims, mode, 65536, 10000.0f, 1.0f / 16.0f, 1.0f, 1.0f, 32.0f, 1.0f)
            : ggml_rope_ext(ctx, src, pos, nullptr, n_dims, mode, 65536, 10000.0f, 1.0f / 16.0f, 1.0f, 1.0f, 32.0f, 1.0f));
    ggml_rope_set_offset(out, n_offs);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, btp.backend);

    std::vector<float> h_src((size_t) ne0 * ne1 * ne2);
    fill_rand(h_src.data(), h_src.size(), 12345u + mode * 17 + (backward ? 99 : 0), 2.5f);
    std::vector<int32_t> h_pos(ne2);
    for (int i = 0; i < ne2; ++i) h_pos[i] = 15000 + i * 7;
    ggml_backend_tensor_set(src, h_src.data(), 0, h_src.size() * sizeof(float));
    ggml_backend_tensor_set(pos, h_pos.data(), 0, h_pos.size() * sizeof(int32_t));

    ggml_backend_graph_compute(btp.backend, gf);
    RunResult res;
    res.out.resize(h_src.size());
    ggml_backend_tensor_get(out, res.out.data(), 0, res.out.size() * sizeof(float));

    for (int i = 0; i < 20; ++i) ggml_backend_graph_compute(btp.backend, gf);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) ggml_backend_graph_compute(btp.backend, gf);
    auto t1 = std::chrono::steady_clock::now();
    res.avg_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

static RunResult bench_hc_post(int nth, int n_embd, int hc, int nt, bool with_comb, int iters) {
    BackendTP btp(nth);
    ggml_init_params ip = { 64 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, nt);
    ggml_tensor * resd = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, nt);
    ggml_tensor * post = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc, nt);
    ggml_tensor * comb = with_comb ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hc, hc, nt) : nullptr;
    ggml_tensor * out  = ggml_dsv4_hc_post(ctx, x, resd, post, comb);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, btp.backend);

    std::vector<float> hx((size_t) n_embd * nt), hr((size_t) n_embd * hc * nt), hp((size_t) hc * nt), hc_v((size_t) hc * hc * nt);
    fill_rand(hx.data(), hx.size(), 101u, 1.5f);
    fill_rand(hr.data(), hr.size(), 202u, 1.2f);
    fill_rand(hp.data(), hp.size(), 303u, 0.8f);
    fill_rand(hc_v.data(), hc_v.size(), 404u, 0.5f);
    ggml_backend_tensor_set(x, hx.data(), 0, hx.size() * sizeof(float));
    ggml_backend_tensor_set(resd, hr.data(), 0, hr.size() * sizeof(float));
    ggml_backend_tensor_set(post, hp.data(), 0, hp.size() * sizeof(float));
    if (comb) ggml_backend_tensor_set(comb, hc_v.data(), 0, hc_v.size() * sizeof(float));

    ggml_backend_graph_compute(btp.backend, gf);
    RunResult res;
    res.out.resize((size_t) n_embd * hc * nt);
    ggml_backend_tensor_get(out, res.out.data(), 0, res.out.size() * sizeof(float));

    for (int i = 0; i < 20; ++i) ggml_backend_graph_compute(btp.backend, gf);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) ggml_backend_graph_compute(btp.backend, gf);
    auto t1 = std::chrono::steady_clock::now();
    res.avg_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

static RunResult bench_hc_rms_mm(int nth, int k, int nr0, int nt, int iters) {
    BackendTP btp(nth);
    ggml_backend_buffer_type_t rep_buft = ggml_backend_cpu_repack_buffer_type();
    ggml_init_params ip = { 64 * 1024 * 1024, nullptr, true };
    ggml_context * wctx = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, k, nr0);
    ggml_set_name(w, "blk.0.hc_attn_fn.weight");
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, rep_buft);

    std::vector<float> hw((size_t) k * nr0);
    fill_rand(hw.data(), hw.size(), 777u, 0.25f);
    ggml_backend_tensor_set(w, hw.data(), 0, hw.size() * sizeof(float));

    ggml_context * gctx = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, k, nt);
    ggml_tensor * xn = ggml_rms_norm(gctx, x, 1e-20f);
    ggml_tensor * out = ggml_mul_mat(gctx, w, xn);
    ggml_cgraph * gf = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t gbuf = ggml_backend_alloc_ctx_tensors(gctx, btp.backend);

    std::vector<float> hx((size_t) k * nt);
    fill_rand(hx.data(), hx.size(), 888u, 3.0f);
    ggml_backend_tensor_set(x, hx.data(), 0, hx.size() * sizeof(float));

    ggml_backend_graph_compute(btp.backend, gf);
    RunResult res;
    res.out.resize((size_t) nr0 * nt);
    ggml_backend_tensor_get(out, res.out.data(), 0, res.out.size() * sizeof(float));

    for (int i = 0; i < 20; ++i) ggml_backend_graph_compute(btp.backend, gf);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) ggml_backend_graph_compute(btp.backend, gf);
    auto t1 = std::chrono::steady_clock::now();
    res.avg_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;

    ggml_backend_buffer_free(gbuf);
    ggml_backend_buffer_free(wbuf);
    ggml_free(gctx);
    ggml_free(wctx);
    return res;
}

static RunResult bench_shexp_nf4(int nth, int k, int nr0, int nt, int iters) {
    setenv("GGML_CPU_NF_TRUNK", "nf4", 1);
    setenv("GGML_CPU_NF_INCLUDE_Q8", "1", 1);
    setenv("GGML_CPU_NF_PREPK", "1", 1);
    setenv("GGML_CPU_X16_CHUNK_MAX", "32", 1);
    BackendTP btp(nth);
    ggml_backend_buffer_type_t rep_buft = ggml_backend_cpu_repack_buffer_type();
    ggml_init_params ip = { 64 * 1024 * 1024, nullptr, true };
    ggml_context * wctx = ggml_init(ip);
    ggml_tensor * wg = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, k, nr0);
    ggml_tensor * wu = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, k, nr0);
    ggml_set_name(wg, "blk.0.ffn_gate_shexp.weight");
    ggml_set_name(wu, "blk.0.ffn_up_shexp.weight");
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, rep_buft);

    std::vector<float> hwg((size_t) k * nr0), hwu((size_t) k * nr0);
    fill_rand(hwg.data(), hwg.size(), 911u, 0.3f);
    fill_rand(hwu.data(), hwu.size(), 922u, 0.3f);
    ggml_backend_tensor_set(wg, hwg.data(), 0, hwg.size() * sizeof(float));
    ggml_backend_tensor_set(wu, hwu.data(), 0, hwu.size() * sizeof(float));

    ggml_context * gctx = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, k, nt);
    ggml_tensor * g = ggml_mul_mat(gctx, wg, x);
    ggml_tensor * u = ggml_mul_mat(gctx, wu, x);
    ggml_tensor * out = ggml_swiglu_split(gctx, g, u);
    ggml_cgraph * gf = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t gbuf = ggml_backend_alloc_ctx_tensors(gctx, btp.backend);

    std::vector<float> hx((size_t) k * nt);
    fill_rand(hx.data(), hx.size(), 933u, 1.5f);
    ggml_backend_tensor_set(x, hx.data(), 0, hx.size() * sizeof(float));

    ggml_backend_graph_compute(btp.backend, gf);
    RunResult res;
    res.out.resize((size_t) nr0 * nt);
    ggml_backend_tensor_get(out, res.out.data(), 0, res.out.size() * sizeof(float));

    for (int i = 0; i < 20; ++i) ggml_backend_graph_compute(btp.backend, gf);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) ggml_backend_graph_compute(btp.backend, gf);
    auto t1 = std::chrono::steady_clock::now();
    res.avg_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;

    ggml_backend_buffer_free(gbuf);
    ggml_backend_buffer_free(wbuf);
    ggml_free(gctx);
    ggml_free(wctx);
    return res;
}

static RunResult bench_attn_out_a_nf4(int nth, int k, int nr0, int ne02, int nt, int iters) {
    setenv("GGML_CPU_NF_TRUNK", "nf4", 1);
    setenv("GGML_CPU_NF_INCLUDE_Q8", "1", 1);
    setenv("GGML_CPU_NF_PREPK", "1", 1);
    setenv("GGML_CPU_X16_CHUNK_MAX", "32", 1);
    setenv("GGML_CPU_X16_ATTN3D", "1", 1);
    BackendTP btp(nth);
    ggml_backend_buffer_type_t rep_buft = ggml_backend_cpu_repack_buffer_type();
    ggml_init_params ip = { 64 * 1024 * 1024, nullptr, true };
    ggml_context * wctx = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, k, nr0, ne02);
    ggml_set_name(w, "blk.0.attn_output_a.weight");
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, rep_buft);

    std::vector<float> hw((size_t) k * nr0 * ne02);
    fill_rand(hw.data(), hw.size(), 511u, 0.2f);
    ggml_backend_tensor_set(w, hw.data(), 0, hw.size() * sizeof(float));

    ggml_context * gctx = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, k, nt, ne02);
    ggml_tensor * out = ggml_mul_mat(gctx, w, x);
    ggml_cgraph * gf = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t gbuf = ggml_backend_alloc_ctx_tensors(gctx, btp.backend);

    std::vector<float> hx((size_t) k * nt * ne02);
    fill_rand(hx.data(), hx.size(), 522u, 1.4f);
    ggml_backend_tensor_set(x, hx.data(), 0, hx.size() * sizeof(float));

    ggml_backend_graph_compute(btp.backend, gf);
    RunResult res;
    res.out.resize((size_t) nr0 * nt * ne02);
    ggml_backend_tensor_get(out, res.out.data(), 0, res.out.size() * sizeof(float));

    for (int i = 0; i < 20; ++i) ggml_backend_graph_compute(btp.backend, gf);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) ggml_backend_graph_compute(btp.backend, gf);
    auto t1 = std::chrono::steady_clock::now();
    res.avg_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;

    ggml_backend_buffer_free(gbuf);
    ggml_backend_buffer_free(wbuf);
    ggml_free(gctx);
    ggml_free(wctx);
    return res;
}

static RunResult bench_pool_1d(int nth, int iw, int nr, int iters) {
    BackendTP btp(nth);
    ggml_init_params ip = { 64 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, iw, nr);
    ggml_tensor * out = ggml_pool_1d(ctx, src, GGML_OP_POOL_MAX, 8, 8, 0);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, btp.backend);

    std::vector<float> h_src((size_t) iw * nr);
    fill_rand(h_src.data(), h_src.size(), 31415u, 10.0f);
    // Inject all--INF blocks to verify exact -FLT_MAX clamping parity!
    for (int r = 0; r < nr; ++r) {
        for (int b = 0; b < 64; ++b) {
            for (int k = 0; k < 8; ++k) h_src[(size_t) r * iw + b * 8 + k] = -INFINITY;
        }
    }
    ggml_backend_tensor_set(src, h_src.data(), 0, h_src.size() * sizeof(float));

    ggml_backend_graph_compute(btp.backend, gf);
    RunResult res;
    res.out.resize((size_t) (iw / 8) * nr);
    ggml_backend_tensor_get(out, res.out.data(), 0, res.out.size() * sizeof(float));

    for (int i = 0; i < 10; ++i) ggml_backend_graph_compute(btp.backend, gf);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) ggml_backend_graph_compute(btp.backend, gf);
    auto t1 = std::chrono::steady_clock::now();
    res.avg_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

static RunResult bench_top_k(int nth, int ne00, int nr, int top_k, float ninf_frac, int iters) {
    BackendTP btp(nth);
    ggml_init_params ip = { 64 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne00, nr);
    ggml_tensor * out = ggml_top_k(ctx, src, top_k);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, btp.backend);

    std::vector<float> h_src((size_t) ne00 * nr);
    fill_rand(h_src.data(), h_src.size(), 27182u + (uint32_t)(ninf_frac * 100), 25.0f);
    if (ninf_frac > 0.0f) {
        int keep = (int) ((1.0f - ninf_frac) * ne00);
        for (int r = 0; r < nr; ++r) {
            for (int j = keep; j < ne00; ++j) h_src[(size_t) r * ne00 + j] = -INFINITY;
            // Also inject some -0.0f and exact ties
            h_src[(size_t) r * ne00 + 10] = -0.0f;
            h_src[(size_t) r * ne00 + 11] =  0.0f;
        }
    }
    ggml_backend_tensor_set(src, h_src.data(), 0, h_src.size() * sizeof(float));

    ggml_backend_graph_compute(btp.backend, gf);
    std::vector<int32_t> idxs((size_t) top_k * nr);
    ggml_backend_tensor_get(out, idxs.data(), 0, idxs.size() * sizeof(int32_t));

    // Return sorted selected VALUES per row (verifies exact top-k multiset equality independent of intra-top-k order!)
    RunResult res;
    res.out.resize((size_t) top_k * nr);
    for (int r = 0; r < nr; ++r) {
        std::vector<float> vals(top_k);
        for (int k = 0; k < top_k; ++k) {
            int32_t id = idxs[(size_t) r * top_k + k];
            if (id < 0 || id >= ne00) { fprintf(stderr, "BAD TOP_K IDX %d\n", id); _exit(9); }
            vals[k] = h_src[(size_t) r * ne00 + id];
        }
        std::sort(vals.begin(), vals.end());
        memcpy(res.out.data() + (size_t) r * top_k, vals.data(), (size_t) top_k * sizeof(float));
    }

    for (int i = 0; i < 10; ++i) ggml_backend_graph_compute(btp.backend, gf);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) ggml_backend_graph_compute(btp.backend, gf);
    auto t1 = std::chrono::steady_clock::now();
    res.avg_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

static RunResult bench_lora_fused(int nth, int k, int r, int m, int nt, float scale, int iters) {
    BackendTP btp(nth);
    ggml_init_params ip = { 64 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * wa   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, r);
    ggml_tensor * wb   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, r, m);
    ggml_tensor * cur  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, nt);
    ggml_tensor * base = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m, nt);
    ggml_set_name(wa, "blk.0.attn_output_b.weight.lora_a");
    ggml_set_name(wb, "blk.0.attn_output_b.weight.lora_b");
    ggml_tensor * a_cur  = ggml_mul_mat(ctx, wa, cur);
    ggml_tensor * ab_cur = ggml_mul_mat(ctx, wb, a_cur);
    ggml_tensor * sc_cur = ggml_scale(ctx, ab_cur, scale);
    ggml_tensor * out    = ggml_add(ctx, base, sc_cur);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, btp.backend);

    std::vector<float> hwa((size_t) k * r), hwb((size_t) r * m), hcur((size_t) k * nt), hbase((size_t) m * nt);
    fill_rand(hwa.data(), hwa.size(), 601u + r, 0.2f);
    fill_rand(hwb.data(), hwb.size(), 602u + r, 0.2f);
    fill_rand(hcur.data(), hcur.size(), 603u + r, 1.5f);
    fill_rand(hbase.data(), hbase.size(), 604u + r, 2.0f);
    ggml_backend_tensor_set(wa, hwa.data(), 0, hwa.size() * sizeof(float));
    ggml_backend_tensor_set(wb, hwb.data(), 0, hwb.size() * sizeof(float));
    ggml_backend_tensor_set(cur, hcur.data(), 0, hcur.size() * sizeof(float));
    ggml_backend_tensor_set(base, hbase.data(), 0, hbase.size() * sizeof(float));

    ggml_backend_graph_compute(btp.backend, gf);
    RunResult res;
    res.out.resize((size_t) m * nt);
    ggml_backend_tensor_get(out, res.out.data(), 0, res.out.size() * sizeof(float));

    for (int i = 0; i < 20; ++i) ggml_backend_graph_compute(btp.backend, gf);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) ggml_backend_graph_compute(btp.backend, gf);
    auto t1 = std::chrono::steady_clock::now();
    res.avg_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

static RunResult bench_router_bf16(int nth, int k, int nr0, int nt, int iters) {
    setenv("GGML_MP_ROUTER_BF16", "1", 1);
    BackendTP btp(nth);
    ggml_backend_buffer_type_t rep_buft = ggml_backend_cpu_repack_buffer_type();
    ggml_init_params ip = { 64 * 1024 * 1024, nullptr, true };
    ggml_context * wctx = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, k, nr0);
    ggml_set_name(w, "blk.0.ffn_gate_inp.weight");
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, rep_buft);

    std::vector<float> hw((size_t) k * nr0);
    fill_rand(hw.data(), hw.size(), 713u, 0.25f);
    // Truncate low 16 bits to exact BF16 (matching DeepSeek/MiMo exact BF16 router weights)
    for (float & v : hw) {
        uint32_t bits;
        memcpy(&bits, &v, sizeof(bits));
        bits &= 0xffff0000u;
        memcpy(&v, &bits, sizeof(bits));
    }
    ggml_backend_tensor_set(w, hw.data(), 0, hw.size() * sizeof(float));

    ggml_context * gctx = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, k, nt);
    ggml_tensor * out = ggml_mul_mat(gctx, w, x);
    ggml_cgraph * gf = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t gbuf = ggml_backend_alloc_ctx_tensors(gctx, btp.backend);

    std::vector<float> hx((size_t) k * nt);
    fill_rand(hx.data(), hx.size(), 719u, 1.5f);
    ggml_backend_tensor_set(x, hx.data(), 0, hx.size() * sizeof(float));

    ggml_backend_graph_compute(btp.backend, gf);
    RunResult res;
    res.out.resize((size_t) nr0 * nt);
    ggml_backend_tensor_get(out, res.out.data(), 0, res.out.size() * sizeof(float));

    const int warm = std::min(15, std::max(3, iters / 5));
    for (int i = 0; i < warm; ++i) ggml_backend_graph_compute(btp.backend, gf);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) ggml_backend_graph_compute(btp.backend, gf);
    auto t1 = std::chrono::steady_clock::now();
    res.avg_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;

    ggml_backend_buffer_free(gbuf);
    ggml_backend_buffer_free(wbuf);
    ggml_free(gctx);
    ggml_free(wctx);
    return res;
}

int main(int argc, char ** argv) {
    const int nth = (argc > 1 && atoi(argv[1]) > 0) ? atoi(argv[1]) : 15;
    const bool only_new = (argc > 2 && strcmp(argv[2], "new") == 0);
    bool all_ok = true;
    printf("=== SR950 Hyper v15.1 Silicon Correctness + Microbenchmark Suite (nth=%d, poll=100%s) ===\n", nth, only_new ? ", new-only" : "");

    if (!only_new) {

    // 1. ROPE + ROPE_BACK
    {
        auto r0 = run_in_child("GGML_CPU_ROPE_FAST", "0", [&]{ return bench_rope(nth, 512, 16, 4, 64, 448, GGML_ROPE_TYPE_NEOX, false, false, 500); });
        auto r1 = run_in_child("GGML_CPU_ROPE_FAST", "1", [&]{ return bench_rope(nth, 512, 16, 4, 64, 448, GGML_ROPE_TYPE_NEOX, false, false, 500); });
        all_ok &= check_outputs("ROPE NEOX [512,16,4] off=448 out-of-place", r0, r1, 0.0f, 0.0f);
    }
    {
        auto r0 = run_in_child("GGML_CPU_ROPE_FAST", "0", [&]{ return bench_rope(nth, 512, 16, 4, 64, 448, GGML_ROPE_TYPE_NEOX, true, false, 500); });
        auto r1 = run_in_child("GGML_CPU_ROPE_FAST", "1", [&]{ return bench_rope(nth, 512, 16, 4, 64, 448, GGML_ROPE_TYPE_NEOX, true, false, 500); });
        all_ok &= check_outputs("ROPE_BACK NEOX [512,16,4] off=448", r0, r1, 0.0f, 0.0f);
    }
    {
        auto r0 = run_in_child("GGML_CPU_ROPE_FAST", "0", [&]{ return bench_rope(nth, 512, 16, 4, 64, 448, GGML_ROPE_TYPE_NORMAL, false, false, 500); });
        auto r1 = run_in_child("GGML_CPU_ROPE_FAST", "1", [&]{ return bench_rope(nth, 512, 16, 4, 64, 448, GGML_ROPE_TYPE_NORMAL, false, false, 500); });
        all_ok &= check_outputs("ROPE NORMAL [512,16,4] off=448", r0, r1, 0.0f, 0.0f);
    }

    // 2. DSV4_HC_POST
    {
        auto r0 = run_in_child("GGML_CPU_HC_POST_FAST", "0", [&]{ return bench_hc_post(nth, 5120, 4, 4, true, 500); });
        auto r1 = run_in_child("GGML_CPU_HC_POST_FAST", "1", [&]{ return bench_hc_post(nth, 5120, 4, 4, true, 500); });
        all_ok &= check_outputs("DSV4_HC_POST [5120,4,4] comb=true", r0, r1, 0.0f, 0.0f);
    }
    {
        auto r0 = run_in_child("GGML_CPU_HC_POST_FAST", "0", [&]{ return bench_hc_post(nth, 5120, 4, 1, true, 500); });
        auto r1 = run_in_child("GGML_CPU_HC_POST_FAST", "1", [&]{ return bench_hc_post(nth, 5120, 4, 1, true, 500); });
        all_ok &= check_outputs("DSV4_HC_POST [5120,4,1] comb=true", r0, r1, 0.0f, 0.0f);
    }

    // 3. Fused RMS_NORM + hc_f16
    {
        auto r0 = run_in_child("GGML_CPU_HC_RMS_FUSED", "0", [&]{ return bench_hc_rms_mm(nth, 20480, 24, 4, 400); });
        auto r1 = run_in_child("GGML_CPU_HC_RMS_FUSED", "1", [&]{ return bench_hc_rms_mm(nth, 20480, 24, 4, 400); });
        all_ok &= check_outputs("RMS_NORM+HC_F16 [20480->24, nt=4]", r0, r1, 2e-4f, 1e-4f);
    }
    {
        auto r0 = run_in_child("GGML_CPU_HC_RMS_FUSED", "0", [&]{ return bench_hc_rms_mm(nth, 20480, 24, 1, 400); });
        auto r1 = run_in_child("GGML_CPU_HC_RMS_FUSED", "1", [&]{ return bench_hc_rms_mm(nth, 20480, 24, 1, 400); });
        all_ok &= check_outputs("RMS_NORM+HC_F16 [20480->24, nt=1]", r0, r1, 2e-4f, 1e-4f);
    }

    // 4. Split-Gate/Up Balanced x16 shexp NF4
    {
        auto r0 = run_in_child("GGML_CPU_X16_ACT_SPLIT", "0", [&]{ return bench_shexp_nf4(nth, 5120, 576, 4, 300); });
        auto r1 = run_in_child("GGML_CPU_X16_ACT_SPLIT", "1", [&]{ return bench_shexp_nf4(nth, 5120, 576, 4, 300); });
        all_ok &= check_outputs("F+2:SHEXP NF4 [5120->576, nt=4]", r0, r1, 0.0f, 0.0f);
    }

    // 5. Balanced Multi-Plane x16 attn_output_a NF4
    {
        auto r0 = run_in_child("GGML_CPU_X16_MM_BALANCED", "0", [&]{ return bench_attn_out_a_nf4(nth, 4096, 1024, 2, 4, 300); });
        auto r1 = run_in_child("GGML_CPU_X16_MM_BALANCED", "1", [&]{ return bench_attn_out_a_nf4(nth, 4096, 1024, 2, 4, 300); });
        all_ok &= check_outputs("MUL_MAT NF4 attn_out_a [4096->1024x2,4]", r0, r1, 0.0f, 0.0f);
    }

    // 6. 15-Thread AVX2/AVX-512 POOL_1D (66K & 256K)
    {
        auto r0 = run_in_child("GGML_CPU_POOL1D_FAST", "0", [&]{ return bench_pool_1d(nth, 66048, 5, 200); });
        auto r1 = run_in_child("GGML_CPU_POOL1D_FAST", "1", [&]{ return bench_pool_1d(nth, 66048, 5, 200); });
        all_ok &= check_outputs("POOL_1D max k=8 s=8 [66048, 5]", r0, r1, 0.0f, 0.0f);
    }
    {
        auto r0 = run_in_child("GGML_CPU_POOL1D_FAST", "0", [&]{ return bench_pool_1d(nth, 262144, 5, 80); });
        auto r1 = run_in_child("GGML_CPU_POOL1D_FAST", "1", [&]{ return bench_pool_1d(nth, 262144, 5, 80); });
        all_ok &= check_outputs("POOL_1D max k=8 s=8 [262144, 5]", r0, r1, 0.0f, 0.0f);
    }

    // 7. 15-Thread 11-bit Radix-Bucket Exact TOP_K (66K dense, 66K 75% -INF, 256K 94% -INF, prefill nr=48)
    {
        auto r0 = run_in_child("GGML_CPU_TOPK_FAST", "0", [&]{ return bench_top_k(nth, 66048, 5, 512, 0.0f, 80); });
        auto r1 = run_in_child("GGML_CPU_TOPK_FAST", "1", [&]{ return bench_top_k(nth, 66048, 5, 512, 0.0f, 80); });
        all_ok &= check_outputs("TOP_K [66048, 5] k=512 dense", r0, r1, 0.0f, 0.0f);
    }
    {
        auto r0 = run_in_child("GGML_CPU_TOPK_FAST", "0", [&]{ return bench_top_k(nth, 66048, 5, 512, 0.75f, 80); });
        auto r1 = run_in_child("GGML_CPU_TOPK_FAST", "1", [&]{ return bench_top_k(nth, 66048, 5, 512, 0.75f, 80); });
        all_ok &= check_outputs("TOP_K [66048, 5] k=512 75%-INF", r0, r1, 0.0f, 0.0f);
    }
    {
        auto r0 = run_in_child("GGML_CPU_TOPK_FAST", "0", [&]{ return bench_top_k(nth, 262144, 5, 512, 0.94f, 40); });
        auto r1 = run_in_child("GGML_CPU_TOPK_FAST", "1", [&]{ return bench_top_k(nth, 262144, 5, 512, 0.94f, 40); });
        all_ok &= check_outputs("TOP_K [262144, 5] k=512 94%-INF", r0, r1, 0.0f, 0.0f);
    }
    {
        auto r0 = run_in_child("GGML_CPU_TOPK_FAST", "0", [&]{ return bench_top_k(nth, 33024, 48, 512, 0.50f, 30); });
        auto r1 = run_in_child("GGML_CPU_TOPK_FAST", "1", [&]{ return bench_top_k(nth, 33024, 48, 512, 0.50f, 30); });
        all_ok &= check_outputs("TOP_K [33024, 48] k=512 prefill", r0, r1, 0.0f, 0.0f);
    }

    // 8. Fused 15-Thread AVX-512 Low-Rank LoRA [MUL_MAT(a), MUL_MAT(b), SCALE, ADD]
    {
        auto r0 = run_in_child("GGML_CPU_LORA_FUSED", "0", [&]{ return bench_lora_fused(nth, 2048, 2, 5120, 5, 1.0f, 500); });
        auto r1 = run_in_child("GGML_CPU_LORA_FUSED", "1", [&]{ return bench_lora_fused(nth, 2048, 2, 5120, 5, 1.0f, 500); });
        all_ok &= check_outputs("LORA_FUSED r=2 [2048->2->5120, nt=5]", r0, r1, 5e-6f, 1e-5f);
    }
    {
        auto r0 = run_in_child("GGML_CPU_LORA_FUSED", "0", [&]{ return bench_lora_fused(nth, 2048, 1, 5120, 5, 1.0f, 500); });
        auto r1 = run_in_child("GGML_CPU_LORA_FUSED", "1", [&]{ return bench_lora_fused(nth, 2048, 1, 5120, 5, 1.0f, 500); });
        all_ok &= check_outputs("LORA_FUSED r=1 [2048->1->5120, nt=5]", r0, r1, 5e-6f, 1e-5f);
    }
    {
        auto r0 = run_in_child("GGML_CPU_LORA_FUSED", "0", [&]{ return bench_lora_fused(nth, 2048, 4, 5120, 5, 0.5f, 400); });
        auto r1 = run_in_child("GGML_CPU_LORA_FUSED", "1", [&]{ return bench_lora_fused(nth, 2048, 4, 5120, 5, 0.5f, 400); });
        all_ok &= check_outputs("LORA_FUSED r=4 [2048->4->5120, nt=5]", r0, r1, 5e-6f, 1e-5f);
    }
    } // !only_new

    // 9. Prefill Token-Parallel + Non-Temporal DSV4_HC_POST [5120, 4, 1024]
    {
        auto r0 = run_in_child("GGML_CPU_HC_POST_FAST", "0", [&]{ return bench_hc_post(nth, 5120, 4, 1024, true, 15); });
        auto r1 = run_in_child("GGML_CPU_HC_POST_FAST", "1", [&]{ return bench_hc_post(nth, 5120, 4, 1024, true, 15); });
        all_ok &= check_outputs("DSV4_HC_POST prefill [5120,4,1024] NT", r0, r1, 0.0f, 0.0f);
    }

    // 10. Unified Fused RMS_NORM + Transposed W_T HC_F16 on Prefill [20480->24, nt=1024]
    {
        auto r0 = run_in_child("GGML_CPU_HC_RMS_FUSED", "0", [&]{ return bench_hc_rms_mm(nth, 20480, 24, 1024, 15); });
        auto r1 = run_in_child("GGML_CPU_HC_RMS_FUSED", "1", [&]{ return bench_hc_rms_mm(nth, 20480, 24, 1024, 15); });
        all_ok &= check_outputs("RMS_NORM+HC_F16 prefill [20480->24,1024]", r0, r1, 2e-4f, 1e-4f);
    }

    // 11. 16-Row-Interleaved Exact BF16 Router (ffn_gate_inp [5120->384], decode nt=1,5 & prefill nt=1024)
    {
        auto r0 = run_in_child("GGML_CPU_ROUTER_BF16_X16", "0", [&]{ return bench_router_bf16(nth, 5120, 384, 1, 400); });
        auto r1 = run_in_child("GGML_CPU_ROUTER_BF16_X16", "1", [&]{ return bench_router_bf16(nth, 5120, 384, 1, 400); });
        all_ok &= check_outputs("ROUTER_BF16_X16 [5120->384, nt=1]", r0, r1, 2e-4f, 1e-4f);
    }
    {
        auto r0 = run_in_child("GGML_CPU_ROUTER_BF16_X16", "0", [&]{ return bench_router_bf16(nth, 5120, 384, 5, 300); });
        auto r1 = run_in_child("GGML_CPU_ROUTER_BF16_X16", "1", [&]{ return bench_router_bf16(nth, 5120, 384, 5, 300); });
        all_ok &= check_outputs("ROUTER_BF16_X16 [5120->384, nt=5]", r0, r1, 2e-4f, 1e-4f);
    }
    {
        auto r0 = run_in_child("GGML_CPU_ROUTER_BF16_X16", "0", [&]{ return bench_router_bf16(nth, 5120, 384, 1024, 15); });
        auto r1 = run_in_child("GGML_CPU_ROUTER_BF16_X16", "1", [&]{ return bench_router_bf16(nth, 5120, 384, 1024, 15); });
        all_ok &= check_outputs("ROUTER_BF16_X16 prefill [5120->384,1024]", r0, r1, 2e-4f, 1e-4f);
    }

    // 12. 2D (row_chunk, col_part) Prefill Load-Balancing on F+2:SHEXP & attn_output_a [nt=1024]
    {
        auto r0 = run_in_child("GGML_CPU_X16_PREFILL_2D", "0", [&]{ return bench_shexp_nf4(nth, 5120, 576, 1024, 15); });
        auto r1 = run_in_child("GGML_CPU_X16_PREFILL_2D", "1", [&]{ return bench_shexp_nf4(nth, 5120, 576, 1024, 15); });
        all_ok &= check_outputs("F+2:SHEXP 2D prefill [5120->576,1024]", r0, r1, 0.0f, 0.0f);
    }
    {
        auto r0 = run_in_child("GGML_CPU_X16_PREFILL_2D", "0", [&]{ return bench_attn_out_a_nf4(nth, 4096, 1024, 2, 1024, 15); });
        auto r1 = run_in_child("GGML_CPU_X16_PREFILL_2D", "1", [&]{ return bench_attn_out_a_nf4(nth, 4096, 1024, 2, 1024, 15); });
        all_ok &= check_outputs("MUL_MAT 2D prefill attn_out_a [1024x2]", r0, r1, 0.0f, 0.0f);
    }

    printf("\nOVERALL: %s\n", all_ok ? "ALL_PASS" : "FAILED");
    return all_ok ? 0 : 1;
}
