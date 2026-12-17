// SR950 Hyper v15.2 + v15.3 Silicon Correctness + Microbenchmark Suite
// Verifies all strictly lossless v15.2 & v15.3 CPU kernel optimizations on AVX-512 silicon:
//   1. v15.2 LIGHTNING_INDEXER K-outer L2-tiled prefill + reverse causal scan (F16 & F32, causal & non-causal)
//   2. v15.3 FLASH_ATTN_EXT 16-head AVX-512 two_seg_idx prefill (T=64, L1D d0+=64, PV prefetch) + two_seg decode sanity
//   3. v15.3 RMS_NORM flat contiguous row partitioning (3D q_norm), 4x-unrolled AVX-512F scale+mul, and K-split (nt < nth)
//
// Initializes ggml_cpu_init(), uses a persistent poll=100 threadpool for true microsecond timing,
// asserts nonzero/finite outputs on every case, and compares GGML_CPU_FA_GQA_H16=0 vs =1 via fork().

#include "ggml.h"
#include "ggml-cpu.h"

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

struct ForkResult {
    std::vector<float> out;
    double med_ms = 0.0;
    double best_ms = 0.0;
};

template <typename Fn>
static ForkResult run_in_fork(const char * env_key, const char * env_val, Fn fn) {
    int pfd[2];
    if (pipe(pfd) != 0) { perror("pipe"); std::exit(1); }
    pid_t pid = fork();
    if (pid < 0) { perror("fork"); std::exit(1); }
    if (pid == 0) {
        close(pfd[0]);
        if (env_key && env_val) setenv(env_key, env_val, 1);
        ggml_cpu_init();
        ForkResult r = fn();
        uint64_t n = (uint64_t) r.out.size();
        bool ok = write_all(pfd[1], &r.med_ms, sizeof(double))
               && write_all(pfd[1], &r.best_ms, sizeof(double))
               && write_all(pfd[1], &n, sizeof(uint64_t))
               && (n == 0 || write_all(pfd[1], r.out.data(), n * sizeof(float)));
        close(pfd[1]);
        _exit(ok ? 0 : 2);
    }
    close(pfd[1]);
    ForkResult r;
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
        fprintf(stderr, "FAIL: child process failed (status=%d)\n", st);
        std::exit(1);
    }
    return r;
}

static void check_lightning_indexer_case(const char * name, int64_t D, int64_t H, int64_t NQ, int64_t NKV,
                                         ggml_type k_type, bool causal, int nth) {
    const size_t mem_sz = (size_t) (NQ * NKV * 4 + NKV * D * 4 + NQ * H * D * 4 + 32 * 1024 * 1024);
    struct ggml_init_params ip = { mem_sz, nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, NQ, 1);
    ggml_tensor * k    = ggml_new_tensor_4d(ctx, k_type,        D, 1, NKV, 1);
    ggml_tensor * w    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, H, NQ, 1, 1);
    ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, NKV, NQ, 1, 1);
    ggml_tensor * dst  = ggml_lightning_indexer(ctx, q, k, w, mask);

    uint32_t rng = 0x9E3779B9u ^ (uint32_t) (NQ * 17 + NKV * 31 + (causal ? 1 : 0));
    float * qp = (float *) q->data;
    for (int64_t i = 0; i < ggml_nelements(q); ++i) qp[i] = next_rng(rng) * 0.5f;
    float * wp = (float *) w->data;
    for (int64_t i = 0; i < ggml_nelements(w); ++i) wp[i] = next_rng(rng) * 0.5f;
    std::vector<float> kf((size_t) (NKV * D));
    for (int64_t i = 0; i < NKV * D; ++i) {
        float v = next_rng(rng) * 0.5f;
        if (k_type == GGML_TYPE_F16) {
            ggml_fp16_t h = ggml_fp32_to_fp16(v);
            ((ggml_fp16_t *) k->data)[i] = h;
            kf[i] = ggml_fp16_to_fp32(h);
        } else {
            ((float *) k->data)[i] = v;
            kf[i] = v;
        }
    }
    {
        ggml_fp16_t * mp = (ggml_fp16_t *) mask->data;
        const ggml_fp16_t z16 = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t ninf16 = ggml_fp32_to_fp16(-INFINITY);
        const int64_t base = std::max<int64_t>(0, NKV - NQ - 13);
        for (int64_t t = 0; t < NQ; ++t) {
            const int64_t lim = causal ? std::min<int64_t>(NKV - 1, base + t) : (NKV - 1);
            for (int64_t kv = 0; kv < NKV; ++kv) mp[t * NKV + kv] = (kv <= lim) ? z16 : ninf16;
        }
    }

    ggml_threadpool_params tpp = ggml_threadpool_params_default(nth);
    tpp.poll = 100;
    ggml_threadpool_t tp = ggml_threadpool_new(&tpp);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);
    struct ggml_cplan plan = ggml_graph_plan(gf, nth, tp);
    std::vector<uint8_t> work(plan.work_size + 64);
    plan.work_data = work.data();

    ggml_graph_compute(gf, &plan);
    std::vector<double> ts;
    for (int it = 0; it < 5; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        ggml_graph_compute(gf, &plan);
        ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(ts.begin(), ts.end());

    const float * out = (const float *) dst->data;
    const ggml_fp16_t * mp = mask ? (const ggml_fp16_t *) mask->data : nullptr;
    int64_t checked = 0, nz = 0, ninf = 0;
    double max_err = 0.0;
    const int64_t t_step = std::max<int64_t>(1, NQ / 16);
    const int64_t k_step = std::max<int64_t>(1, NKV / 64);
    for (int64_t t = 0; t < NQ; t += t_step) {
        for (int64_t kv = 0; kv < NKV; kv += k_step) {
            checked++;
            const float got = out[t * NKV + kv];
            if (mp && std::isinf(ggml_fp16_to_fp32(mp[t * NKV + kv]))) {
                if (!(std::isinf(got) && got < 0.0f)) {
                    fprintf(stderr, "FAIL %s: expected -inf at (%lld,%lld), got %g\n", name, (long long) t, (long long) kv, got);
                    std::exit(1);
                }
                ninf++;
                continue;
            }
            double acc = 0.0;
            for (int64_t h = 0; h < H; ++h) {
                double dot = 0.0;
                const float * qh = qp + (t * H + h) * D;
                const float * kvp = kf.data() + kv * D;
                for (int64_t d = 0; d < D; ++d) dot += (double) qh[d] * (double) kvp[d];
                if (dot > 0.0) acc += (double) wp[t * H + h] * dot;
            }
            if (!std::isfinite(got)) { fprintf(stderr, "FAIL %s: non-finite\n", name); std::exit(1); }
            if (std::fabs(got) > 1e-6f) nz++;
            max_err = std::max(max_err, std::fabs((double) got - acc));
        }
    }
    if (nz < (checked - ninf) / 2 || max_err > 5e-5) {
        fprintf(stderr, "FAIL %s: nz=%lld checked=%lld ninf=%lld max_err=%.3e\n",
                name, (long long) nz, (long long) checked, (long long) ninf, max_err);
        std::exit(1);
    }
    printf("LIGHTNING_INDEXER %-22s | NQ=%4lld NKV=%5lld | med=%6.3f ms | nz=%5lld ninf=%4lld max_err=%.2e | PASS\n",
           name, (long long) NQ, (long long) NKV, ts[2], (long long) nz, (long long) ninf, max_err);

    ggml_threadpool_free(tp);
    ggml_free(ctx);
}

static ForkResult run_two_seg_idx(int64_t N, int nth) {
    const int64_t DK = 512, H = 16, n_raw = 384, n_comp = 8192, k_sel = 512;
    const size_t mem_sz = (size_t) (N * H * DK * 16 + 128ull * 1024 * 1024);
    struct ggml_init_params ip = { mem_sz, nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * q      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DK, N, H, 1);
    ggml_tensor * k0     = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DK, n_raw, 1, 1);
    ggml_tensor * k1_raw = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DK + 128, n_comp, 1, 1);
    ggml_tensor * k1     = ggml_view_4d(ctx, k1_raw, DK, n_comp, 1, 1, k1_raw->nb[1], k1_raw->nb[2], k1_raw->nb[3], 0);
    ggml_tensor * mask0  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_raw, N, 1, 1);
    ggml_tensor * sinks  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    ggml_tensor * idx1   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k_sel, N);

    ggml_tensor * dst = ggml_flash_attn_ext_two_seg_idx(ctx, q, k0, k1, mask0, idx1, 1.0f / sqrtf((float) DK), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_sinks(dst, sinks);

    uint32_t rng = 0x12345678u;
    for (int64_t i = 0; i < ggml_nelements(q); ++i) ((float *) q->data)[i] = next_rng(rng) * 0.25f;
    for (int64_t i = 0; i < ggml_nelements(k0); ++i) ((ggml_fp16_t *) k0->data)[i] = ggml_fp32_to_fp16(next_rng(rng) * 0.25f);
    for (int64_t i = 0; i < ggml_nelements(k1_raw); ++i) ((ggml_fp16_t *) k1_raw->data)[i] = ggml_fp32_to_fp16(next_rng(rng) * 0.25f);
    for (int64_t h = 0; h < H; ++h) ((float *) sinks->data)[h] = -0.5f + 0.07f * h;

    ggml_fp16_t * mp = (ggml_fp16_t *) mask0->data;
    const ggml_fp16_t z16 = ggml_fp32_to_fp16(0.0f), b16 = ggml_fp32_to_fp16(-0.125f), ninf16 = ggml_fp32_to_fp16(-INFINITY);
    for (int64_t iq = 0; iq < N; ++iq) {
        int64_t hi = std::min<int64_t>(n_raw - 1, 128 + (iq % 256));
        int64_t lo = std::max<int64_t>(0, hi - 133);
        for (int64_t col = 0; col < n_raw; ++col) {
            mp[iq * n_raw + col] = (col >= lo && col <= hi) ? ((col % 37 == 0) ? b16 : z16) : ninf16;
        }
        int32_t * ipr = (int32_t *) idx1->data + iq * k_sel;
        int64_t nv = (iq % 5 == 0) ? 499 : 512;
        for (int64_t j = 0; j < k_sel; ++j) ipr[j] = (j < nv) ? (int32_t) ((j * 13 + iq * 7) % n_comp) : -1;
    }

    ggml_threadpool_params tpp = ggml_threadpool_params_default(nth);
    tpp.poll = 100;
    ggml_threadpool_t tp = ggml_threadpool_new(&tpp);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);
    struct ggml_cplan plan = ggml_graph_plan(gf, nth, tp);
    std::vector<uint8_t> work(plan.work_size + 64);
    plan.work_data = work.data();

    ggml_graph_compute(gf, &plan);
    std::vector<double> ts;
    for (int it = 0; it < 5; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        ggml_graph_compute(gf, &plan);
        ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(ts.begin(), ts.end());

    ForkResult r;
    r.med_ms = ts[2];
    r.best_ms = ts[0];
    const float * out = (const float *) dst->data;
    r.out.assign(out, out + ggml_nelements(dst));
    ggml_threadpool_free(tp);
    ggml_free(ctx);
    return r;
}

static ForkResult run_two_seg_dec(int64_t B, int nth) {
    const int64_t DK = 512, H = 16, n_raw = 128, k_sel = 512;
    const size_t mem_sz = 128ull * 1024 * 1024;
    struct ggml_init_params ip = { mem_sz, nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DK, 1, H, B);
    ggml_tensor * k0    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DK, n_raw, 1, 1);
    ggml_tensor * k1    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DK, k_sel, 1, B);
    ggml_tensor * mask  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_raw + k_sel, 1, 1, B);
    ggml_tensor * sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);

    ggml_tensor * dst = ggml_flash_attn_ext_two_seg(ctx, q, k0, k1, mask, 1.0f / sqrtf((float) DK), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_sinks(dst, sinks);

    uint32_t rng = 0x87654321u ^ (uint32_t) B;
    for (int64_t i = 0; i < ggml_nelements(q); ++i) ((float *) q->data)[i] = next_rng(rng) * 0.25f;
    for (int64_t i = 0; i < ggml_nelements(k0); ++i) ((ggml_fp16_t *) k0->data)[i] = ggml_fp32_to_fp16(next_rng(rng) * 0.25f);
    for (int64_t i = 0; i < ggml_nelements(k1); ++i) ((ggml_fp16_t *) k1->data)[i] = ggml_fp32_to_fp16(next_rng(rng) * 0.25f);
    for (int64_t h = 0; h < H; ++h) ((float *) sinks->data)[h] = -0.4f + 0.05f * h;

    ggml_fp16_t * mp = (ggml_fp16_t *) mask->data;
    const ggml_fp16_t z16 = ggml_fp32_to_fp16(0.0f), b16 = ggml_fp32_to_fp16(-0.1f), ninf16 = ggml_fp32_to_fp16(-INFINITY);
    for (int64_t ib = 0; ib < B; ++ib) {
        ggml_fp16_t * mr = mp + ib * (n_raw + k_sel);
        for (int64_t c = 0; c < n_raw; ++c) mr[c] = (c < 110 + ib * 3) ? ((c % 23 == 0) ? b16 : z16) : ninf16;
        for (int64_t c = 0; c < k_sel; ++c) mr[n_raw + c] = (c < 495 + ib * 2) ? z16 : ninf16;
    }

    ggml_threadpool_params tpp = ggml_threadpool_params_default(nth);
    tpp.poll = 100;
    ggml_threadpool_t tp = ggml_threadpool_new(&tpp);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);
    struct ggml_cplan plan = ggml_graph_plan(gf, nth, tp);
    std::vector<uint8_t> work(plan.work_size + 64);
    plan.work_data = work.data();

    for (int w = 0; w < 5; ++w) ggml_graph_compute(gf, &plan);
    std::vector<double> ts;
    for (int it = 0; it < 25; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        ggml_graph_compute(gf, &plan);
        ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(ts.begin(), ts.end());

    ForkResult r;
    r.med_ms = ts[12];
    r.best_ms = ts[0];
    const float * out = (const float *) dst->data;
    r.out.assign(out, out + ggml_nelements(dst));
    ggml_threadpool_free(tp);
    ggml_free(ctx);
    return r;
}

static void check_fa_pair(const char * name, const ForkResult & ref, const ForkResult & opt) {
    if (ref.out.size() != opt.out.size() || ref.out.empty()) {
        fprintf(stderr, "FAIL %s: size mismatch\n", name);
        std::exit(1);
    }
    size_t nz = 0;
    double max_abs = 0.0;
    for (size_t i = 0; i < opt.out.size(); ++i) {
        if (!std::isfinite(opt.out[i]) || !std::isfinite(ref.out[i])) {
            fprintf(stderr, "FAIL %s: non-finite at %zu\n", name, i);
            std::exit(1);
        }
        if (std::fabs(opt.out[i]) > 1e-6f) nz++;
        max_abs = std::max(max_abs, std::fabs((double) opt.out[i] - (double) ref.out[i]));
    }
    if (nz < opt.out.size() / 2 || max_abs > 1e-5) {
        fprintf(stderr, "FAIL %s: nz=%zu/%zu max_abs=%.3e\n", name, nz, opt.out.size(), max_abs);
        std::exit(1);
    }
    printf("FLASH_ATTN_EXT    %-22s | n=%7zu nz=%7zu | max_abs=%.2e | ref=%7.4f ms opt=%7.4f ms (%5.2fx) | PASS\n",
           name, opt.out.size(), nz, max_abs, ref.med_ms, opt.med_ms, ref.med_ms / std::max(opt.med_ms, 1e-9));
}

static void check_rms(const char * name, int64_t ne00, int64_t ne01, int64_t ne02, int nth) {
    const size_t mem_sz = (size_t) (ne00 * ne01 * ne02 * 12 + 32 * 1024 * 1024);
    struct ggml_init_params ip = { mem_sz, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne00, ne01, ne02);
    ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne00);
    ggml_tensor * rn = ggml_rms_norm(ctx, x, 1e-6f);
    ggml_tensor * dst = ggml_mul(ctx, rn, w);

    uint32_t rng = 0xCAFEBABEu ^ (uint32_t) (ne00 + ne01 * 17 + ne02 * 31);
    float * xp = (float *) x->data;
    float * wp = (float *) w->data;
    for (int64_t i = 0; i < ggml_nelements(x); ++i) xp[i] = next_rng(rng) * 2.0f;
    for (int64_t i = 0; i < ne00; ++i) wp[i] = 0.8f + 0.4f * next_rng(rng);

    ggml_threadpool_params tpp = ggml_threadpool_params_default(nth);
    tpp.poll = 100;
    ggml_threadpool_t tp = ggml_threadpool_new(&tpp);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);
    struct ggml_cplan plan = ggml_graph_plan(gf, nth, tp);
    std::vector<uint8_t> work(plan.work_size + 64);
    plan.work_data = work.data();

    for (int it = 0; it < 5; ++it) ggml_graph_compute(gf, &plan);
    int reps = (ne01 * ne02 < 200) ? 51 : 9;
    std::vector<double> ts;
    for (int it = 0; it < reps; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        ggml_graph_compute(gf, &plan);
        ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(ts.begin(), ts.end());

    const float * out = (const float *) dst->data;
    double max_err = 0.0;
    int64_t n_rows = ne01 * ne02, nz = 0;
    for (int64_t r = 0; r < n_rows; r += std::max<int64_t>(1, n_rows / 64)) {
        double ss = 0.0;
        for (int64_t i = 0; i < ne00; ++i) ss += (double) xp[r * ne00 + i] * (double) xp[r * ne00 + i];
        float sc = 1.0f / sqrtf((float) (ss / (double) ne00) + 1e-6f);
        for (int64_t i = 0; i < ne00; ++i) {
            float ref = xp[r * ne00 + i] * sc * wp[i];
            float got = out[r * ne00 + i];
            if (!std::isfinite(got)) { fprintf(stderr, "FAIL RMS %s: non-finite\n", name); std::exit(1); }
            if (std::fabs(got) > 1e-6f) nz++;
            max_err = std::max(max_err, std::fabs((double) got - (double) ref));
        }
    }
    if (nz == 0 || max_err > 1e-5) {
        fprintf(stderr, "FAIL RMS %s: nz=%lld max_err=%.3e\n", name, (long long) nz, max_err);
        std::exit(1);
    }
    printf("RMS_NORM          %-22s | [%4lld,%4lld,%4lld] | med=%7.4f ms | nz=%6lld max_err=%.2e | PASS\n",
           name, (long long) ne00, (long long) ne01, (long long) ne02, ts[reps / 2], (long long) nz, max_err);

    ggml_threadpool_free(tp);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    const int nth = (argc > 1) ? std::max(1, atoi(argv[1])) : 15;
    printf("=== SR950 Hyper v15.2 + v15.3 Silicon Correctness + Microbenchmark Suite (nth=%d, poll=100) ===\n", nth);
    ggml_cpu_init();

    // 1. v15.2 LIGHTNING_INDEXER K-outer L2-tiled prefill (verified vs FP64 reference)
    check_lightning_indexer_case("short_kv_tail_f16",     128, 16,  97,  333, GGML_TYPE_F16, true,  nth);
    check_lightning_indexer_case("decode_small_f16",      128, 16,   5, 4096, GGML_TYPE_F16, true,  nth);
    check_lightning_indexer_case("long_kv_prefill_f16",   128, 16, 257, 4109, GGML_TYPE_F16, true,  nth);
    check_lightning_indexer_case("long_kv_noncausal_f32", 128, 16, 131, 4103, GGML_TYPE_F32, false, nth);

    // 2. v15.3 FLASH_ATTN_EXT 16-head AVX-512 two_seg_idx prefill (H16=0 vs H16=1) + two_seg decode sanity
    check_fa_pair("two_seg_idx(N=256)",  run_in_fork("GGML_CPU_FA_GQA_H16", "0", [&]() { return run_two_seg_idx(256, nth); }),
                                         run_in_fork("GGML_CPU_FA_GQA_H16", "1", [&]() { return run_two_seg_idx(256, nth); }));
    check_fa_pair("two_seg_idx(N=1024)", run_in_fork("GGML_CPU_FA_GQA_H16", "0", [&]() { return run_two_seg_idx(1024, nth); }),
                                         run_in_fork("GGML_CPU_FA_GQA_H16", "1", [&]() { return run_two_seg_idx(1024, nth); }));
    check_fa_pair("two_seg_dec(B=1)",    run_in_fork("GGML_CPU_FA_GQA_H16", "0", [&]() { return run_two_seg_dec(1, nth); }),
                                         run_in_fork("GGML_CPU_FA_GQA_H16", "1", [&]() { return run_two_seg_dec(1, nth); }));
    check_fa_pair("two_seg_dec(B=5)",    run_in_fork("GGML_CPU_FA_GQA_H16", "0", [&]() { return run_two_seg_dec(5, nth); }),
                                         run_in_fork("GGML_CPU_FA_GQA_H16", "1", [&]() { return run_two_seg_dec(5, nth); }));

    // 3. v15.3 RMS_NORM flat contiguous + 4x AVX-512 + K-split (verified vs FP64 reference)
    check_rms("dec_5120x1",    5120,    1,    1, nth);
    check_rms("dec_5120x5",    5120,    5,    1, nth);
    check_rms("dec_qnorm",      512,   16,    5, nth);
    check_rms("pre_qnorm",      512,   16, 1024, nth);
    check_rms("pre_5120x1024", 5120, 1024,    1, nth);

    printf("\nOVERALL: ALL_PASS\n");
    return 0;
}
