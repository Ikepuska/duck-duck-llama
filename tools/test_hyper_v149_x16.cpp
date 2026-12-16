// SR950 Hyper v14.9 — Bit-Exact Numerical Test + 15-Core NUMA-0 Silicon A/B Microbench
// Verifies NR = 1..16 across ptrs, dual, and prepk for MXFP4_x16 and Q8_0_x16 (with ggml_cpu_init() + nonzero asserts).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>
#include <chrono>
#include <sched.h>

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"
#include "repack.h"

static void pack_q8_0_x16(const block_q8_0 * in, int nb, block_q8_0_x16 * out) {
    for (int b = 0; b < nb; b++) {
        block_q8_0_x16 & o = out[b];
        for (int r = 0; r < 16; r++) {
            const block_q8_0 & x = in[(size_t) r * nb + b];
            o.d[r] = x.d;
            for (int i0 = 0; i0 < 8; i0++)
                for (int t = 0; t < 4; t++)
                    o.qs[(i0 * 16 + r) * 4 + t] = (uint8_t) ((int) x.qs[4 * i0 + t] + 128);
        }
    }
}

static void build_prepk(int nb, int nr, const block_q8_0 * const * y, int32_t mult, bool mxfp4_order,
                        std::vector<int32_t> & ypk, std::vector<int32_t> & yb_pk, std::vector<float> & yd_pk) {
    ypk.assign((size_t) nb * 8 * nr, 0);
    yb_pk.assign((size_t) nb * nr, 0);
    yd_pk.assign((size_t) nb * nr, 0.0f);
    std::vector<int32_t> tmp_b(nb);
    std::vector<float>   tmp_d(nb);
    for (int j = 0; j < nr; j++) {
        ggml_x16_q8_0_col_prep_bias(y[j], nb, mult, tmp_b.data(), tmp_d.data());
        for (int b = 0; b < nb; b++) {
            int32_t * py = ypk.data() + (size_t) b * 8 * nr;
            const int32_t * q32 = (const int32_t *) y[j][b].qs;
            if (mxfp4_order) {
                for (int i0 = 0; i0 < 4; i0++) {
                    py[(2 * i0)     * nr + j] = q32[i0];
                    py[(2 * i0 + 1) * nr + j] = q32[4 + i0];
                }
            } else {
                for (int i0 = 0; i0 < 8; i0++) py[i0 * nr + j] = q32[i0];
            }
            yb_pk[(size_t) b * nr + j] = tmp_b[b];
            yd_pk[(size_t) b * nr + j] = tmp_d[b];
        }
    }
}

static void pin_core(int core) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core, &set);
    sched_setaffinity(0, sizeof(set), &set);
}

int main() {
    ggml_cpu_init();
    std::mt19937 rng(20261215);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    // 1. Exhaustive bit-exact numerical tests across NR = 1..16 (and nc = 64, 128, 288)
    const int K = 576; // 18 blocks of 32 (matches DSV4.1 ffn_down_exps K)
    const int nb = K / 32;
    const int nc_cases[] = { 64, 128, 288 };
    int64_t total_vals = 0, nz_vals = 0, mismatches = 0;
    float max_abs = 0.0f;

    std::vector<float> act_f(16 * K);
    for (float & v : act_f) v = dist(rng);
    auto q_q8_0  = ggml_get_type_traits(GGML_TYPE_Q8_0)->from_float_ref;
    auto q_mxfp4 = ggml_get_type_traits(GGML_TYPE_MXFP4)->from_float_ref;
    std::vector<block_q8_0> y_all(16 * nb);
    for (int j = 0; j < 16; j++) q_q8_0(act_f.data() + j * K, y_all.data() + j * nb, K);

    for (int nc : nc_cases) {
        const int ng = nc / 16;
        std::vector<float> wf0(nc * K), wf1(nc * K);
        for (float & v : wf0) v = dist(rng);
        for (float & v : wf1) v = dist(rng);

        // Pack MXFP4_x16
        std::vector<block_mxfp4> w0_m(nc * nb), w1_m(nc * nb);
        for (int r = 0; r < nc; r++) {
            q_mxfp4(wf0.data() + r * K, w0_m.data() + r * nb, K);
            q_mxfp4(wf1.data() + r * K, w1_m.data() + r * nb, K);
        }
        std::vector<block_mxfp4_x16> w0_mx(ng * nb), w1_mx(ng * nb);
        for (int g = 0; g < ng; g++) {
            ggml_x16_pack_mxfp4(w0_m.data() + g * 16 * nb, nb, w0_mx.data() + g * nb);
            ggml_x16_pack_mxfp4(w1_m.data() + g * 16 * nb, nb, w1_mx.data() + g * nb);
        }

        // Pack Q8_0_x16
        std::vector<block_q8_0> w0_q(nc * nb), w1_q(nc * nb);
        for (int r = 0; r < nc; r++) {
            q_q8_0(wf0.data() + r * K, w0_q.data() + r * nb, K);
            q_q8_0(wf1.data() + r * K, w1_q.data() + r * nb, K);
        }
        std::vector<block_q8_0_x16> w0_qx(ng * nb), w1_qx(ng * nb);
        for (int g = 0; g < ng; g++) {
            pack_q8_0_x16(w0_q.data() + g * 16 * nb, nb, w0_qx.data() + g * nb);
            pack_q8_0_x16(w1_q.data() + g * 16 * nb, nb, w1_qx.data() + g * nb);
        }

        // Reference via gemv (nr=1)
        std::vector<float> ref_m0(16 * nc), ref_m1(16 * nc), ref_q0(16 * nc), ref_q1(16 * nc);
        for (int j = 0; j < 16; j++) {
            ggml_gemv_mxfp4_x16_q8_0(K, ref_m0.data() + j * nc, 0, w0_mx.data(), y_all.data() + j * nb, 1, nc);
            ggml_gemv_mxfp4_x16_q8_0(K, ref_m1.data() + j * nc, 0, w1_mx.data(), y_all.data() + j * nb, 1, nc);
            ggml_gemv_q8_0_x16_q8_0 (K, ref_q0.data() + j * nc, 0, w0_qx.data(), y_all.data() + j * nb, 1, nc);
            ggml_gemv_q8_0_x16_q8_0 (K, ref_q1.data() + j * nc, 0, w1_qx.data(), y_all.data() + j * nb, 1, nc);
        }

        auto check_exact = [&](const char * tag, int nr, const std::vector<float> & got, const std::vector<float> & ref) {
            for (int j = 0; j < nr; j++) {
                for (int r = 0; r < nc; r++) {
                    float a = got[j * nc + r], b = ref[j * nc + r];
                    total_vals++;
                    if (std::fabs(b) > 1e-6f) nz_vals++;
                    max_abs = std::max(max_abs, std::fabs(b));
                    uint32_t ua, ub;
                    std::memcpy(&ua, &a, 4);
                    std::memcpy(&ub, &b, 4);
                    if (ua != ub) {
                        if (mismatches < 5)
                            std::printf("MISMATCH %s nr=%d nc=%d j=%d r=%d: got=%.8g ref=%.8g (diff=%.3e)\n",
                                        tag, nr, nc, j, r, a, b, std::fabs(a - b));
                        mismatches++;
                    }
                }
            }
        };

        for (int nr = 1; nr <= 16; nr++) {
            const void * ys[16];
            const block_q8_0 * ybp_arr[16];
            std::vector<float> out0(nr * nc, -999.0f), out1(nr * nc, -999.0f);
            float * o0[16], * o1[16];
            for (int j = 0; j < nr; j++) {
                ys[j] = y_all.data() + j * nb;
                ybp_arr[j] = y_all.data() + j * nb;
                o0[j] = out0.data() + j * nc;
                o1[j] = out1.data() + j * nc;
            }
            // MXFP4 ptrs
            ggml_gemm_ptrs_mxfp4_x16_q8_0(K, nr, o0, ys, w0_mx.data(), nc, nullptr, nullptr);
            check_exact("mxfp4_ptrs", nr, out0, ref_m0);
            // MXFP4 dual
            std::fill(out0.begin(), out0.end(), -999.0f); std::fill(out1.begin(), out1.end(), -999.0f);
            ggml_gemm_dual_mxfp4_x16_q8_0(K, nr, o0, o1, ys, w0_mx.data(), w1_mx.data(), nc, nullptr, nullptr);
            check_exact("mxfp4_dual_g", nr, out0, ref_m0);
            check_exact("mxfp4_dual_u", nr, out1, ref_m1);
            // MXFP4 prepk
            std::vector<int32_t> ypk, ybp; std::vector<float> ydp;
            build_prepk(nb, nr, ybp_arr, 12, true, ypk, ybp, ydp);
            ggml_x16_q8_0_prepk_slice sl{ ypk.data(), ybp.data(), ydp.data() };
            std::fill(out0.begin(), out0.end(), -999.0f);
            ggml_gemm_prepk_mxfp4_x16_q8_0(K, nr, o0, &sl, w0_mx.data(), nc);
            check_exact("mxfp4_prepk", nr, out0, ref_m0);

            // Q8_0 ptrs
            std::fill(out0.begin(), out0.end(), -999.0f);
            ggml_gemm_ptrs_q8_0_x16_q8_0(K, nr, o0, ys, w0_qx.data(), nc, nullptr, nullptr);
            check_exact("q8_0_ptrs", nr, out0, ref_q0);
            // Q8_0 dual
            std::fill(out0.begin(), out0.end(), -999.0f); std::fill(out1.begin(), out1.end(), -999.0f);
            ggml_gemm_dual_q8_0_x16_q8_0(K, nr, o0, o1, ys, w0_qx.data(), w1_qx.data(), nc, nullptr, nullptr);
            check_exact("q8_0_dual_g", nr, out0, ref_q0);
            check_exact("q8_0_dual_u", nr, out1, ref_q1);
            // Q8_0 prepk
            build_prepk(nb, nr, ybp_arr, 128, false, ypk, ybp, ydp);
            sl = { ypk.data(), ybp.data(), ydp.data() };
            std::fill(out0.begin(), out0.end(), -999.0f);
            ggml_gemm_prepk_q8_0_x16_q8_0(K, nr, o0, &sl, w0_qx.data(), nc);
            check_exact("q8_0_prepk", nr, out0, ref_q0);
        }
    }

    std::printf("[NUMERICAL] total=%lld nonzero=%lld max_abs=%.3f bitwise_mismatches=%lld\n",
                (long long) total_vals, (long long) nz_vals, max_abs, (long long) mismatches);
    if (nz_vals < (total_vals * 99) / 100 || max_abs < 1.0f || mismatches != 0) {
        std::printf("FAILED NUMERICAL CHECK!\n");
        return 1;
    }

    // 2. 15-Core NUMA-0 Silicon A/B Microbenchmark (DSV4.1 MXFP4 Dual Gate+Up, MXFP4 Down, Q8_0 Dense Prepk)
    constexpr int NTH = 15;
    std::printf("\n=== 15-CORE NUMA-0 SILICON A/B (NR=12 vs NR=13..16, and N_tok=14,16,24,32 wmax=12 vs wmax=16) ===\n");

    auto bench_mxfp4_dual = [&](const char * label, int BK, int nc, int n_exps, int nr, int iters) -> double {
        const int bnb = BK / 32;
        const int ng = nc / 16;
        std::vector<block_mxfp4_x16> gw((size_t) n_exps * ng * bnb), uw((size_t) n_exps * ng * bnb);
        std::memset(gw.data(), 0x55, gw.size() * sizeof(block_mxfp4_x16));
        std::memset(uw.data(), 0x33, uw.size() * sizeof(block_mxfp4_x16));
        std::vector<block_q8_0> y(nr * bnb);
        std::memset(y.data(), 0x11, y.size() * sizeof(block_q8_0));
        std::vector<int32_t> yb(nr * bnb, 1); std::vector<float> yd(nr * bnb, 0.01f);
        const void * ys[16]; const int32_t * ybp[16]; const float * ydp[16];
        for (int j = 0; j < nr; j++) { ys[j] = y.data() + j * bnb; ybp[j] = yb.data() + j * bnb; ydp[j] = yd.data() + j * bnb; }
        std::vector<float> go(NTH * 16 * nc), uo(NTH * 16 * nc);
        auto run_once = [&]() {
            std::vector<std::thread> ts;
            for (int t = 0; t < NTH; t++) {
                ts.emplace_back([&, t]() {
                    pin_core(t);
                    float * gp[16], * up[16];
                    for (int j = 0; j < nr; j++) { gp[j] = go.data() + (t * 16 + j) * nc; up[j] = uo.data() + (t * 16 + j) * nc; }
                    for (int e = t; e < n_exps; e += NTH) {
                        ggml_gemm_dual_mxfp4_x16_q8_0(BK, nr, gp, up, ys,
                            gw.data() + (size_t) e * ng * bnb, uw.data() + (size_t) e * ng * bnb, nc, ybp, ydp);
                    }
                });
            }
            for (auto & th : ts) th.join();
        };
        run_once(); // warmup
        std::vector<double> gops;
        for (int it = 0; it < iters; it++) {
            auto t0 = std::chrono::steady_clock::now();
            run_once();
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double ops = 2.0 * 2.0 * (double) n_exps * nc * BK * nr;
            gops.push_back(ops / sec / 1e9);
        }
        std::sort(gops.begin(), gops.end());
        double med = gops[gops.size() / 2];
        std::printf("  %-26s NR=%2d -> %7.1f GOPS (med of %d)\n", label, nr, med, iters);
        return med;
    };

    auto bench_mxfp4_down = [&](const char * label, int BK, int nc, int n_exps, int nr, int iters) -> double {
        const int bnb = BK / 32;
        const int ng = nc / 16;
        std::vector<block_mxfp4_x16> w((size_t) n_exps * ng * bnb);
        std::memset(w.data(), 0x55, w.size() * sizeof(block_mxfp4_x16));
        std::vector<block_q8_0> y(nr * bnb);
        std::memset(y.data(), 0x11, y.size() * sizeof(block_q8_0));
        std::vector<int32_t> yb(nr * bnb, 1); std::vector<float> yd(nr * bnb, 0.01f);
        const void * ys[16]; const int32_t * ybp[16]; const float * ydp[16];
        for (int j = 0; j < nr; j++) { ys[j] = y.data() + j * bnb; ybp[j] = yb.data() + j * bnb; ydp[j] = yd.data() + j * bnb; }
        std::vector<float> out(NTH * 16 * nc);
        auto run_once = [&]() {
            std::vector<std::thread> ts;
            for (int t = 0; t < NTH; t++) {
                ts.emplace_back([&, t]() {
                    pin_core(t);
                    float * op[16];
                    for (int j = 0; j < nr; j++) op[j] = out.data() + (t * 16 + j) * nc;
                    for (int e = t; e < n_exps; e += NTH) {
                        ggml_gemm_ptrs_mxfp4_x16_q8_0(BK, nr, op, ys, w.data() + (size_t) e * ng * bnb, nc, ybp, ydp);
                    }
                });
            }
            for (auto & th : ts) th.join();
        };
        run_once();
        std::vector<double> gops;
        for (int it = 0; it < iters; it++) {
            auto t0 = std::chrono::steady_clock::now();
            run_once();
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double ops = 2.0 * (double) n_exps * nc * BK * nr;
            gops.push_back(ops / sec / 1e9);
        }
        std::sort(gops.begin(), gops.end());
        double med = gops[gops.size() / 2];
        std::printf("  %-26s NR=%2d -> %7.1f GOPS (med of %d)\n", label, nr, med, iters);
        return med;
    };

    auto bench_q8_prepk = [&](const char * label, int BK, int nc, int n_chunks, int nr, int iters) -> double {
        const int bnb = BK / 32;
        const int ng = nc / 16;
        std::vector<block_q8_0_x16> w((size_t) n_chunks * ng * bnb);
        std::memset(w.data(), 0x55, w.size() * sizeof(block_q8_0_x16));
        std::vector<int32_t> ypk(bnb * 8 * nr, 0x01010101), ybp(bnb * nr, 1);
        std::vector<float> ydp(bnb * nr, 0.01f);
        ggml_x16_q8_0_prepk_slice sl{ ypk.data(), ybp.data(), ydp.data() };
        std::vector<float> out(NTH * 16 * nc);
        auto run_once = [&]() {
            std::vector<std::thread> ts;
            for (int t = 0; t < NTH; t++) {
                ts.emplace_back([&, t]() {
                    pin_core(t);
                    float * op[16];
                    for (int j = 0; j < nr; j++) op[j] = out.data() + (t * 16 + j) * nc;
                    for (int c = t; c < n_chunks; c += NTH) {
                        ggml_gemm_prepk_q8_0_x16_q8_0(BK, nr, op, &sl, w.data() + (size_t) c * ng * bnb, nc);
                    }
                });
            }
            for (auto & th : ts) th.join();
        };
        run_once();
        std::vector<double> gops;
        for (int it = 0; it < iters; it++) {
            auto t0 = std::chrono::steady_clock::now();
            run_once();
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double ops = 2.0 * (double) n_chunks * nc * BK * nr;
            gops.push_back(ops / sec / 1e9);
        }
        std::sort(gops.begin(), gops.end());
        double med = gops[gops.size() / 2];
        std::printf("  %-26s NR=%2d -> %7.1f GOPS (med of %d)\n", label, nr, med, iters);
        return med;
    };

    for (int nr : { 8, 10, 12, 13, 14, 15, 16 }) bench_mxfp4_dual("DSV41-MXFP4-Dual(5120,288)", 5120, 288, 90, nr, 5);
    std::printf("\n");
    for (int nr : { 8, 10, 12, 13, 14, 15, 16 }) bench_mxfp4_down("DSV41-MXFP4-Down(576,512)",  576,  512, 240, nr, 5);
    std::printf("\n");
    for (int nr : { 8, 10, 12, 13, 14, 15, 16 }) bench_q8_prepk  ("Q8_0-Prepk(5120,256)",      5120, 256, 60, nr, 5);

    return 0;
}
