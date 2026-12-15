// Bit-exactness regression check for SR950 Hyper v14.5+ L1-prepacked
// zero-spill MXFP4_x16 and Q8_0_x16 multi-column kernels (NR = 1..12).
//
// Calls ggml_cpu_init() to initialize GGML's FP16 lookup tables, then compares
// ggml_gemm_ptrs_{mxfp4,q8_0}_x16_q8_0 against single-column
// ggml_gemv_{mxfp4,q8_0}_x16_q8_0 across 6 shapes x 12 column counts x 2
// formats (144 cases), asserting nonzero outputs and max_diff == 0.0f.
//
// Build and run against a patched llama.cpp build directory (BUILD_DIR):
//   g++ -O3 -std=c++17 tools/test_hyper_v145_x16.cpp \
//     -L"$BUILD_DIR/bin" -Wl,-rpath,"$BUILD_DIR/bin" -lggml-cpu -lggml-base \
//     -o /tmp/test_hyper_v145_x16 && /tmp/test_hyper_v145_x16

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
void ggml_cpu_init(void);
void ggml_gemv_mxfp4_x16_q8_0(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void ggml_gemv_q8_0_x16_q8_0 (int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void ggml_gemm_ptrs_mxfp4_x16_q8_0(int n, int nr, float * const * outs, const void * const * ys, const void * vx, int nc, const int32_t * const * ybias, const float * const * yds);
void ggml_gemm_ptrs_q8_0_x16_q8_0 (int n, int nr, float * const * outs, const void * const * ys, const void * vx, int nc, const int32_t * const * ybias, const float * const * yds);
void ggml_x16_q8_0_col_prep_bias(const void * y, int nb, int32_t mult, int32_t * ybias, float * yd);
}

struct block_mxfp4_x16 { uint8_t e[16]; uint8_t qs[256]; };
struct block_q8_0_x16  { uint16_t d[16]; uint8_t qs[512]; };
struct block_q8_0      { uint16_t d; int8_t qs[32]; };

static uint32_t g_rng = 0x12345678u;
static uint32_t xrnd() { g_rng = g_rng * 1664525u + 1013904223u; return g_rng; }

static int run_mxfp4(int k, int nc, size_t & total_vals, size_t & nonzero_vals, float & max_abs) {
    const int nb = k / 32;
    std::vector<block_mxfp4_x16> w((size_t)(nc / 16) * nb);
    for (auto & b : w) {
        for (int i = 0; i < 16; i++) b.e[i] = (i == 0) ? (xrnd() & 3) : (115 + (xrnd() & 31));
        for (int i = 0; i < 256; i++) b.qs[i] = (uint8_t)(xrnd() & 255);
    }
    int fails = 0;
    for (int nr = 1; nr <= 12; nr++) {
        std::vector<std::vector<block_q8_0>> ys(nr, std::vector<block_q8_0>(nb));
        std::vector<std::vector<int32_t>> yb(nr, std::vector<int32_t>(nb));
        std::vector<std::vector<float>> yd(nr, std::vector<float>(nb));
        std::vector<const void *> yp(nr);
        std::vector<const int32_t *> ybp(nr);
        std::vector<const float *> ydp(nr);
        for (int j = 0; j < nr; j++) {
            for (int b = 0; b < nb; b++) {
                ys[j][b].d = 0x3800 + (xrnd() & 0x3ff);
                for (int i = 0; i < 32; i++) ys[j][b].qs[i] = (int8_t)((int)(xrnd() % 251) - 125);
            }
            ggml_x16_q8_0_col_prep_bias(ys[j].data(), nb, 12, yb[j].data(), yd[j].data());
            yp[j] = ys[j].data(); ybp[j] = yb[j].data(); ydp[j] = yd[j].data();
        }
        std::vector<std::vector<float>> ref(nr, std::vector<float>(nc)), got(nr, std::vector<float>(nc));
        std::vector<float *> gp(nr);
        for (int j = 0; j < nr; j++) {
            ggml_gemv_mxfp4_x16_q8_0(k, ref[j].data(), 0, w.data(), ys[j].data(), 1, nc);
            gp[j] = got[j].data();
        }
        ggml_gemm_ptrs_mxfp4_x16_q8_0(k, nr, gp.data(), yp.data(), w.data(), nc, ybp.data(), ydp.data());
        float md = 0.0f, case_max_abs = 0.0f;
        size_t case_nz = 0;
        for (int j = 0; j < nr; j++) {
            for (int i = 0; i < nc; i++) {
                const float a = fabsf(ref[j][i]);
                case_max_abs = std::max(case_max_abs, a);
                max_abs = std::max(max_abs, a);
                if (a > 0.0f) { case_nz++; nonzero_vals++; }
                total_vals++;
                md = std::max(md, fabsf(ref[j][i] - got[j][i]));
            }
        }
        if (case_max_abs <= 1e-3f || case_nz == 0) {
            printf("FAIL mxfp4 k=%d nc=%d nr=%d zero/degenerate reference (max_abs=%.3e nz=%zu)\n", k, nc, nr, case_max_abs, case_nz);
            fails++;
        }
        if (md != 0.0f) { printf("FAIL mxfp4 k=%d nc=%d nr=%d max_diff=%.3e\n", k, nc, nr, md); fails++; }
    }
    return fails;
}

static int run_q8_0(int k, int nc, size_t & total_vals, size_t & nonzero_vals, float & max_abs) {
    const int nb = k / 32;
    std::vector<block_q8_0_x16> w((size_t)(nc / 16) * nb);
    for (auto & b : w) {
        for (int i = 0; i < 16; i++) b.d[i] = 0x3800 + (xrnd() & 0x3ff);
        for (int i = 0; i < 512; i++) b.qs[i] = (uint8_t)(xrnd() & 255);
    }
    int fails = 0;
    for (int nr = 1; nr <= 12; nr++) {
        std::vector<std::vector<block_q8_0>> ys(nr, std::vector<block_q8_0>(nb));
        std::vector<std::vector<int32_t>> yb(nr, std::vector<int32_t>(nb));
        std::vector<std::vector<float>> yd(nr, std::vector<float>(nb));
        std::vector<const void *> yp(nr);
        std::vector<const int32_t *> ybp(nr);
        std::vector<const float *> ydp(nr);
        for (int j = 0; j < nr; j++) {
            for (int b = 0; b < nb; b++) {
                ys[j][b].d = 0x3800 + (xrnd() & 0x3ff);
                for (int i = 0; i < 32; i++) ys[j][b].qs[i] = (int8_t)((int)(xrnd() % 251) - 125);
            }
            ggml_x16_q8_0_col_prep_bias(ys[j].data(), nb, 128, yb[j].data(), yd[j].data());
            yp[j] = ys[j].data(); ybp[j] = yb[j].data(); ydp[j] = yd[j].data();
        }
        std::vector<std::vector<float>> ref(nr, std::vector<float>(nc)), got(nr, std::vector<float>(nc));
        std::vector<float *> gp(nr);
        for (int j = 0; j < nr; j++) {
            ggml_gemv_q8_0_x16_q8_0(k, ref[j].data(), 0, w.data(), ys[j].data(), 1, nc);
            gp[j] = got[j].data();
        }
        ggml_gemm_ptrs_q8_0_x16_q8_0(k, nr, gp.data(), yp.data(), w.data(), nc, ybp.data(), ydp.data());
        float md = 0.0f, case_max_abs = 0.0f;
        size_t case_nz = 0;
        for (int j = 0; j < nr; j++) {
            for (int i = 0; i < nc; i++) {
                const float a = fabsf(ref[j][i]);
                case_max_abs = std::max(case_max_abs, a);
                max_abs = std::max(max_abs, a);
                if (a > 0.0f) { case_nz++; nonzero_vals++; }
                total_vals++;
                md = std::max(md, fabsf(ref[j][i] - got[j][i]));
            }
        }
        if (case_max_abs <= 1e-3f || case_nz == 0) {
            printf("FAIL q8_0 k=%d nc=%d nr=%d zero/degenerate reference (max_abs=%.3e nz=%zu)\n", k, nc, nr, case_max_abs, case_nz);
            fails++;
        }
        if (md != 0.0f) { printf("FAIL q8_0 k=%d nc=%d nr=%d max_diff=%.3e\n", k, nc, nr, md); fails++; }
    }
    return fails;
}

int main() {
    ggml_cpu_init();
    int fails = 0;
    size_t total_vals = 0, nonzero_vals = 0;
    float max_abs = 0.0f;
    const int cases[][2] = { {384, 32}, {384, 80}, {384, 128}, {5120, 64}, {5120, 112}, {9216, 128} };
    for (auto & c : cases) {
        fails += run_mxfp4(c[0], c[1], total_vals, nonzero_vals, max_abs);
        fails += run_q8_0 (c[0], c[1], total_vals, nonzero_vals, max_abs);
    }
    if (fails == 0) {
        printf("PASS: ALL 144 MXFP4_x16 + Q8_0_x16 unit tests bit-exact (nonzero=%zu/%zu, max_abs=%.3f, max_diff=0.000e+00)!\n",
               nonzero_vals, total_vals, max_abs);
    }
    return fails ? 1 : 0;
}
