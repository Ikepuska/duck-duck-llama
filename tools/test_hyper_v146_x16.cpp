// Bit-exactness regression check for SR950 Hyper v14.6 zero-spill AVX-512 VNNI
// x16 kernels across ALL FIVE formats: MXFP4, Q8_0, Q4_K, Q5_K, Q6_K (NR=1..12).
//
// Calls ggml_cpu_init() to initialize GGML's FP16 lookup tables, then asserts
// nonzero reference outputs (max_abs > 1e-3f) and bit-exactness (max_diff == 0.0f)
// across both small-nc (unpacked) and large-nc (L1-prepacked) execution paths.
//
// Build and run against a patched llama.cpp build directory (BUILD_DIR):
//   g++ -O3 -std=c++17 tools/test_hyper_v146_x16.cpp \
//     -L"$BUILD_DIR/bin" -Wl,-rpath,"$BUILD_DIR/bin" -lggml-cpu -lggml-base \
//     -o /tmp/test_hyper_v146_x16 && /tmp/test_hyper_v146_x16

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

extern "C" {
void ggml_cpu_init(void);
void ggml_gemv_mxfp4_x16_q8_0(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void ggml_gemv_q8_0_x16_q8_0 (int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void ggml_gemv_q4_K_x16_q8_K (int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void ggml_gemv_q5_K_x16_q8_K (int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void ggml_gemv_q6_K_x16_q8_K (int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void ggml_gemm_ptrs_mxfp4_x16_q8_0(int n, int nr, float * const * outs, const void * const * ys, const void * vx, int nc, const int32_t * const * ybias, const float * const * yds);
void ggml_gemm_ptrs_q8_0_x16_q8_0 (int n, int nr, float * const * outs, const void * const * ys, const void * vx, int nc, const int32_t * const * ybias, const float * const * yds);
void ggml_gemm_ptrs_q4_K_x16_q8_K (int n, int nr, float * const * outs, const void * const * ys, const void * vx, int nc, const int32_t * const * ybias, const float * const * yds);
void ggml_gemm_ptrs_q5_K_x16_q8_K (int n, int nr, float * const * outs, const void * const * ys, const void * vx, int nc, const int32_t * const * ybias, const float * const * yds);
void ggml_gemm_ptrs_q6_K_x16_q8_K (int n, int nr, float * const * outs, const void * const * ys, const void * vx, int nc, const int32_t * const * ybias, const float * const * yds);
}

struct block_mxfp4_x16 { uint8_t e[16]; uint8_t qs[256]; };
struct block_q8_0_x16  { uint16_t d[16]; uint8_t qs[512]; };
struct block_q8_0      { uint16_t d; int8_t qs[32]; };
struct block_q4_K_x16  { uint16_t d[16]; uint16_t dmin[16]; uint8_t scales[8][16]; uint8_t mins[8][16]; uint8_t qs[2048]; };
struct block_q5_K_x16  { uint16_t d[16]; uint16_t dmin[16]; uint8_t scales[8][16]; uint8_t mins[8][16]; uint8_t qsh[2560]; };
struct block_q6_K_x16  { uint16_t d[16]; int8_t scales[16][16]; uint8_t q[3072]; };
struct block_q8_K      { float d; int8_t qs[256]; int16_t bsums[16]; };

static uint32_t g_rng = 0xCAFEBABEu;
static uint32_t xrnd() { g_rng = g_rng * 1664525u + 1013904223u; return g_rng; }

template <typename B, typename Y, typename GemvFn, typename GemmFn>
static int test_format(const char * name, int blck, const int (*cases)[2], int n_cases, GemvFn gemv, GemmFn gemm) {
    int fails = 0;
    size_t total_vals = 0, nz_vals = 0;
    float max_abs = 0.0f;
    for (int ci = 0; ci < n_cases; ci++) {
        const int k = cases[ci][0], nc = cases[ci][1], nb = k / blck;
        std::vector<B> w((size_t)(nc / 16) * nb);
        uint8_t * raw = (uint8_t *) w.data();
        for (size_t i = 0; i < w.size() * sizeof(B); i++) raw[i] = (uint8_t)(xrnd() & 255);
        for (auto & b : w) {
            if constexpr (std::is_same_v<B, block_mxfp4_x16>) {
                for (int i = 0; i < 16; i++) b.e[i] = (i == 0) ? (uint8_t)(xrnd() & 3) : (uint8_t)(115 + (xrnd() & 31));
            } else {
                for (int i = 0; i < 16; i++) b.d[i] = 0x3800 + (xrnd() & 0x3ff);
            }
            if constexpr (std::is_same_v<B, block_q4_K_x16> || std::is_same_v<B, block_q5_K_x16>) {
                for (int i = 0; i < 16; i++) b.dmin[i] = 0x3800 + (xrnd() & 0x3ff);
                for (int s = 0; s < 8; s++) for (int i = 0; i < 16; i++) { b.scales[s][i] &= 63; b.mins[s][i] &= 63; }
            }
        }
        for (int nr = 1; nr <= 12; nr++) {
            std::vector<std::vector<Y>> ys(nr, std::vector<Y>(nb));
            std::vector<const void *> yp(nr);
            for (int j = 0; j < nr; j++) {
                for (auto & b : ys[j]) {
                    if constexpr (std::is_same_v<Y, block_q8_0>) {
                        b.d = 0x3800 + (xrnd() & 0x3ff);
                        for (int i = 0; i < 32; i++) b.qs[i] = (int8_t)((int)(xrnd() % 251) - 125);
                    } else {
                        b.d = 0.01f + (float)(xrnd() & 255) * 1e-4f;
                        for (int i = 0; i < 256; i++) b.qs[i] = (int8_t)((int)(xrnd() % 255) - 127);
                        for (int s = 0; s < 16; s++) {
                            int sum = 0;
                            for (int i = 0; i < 16; i++) sum += b.qs[s * 16 + i];
                            b.bsums[s] = (int16_t) sum;
                        }
                    }
                }
                yp[j] = ys[j].data();
            }
            std::vector<std::vector<float>> ref(nr, std::vector<float>(nc)), got(nr, std::vector<float>(nc));
            std::vector<float *> gp(nr);
            for (int j = 0; j < nr; j++) {
                gemv(k, ref[j].data(), 0, w.data(), ys[j].data(), 1, nc);
                gp[j] = got[j].data();
            }
            gemm(k, nr, gp.data(), yp.data(), w.data(), nc, nullptr, nullptr);
            float md = 0.0f, case_abs = 0.0f;
            size_t case_nz = 0;
            for (int j = 0; j < nr; j++) {
                for (int i = 0; i < nc; i++) {
                    const float a = fabsf(ref[j][i]);
                    case_abs = std::max(case_abs, a);
                    max_abs  = std::max(max_abs, a);
                    if (a > 0.0f) { case_nz++; nz_vals++; }
                    total_vals++;
                    md = std::max(md, fabsf(ref[j][i] - got[j][i]));
                }
            }
            if (case_abs <= 1e-3f || case_nz == 0) {
                printf("FAIL %s k=%d nc=%d nr=%d zero/degenerate reference (max_abs=%.3e nz=%zu)\n", name, k, nc, nr, case_abs, case_nz);
                fails++;
            }
            if (md != 0.0f) {
                printf("FAIL %s k=%d nc=%d nr=%d max_diff=%.3e\n", name, k, nc, nr, md);
                fails++;
            }
        }
    }
    printf("  %-6s: %3d cases | nonzero=%6zu/%6zu | max_abs=%11.2f | fails=%d\n", name, n_cases * 12, nz_vals, total_vals, max_abs, fails);
    return fails;
}

int main() {
    ggml_cpu_init();
    const int q80_cases[][2] = { {384, 32}, {384, 80}, {2048, 64}, {5120, 64}, {5120, 144}, {9216, 128} };
    const int q8k_cases[][2] = { {256, 32}, {1024, 64}, {2048, 128}, {4096, 144} };
    int fails = 0;
    fails += test_format<block_mxfp4_x16, block_q8_0>("MXFP4", 32,  q80_cases, 6, ggml_gemv_mxfp4_x16_q8_0, ggml_gemm_ptrs_mxfp4_x16_q8_0);
    fails += test_format<block_q8_0_x16,  block_q8_0>("Q8_0",  32,  q80_cases, 6, ggml_gemv_q8_0_x16_q8_0,  ggml_gemm_ptrs_q8_0_x16_q8_0);
    fails += test_format<block_q4_K_x16,  block_q8_K>("Q4_K",  256, q8k_cases, 4, ggml_gemv_q4_K_x16_q8_K,  ggml_gemm_ptrs_q4_K_x16_q8_K);
    fails += test_format<block_q5_K_x16,  block_q8_K>("Q5_K",  256, q8k_cases, 4, ggml_gemv_q5_K_x16_q8_K,  ggml_gemm_ptrs_q5_K_x16_q8_K);
    fails += test_format<block_q6_K_x16,  block_q8_K>("Q6_K",  256, q8k_cases, 4, ggml_gemv_q6_K_x16_q8_K,  ggml_gemm_ptrs_q6_K_x16_q8_K);
    if (fails == 0) {
        printf("PASS: ALL 288 Hyper v14.6 x16 unit tests nonzero and bit-exact (max_diff = 0.000e+00)!\n");
    }
    return fails ? 1 : 0;
}
