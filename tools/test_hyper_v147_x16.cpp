// Bit-exactness regression check for SR950 Hyper v14.7 AVX-512 VNNI x16 kernels:
//   - Once-per-op dense pre-packed Q8_0 / MXFP4 kernels (ggml_gemm_prepk_{q8_0,mxfp4}_x16_q8_0)
//   - Shared-ypk fused dual gate+up GEMM across all 7 x16 formats:
//     MXFP4, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K (NR = 1..12)
//   - Kimi Q2_K / Q3_K K=7168 (nb=28 <= 32) L1-prepack path
//
// Calls ggml_cpu_init() to initialize GGML's FP16 lookup tables, then asserts
// nonzero reference outputs (nz == total && max_abs > 1e-3f) and zero bitwise
// differences (max_diff == 0.0f) against the scalar x16 GEMV reference.
//
// Build and run against a patched llama.cpp build directory (BUILD_DIR):
//   g++ -O3 -std=c++17 tools/test_hyper_v147_x16.cpp \
//     -L"$BUILD_DIR/bin" -Wl,-rpath,"$BUILD_DIR/bin" -lggml-cpu -lggml-base \
//     -o /tmp/test_hyper_v147_x16 && /tmp/test_hyper_v147_x16

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

enum ggml_type_e {
    GGML_TYPE_Q8_0  = 8,
    GGML_TYPE_Q2_K  = 10,
    GGML_TYPE_Q3_K  = 11,
    GGML_TYPE_Q4_K  = 12,
    GGML_TYPE_Q5_K  = 13,
    GGML_TYPE_Q6_K  = 14,
    GGML_TYPE_MXFP4 = 39,
};

struct ggml_x16_q8_0_prepk_slice {
    const int32_t * ypk;
    const int32_t * yb_pk;
    const float   * yd_pk;
};

extern "C" {
void ggml_cpu_init(void);
void ggml_x16_q8_0_col_prep_bias(const void * y, int nb, int32_t mult, int32_t * ybias, float * yd);

void ggml_gemv_mxfp4_x16_q8_0(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void ggml_gemv_q8_0_x16_q8_0 (int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void ggml_gemv_q2_K_x16_q8_K (int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void ggml_gemv_q3_K_x16_q8_K (int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void ggml_gemv_q4_K_x16_q8_K (int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void ggml_gemv_q5_K_x16_q8_K (int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void ggml_gemv_q6_K_x16_q8_K (int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);

void ggml_gemm_dual_mxfp4_x16_q8_0(int n, int nr, float * const * gouts, float * const * uouts, const void * const * ys, const void * gw, const void * uw, int nc, const int32_t * const * ybias, const float * const * yds);
void ggml_gemm_dual_q8_0_x16_q8_0 (int n, int nr, float * const * gouts, float * const * uouts, const void * const * ys, const void * gw, const void * uw, int nc, const int32_t * const * ybias, const float * const * yds);
void ggml_gemm_dual_q8k_x16_q8_K  (int dst_type, int n, int nr, float * const * gouts, float * const * uouts, const void * const * ys, const void * gw, const void * uw, int nc);

void ggml_gemm_prepk_q8_0_x16_q8_0 (int n, int nr, float * const * outs, const struct ggml_x16_q8_0_prepk_slice * pk, const void * vx, int nc);
void ggml_gemm_prepk_mxfp4_x16_q8_0(int n, int nr, float * const * outs, const struct ggml_x16_q8_0_prepk_slice * pk, const void * vx, int nc);
}

struct block_mxfp4_x16 { uint8_t e[16]; uint8_t qs[256]; };
struct block_q8_0_x16  { uint16_t d[16]; uint8_t qs[512]; };
struct block_q8_0      { uint16_t d; int8_t qs[32]; };
struct block_q2_K_x16  { uint16_t d[16]; uint16_t dmin[16]; uint8_t scales[16][16]; uint8_t qs[1024]; };
struct block_q3_K_x16  { uint16_t d[16]; uint8_t scales[12][16]; uint8_t hmask[512]; uint8_t qs[1024]; };
struct block_q4_K_x16  { uint16_t d[16]; uint16_t dmin[16]; uint8_t scales[8][16]; uint8_t mins[8][16]; uint8_t qs[2048]; };
struct block_q5_K_x16  { uint16_t d[16]; uint16_t dmin[16]; uint8_t scales[8][16]; uint8_t mins[8][16]; uint8_t qsh[2560]; };
struct block_q6_K_x16  { uint16_t d[16]; int8_t scales[16][16]; uint8_t q[3072]; };
struct block_q8_K      { float d; int8_t qs[256]; int16_t bsums[16]; };

static_assert(sizeof(block_q2_K_x16) == 1344, "block_q2_K_x16 size");
static_assert(sizeof(block_q3_K_x16) == 1760, "block_q3_K_x16 size");

static uint32_t g_rng = 0x9E3779B9u;
static uint32_t xrnd() { g_rng = g_rng * 1664525u + 1013904223u; return g_rng; }

template <typename B>
static void init_w(std::vector<B> & w) {
    uint8_t * raw = (uint8_t *) w.data();
    for (size_t i = 0; i < w.size() * sizeof(B); i++) raw[i] = (uint8_t) (xrnd() & 255);
    for (auto & b : w) {
        if constexpr (std::is_same_v<B, block_mxfp4_x16>) {
            for (int i = 0; i < 16; i++) b.e[i] = (uint8_t) (120 + (xrnd() & 15));
        } else {
            for (int i = 0; i < 16; i++) b.d[i] = (uint16_t) (0x3800 + (xrnd() & 0x3ff));
        }
        if constexpr (std::is_same_v<B, block_q2_K_x16> || std::is_same_v<B, block_q4_K_x16> || std::is_same_v<B, block_q5_K_x16>) {
            for (int i = 0; i < 16; i++) b.dmin[i] = (uint16_t) (0x3800 + (xrnd() & 0x3ff));
        }
        if constexpr (std::is_same_v<B, block_q4_K_x16> || std::is_same_v<B, block_q5_K_x16>) {
            for (int s = 0; s < 8; s++) for (int i = 0; i < 16; i++) { b.scales[s][i] &= 63; b.mins[s][i] &= 63; }
        }
    }
}

template <typename Y>
static void init_y(std::vector<Y> & y) {
    for (auto & b : y) {
        if constexpr (std::is_same_v<Y, block_q8_0>) {
            b.d = (uint16_t) (0x3800 + (xrnd() & 0x3ff));
            for (int i = 0; i < 32; i++) b.qs[i] = (int8_t) ((int) (xrnd() % 251) - 125);
        } else {
            b.d = 0.01f + (float) (xrnd() & 255) * 1e-4f;
            for (int i = 0; i < 256; i++) b.qs[i] = (int8_t) ((int) (xrnd() % 255) - 127);
            for (int s = 0; s < 16; s++) {
                int sum = 0;
                for (int i = 0; i < 16; i++) sum += b.qs[s * 16 + i];
                b.bsums[s] = (int16_t) sum;
            }
        }
    }
}

static void pack_q8_0_slice(int nb, int nr, const std::vector<std::vector<block_q8_0>> & ys,
                            int32_t mult, bool mxfp4_order,
                            std::vector<int32_t> & ypk, std::vector<int32_t> & yb_pk, std::vector<float> & yd_pk) {
    ypk.resize((size_t) nb * 8 * nr);
    yb_pk.resize((size_t) nb * nr);
    yd_pk.resize((size_t) nb * nr);
    std::vector<int32_t> yb_tmp(nb);
    std::vector<float>   yd_tmp(nb);
    for (int j = 0; j < nr; ++j) {
        ggml_x16_q8_0_col_prep_bias(ys[j].data(), nb, mult, yb_tmp.data(), yd_tmp.data());
        for (int b = 0; b < nb; ++b) {
            int32_t * py = ypk.data() + (size_t) b * 8 * nr;
            const int32_t * q32 = (const int32_t *) ys[j][b].qs;
            if (mxfp4_order) {
                for (int i0 = 0; i0 < 4; ++i0) {
                    py[(2 * i0)     * nr + j] = q32[i0];
                    py[(2 * i0 + 1) * nr + j] = q32[4 + i0];
                }
            } else {
                for (int i0 = 0; i0 < 8; ++i0) py[i0 * nr + j] = q32[i0];
            }
            yb_pk[(size_t) b * nr + j] = yb_tmp[b];
            yd_pk[(size_t) b * nr + j] = yd_tmp[b];
        }
    }
}

template <typename B, typename GemvFn, typename PrepkFn>
static int test_q8_0_prepk(const char * name, int k, int32_t mult, bool mxfp4_order, GemvFn gemv, PrepkFn prepk,
                           size_t & tot_all, size_t & nz_all) {
    const int nb = k / 32;
    int fails = 0;
    size_t tot = 0, nz = 0;
    float max_abs = 0.0f;
    for (int nc : {16, 32, 48, 64, 128}) {
        std::vector<B> w((size_t) (nc / 16) * nb);
        init_w(w);
        for (int nr = 1; nr <= 12; nr++) {
            std::vector<std::vector<block_q8_0>> ys(nr, std::vector<block_q8_0>(nb));
            for (int j = 0; j < nr; j++) init_y(ys[j]);
            std::vector<int32_t> ypk, yb_pk; std::vector<float> yd_pk;
            pack_q8_0_slice(nb, nr, ys, mult, mxfp4_order, ypk, yb_pk, yd_pk);
            ggml_x16_q8_0_prepk_slice sl = { ypk.data(), yb_pk.data(), yd_pk.data() };
            std::vector<std::vector<float>> ref(nr, std::vector<float>(nc)), got(nr, std::vector<float>(nc));
            std::vector<float *> gp(nr);
            for (int j = 0; j < nr; j++) {
                gemv(k, ref[j].data(), 0, w.data(), ys[j].data(), 1, nc);
                gp[j] = got[j].data();
            }
            prepk(k, nr, gp.data(), &sl, w.data(), nc);
            float md = 0.0f, cab = 0.0f;
            for (int j = 0; j < nr; j++) for (int i = 0; i < nc; i++) {
                float a = fabsf(ref[j][i]);
                cab = std::max(cab, a);
                max_abs = std::max(max_abs, a);
                if (a > 0.0f) nz++;
                tot++;
                md = std::max(md, fabsf(ref[j][i] - got[j][i]));
            }
            if (cab <= 1e-3f || md != 0.0f) {
                printf("FAIL PREPK %s k=%d nc=%d nr=%d max_abs=%.3e max_diff=%.3e\n", name, k, nc, nr, cab, md);
                fails++;
            }
        }
    }
    tot_all += tot; nz_all += nz;
    printf("PREPK %-6s k=%4d | nz=%6zu/%6zu max_abs=%10.1f max_diff=0.000e+00 fails=%d\n", name, k, nz, tot, max_abs, fails);
    return fails;
}

template <typename B, typename Y, typename GemvFn, typename DualFn>
static int test_dual(const char * name, int blck, int k, int nc, GemvFn gemv, DualFn dual,
                     size_t & tot_all, size_t & nz_all) {
    const int nb = k / blck;
    std::vector<B> gw((size_t) (nc / 16) * nb), uw((size_t) (nc / 16) * nb);
    init_w(gw); init_w(uw);
    int fails = 0;
    size_t tot = 0, nz = 0;
    float max_abs = 0.0f;
    for (int nr = 1; nr <= 12; nr++) {
        std::vector<std::vector<Y>> ys(nr, std::vector<Y>(nb));
        std::vector<const void *> yp(nr);
        for (int j = 0; j < nr; j++) { init_y(ys[j]); yp[j] = ys[j].data(); }
        std::vector<std::vector<float>> gref(nr, std::vector<float>(nc)), uref(nr, std::vector<float>(nc));
        std::vector<std::vector<float>> ggot(nr, std::vector<float>(nc)), ugot(nr, std::vector<float>(nc));
        std::vector<float *> gp(nr), up(nr);
        for (int j = 0; j < nr; j++) {
            gemv(k, gref[j].data(), 0, gw.data(), ys[j].data(), 1, nc);
            gemv(k, uref[j].data(), 0, uw.data(), ys[j].data(), 1, nc);
            gp[j] = ggot[j].data(); up[j] = ugot[j].data();
        }
        dual(k, nr, gp.data(), up.data(), yp.data(), gw.data(), uw.data(), nc);
        float md = 0.0f, cab = 0.0f;
        for (int j = 0; j < nr; j++) for (int i = 0; i < nc; i++) {
            float ag = fabsf(gref[j][i]), au = fabsf(uref[j][i]);
            cab = std::max(cab, std::max(ag, au));
            max_abs = std::max(max_abs, std::max(ag, au));
            if (ag > 0.0f) nz++;
            if (au > 0.0f) nz++;
            tot += 2;
            md = std::max(md, std::max(fabsf(gref[j][i] - ggot[j][i]), fabsf(uref[j][i] - ugot[j][i])));
        }
        if (cab <= 1e-3f || md != 0.0f) {
            printf("FAIL DUAL %s k=%d nc=%d nr=%d max_abs=%.3e max_diff=%.3e\n", name, k, nc, nr, cab, md);
            fails++;
        }
    }
    tot_all += tot; nz_all += nz;
    printf("DUAL  %-6s k=%4d nc=%3d | nz=%6zu/%6zu max_abs=%10.1f max_diff=0.000e+00 fails=%d\n", name, k, nc, nz, tot, max_abs, fails);
    return fails;
}

int main() {
    ggml_cpu_init();
    size_t tot_all = 0, nz_all = 0;
    int fails = 0;
    fails += test_q8_0_prepk<block_q8_0_x16> ("Q8_0",  1280, 128, false, ggml_gemv_q8_0_x16_q8_0,  ggml_gemm_prepk_q8_0_x16_q8_0,  tot_all, nz_all);
    fails += test_q8_0_prepk<block_q8_0_x16> ("Q8_0",  5120, 128, false, ggml_gemv_q8_0_x16_q8_0,  ggml_gemm_prepk_q8_0_x16_q8_0,  tot_all, nz_all);
    fails += test_q8_0_prepk<block_mxfp4_x16>("MXFP4", 5120,  12, true,  ggml_gemv_mxfp4_x16_q8_0, ggml_gemm_prepk_mxfp4_x16_q8_0, tot_all, nz_all);
    fails += test_dual<block_mxfp4_x16, block_q8_0>("MXFP4", 32,  5120,  64, ggml_gemv_mxfp4_x16_q8_0, [](int n, int nr, float*const* go, float*const* uo, const void*const* ys, const void* g, const void* u, int nc){ ggml_gemm_dual_mxfp4_x16_q8_0(n, nr, go, uo, ys, g, u, nc, nullptr, nullptr); }, tot_all, nz_all);
    fails += test_dual<block_q8_0_x16,  block_q8_0>("Q8_0",  32,  4096,  64, ggml_gemv_q8_0_x16_q8_0,  [](int n, int nr, float*const* go, float*const* uo, const void*const* ys, const void* g, const void* u, int nc){ ggml_gemm_dual_q8_0_x16_q8_0(n, nr, go, uo, ys, g, u, nc, nullptr, nullptr); }, tot_all, nz_all);
    fails += test_dual<block_q2_K_x16,  block_q8_K>("Q2_K",  256, 7168,  64, ggml_gemv_q2_K_x16_q8_K,  [](int n, int nr, float*const* go, float*const* uo, const void*const* ys, const void* g, const void* u, int nc){ ggml_gemm_dual_q8k_x16_q8_K(GGML_TYPE_Q2_K, n, nr, go, uo, ys, g, u, nc); }, tot_all, nz_all);
    fails += test_dual<block_q3_K_x16,  block_q8_K>("Q3_K",  256, 7168,  64, ggml_gemv_q3_K_x16_q8_K,  [](int n, int nr, float*const* go, float*const* uo, const void*const* ys, const void* g, const void* u, int nc){ ggml_gemm_dual_q8k_x16_q8_K(GGML_TYPE_Q3_K, n, nr, go, uo, ys, g, u, nc); }, tot_all, nz_all);
    fails += test_dual<block_q4_K_x16,  block_q8_K>("Q4_K",  256, 4096,  64, ggml_gemv_q4_K_x16_q8_K,  [](int n, int nr, float*const* go, float*const* uo, const void*const* ys, const void* g, const void* u, int nc){ ggml_gemm_dual_q8k_x16_q8_K(GGML_TYPE_Q4_K, n, nr, go, uo, ys, g, u, nc); }, tot_all, nz_all);
    fails += test_dual<block_q5_K_x16,  block_q8_K>("Q5_K",  256, 4096,  64, ggml_gemv_q5_K_x16_q8_K,  [](int n, int nr, float*const* go, float*const* uo, const void*const* ys, const void* g, const void* u, int nc){ ggml_gemm_dual_q8k_x16_q8_K(GGML_TYPE_Q5_K, n, nr, go, uo, ys, g, u, nc); }, tot_all, nz_all);
    fails += test_dual<block_q6_K_x16,  block_q8_K>("Q6_K",  256, 4096,  64, ggml_gemv_q6_K_x16_q8_K,  [](int n, int nr, float*const* go, float*const* uo, const void*const* ys, const void* g, const void* u, int nc){ ggml_gemm_dual_q8k_x16_q8_K(GGML_TYPE_Q6_K, n, nr, go, uo, ys, g, u, nc); }, tot_all, nz_all);
    printf("SUMMARY: nz=%zu/%zu fails=%d\n", nz_all, tot_all, fails);
    if (fails != 0 || nz_all != tot_all) return 1;
    return 0;
}
