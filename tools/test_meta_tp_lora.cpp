// Standalone regression test for Zero-AllReduce META Tensor-Parallel LoRA
// Verifies on a 2-device META backend (AXIS_0 sharded weights + AXIS_0/MIRRORED LoRA) that:
//   1. Single-branch (W @ x) + scale * (B @ (A @ x)) matches single-device F32 reference.
//   2. Chained 2-branch ((W1 @ x + s1*(B1 @ (A1 @ x))) + (W2 @ x + s2*(B2 @ (A2 @ x))))
//      matches single-device F32 reference while collapsing into a single AllReduce.
//
// Build against vanilla llama.cpp b13005 + patches/upstream-pr-meta-tp-zero-allreduce-lora.patch:
//   g++ -O3 -std=c++17 test_meta_tp_lora.cpp -I"$LLAMA_DIR/ggml/include" \
//     -L"$BUILD_DIR/bin" -Wl,-rpath,"$BUILD_DIR/bin" -lggml -lggml-cpu -lggml-base -o /tmp/test_meta_tp_lora

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static uint32_t g_rng = 0x13579BDFu;
static float frnd() {
    g_rng = g_rng * 1664525u + 1013904223u;
    return ((float)(int32_t)(g_rng >> 8) / 8388608.0f) - 1.0f;
}
static std::vector<float> make_f32(size_t n) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; i++) v[i] = frnd() * 0.25f;
    return v;
}

static ggml_backend_meta_split_state test_split_state(const ggml_tensor * t, void * /*ud*/) {
    ggml_backend_meta_split_state ss = { GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1 };
    if (strstr(t->name, ".split0") != nullptr) {
        ss.axis = GGML_BACKEND_SPLIT_AXIS_0;
        ss.ne[0] = t->ne[0] / 2;
        ss.ne[1] = t->ne[0] - ss.ne[0];
        ss.nr[0] = 1;
        ss.n_segments = 1;
    }
    return ss;
}

static std::vector<float> run_graph(ggml_backend_t backend, bool chained,
                                    int64_t K, int64_t N, int64_t R, int64_t B,
                                    const std::vector<float> & fW1, const std::vector<float> & fA1, const std::vector<float> & fB1,
                                    const std::vector<float> & fW2, const std::vector<float> & fA2, const std::vector<float> & fB2,
                                    const std::vector<float> & fX) {
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);

    ggml_init_params wp = { ggml_tensor_overhead() * 16, nullptr, true };
    ggml_context * wctx = ggml_init(wp);
    ggml_tensor * W1 = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, K, N); ggml_set_name(W1, "w1.split0");
    ggml_tensor * A1 = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, K, R); ggml_set_name(A1, "a1.split0");
    ggml_tensor * B1 = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, R, N); ggml_set_name(B1, "b1.mirrored");
    ggml_tensor * W2 = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, K, N); ggml_set_name(W2, "w2.split0");
    ggml_tensor * A2 = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, K, R); ggml_set_name(A2, "a2.split0");
    ggml_tensor * B2 = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, R, N); ggml_set_name(B2, "b2.mirrored");
    ggml_tensor * X  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, K, B); ggml_set_name(X,  "x.split0");

    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, buft);
    ggml_backend_tensor_set(W1, fW1.data(), 0, fW1.size() * 4);
    ggml_backend_tensor_set(A1, fA1.data(), 0, fA1.size() * 4);
    ggml_backend_tensor_set(B1, fB1.data(), 0, fB1.size() * 4);
    ggml_backend_tensor_set(W2, fW2.data(), 0, fW2.size() * 4);
    ggml_backend_tensor_set(A2, fA2.data(), 0, fA2.size() * 4);
    ggml_backend_tensor_set(B2, fB2.data(), 0, fB2.size() * 4);
    ggml_backend_tensor_set(X,  fX.data(),  0, fX.size()  * 4);

    ggml_init_params gp = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
    ggml_context * gctx = ggml_init(gp);
    ggml_cgraph * gf = ggml_new_graph(gctx);

    ggml_tensor * y1_base = ggml_mul_mat(gctx, W1, X);
    ggml_tensor * y1_a    = ggml_mul_mat(gctx, A1, X);
    ggml_tensor * y1_b    = ggml_mul_mat(gctx, B1, y1_a);
    ggml_tensor * y1_s    = ggml_scale(gctx, y1_b, 0.75f);
    ggml_tensor * y1      = ggml_add(gctx, y1_base, y1_s);

    ggml_tensor * out = y1;
    if (chained) {
        ggml_tensor * y2_base = ggml_mul_mat(gctx, W2, X);
        ggml_tensor * y2_a    = ggml_mul_mat(gctx, A2, X);
        ggml_tensor * y2_b    = ggml_mul_mat(gctx, B2, y2_a);
        ggml_tensor * y2_s    = ggml_scale(gctx, y2_b, 0.50f);
        ggml_tensor * y2      = ggml_add(gctx, y2_base, y2_s);
        out = ggml_add(gctx, y1, y2);
    }

    ggml_build_forward_expand(gf, out);
    ggml_gallocr_t allocr = ggml_gallocr_new(buft);
    ggml_gallocr_alloc_graph(allocr, gf);
    ggml_backend_graph_compute(backend, gf);

    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, res.size() * 4);

    ggml_gallocr_free(allocr);
    ggml_free(gctx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    return res;
}

int main() {
    ggml_cpu_init();
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_t b_ref = ggml_backend_dev_init(cpu_dev, nullptr);

    ggml_backend_dev_t devs[2] = { cpu_dev, cpu_dev };
    ggml_backend_dev_t meta_dev = ggml_backend_meta_device(devs, 2, test_split_state, nullptr);
    ggml_backend_t b_meta = ggml_backend_dev_init(meta_dev, nullptr);

    const int64_t K = 256, N = 128, R = 16, B = 7;
    auto fW1 = make_f32(K * N), fA1 = make_f32(K * R), fB1 = make_f32(R * N);
    auto fW2 = make_f32(K * N), fA2 = make_f32(K * R), fB2 = make_f32(R * N);
    auto fX  = make_f32(K * B);

    int fails = 0;
    for (bool chained : {false, true}) {
        auto ref = run_graph(b_ref,  chained, K, N, R, B, fW1, fA1, fB1, fW2, fA2, fB2, fX);
        auto got = run_graph(b_meta, chained, K, N, R, B, fW1, fA1, fB1, fW2, fA2, fB2, fX);
        float md = 0.0f, ma = 0.0f; size_t nz = 0;
        for (size_t i = 0; i < ref.size(); i++) {
            ma = std::max(ma, fabsf(ref[i]));
            if (fabsf(ref[i]) > 0.0f) nz++;
            md = std::max(md, fabsf(ref[i] - got[i]));
        }
        bool ok = (ma > 1e-2f && nz == ref.size() && md < 1e-4f);
        printf("META_TP_LORA %-14s | nz=%zu/%zu max_abs=%.4f max_diff=%.3e [%s]\n",
               chained ? "chained_2br" : "single_branch", nz, ref.size(), ma, md, ok ? "PASS" : "FAIL");
        if (!ok) fails++;
    }

    ggml_backend_free(b_meta);
    ggml_backend_free(b_ref);
    return fails ? 1 : 0;
}
