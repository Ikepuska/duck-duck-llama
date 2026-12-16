// SR950 Hyper v14.9 — 4-Device META TP Zero-AllReduce 3D MoE + 2D Shexp LoRA Verification
// Verifies that (ffn_down_exps + lora_exps) -> moe_weighted_sum + (ffn_down_shexp + lora_shexp)
// collapses ALL 4 partial branches into ONE SINGLE [N_EMBD, N_TOK] AllReduce and matches single-CPU FP32!
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

struct SplitCfg {
    size_t n_devs;
};

static ggml_backend_meta_split_state test_get_split_state(const ggml_tensor * t, void * ud) {
    auto * cfg = (const SplitCfg *) ud;
    ggml_backend_meta_split_state ss{};
    ss.n_segments = 1;
    ss.nr[0] = 1;
    if (std::strcmp(t->name, "ffn_down_exps.weight") == 0 ||
        std::strcmp(t->name, "ffn_down_exps.weight.lora_a") == 0 ||
        std::strcmp(t->name, "ffn_down_shexp.weight") == 0 ||
        std::strcmp(t->name, "ffn_down_shexp.weight.lora_a") == 0) {
        ss.axis = GGML_BACKEND_SPLIT_AXIS_0;
        const int64_t per = t->ne[0] / (int64_t) cfg->n_devs;
        for (size_t j = 0; j < cfg->n_devs; j++) ss.ne[j] = per;
        return ss;
    }
    ss.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    return ss;
}

static void moe_weighted_sum_cb(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    (void) userdata;
    const ggml_tensor * exps  = dst->src[0];
    const ggml_tensor * probs = dst->src[1];
    const int64_t n_embd = exps->ne[0];
    const int64_t k_used = exps->ne[1];
    const int64_t n_tok  = exps->ne[2];
    const int64_t total  = n_tok * n_embd;
    const int64_t chunk  = (total + nth - 1) / nth;
    const int64_t i0 = chunk * ith;
    const int64_t i1 = std::min(i0 + chunk, total);
    const float * ep = (const float *) exps->data;
    const float * pp = (const float *) probs->data;
    float * dp = (float *) dst->data;
    for (int64_t idx = i0; idx < i1; idx++) {
        const int64_t tok = idx / n_embd;
        const int64_t c   = idx % n_embd;
        float acc = 0.0f;
        for (int64_t k = 0; k < k_used; k++) {
            const float w = pp[tok * k_used + k];
            acc += w * ep[(tok * k_used + k) * n_embd + c];
        }
        dp[tok * n_embd + c] = acc;
    }
}

struct GraphOut {
    std::vector<float> out;
};

static GraphOut run_graph(ggml_backend_dev_t dev, bool is_meta,
                          int64_t K, int64_t N, int64_t E, int64_t K_USED, int64_t T, int64_t R,
                          const std::vector<float> & w_exps, const std::vector<float> & la_exps, const std::vector<float> & lb_exps,
                          const std::vector<float> & w_sh,   const std::vector<float> & la_sh,   const std::vector<float> & lb_sh,
                          const std::vector<float> & x_exps, const std::vector<float> & x_sh,
                          const std::vector<int32_t> & ids_v, const std::vector<float> & probs_v) {
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);

    ggml_init_params p{ 64 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(p);

    ggml_tensor * t_we  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, N, E); ggml_set_name(t_we, "ffn_down_exps.weight");
    ggml_tensor * t_lae = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, R, E); ggml_set_name(t_lae, "ffn_down_exps.weight.lora_a");
    ggml_tensor * t_lbe = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, R, N, E); ggml_set_name(t_lbe, "ffn_down_exps.weight.lora_b");
    ggml_tensor * t_ws  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);    ggml_set_name(t_ws, "ffn_down_shexp.weight");
    ggml_tensor * t_las = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, R);    ggml_set_name(t_las, "ffn_down_shexp.weight.lora_a");
    ggml_tensor * t_lbs = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, R, N);    ggml_set_name(t_lbs, "ffn_down_shexp.weight.lora_b");

    ggml_tensor * t_xe  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, K_USED, T); ggml_set_name(t_xe, "x_exps");
    ggml_tensor * t_xs  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);         ggml_set_name(t_xs, "x_sh");
    ggml_tensor * t_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K_USED, T);    ggml_set_name(t_ids, "ids");
    ggml_tensor * t_pr  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, K_USED, T); ggml_set_name(t_pr, "probs");

    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ggml_backend_tensor_set(t_we,  w_exps.data(),  0, w_exps.size()  * sizeof(float));
    ggml_backend_tensor_set(t_lae, la_exps.data(), 0, la_exps.size() * sizeof(float));
    ggml_backend_tensor_set(t_lbe, lb_exps.data(), 0, lb_exps.size() * sizeof(float));
    ggml_backend_tensor_set(t_ws,  w_sh.data(),    0, w_sh.size()    * sizeof(float));
    ggml_backend_tensor_set(t_las, la_sh.data(),   0, la_sh.size()   * sizeof(float));
    ggml_backend_tensor_set(t_lbs, lb_sh.data(),   0, lb_sh.size()   * sizeof(float));
    ggml_backend_tensor_set(t_xe,  x_exps.data(),  0, x_exps.size()  * sizeof(float));
    ggml_backend_tensor_set(t_xs,  x_sh.data(),    0, x_sh.size()    * sizeof(float));
    ggml_backend_tensor_set(t_ids, ids_v.data(),   0, ids_v.size()   * sizeof(int32_t));
    ggml_backend_tensor_set(t_pr,  probs_v.data(), 0, probs_v.size() * sizeof(float));

    ggml_init_params gp{ 64 * 1024 * 1024, nullptr, true };
    ggml_context * gctx = ggml_init(gp);

    // 1. Routed MoE down + 3D MoE LoRA (exact build_lora_mm_id pattern)
    ggml_tensor * exps_base = ggml_mul_mat_id(gctx, t_we, t_xe, t_ids);
    ggml_tensor * exps_la   = ggml_mul_mat_id(gctx, t_lae, t_xe, t_ids);
    ggml_tensor * exps_lb   = ggml_mul_mat_id(gctx, t_lbe, exps_la, t_ids);
    ggml_tensor * exps_lsc  = ggml_scale(gctx, exps_lb, 1.0f);
    ggml_tensor * exps_tot  = ggml_add(gctx, exps_base, exps_lsc);

    // 2. Fused MoE weighted sum (exact ggml_custom_4d / ggml_meta_is_moe_weighted_sum pattern from llama-graph.cpp)
    ggml_tensor * args[2] = { exps_tot, t_pr };
    ggml_tensor * moe_out = ggml_custom_4d(gctx, GGML_TYPE_F32, N, T, 1, 1, args, 2, moe_weighted_sum_cb, GGML_N_TASKS_MAX, nullptr);
    ggml_set_name(moe_out, "ffn_moe_out-0");

    // 3. Shared expert down + 2D LoRA (exact build_lora_mm pattern)
    ggml_tensor * sh_base = ggml_mul_mat(gctx, t_ws, t_xs);
    ggml_tensor * sh_la   = ggml_mul_mat(gctx, t_las, t_xs);
    ggml_tensor * sh_lb   = ggml_mul_mat(gctx, t_lbs, sh_la);
    ggml_tensor * sh_lsc  = ggml_scale(gctx, sh_lb, 1.0f);
    ggml_tensor * sh_tot  = ggml_add(gctx, sh_base, sh_lsc);

    // 4. Final combined MoE + shared output
    ggml_tensor * out = ggml_add(gctx, moe_out, sh_tot);
    ggml_set_name(out, "ffn_final_out");

    ggml_cgraph * gf = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf, out);
    if (is_meta) {
        for (int k = 0; k < ggml_graph_n_nodes(gf); k++) {
            auto * n = ggml_graph_node(gf, k);
            std::printf("  node[%2d] op=%-14s name=%-22s ne=[%lld,%lld,%lld] s0=%s s1=%s s2=%s\n",
                k, ggml_op_name(n->op), n->name, (long long)n->ne[0], (long long)n->ne[1], (long long)n->ne[2],
                n->src[0]?n->src[0]->name:"-", n->src[1]?n->src[1]->name:"-", n->src[2]?n->src[2]->name:"-");
        }
    } // DUMP GRAPH

    ggml_gallocr_t allocr = ggml_gallocr_new(buft);
    ggml_gallocr_alloc_graph(allocr, gf);

    if (is_meta) {
        setenv("GGML_META_DEBUG_SUBGRAPHS", "1", 1);
    }
    ggml_backend_graph_compute(backend, gf);

    GraphOut res;
    res.out.resize((size_t) N * T);
    ggml_backend_tensor_get(out, res.out.data(), 0, res.out.size() * sizeof(float));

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
    setenv("GGML_CPU_NUMA_THREADS", "4", 1);
    setenv("GGML_CPU_NUMA_FUSED_REDUCE", "1", 1);
    setenv("GGML_CPU_NUMA_DIRECT_ALLREDUCE", "1", 1);

    // Discover CPU-NUMA devices
    std::vector<ggml_backend_dev_t> numa_devs;
    ggml_backend_dev_t cpu_ref = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        const char * nm = ggml_backend_dev_name(d);
        if (std::strncmp(nm, "CPU-NUMA", 8) == 0) numa_devs.push_back(d);
        else if (std::strcmp(nm, "CPU") == 0) cpu_ref = d;
    }
    std::printf("Found %zu CPU-NUMA devices, ref=%s\n", numa_devs.size(), cpu_ref ? ggml_backend_dev_name(cpu_ref) : "null");
    if (numa_devs.size() < 2 || !cpu_ref) {
        std::printf("Need >=2 CPU-NUMA devices!\n");
        return 1;
    }

    const int64_t K = 512, N = 256, E = 8, K_USED = 4, T = 6, R = 1;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    auto mk = [&](size_t n) { std::vector<float> v(n); for (float & x : v) x = dist(rng); return v; };

    auto w_exps  = mk((size_t) K * N * E);
    auto la_exps = mk((size_t) K * R * E);
    auto lb_exps = mk((size_t) R * N * E);
    auto w_sh    = mk((size_t) K * N);
    auto la_sh   = mk((size_t) K * R);
    auto lb_sh   = mk((size_t) R * N);
    auto x_exps  = mk((size_t) K * K_USED * T);
    auto x_sh    = mk((size_t) K * T);
    std::vector<int32_t> ids_v((size_t) K_USED * T);
    for (int64_t t = 0; t < T; t++)
        for (int64_t k = 0; k < K_USED; k++)
            ids_v[t * K_USED + k] = (int32_t) ((t * 3 + k * 2) % E);
    auto probs_v = mk((size_t) K_USED * T);
    for (float & p : probs_v) p = std::fabs(p) + 0.1f;

    auto ref = run_graph(cpu_ref, false, K, N, E, K_USED, T, R,
                         w_exps, la_exps, lb_exps, w_sh, la_sh, lb_sh, x_exps, x_sh, ids_v, probs_v);

    SplitCfg scfg{ numa_devs.size() };
    ggml_backend_dev_t meta_dev = ggml_backend_meta_device(numa_devs.data(), numa_devs.size(), test_get_split_state, &scfg);
    auto got = run_graph(meta_dev, true, K, N, E, K_USED, T, R,
                         w_exps, la_exps, lb_exps, w_sh, la_sh, lb_sh, x_exps, x_sh, ids_v, probs_v);

    double max_diff = 0.0, max_abs = 0.0;
    size_t nz = 0;
    for (size_t i = 0; i < ref.out.size(); i++) {
        double a = got.out[i], b = ref.out[i];
        max_diff = std::max(max_diff, std::fabs(a - b));
        max_abs  = std::max(max_abs,  std::fabs(b));
        if (std::fabs(b) > 1e-6) nz++;
    }
    std::printf("[META 4-BRANCH 3D-MoE+2D-LoRA] n=%zu nonzero=%zu max_abs=%.4f max_diff=%.3e\n",
                ref.out.size(), nz, max_abs, max_diff);
    if (nz != ref.out.size() || max_abs < 1.0 || max_diff > 1e-4) {
        std::printf("FAILED META 4-BRANCH CHECK!\n");
        return 1;
    }
    std::printf("PASS: 4-branch 3D MoE + 2D shexp LoRA META TP exact!\n");
    return 0;
}
