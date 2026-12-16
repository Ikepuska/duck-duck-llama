# Lossless Native MXFP4 vs. Pruned Q2_K/Q3_K on Zero-GPU CPU Hardware (3-Way Public Benchmark Study, 2026-12-15)

When deploying frontier sparse Mixture-of-Experts (MoE) models on a high-RAM CPU-only server (e.g., 755 GiB DDR4 across four sockets), engineers face a recurring architecture choice:

> **Should you run a smaller frontier MoE unpruned at lossless native `MXFP4` precision, or cram a 2.8T giant into the same RAM budget using heavy expert pruning (`-37%`) and 2-bit/3-bit quantization (`Q2_K`/`Q3_K`)?**

To test this empirically — rather than relying on publisher BF16/FP8 cloud tables — we froze **44 unsaturated tasks** from five official public benchmarks plus four writing/LoRA prompts and evaluated all three flagship checkpoints head-to-head on the **exact same 0-GPU four-socket Xeon Gold 6242 (DDR4-2400, 755 GiB RAM) reference server running SR950 Hyper v14.8**:

1. **DeepSeek-V4.1-Flash-1214** — Unpruned `748.5B` (`551.9B` backbone + `196.6B` Engram, `16B` active decode), **lossless native `MXFP4` routed experts** + `Q5_K` `--ple` Engram + `BF16` DSpark + `BF16` Vision (`~404 GiB` RAM, co-resident with `Qwen4-35B-A3B`). Independently rated **41** on the Artificial Analysis Intelligence Index v5.0.2 (December 15, 2026).
2. **Amazon Ergo 1.1T (`Ergo-MXFP4`)** — Unpruned `1.1T` (`55B` active), **lossless native `MXFP4` routed experts** + exact zero-skip `ReLU^2` down experts + `Q8_0` DSpark (`~580 GiB` disk / `617 GiB` RAM). Rated **38** on the Artificial Analysis Intelligence Index.
3. **Kimi-K3.1-Pro-General** — **`1.758T` non-uniformly expert-pruned derivative** (`-37%` experts from Moonshot's `2.8T` checkpoint; `536–896` experts/layer), **`66× Q2_K + 22× Q3_K`** routed experts + `Q8_0` DSpark + opt-in `12/16` KDA expert pooling (`~645 GiB` disk / `691 GiB` exclusive RAM). *(Moonshot's full 1.5 TB cloud checkpoint is rated 47 on AA; this test evaluates what actually fits inside 755 GiB RAM.)*

---

## Executive Summary & Audited 3-Way Results

Every model received **byte-identical prompts**, **greedy decoding (`temperature = 0.0`, `seed = 42`)**, and **identical `max_tokens` budgets** (`SimpleQA`: `2,048`, `SuperGPQA-Hard` & `BBEH`: `5,120`, `MathArena 2026`: `8,192`, `BigCodeBench-Hard`: `6,144`, `Blind A/B + LoRA`: `3,072`) with a `900 s` per-task HTTP timeout.

| Benchmark Suite *(Frozen Source)* | **DeepSeek-V4.1-Flash-1214** *(Lossless `MXFP4`, `16B` act)* | **Amazon Ergo 1.1T** *(Lossless `MXFP4`, `55B` act)* | **Kimi-K3.1-Pro-General** *(Pruned `1.76T`, `Q2_K/Q3_K`)* |
| --- | :---: | :---: | :---: |
| **SimpleQA** (`15` Qs, `basicv8vc/SimpleQA`) | **6 / 15 (`40.0%`)** | 5 / 15 (`33.3%`) | 2 / 15 (`13.3%`) |
| **SuperGPQA-Hard** (`10` PhD 10-choice A–J, `m-a-p/SuperGPQA`) | **7 / 10 (`70.0%`)** | 4 / 10 (`40.0%`) | 4 / 10 (`40.0%`) |
| **BBEH** (`6` subtasks, `MrLight/bbeh-eval`) | **2 / 6 (`33.3%`)** | **2 / 6 (`33.3%`)** | 1 / 6 strict *(2 / 6 raw)* |
| **MathArena 2026** (`2` hard AIME 2026 + `2` hard HMMT Feb 2026) | **1 / 4 (`25.0%`)** *(`53 s`)* | **1 / 4 (`25.0%`)** *(`9.9 min`)* | 0 / 4 (`0.0%`) |
| **BigCodeBench-Hard** (`5` executed official `unittest` suites) | **1 / 5 (`20.0%`)** | 0 / 5 (`0.0%`) | 0 / 5 (`0.0%`) |
| **Objective Total (`40` public tasks, strict audited)** | **17 / 40 (`42.5%`) — #1** | **12 / 40 (`30.0%`) — #2** | **7 / 40 (`17.5%`) — #3** |
| **Writing & Hot-Swap LoRA (`4` tasks, `2` base + `2` `scale=1.0`)** | **3 / 4 clean stop** *(`4 / 4` emitted content)* | **0 / 4** *(`0` final chars on all 4 — hit `3,072` tok thinking)* | **0 / 4** *(`0` final chars on all 4 — hit `3,072` tok thinking)* |
| **Unique Objective Wins vs. DeepSeek-1214** | — | **DeepSeek `7` – `2` Ergo** *(10 both solved)* | **DeepSeek `10` – `0` Kimi** *(7 both solved)* |
| **Truncations / Timeouts (`out of 44`)** | **`7 / 44`** (`0` timeouts) | **`21 / 44`** (`18` truncs + `3` >900s timeouts) | **`19 / 44`** (`18` truncs + `1` >900s timeout) |
| **Mean Eval Decode Speed** | **`27.28 tok/s`** (`49.0%` spec) | **`8.78 tok/s`** (`44.7%` spec) | **`12.75 tok/s`** (`38.2%` spec) |
| **Total 44-Task Wall Time** | **`55.8 min`** | **`235.3 min` (`3.9 hrs`, `4.2×` slower)** | **`186.0 min` (`3.1 hrs`, `3.3×` slower)** |
| **Cold Model Load Time (SATA DIO + NUMA repack)** | **`11.1 min`** *(+ `2.3 min` Qwen4)* | **`23.3 min`** (`1,396 s`, `617 GiB`) | **`24.5 min`** (`1,467 s`, `691 GiB`) |

---

## Key Engineering Findings

### 1. Expert pruning + `Q2_K` quantization collapses MoE factual memory and stability
In the cloud (unpruned `2.8T` native `MXFP4`), Moonshot's Kimi K3.1 Pro leads DeepSeek-V4.1-Flash-1017 on SimpleQA Verified (`62.2%` vs. `42.7%`). On 755 GiB bare metal, however, the two **lossless native `MXFP4`** checkpoints (`DeepSeek-V4.1-Flash-1214` at **`40.0%`** and `Amazon Ergo 1.1T` at **`33.3%`**) both held close to their cloud SimpleQA baselines (`42.7%` and `39.3%` respectively), whereas the **37%-pruned `Q2_K/Q3_K` Kimi build collapsed to `13.3%` (`2/15`)** — losing **`10–0`** on unique wins to lossless DeepSeek-1214 (`17/40` vs. `7/40` strict) and truncating inside thinking loops on `19/44` tasks (including `0/4` completed final responses on writing/LoRA tasks).

### 2. Lossless `DeepSeek-V4.1-Flash-1214` (16B active) beats lossless `Amazon Ergo 1.1T` (55B active) on both accuracy and speed
Comparing the two **0%-loss native `MXFP4`** checkpoints directly:
- **Accuracy:** DeepSeek-1214 scored **`17/40` (`42.5%`)** vs. Ergo's **`12/40` (`30.0%`)** (**`+12.5` points / `+41.7%` relative**, **`7–2`** unique wins: DeepSeek uniquely solved `simpleqa_04`, `simpleqa_12`, `supergpqa_01`, `supergpqa_02`, `supergpqa_05`, `supergpqa_08`, and `BigCodeBench/19`; Ergo uniquely solved `simpleqa_08` and `supergpqa_04`).
- **Latency & efficiency:** Because DeepSeek activates `16B` parameters per decode token vs. Ergo's `55B`, DeepSeek ran **`3.1×` faster in tokens/sec** (`27.28` vs. `8.78 tok/s`) and **`4.2×` faster wall-clock** (`55.8 min` vs. `235.3 min`), with **`3×` fewer thinking-budget truncations** (`7/44` vs. `21/44`) — while using `~175 GiB` less RAM and supporting native BF16 vision and parallel tool calling.
- **Note on calibration vs. raw accuracy (SimpleQA):** On SimpleQA, DeepSeek answered aggressively (`6` correct, `2` abstained, `7` wrong -> `-6.7%` Omniscience penalty), whereas pruned Kimi abstained `7` times (`2` correct, `7` abstained, `6` wrong -> `-26.7%`). This matches the community observation that AA-Omniscience's `-1` wrong-guess penalty heavily weights abstention calibration alongside raw recall.

---

## Audit & Methodology Notes

- **Zero format-only false negatives:** Every row across all three JSON reports was inspected. Exactly one formatting discrepancy occurred: on `simpleqa_02` (gold `'4 years, 122 days'`), **both** DeepSeek-1214 and Ergo-MXFP4 answered `'4 years and 122 days'`. Both are credited identically above (`+1` each over raw regex scores `16/40` and `11/40`).
- **Strict final-answer grading:** On `bbeh_05_boolean_expression`, Kimi hit `finish_reason = "length"` (`5,120` tokens, `content = ""`) mid-reasoning (`"C. I'll verify"`). Raw fallback scanning matched `C` (`8/40`); strict final-output grading requires non-empty final `content` (`7/40`). DeepSeek and Ergo both completed `bbeh_05` cleanly (`finish_reason = "stop"`).
- **Important scope boundaries:**
  1. This evaluates what fits inside **755 GiB RAM** on a 0-GPU server — it is **not** a benchmark of Moonshot's full 1.5 TB `2.8T` native `MXFP4` Kimi K3.1 Pro checkpoint.
  2. Greedy decoding (`temp = 0.0`) and fixed `max_tokens` caps (`2,048–8,192`) were held strictly identical across all three models; larger token budgets (e.g., `16K–32K`) and sampled decoding (`temp = 1.0`) would raise absolute scores on long-thinking math/BBEH tasks for all models, at proportionally longer CPU wall-clock times.

---

## Reproducible Artifacts

All frozen prompts, graders, and sanitized raw outputs are included in this repository:
- Portable evaluator (zero external pip deps, offline `--self-test` verified): [`tools/h2h_public_eval.py`](../tools/h2h_public_eval.py)
- Frozen Hugging Face benchmark snapshot (`seed = 20261215`, `70` tasks; `--subset 44` used above): [`benchmarks/h2h-20261215/dataset_70.json`](h2h-20261215/dataset_70.json)
- Raw sanitized model results:
  - [`benchmarks/h2h-20261215/dsv41_44.json`](h2h-20261215/dsv41_44.json)
  - [`benchmarks/h2h-20261215/ergo_44.json`](h2h-20261215/ergo_44.json)
  - [`benchmarks/h2h-20261215/kimi_44.json`](h2h-20261215/kimi_44.json)

```bash
# Offline self-test (verifies all canonical BigCodeBench unittests and graders)
python3 tools/h2h_public_eval.py --dataset benchmarks/h2h-20261215/dataset_70.json --self-test

# Reproduce against any OpenAI-compatible endpoint
python3 tools/h2h_public_eval.py \
  --dataset benchmarks/h2h-20261215/dataset_70.json \
  --subset 44 \
  --url http://127.0.0.1:8080/v1 \
  --model your-model-alias \
  --out results.json
```
