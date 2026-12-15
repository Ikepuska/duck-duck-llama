# Engineering guide

This guide is the curated entry point to Duck Duck Llama. Each case study connects a concrete problem to its implementation, measured result, and remaining limits.

## Engineering case studies

| Case study | Questions it answers |
| --- | --- |
| [NUMA execution and memory bandwidth](case-studies/numa-and-bandwidth.md) | Why can using more sockets make inference slower? How do worker placement, tensor layout, and collectives interact? |
| [Quantization, layout, and correctness](case-studies/quantization-and-layout.md) | Why is a quantization label insufficient? When does repacking help, and how do numerical checks catch an incorrect optimization? |
| [Speculative decoding and request state](case-studies/speculative-decoding.md) | When does MTP increase useful output? How are acceptance, rollback, cache state, and benchmark fairness checked? |
| [Native DeepSeek on CPU](case-studies/native-deepseek.md) | What does native FP8/FP4 execution require beyond loading weights? How are lookup, sparse attention, cache limits, and model integration validated? |
| [Making a block drafter work](case-studies/block-drafter.md) | Why did the model's own drafter start out slower than no speculation? What six defects sat between it and the target, how was each found cheaply, why is `p_min` the right control, and what does a cycle model rule out? |
| [SR950 Hyper v14: scaling sparse frontier MoE models](case-studies/sr950-hyper-v14.md) | How did DeepSeek-V4.1-Flash reach 34–40 tok/s and 1T Kimi K3.1 Pro reach 15–25 tok/s on four CPU sockets? How do zero-spill L1-prepacked VNNI kernels, 10× transposed indexers, sparse DSA compaction, 16× smaller MoE AllReduces, zero-AllReduce META TP LoRA, and 4-beam Markov trees interact? |

## Read by task

- **Deploy on your own server:** [hardware sizing, deployment & troubleshooting](hardware-sizing-and-deployment.md), [environment variable reference](environment-variables.md), [reproduction](reproducing.md), and [profiles](../profiles/README.md).
- **Assess the results:** [measurements](results.md), [methodology](methodology.md), and [model status](models/README.md).
- **Understand the implementation:** [architecture](architecture.md), the case studies above, and [source provenance](provenance.md).
- **Extend or audit the work:** [tools](../tools/README.md), [contribution guidance](../CONTRIBUTING.md), [archive index](../engineering/README.md), and `python3 tools/search_archive.py QUERY`.
- **See what remains:** [roadmap](roadmap.md).
- **See it on another machine:** [independent verification](independent-verification.md), a two-socket reproduction by an outside tester.

The [previous repository overview](history/legacy-overview-20260912.md) is preserved for historical context. Its chronological runtime updates are superseded by the model guides when discussing current validation status.

## Further reading

- [Independent verification on a two-socket machine](independent-verification.md) — what an outside tester's run confirmed, the bug it found, and how to read its numbers
- [The case for CPU + multi-channel memory](case-for-cpu-multichannel.md) — capacity economics, the 4.07x NUMA scaling result, and where CPU honestly loses
- [What is worth taking upstream, and who has to do it](upstream-candidates.md) — every candidate checked against upstream `b23efaa2`, what is already fixed there, and why submission is a human's job
- [Qwen3.8-Flash-Next: where the ceiling actually is](qwen4exp-ceiling-20260915.md) — the decode-vs-context curve, 35% bandwidth extraction, the indexer finding, and eight refuted claims including our own
