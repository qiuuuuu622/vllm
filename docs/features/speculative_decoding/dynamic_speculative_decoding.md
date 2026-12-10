# Dynamic Speculative Decoding

## Why is Dynamic SD needed?

SD methods need to verify K tokens for each sequence during decoding. As BS increases, the effective BS becomes BS\*K which increases the compute requirement during verification. When this BS\*K goes beyond a critical BS then SD negatively impacts the decode speed (TPOT). DSD helps by tuning the K to an optimal value such that we continue to reap the benefits from SD.

## Use cases

* Variable concurrency workload using same deployment. K would decrease as concurrency increases.
* During RL rollout where we start off with high BS but then end up with small BS due to very few long tail request which end up generating a lot of tokens stalling the progress of the current rollout. Here K would go up during the end of rollout.

## `--speculative-config` schema

The concurrency is the number of running requests, including requests awaiting
pipeline output. This keeps the tier stable as a prefill wave is admitted.

To use Dynamic SD, add `num_speculative_tokens_per_batch_size` to the config of an SD method which is a list of list. Here, an entry is `[start_bs, end_bs, optimal_K]` which means when the concurrency is within range `[start_bs, end_bs]` then `optimal_K` number of draft tokens are used. For e.g.,

```bash
--speculative-config '{
    "method": "eagle",
    "model": "yuhuili/EAGLE-LLaMA3.1-Instruct-8B",
    "num_speculative_tokens": 3,
    "num_speculative_tokens_per_batch_size": [
      [1, 64, 3],
      [65, 128, 1],
      [129, 512, 0]
    ]
  }'
```

implies that:

* K=3 will be used when the concurrency is in range [1, 64]
* K=1 will be used when the concurrency is in range [65, 128]
* K=0 will be used when the concurrency is in range [129, 512], i.e., no draft tokens will be produced.

### Narrowing the DFlash / DSpark draft block

DFlash, DFlash2, and DSpark draft every token in one forward pass over `1 + num_speculative_tokens` (or `num_speculative_tokens` for anchor-first DSpark) query positions per request, and by default they keep that width when the schedule picks a smaller K, so drafting costs the same at K=1 as at the maximum. Set `narrow_dflash_draft_block` to `true` to run the pass over the scheduled K positions instead. It is off by default.

```bash
--speculative-config '{
    "model": "z-lab/Qwen3-8B-DFlash-b16",
    "num_speculative_tokens": 7,
    "num_speculative_tokens_per_batch_size": [
      [1, 24, 7],
      [25, 48, 5],
      [49, 96, 3],
      [97, 128, 1]
    ],
    "narrow_dflash_draft_block": true
  }'
```

* Supported for DFlash, DFlash2, and DSpark drafters. XPress and LiLiCorr drafters reject it.
* It has no effect without `num_speculative_tokens_per_batch_size` or `dynamic_speculative_tokens`.
* The drafter captures FULL CUDA graphs for each K in the schedule, each up to the largest batch size that uses it.
* The mask positions of a block attend to each other, so a shorter block can change the drafts. The target still verifies every draft token.

### Deriving the schedule from a throughput model

`num_speculative_tokens_model` replaces a written `num_speculative_tokens_per_batch_size`. At startup vLLM derives the schedule and logs it. The schedule gives each concurrency `B` the depth that maximizes the tokens a request emits per unit of step time:

```text
K*(B) = argmax_K tau(K) / T(B, K)
tau(K) = 1 + a_1 + ... + a_K
T(B, K) = base_ms + expert_ms * E_eff(B * (1 + K)) + token_ms * B * (1 + K) + request_ms * B
E_eff(M) = E * (1 - (1 - topk / E) ** M)
```

* `acceptance_rates` holds `a_j`, the probability that the first `j` drafts are accepted, with one entry per speculative token. On a running deployment it is `vllm:spec_decode_num_accepted_tokens_per_pos` divided by `vllm:spec_decode_num_verified_tokens_per_pos`, per position.
* `base_ms`, `expert_ms`, `token_ms` and `request_ms` give the time `T(B, K)` of a decode step of `B` requests that draft `K` tokens each. `E_eff(M)` is the expected number of distinct routed experts a step of `M` tokens reads, using the target model's expert count `E` and its `topk`; it is 0 for dense models. `request_ms` is the per-request time that K does not change, such as a DFlash or DSpark draft pass over the full block.
* Calibrate `T` on decode steps measured at several K for the same concurrency: `expert_ms` and `token_ms` from the step-time differences between depths, then `base_ms` and `request_ms` from the levels. Steps of a production ladder alone, where each concurrency runs one K, cannot separate the per-token cost from the per-request cost.
* K stays within `[min_speculative_tokens, num_speculative_tokens]` and never grows with the concurrency. Depths within 1% of the best predicted rate count as tied, and the deepest of them is kept.
* It cannot be combined with `num_speculative_tokens_per_batch_size`, `dynamic_speculative_tokens` or `dynamic_spec_batch_thresholds`.

```bash
--speculative-config '{
    "method": "dspark",
    "model": "/draft",
    "num_speculative_tokens": 4,
    "num_speculative_tokens_model": {
      "acceptance_rates": [0.747, 0.511, 0.342, 0.215],
      "base_ms": 7.311,
      "expert_ms": 0.01329,
      "token_ms": 0.1102,
      "request_ms": 0.1912
    }
  }'
```

## Online Examples

### Dynamic SD Eagle Drafter

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --speculative-config '{
    "method": "eagle",
    "model": "yuhuili/EAGLE-LLaMA3.1-Instruct-8B",
    "num_speculative_tokens": 3,
    "num_speculative_tokens_per_batch_size": [
      [1, 64, 3],
      [65, 128, 1],
      [129, 512, 0]
    ]
  }'
```

### Dynamic SD Eagle3 Drafter

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --speculative-config '{
    "method": "eagle3",
    "model": "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B",
    "num_speculative_tokens": 3,
    "num_speculative_tokens_per_batch_size": [
      [1, 16, 5],
      [17, 32, 4],
      [33, 64, 3],
      [65, 128, 1],
      [129, 512, 0]
    ]
  }'

```

## Limitations

* Tested with Eagle, Eagle-3, and DFlash. Other SD methods may or may not work out of the box
* Not compatible with data parallelism (`--data-parallel-size > 1`) for MoE models. Their DP ranks step together, but each schedules independently, so ranks can pick different K values, causing DP collective divergence and deadlocks. For MoE models with DP, vLLM automatically disables `num_speculative_tokens_per_batch_size` and falls back to the static `num_speculative_tokens` value. Dense models run each DP rank as an independent engine, so each rank uses its own schedule.
