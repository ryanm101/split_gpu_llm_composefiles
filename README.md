# Split-GPU LLM compose files

Docker Compose deployments for running large models across two *mismatched*
NVIDIA GPUs — a 24 GiB Tesla P40 (Pascal, sm_61) paired with an 8 GiB
RTX 3060 Ti (Ampere, sm_86).

The interesting problem here is not capacity, it is that the big card is the
*old* one. Several modern kernels — sparse flash attention among them — require
sm_75 or newer, so the card with the memory cannot run them and silently falls
back to a much more expensive path. Naively splitting layers in proportion to
VRAM puts most of the work on exactly the wrong device.

| File | Model | Context | Notes |
|---|---|---|---|
| `qwen38.yaml` | Qwen3.8-27B-Uncensored Q5_K_M | 131072 | Original deployment, proportional split. Kept as the control. |
| `qwen40.yaml` | Qwen4-35B-A3B AD-IQ4_XS | 262144 | Attention-aware split. Supersedes qwen38 on the same port. |
| `templates/qwen38-agentic.jinja` | — | — | Chat template with vision and tool-calling support, used by `qwen38.yaml`. |

Both files bind port 8089 because they are alternative occupants of the same
slot — run one at a time.

## What `qwen40.yaml` does differently

Four changes, all measured on the hardware rather than assumed. Each file
carries the full reasoning inline; the short version:

1. **Inverted split (`--tensor-split 3,1`).** Gives the *small, modern* card the
   layer prefix, so 8 of the model's 10 full-attention layers run where the
   sparse kernel exists, instead of 2 of 10.
2. **MoE experts pinned to the big card** (`--override-tensor`). This is what
   makes (1) fit: each layer carries ~476 MiB of expert weights, far more than
   the 8 GiB card could hold for 32 layers. A narrow first-match-wins exception
   keeps two layers' experts local to relieve the other card.
3. **MTP speculative decoding on.** Draft acceptance on real source code
   measured 68–82%, and the gain *grows* with depth because each accepted token
   amortises an increasingly expensive attention step.
4. **Prompt cache raised to 32 GiB** (`--cache-ram 32768`). The 8 GiB default
   held only 3–5 contexts of this size and evicted on *every* large request —
   see the gotcha below, which was by far the largest single win in the file.

### Benchmark

Measured against a proportional split at ~122K populated tokens of real C++:

| | prefill | decode |
|---|---|---|
| Proportional split | 312.97 tok/s | 13.83 tok/s |
| Attention-aware split | **734.95 tok/s** | **25.87 tok/s** |

With MTP on, decode at 227K reaches 32.81 tok/s — i.e. it degrades only
slightly from its short-context value, because speculation absorbs most of the
per-token attention cost.

### In production

Benchmarks turned out to be the easy part. The figures below are from a real
agentic code-review session against a Rust codebase, 184 requests over two
hours, taken from the server's own `/metrics` and logs — before and after the
prompt cache was sized correctly (item 4 above, and the gotcha below).

| | `--cache-ram` 8192 (default) | `--cache-ram` 32768 |
|---|---|---|
| Requests needing a full reprefill | **17 of 17** | **8 of 184** |
| Median new tokens per request | 78 809 | **1 896** |
| Median wait for a cache-served request | — | **3.0 s** |
| Median wait when a reprefill is needed | **116 s** | 53.9 s |
| Prompt-token reuse | ~0% on large requests | **92.9%** |
| Share of wall time spent in prefill | ~80% | **~26%** |
| Cache evictions | one per large request | 9 in two hours |

Decode held 25.4–67.1 tok/s (median 49.2) across the session, the low end
corresponding to requests at ~258K context. Prefill on genuinely new tokens ran
at a median 573–851 tok/s.

Speculation is also visible at runtime, which is the cleanest confirmation it is
earning its place:

```
llamacpp:tokens_predicted_total  98718
llamacpp:n_decode_total          45924     ->  2.15 tokens per decode step
```

With `--spec-draft-n-max 2` a step yields 1 + accepted, so 2.15 means roughly
58% of drafts are accepted on real source — close to the 68% measured on C++
fixtures.

## Gotchas worth knowing before you copy these

- **Device order is inverted.** llama.cpp enumerates CUDA devices in the
  opposite order to `nvidia-smi` on this host. `--tensor-split` is in
  llama.cpp's order; DCGM and `nvidia-smi` telemetry are not. Check the
  server's own startup line rather than guessing.
- **No GPU peer-to-peer.** `nvidia-smi topo -p2p r` reports `NS` both
  directions, so every cross-device hop is staged through system RAM over
  PCIe 3.0 x16. That makes the *number* of device transitions matter as much as
  the bytes.
- **`--hf-repo` is not pinned.** It resolves to whatever revision upstream
  currently serves, so a restart can silently download a different file and
  invalidate your baselines. `qwen40.yaml` loads by explicit local path for
  this reason.
- **Usable VRAM is below nameplate.** 7850 + 22905 MiB here, not 8192 + 24576.
- **Reasoning budget is load-bearing.** Without it these models can spend the
  whole token allowance inside the reasoning block and return empty content.
  Clients must also allow enough tokens for reasoning *plus* the answer.
- **The default prompt cache is far too small for agentic use, and it fails
  silently.** This was the single largest practical win in these files, worth
  far more than any placement tuning. At a 262144 context each stored prompt
  state measured 1419–2469 MiB, because the saved state bundles the speculation
  draft state and up to `--ctx-checkpoints` checkpoints alongside the KV. The
  8192 MiB default therefore holds only 3–5 contexts, and an agent session
  cycles through more than that — so every large request evicted the entry it
  was about to need. Seventeen of seventeen large requests reprefilled from
  scratch: a median 78809-token prompt and a **median 116-second wait**.

  **Nothing in the throughput figures shows this.** Decode and prefill rates
  both sat squarely on their benchmark values the whole time, because each
  individual prefill runs at full speed — there are just far too many of them.
  Eviction is also FIFO, not LRU, so a frequently used entry is no safer than a
  stale one, and the only dependable remedy is enough room that nothing needs
  evicting.

  Watch reuse, not throughput:

  ```sh
  curl -s localhost:8089/metrics | grep prompt_tokens
  docker logs qwen40 2>&1 | grep -c "making room for prompt cache entry"
  ```

  `prompt_tokens_cached_total` should dominate `prompt_tokens_total` — 92.9%
  reuse in the session above. A near-zero eviction count means the cache is
  sized correctly.

  Beware synthetic reuse tests. A single monotonically growing prompt reports
  ~98% reuse even at the broken default, because the scheduler discards the
  shorter previous entry as a prefix of the new one, so it occupies one slot
  forever and can never evict anything. Only competing, unrelated contexts
  exercise the limit.

- **Cache entries scale with context depth, so a cache that is right at 80K is
  wrong at 260K.** Two hours into the session above the working contexts had
  grown from ~84K to ~258K tokens, tripling each entry, and 32 GiB no longer
  held enough of them — evictions resumed and 8 requests reprefilled. If you
  work at the top of the window, either raise `--cache-ram` further or lower
  `--ctx-checkpoints` (32 by default) to shrink every entry at no RAM cost. Size
  the cache for the depth you actually reach, not the depth you start at.

- **Watch `n_tokens_max` against `--ctx-size`.** The same session reached 258071
  of 262144 tokens, 98.4% of the window, with no warning other than that gauge.
  Crossing it starts discarding earlier context. On this hardware 262144 is the
  ceiling with speculation on; 393216 loads only with it off, which costs the
  2.15× decode gain above.

  ```sh
  curl -s localhost:8089/metrics | grep n_tokens_max
  ```

## Verifying a deployment

```sh
docker compose -f qwen40.yaml up -d
curl -fsS http://localhost:8089/health
```

Then check the three things that actually go wrong in use, none of which show
up in throughput:

```sh
# 1. prompt reuse - cached should dominate processed
curl -s localhost:8089/metrics | grep prompt_tokens

# 2. cache evictions - near zero over a working session
docker logs qwen40 2>&1 | grep -c "making room for prompt cache entry"

# 3. headroom against the context ceiling
curl -s localhost:8089/metrics | grep n_tokens_max
```

To confirm the placement actually took effect, uncomment the `-lv 5` lines in
the compose file, restart, and check which device each attention layer's KV
cache landed on:

```sh
docker logs qwen40 2>&1 | grep 'common_param:   - CUDA'
docker logs qwen40 2>&1 | grep -E 'llama_kv_cache: layer +[0-9]+: dev'
```
