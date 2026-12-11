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

Measured against a proportional split at ~122K populated tokens of real C++:

| | prefill | decode |
|---|---|---|
| Proportional split | 312.97 tok/s | 13.83 tok/s |
| Attention-aware split | **734.95 tok/s** | **25.87 tok/s** |

With MTP on, decode at 227K reaches 32.81 tok/s — i.e. it degrades only
slightly from its short-context value, because speculation absorbs most of the
per-token attention cost.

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
- **The default prompt cache is far too small for agentic use, and fails
  silently.** At a 262144 context each stored prompt state measured
  1419–2469 MiB, because the state includes the speculation draft state and up
  to `--ctx-checkpoints` checkpoints as well as the KV. The 8192 MiB default
  therefore holds only 3–5 contexts. In a real code-review session every one of
  17 requests over 20K tokens triggered an eviction and reprefilled from
  scratch — a median 78809-token prompt and a **median 116-second wait**, for
  2678 seconds of prefill that should mostly have been cache hits. Throughput
  metrics look perfectly healthy while this happens, because each individual
  prefill runs at full speed. Eviction is FIFO, not LRU, so a hot entry is no
  safer than a cold one. Watch the counter, not the throughput:

  ```sh
  docker logs qwen40 2>&1 | grep -c "making room for prompt cache entry"
  ```

  Zero over a working session means the cache is sized correctly. Beware
  synthetic reuse tests: a single monotonically growing prompt shows ~98% reuse
  even at the broken default, because it never competes for a slot.

## Verifying a deployment

```sh
docker compose -f qwen40.yaml up -d
curl -fsS http://localhost:8089/health
```

To confirm the placement actually took effect, uncomment the `-lv 5` lines in
the compose file, restart, and check which device each attention layer's KV
cache landed on:

```sh
docker logs qwen40 2>&1 | grep 'common_param:   - CUDA'
docker logs qwen40 2>&1 | grep -E 'llama_kv_cache: layer +[0-9]+: dev'
```
