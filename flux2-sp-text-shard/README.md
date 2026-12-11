# flux2-sp-text-shard evidence

FLUX.2-dev image edit with Ulysses sequence parallelism on 8x AMD Instinct MI350 (gfx950), one node, the same 8 GPUs in the same order for every run. Container `amdsiloai/pytorch-xdit-omni:v26.12-custom` (vLLM 0.34, torch 2.14.0+git4a9b2df, amdgpu driver 7.2.4).

The PR head is on current main, which needs vLLM 0.35, so the change was measured as the same production code cherry-picked onto older upstream main revisions that run on vLLM 0.34.

## Pairs

| pair | attention | before | after |
|---|---|---|---|
| fa | FLASH_ATTN (platform default), default Ulysses exchange | `ccb8246ef` (upstream main) | `fdcee8c00` = `ccb8246ef` + this PR |
| aiter | AITER_QUANT_ATTN BF16, packed Ulysses exchange (`VLLM_OMNI_PACKED_QKV=1`) | `dcbaa0967` = upstream main `97578a9e0` + 27 commits: the #7203 commits, the AITER MHA v4 extension commits (spans and masks, KV-split count, per-role `aiter_quant`) and a timing change that adds `pipeline_forward_ms` | `e6a6f7c6b` = `dcbaa0967` + this PR |

## Commands

```bash
# fa pair
vllm-omni serve black-forest-labs/FLUX.2-dev --omni --port 8098 --usp 8 --stage-overrides '{"0":{"diffusion_use_graph":true}}'
# aiter pair
VLLM_OMNI_PACKED_QKV=1 vllm-omni serve black-forest-labs/FLUX.2-dev --omni --port 8098 --usp 8 --stage-overrides '{"0":{"diffusion_use_graph":true}}' --diffusion-attention-config '{"default":{"backend":"AITER_QUANT_ATTN","aiter_quant":{"format":"bf16","kv_splits":"auto"}}}'

# requests: 5 warm-up, then 25 timed
curl -s -X POST http://localhost:8098/v1/images/edits -F "prompt=Add a cool hat to the cat" -F "size=1024x1024" -F "num_inference_steps=50" -F "guidance_scale=4.0" -F "seed=42" -F "image=@input-cat.png" | jq -r '.data[0].b64_json' | base64 -d > out.png
```

`torch.compile` (regional) is on in all runs. `diffusion_use_graph` has no effect on FLUX.2 at these revisions; the logs say so. The input image is 1024x704, so a request has 4,096 output-image tokens, 2,816 input-image tokens and 512 text tokens.

## Results

Time per request is the server's `stage_0_gen_ms`, with the client's wall time next to it; peak memory is the largest per-request value the server reports. n=25 timed requests per run.

| pair | side | server time, mean ± stdev (s) | median (s) | client wall time (s) | peak memory (MB) | delta (server time) |
|---|---|---|---|---|---|---|
| fa | before | 6.228 ± 0.035 | 6.233 | 6.243 ± 0.035 | 110548 | |
| fa | after | 4.705 ± 0.035 | 4.711 | 4.721 ± 0.035 | 110552 | -24.4% |
| aiter | before | 6.113 ± 0.039 | 6.124 | 6.129 ± 0.039 | 110526 | |
| aiter | after | 4.629 ± 0.027 | 4.637 | 4.643 ± 0.027 | 110552 | -24.3% |

Image PSNR, after against before: 50.3 dB (fa), 45.1 dB (aiter). For scale, swapping only the attention kernel on the same code (fa against aiter) gives 55.0 dB before and 47.0 dB after this change.

## Files

- `fa-*.png`, `aiter-*.png`: the output images. `input-cat.png`: the edit input.
- `timings-*.json`: every request of a run (warm-up first): the server's stage durations, peak memory and the client's wall time; `timed_gen_seconds` holds the server time of the 25 timed requests.
- `log-*.txt`: server command, compile and graph messages, and the per-request result lines, filtered from the full run logs.
- `tests.txt`: `test_flux2_sp_text_shard_parity.py` (2 GPUs, Ulysses 2 and Ring 2), `test_flux2_sp_text_shard.py` and `test_flux2_validation.py` at `1c610b104` = `ccb8246ef` + this PR: 25 passed.
