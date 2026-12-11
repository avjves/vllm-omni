# flux3-sp evidence

FLUX.3 Klein base text-to-image on AMD Instinct MI350 (gfx950), one node, the same 8 GPUs in the same order for both runs. Container `amdsiloai/pytorch-xdit-omni:v26.12-custom` (vLLM 0.34, torch 2.14.0+git4a9b2df, amdgpu driver 7.2.4).

The PR head is on current main, which needs vLLM 0.35, so the change was measured as the same commit cherry-picked onto upstream main from before the vLLM 0.35 upgrade.

## Runs

| run | revision | parallelism | GPUs busy |
|---|---|---|---|
| cfg2-u1 | `ccb8246ef` (upstream main; Flux3 has no sequence parallelism there) | CFG parallel 2, Ulysses 1 | 2 |
| cfg2-u4 | `64698ecda` = `ccb8246ef` + an earlier revision of this PR whose Flux3 code is functionally the same as the PR head | CFG parallel 2, Ulysses 4 | 8 |

## Commands

```bash
# cfg2-u1 (the runner sizes VAE patch parallelism to the GPUs in use)
HF_HUB_OFFLINE=1 vllm-omni serve black-forest-labs/flux-3-image-klein-base --omni --port 8098 --cfg-parallel-size 2 --vae-patch-parallel-size 2 --stage-overrides '{"0":{"diffusion_use_graph":true}}'
# cfg2-u4
HF_HUB_OFFLINE=1 vllm-omni serve black-forest-labs/flux-3-image-klein-base --omni --port 8098 --usp 4 --cfg-parallel-size 2 --vae-patch-parallel-size 8 --stage-overrides '{"0":{"diffusion_use_graph":true}}'

# requests: 1 warm-up, then 10 timed
curl -X POST http://localhost:8098/v1/images/generations -H "Content-Type: application/json" -d '{"prompt": "A cat standing on a sunlit windowsill, looking out at a quiet city street in the late afternoon.", "size": "2048x2048", "num_inference_steps": 50, "guidance_scale": 3.5, "seed": 42}'
```

Platform-default attention (FLASH_ATTN), regional `torch.compile`. `diffusion_use_graph` has no effect on Flux3 at these revisions.

## Results

Time per request is the server's `stage_0_gen_ms`, with the client's wall time next to it; peak memory is the largest per-request value the server reports over the timed requests. The denoising time comes from the 50-step progress bars in the logs. n=10 timed requests per run.

| run | server time, mean ± stdev (s) | client wall time (s) | denoising, 50 steps (s) | peak memory (MB) | delta (server time) |
|---|---|---|---|---|---|
| cfg2-u1 | 14.295 ± 0.044 | 14.337 ± 0.046 | 14.0 (3.57 it/s) | 29964 | |
| cfg2-u4 | 5.006 ± 0.022 | 5.045 ± 0.025 | 4.8 (10.46 it/s) | 27850 | -65.0% |

The images show the same scene (PSNR 36.9 dB). The two runs split the attention work differently across GPUs (Ulysses 4 shards the sequence, Ulysses 1 does not), so the bf16 rounding differs; the 2-GPU parity test matches the single-rank output to 1e-4 in fp32.

## Files

- `cfg2-u1.png`, `cfg2-u4.png`: the output images.
- `timings-*.json`: every request of a run (warm-up first): the server's stage durations, peak memory and the client's wall time; `timed_gen_seconds` holds the server time of the 10 timed requests.
- `log-*.txt`: server command, compile and graph messages, and the per-request result lines, filtered from the full run logs.
- `tests.txt`: `test_flux3_sp_parity.py` (2 GPUs) and `test_flux3_transformer.py` at `dceb8ea86` = `ccb8246ef` + this PR: 47 passed.
