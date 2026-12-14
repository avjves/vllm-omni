# flux3-sp evidence

FLUX.3 Klein base text-to-image on AMD Instinct MI350 (gfx950), one node, the same 8 GPUs in the same order for every run. Software: vLLM 0.34.0, torch 2.14.0+git4a9b2df (ROCm), AITER `ea52533`, amdgpu driver 7.2.4.

The PR head is on current main, which needs vLLM 0.35, so the change was measured as the same commit cherry-picked onto upstream main from before the vLLM 0.35 upgrade.

## Runs

| run | revision | parallelism | GPUs busy |
|---|---|---|---|
| cfg2-u1 | `ccb8246ef` (upstream main; Flux3 does not shard the sequence there) | CFG parallel 2 | 2 |
| cfg2-tp4 | `ccb8246ef` | CFG parallel 2, tensor parallel 4 | 8 |
| cfg2-u4 | `64698ecda` = `ccb8246ef` + an earlier revision of this PR whose Flux3 code is functionally the same as the PR head | CFG parallel 2, Ulysses 4 | 8 |

cfg2-tp4 uses the 8 GPUs without sequence parallelism, as was possible before this PR; cfg2-u4 uses them with it.

## Commands

```bash
# cfg2-u1 (VAE patch parallelism is sized to the GPUs in use)
HF_HUB_OFFLINE=1 vllm-omni serve black-forest-labs/flux-3-image-klein-base --omni --port 8098 --cfg-parallel-size 2 --vae-patch-parallel-size 2 --stage-overrides '{"0":{"diffusion_use_graph":true}}'
# cfg2-tp4
HF_HUB_OFFLINE=1 vllm-omni serve black-forest-labs/flux-3-image-klein-base --omni --port 8098 --cfg-parallel-size 2 --vae-patch-parallel-size 8 --stage-overrides '{"0":{"diffusion_use_graph":true}}' --tensor-parallel-size 4
# cfg2-u4
HF_HUB_OFFLINE=1 vllm-omni serve black-forest-labs/flux-3-image-klein-base --omni --port 8098 --usp 4 --cfg-parallel-size 2 --vae-patch-parallel-size 8 --stage-overrides '{"0":{"diffusion_use_graph":true}}'

# requests: 1 warm-up, then 10 timed
curl -X POST http://localhost:8098/v1/images/generations -H "Content-Type: application/json" -d '{"prompt": "A cat standing on a sunlit windowsill, looking out at a quiet city street in the late afternoon.", "size": "2048x2048", "num_inference_steps": 50, "guidance_scale": 3.5, "seed": 42}'
```

Platform-default attention (FLASH_ATTN), regional `torch.compile`. `diffusion_use_graph` has no effect on Flux3 at these revisions.

## Results

Time per request is the server's `stage_0_gen_ms`, with the client's wall time next to it; peak memory is the largest per-request value the server reports over the timed requests. The denoising time is 50 steps divided by the median step rate of the progress bars of the timed requests. n=10 timed requests per run.

| run | server time, median (s) | min–max (s) | client wall time, median (s) | denoising, 50 steps (s) | peak memory (MB) | delta against cfg2-tp4 (median server time) |
|---|---|---|---|---|---|---|
| cfg2-u1 | 14.311 | 14.197–14.342 | 14.355 | 13.97 (3.58 it/s) | 29964 | +93.4% |
| cfg2-tp4 | 7.401 | 7.385–7.420 | 7.442 | 7.15 (7.00 it/s) | 22440 | |
| cfg2-u4 | 5.004 | 4.968–5.038 | 5.044 | 4.76 (10.50 it/s) | 27850 | -32.4% |

Almost all of the difference is in denoising; the rest of a request (encoding, VAE decode) takes 0.2 to 0.3 s in every run. Tensor parallelism holds a quarter of the transformer weights per GPU, so cfg2-tp4 has the lowest peak memory.

The images show the same scene: PSNR 41.0 dB between cfg2-tp4 and cfg2-u4, 36.1 dB between cfg2-u1 and cfg2-tp4, and 36.9 dB between cfg2-u1 and cfg2-u4. The runs split the work differently across GPUs, so the bf16 rounding differs; the 2-GPU parity test matches the single-rank output to 1e-4 in fp32.

## Files

- `cfg2-u1.png`, `cfg2-tp4.png`, `cfg2-u4.png`: the output images (`cfg2-tp4.png` is losslessly recompressed; its pixels are those of the run output).
- `timings-*.json`: every request of a run (warm-up first): the server's stage durations, peak memory and the client's wall time; `timed_gen_seconds` holds the server time of the 10 timed requests.
- `log-*.txt`: server command, compile and graph messages, and the per-request result lines, filtered from the full run logs.
- `tests.txt`: at `17e239569` = `ccb8246ef` + this PR, `test_flux3_sp_parity.py` (2 GPUs) and `test_flux3_transformer.py`: 46 passed; then, with the GPUs hidden, the CPU tests of `test_flux3_pipeline.py`: 47 passed, 3 skipped.
