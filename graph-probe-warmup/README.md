# graph-probe-warmup evidence

Z-Image with denoise-step graphs on AMD Instinct MI355X (vLLM 0.34.0, torch 2.13.0, HIP 7.18). Each pair ran on the same node and GPUs.

- base: vllm-omni `d896cbaea` (upstream main)
- fix: vllm-omni `aa9a57a1b` (this PR)

Server: `vllm-omni serve Tongyi-MAI/Z-Image --omni [parallel flags] --stage-overrides '{"0":{"diffusion_use_graph":true}}' --diffusion-attention-backend FLASH_ATTN`, with `torch.compile` enabled. Requests: prompt "A crowded beach", 50 steps, guidance scale 4.0, seed 42, 2 warm-up requests, then the measured requests (`timings-*.json`, seconds per request). Peak memory is the per-request value the server reports.

| Config | Side | Graph runner | Measured | Mean ± stdev (s) | Peak memory (MB) | Files |
|---|---|---|---|---|---|---|
| 8 GPUs (`--usp 2 --ring 2 --cfg-parallel-size 2`), 1920x1088 | base | capture failed on all 8 ranks, graphs disabled | 10 | 9.641 ± 0.007 | 53778 | `*-sp8-base.*` |
| | fix | 2 graphs captured per rank, replayed | 10 | 9.219 ± 0.018 | 31576 | `*-sp8-fix.*` |
| 1 GPU, 1920x1088 | base | capture failed, graphs disabled | 5 | 11.833 ± 0.020 | 26416 | `*-base.*` |
| | fix | 2 graphs captured, replayed | 5 | 11.837 ± 0.020 | 28354 | `*-fix.*` |
| 1 GPU, 1024x1024 | base | capture failed, graphs disabled | 5 | 5.400 ± 0.011 | 23300 | `*-1024-base.*` |
| | fix | 2 graphs captured, replayed | 5 | 5.386 ± 0.017 | 24498 | `*-1024-fix.*` |

In every pair the base and fix images are identical (PSNR infinite).
