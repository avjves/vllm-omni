# graph-probe-warmup evidence

Z-Image with denoise-step graphs on 1x AMD Instinct MI355X (ROCm 7.18 HIP, vLLM 0.34.0, torch 2.13.0), same node and GPU for both sides.

- base: vllm-omni `d896cbaea` (upstream main)
- fix: vllm-omni `aa9a57a1b` (this PR)

Server: `vllm-omni serve Tongyi-MAI/Z-Image --omni --stage-overrides '{"0":{"diffusion_use_graph":true}}' --diffusion-attention-backend FLASH_ATTN`, with `torch.compile` enabled.

Requests: prompt "A crowded beach", 1920x1088, 50 steps, guidance scale 4.0, seed 42. 2 warm-up requests, then 5 measured requests (`timings-*.json`, seconds per request).

| Side | Graph runner | Mean ± stdev (s) | Peak memory (MB) | Output |
|---|---|---|---|---|
| base | capture failed, graphs disabled | 11.833 ± 0.020 | 26416 | zimage-base.png |
| fix | 2 graphs captured, replayed | 11.837 ± 0.020 | 28354 | zimage-fix.png |

The two images are identical (PSNR infinite). Log excerpts: `log-base.txt`, `log-fix.txt`.
