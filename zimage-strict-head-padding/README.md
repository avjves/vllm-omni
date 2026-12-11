# zimage-strict-head-padding evidence

Z-Image text-to-image with Ulysses 8 on 8x AMD Instinct MI350 (gfx950), one node, the same 8 GPUs in the same order for every run. Container `amdsiloai/pytorch-xdit-omni:v26.12-custom` (vLLM 0.34, torch 2.14.0+git4a9b2df, amdgpu driver 7.2.4).

The PR head is on current main, which needs vLLM 0.35, so the change was measured as the same commit cherry-picked onto upstream main from before the vLLM 0.35 upgrade.

## Runs

| run | revision | Ulysses mode |
|---|---|---|
| uaa | `ccb8246ef` (upstream main) | `advanced_uaa` (strict mode rejects 30 heads on 8 GPUs at this revision) |
| strict | `5b459e461` = `ccb8246ef` + an earlier revision of this PR (it also padded in `advanced_uaa` mode, which these runs do not use) | strict (default) |
| strict-repeat | `5b459e461` | strict, repeated for the run-to-run noise floor |

## Commands

```bash
# strict (the uaa run adds --ulysses-mode advanced_uaa)
vllm-omni serve Tongyi-MAI/Z-Image --omni --port 8098 --usp 8 --stage-overrides '{"0":{"diffusion_use_graph":true}}'

# requests: 2 warm-up, then 25 timed
curl -X POST http://localhost:8098/v1/images/generations -H "Content-Type: application/json" -d '{"prompt": "A crowded beach", "size": "1920x1088", "num_inference_steps": 50, "guidance_scale": 4.0, "seed": 42}'
```

Platform-default attention (FLASH_ATTN), regional `torch.compile`. The denoise-graph capture fails at this revision in every run (the sync probe runs on the first forward; #11499 addresses it), so all runs use compiled blocks without CUDA graphs.

## Results

Time per request is the server's `stage_0_gen_ms`, with the client's wall time next to it; peak memory is the largest per-request value the server reports over the timed requests. n=25 timed requests per run.

| run | server time, mean ± stdev (s) | median (s) | client wall time (s) | peak memory (MB) | delta (server time) |
|---|---|---|---|---|---|
| uaa | 6.117 ± 0.048 | 6.133 | 6.137 ± 0.048 | 25652 | |
| strict | 5.231 ± 0.032 | 5.243 | 5.252 ± 0.032 | 25652 | -14.5% |
| strict-repeat | 5.226 ± 0.032 | 5.233 | 5.245 ± 0.032 | 25652 | -14.6% |

The strict and strict-repeat images are byte-identical. The strict image against the uaa image: PSNR 28.7 dB, the same scene. Both modes give each GPU the same 4-head groups; in this configuration `advanced_uaa` all-gathers the local sequence lengths in every SP attention call (`_all_gather_int`, compile-disabled, with a host sync), which splits the compiled blocks, so the two modes likely run different compiled kernels.

## Files

- `uaa.png`, `strict.png`, `strict-repeat.png`: the output images.
- `timings-*.json`: every request of a run (warm-up first): the server's stage durations, peak memory and the client's wall time; `timed_gen_seconds` holds the server time of the 25 timed requests.
- `log-*.txt`: server command, compile and graph messages, and the per-request result lines, filtered from the full run logs.
- `tests.txt`: `test_z_image_strict_ulysses_parity.py` (2 GPUs), `test_z_image_ulysses_head_padding.py` and `test_zimage_tp_constraints.py` at `f176452cc` = `ccb8246ef` + this PR: 14 passed.
