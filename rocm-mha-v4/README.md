# rocm-mha-v4 evidence

Qwen-Image 2.1 text-to-image and MiniMax-H3 video generation on AMD Instinct MI350 (gfx950), one node, the same 8 GPUs in the same order for every run. Software: vLLM 0.34.0, torch 2.14.0+git4a9b2df (ROCm), AITER `ea52533`, amdgpu driver 7.2.4.

The PR head is on current main, which needs vLLM 0.35, so the PR's commits were tested and measured on upstream main from before the vLLM 0.35 upgrade:

- `366ceaeef` = `ccb8246ef` + the 30 commits of this PR (the same patch as the PR head): tests, the per-format check, and the `qwen-mha-rework` and `qwen-fp8` runs.
- `906c7685b` = `ccb8246ef` + the first 28 commits of this PR: the FLASH_ATTN and AITER_MHA_V4 pairs. The last two commits remove the optional SP padding mask flag and change how masks and `kv_splits` are routed; `qwen-mha-rework` repeats `qwen-mha` at `366ceaeef` and gives the same image, byte for byte.

## Runs

All runs use Ulysses 8 and regional `torch.compile`; only the attention backend differs within each group.

| run | revision | model | attention backend |
|---|---|---|---|
| qwen-fa | `906c7685b` | Qwen-Image 2.1 | FLASH_ATTN (platform default) |
| qwen-mha | `906c7685b` | Qwen-Image 2.1 | AITER_MHA_V4, `format: bf16`, `kv_splits: auto` |
| qwen-mha-rework | `366ceaeef` | Qwen-Image 2.1 | AITER_MHA_V4, `format: bf16`, `kv_splits: auto` |
| qwen-fp8 | `366ceaeef` | Qwen-Image 2.1 | AITER_MHA_V4, `format: fp8`, `kv_splits: auto` |
| minimax-fa | `906c7685b` | MiniMax-H3 | FLASH_ATTN (platform default) |
| minimax-mha | `906c7685b` | MiniMax-H3 | AITER_MHA_V4, `format: bf16`, `kv_splits: auto` |
| minimax-fa-eager | `906c7685b` | MiniMax-H3 | FLASH_ATTN with `--enforce-eager` (sensitivity reference, 1 request) |

## Commands

```bash
# Qwen-Image 2.1
vllm-omni serve Qwen/Qwen-Image-2.1 --omni --port 8098 --usp 8 --diffusion-attention-backend FLASH_ATTN
vllm-omni serve Qwen/Qwen-Image-2.1 --omni --port 8098 --usp 8 --diffusion-attention-config '{"default":{"backend":"AITER_MHA_V4","aiter_mha_v4":{"format":"bf16","kv_splits":"auto"}}}'
# qwen-fp8: the same with "format":"fp8"
# requests: 2 warm-up, then 10 timed
curl -X POST http://localhost:8098/v1/images/generations -H "Content-Type: application/json" -d '{"prompt": "A cat holding a sign that says hello world", "size": "2048x2048", "num_inference_steps": 40, "guidance_scale": 1.0, "seed": 42}'

# MiniMax-H3
vllm-omni serve MiniMaxAI/MiniMax-H3 --omni --port 8098 --task-type fl2va --usp 8 --text-encoder-tp-size 8 --vae-patch-parallel-size 8 --trust-remote-code --diffusion-attention-backend FLASH_ATTN
vllm-omni serve MiniMaxAI/MiniMax-H3 --omni --port 8098 --task-type fl2va --usp 8 --text-encoder-tp-size 8 --vae-patch-parallel-size 8 --trust-remote-code --diffusion-attention-config '{"default":{"backend":"AITER_MHA_V4","aiter_mha_v4":{"format":"bf16","kv_splits":"auto"}}}'
# minimax-fa-eager: the FLASH_ATTN command with --enforce-eager
# requests: 1 warm-up, then 5 timed (minimax-fa-eager: 1 request)
curl -X POST http://localhost:8098/v1/videos/sync -F "prompt=A cat flying through the universe on a broom, playing rap music from his boombox" -F "height=768" -F "width=1344" -F "num_frames=124" -F "fps=24" -F "aspect_ratio=16:9" -F "num_inference_steps=50" -F "seed=42" -F 'extra_params={"task": "t2va"}' -o out.mp4
```

## Results

Time per request is the server's `stage_0_gen_ms`, with the client's wall time next to it; peak memory is the largest per-request value the server reports over the timed requests.

| run | server time, median (s) | min–max (s) | client wall time, median (s) | peak memory (MB) | delta against FLASH_ATTN (median server time) |
|---|---|---|---|---|---|
| qwen-fa (n=10) | 2.841 | 2.814–2.865 | 2.888 | 121198 |  |
| qwen-mha (n=10) | 2.767 | 2.745–2.780 | 2.815 | 121204 | -2.6% |
| qwen-mha-rework (n=10) | 2.758 | 2.726–2.790 | 2.806 | 121200 | -2.9% |
| qwen-fp8 (n=10) | 2.402 | 2.390–2.426 | 2.449 | 121196 | -15.5% |
| minimax-fa (n=5) | 30.584 | 30.088–30.815 | 30.592 | 84976 |  |
| minimax-mha (n=5) | 28.103 | 27.777–28.229 | 28.111 | 84952 | -8.1% |

qwen-mha and qwen-mha-rework differ by less than their run-to-run spread. In both MiniMax-H3 runs the request time rises by about 2% from the first to the fifth timed request; request by request, AITER_MHA_V4 is 7.7% to 8.4% faster.

In the AITER_MHA_V4 runs at `366ceaeef`, the server logs `AITER_MHA_V4 runs causal attention with AITER flash attention in BF16.`: the causal segments of Qwen-Image 2.1's attention run in BF16 in every format, and the other calls in MHA v4.

Output comparison:

- Qwen-Image 2.1, `bf16`: PSNR 42.9 dB between `qwen-fa.png` and `qwen-mha.png`. The `qwen-mha-rework` output is byte-identical to the `qwen-mha` output (both PNGs here are losslessly recompressed and have the same pixels).
- Qwen-Image 2.1, `fp8`: PSNR 15.0 dB against both `qwen-fa.png` and `qwen-mha.png`. The image shows the same subject and composition with the sign text written correctly; the cat's pose and the sign's position shift. FP8 operands change the sampling path more than a rounding difference does.
- MiniMax-H3, frames 0, 40, 80 and 120: FLASH_ATTN against AITER_MHA_V4 gives 24.9, 22.8, 23.0 and 20.6 dB. For scale, the same FLASH_ATTN kernel with and without `torch.compile` (`minimax-fa` against `minimax-fa-eager`), a rounding-only change, gives 23.3, 23.1, 23.0 and 20.2 dB on the same frames. The videos show the same scene and motion.
- Earlier runs on an earlier revision of these commits (backend name `AITER_QUANT_ATTN`, the same `bf16` format, and the packed Ulysses exchange) gave frames identical to `minimax-fa` and `minimax-mha`, so each backend reproduces its output and the difference between them is the kernels' rounding, not run-to-run noise.

## Operand formats

`format_check.py` runs the backend once in every operand format that gfx950 supports, on random bf16 q/k/v of shape (1, 4096, 8, 128), non-causal, and compares each output with fp32 SDPA (`format_check.txt`, one GPU). It gave the same output at `906c7685b` and at `366ceaeef`. Every format runs and gives finite output, and the error grows as the operand precision drops: cosine similarity 0.999997 for `bf16`, 0.998 to 0.999 for `fp8`, `i8fp8`, `mxfp8`, `mxfp6` and `f8f6`, 0.992 for `f6f4` and 0.979 for `mxfp4`. Random inputs without structure are a hard case for low-bit formats; this check shows that each format runs, not its quality on a model.

## Files

- `qwen-*.png`, `minimax-*.mp4`: the outputs.
- `timings-*.json`: every request of a run (warm-up first): the server's stage durations, peak memory and the client's wall time; `timed_gen_seconds` holds the server time of the timed requests.
- `log-*.txt`: server command, compile, graph and backend-path messages, and the per-request result lines, filtered from the full run logs.
- `format_check.py`, `format_check.txt`: the per-format check and its output.
- `tests.txt`: at `366ceaeef`, `test_aiter_mha_v4.py`, `test_aiter_mha_v4_masks.py` (1 GPU) and `test_sp_plan_hooks.py`: 154 passed.
- `cpu_suite.txt`: the `tests/diffusion/attention` CPU suite at `366ceaeef` with the GPUs hidden: 1730 passed and 157 errors; the same 157 tests end in an error at `ccb8246ef` in this container.
