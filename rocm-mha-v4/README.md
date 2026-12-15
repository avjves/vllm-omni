# rocm-mha-v4 evidence

Qwen-Image 2.1 text-to-image and MiniMax-H3 text-to-audio-video generation on AMD Instinct MI350 (gfx950), one node, the same 8 GPUs in the same order for every run. Software: vLLM 0.34.0, torch 2.14.0+git4a9b2df (ROCm), AITER `ea52533`, amdgpu driver 7.2.4. Checkpoints (the cached Hugging Face revisions that every run loaded): `Qwen/Qwen-Image-2.1` at `d26bb61231c349cf6b7896fa83353113880e1ba3`, `MiniMaxAI/MiniMax-H3` at `12253298adb81e36757eabebb81d2ba1c0cc70cc`.

The PR head (`670d0d872`, 30 commits on `075a4ba3e`) is on current main, which needs vLLM 0.35, so the PR's commits were tested and measured on upstream main from before the vLLM 0.35 upgrade:

- `577c13086` = `ccb8246ef` + the 30 commits of this PR. `git diff ccb8246ef 577c13086` and `git diff 075a4ba3e 670d0d872` have the same `git patch-id --stable`. The tests, the per-format check and the five measured runs (`qwen-fa`, `qwen-mha`, `qwen-fp8`, `minimax-fa`, `minimax-mha`) ran at this revision, one after the other on the same day.
- `906c7685b` = `ccb8246ef` + the first 28 commits of this PR. Three earlier MiniMax-H3 runs at this revision are kept as references: `minimax-fa-eager`, `minimax-fa-earlier` and `minimax-mha-earlier`. The last two commits do not change FLASH_ATTN or the MiniMax-H3 model code.

This PR does not change FLASH_ATTN, the attention layer or the two models: outside the new backend, it only adds the backend's registry entry, its ring-attention rejection, its typed config and the platform's `get_gfx_arch()`. So the FLASH_ATTN runs also stand for the code without this PR.

## Runs

All runs use Ulysses 8 and regional `torch.compile` unless noted; only the attention backend differs within each group.

| run | revision | model | attention backend |
|---|---|---|---|
| qwen-fa | `577c13086` | Qwen-Image 2.1 | FLASH_ATTN (platform default) |
| qwen-mha | `577c13086` | Qwen-Image 2.1 | AITER_MHA_V4, `format: bf16`, `kv_splits: auto` |
| qwen-fp8 | `577c13086` | Qwen-Image 2.1 | AITER_MHA_V4, `format: fp8`, `kv_splits: auto` |
| minimax-fa | `577c13086` | MiniMax-H3 | FLASH_ATTN (platform default) |
| minimax-mha | `577c13086` | MiniMax-H3 | AITER_MHA_V4, `format: bf16`, `kv_splits: auto` |
| minimax-fa-eager | `906c7685b` | MiniMax-H3 | FLASH_ATTN with `--enforce-eager` (sensitivity reference, 1 request) |
| minimax-fa-earlier | `906c7685b` | MiniMax-H3 | FLASH_ATTN, the `minimax-fa` command (run-to-run reference) |
| minimax-mha-earlier | `906c7685b` | MiniMax-H3 | AITER_MHA_V4, the `minimax-mha` command (run-to-run reference) |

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

The server command of each run is in its `log-*.txt`.

## Results

Time per request is the server's `stage_0_gen_ms`, with the client's wall time next to it; peak memory is the largest per-request value the server reports over the timed requests.

| run | server time, median (s) | min–max (s) | client wall time, median (s) | peak memory (MB) | delta against FLASH_ATTN (median server time) |
|---|---|---|---|---|---|
| qwen-fa (n=10) | 2.837 | 2.805–2.866 | 2.883 | 121200 |  |
| qwen-mha (n=10) | 2.765 | 2.735–2.783 | 2.807 | 121200 | -2.5% |
| qwen-fp8 (n=10) | 2.420 | 2.395–2.460 | 2.464 | 121200 | -14.7% |
| minimax-fa (n=5) | 30.128 | 29.812–30.225 | 30.136 | 84976 |  |
| minimax-mha (n=5) | 27.818 | 27.566–27.912 | 27.826 | 84952 | -7.7% |

In both MiniMax-H3 runs the request time rises from the first to the fifth timed request, by 1.4% with FLASH_ATTN and 1.3% with AITER_MHA_V4; request by request, AITER_MHA_V4 is 7.5% to 7.7% faster.

In `qwen-mha` and `qwen-fp8` the server logs `AITER_MHA_V4 runs causal attention with AITER flash attention in BF16.` once: the causal segments of Qwen-Image 2.1's attention run in BF16 in every format, and the other calls in MHA v4. The MiniMax-H3 runs log no fallback warning.

## Output comparison

Qwen-Image 2.1:

- `bf16`: PSNR 42.9 dB between `qwen-fa.png` and `qwen-mha.png`.
- `fp8`: PSNR 15.0 dB against both `qwen-fa.png` and `qwen-mha.png`. The image shows the same subject and composition with the sign text written correctly; the cat's pose and the sign's position shift. FP8 operands change the sampling path more than a rounding difference does.
- The PNGs here are losslessly recompressed from the server output; the pixels are unchanged.

MiniMax-H3 (`av_check.py`, output in `av_check.txt`):

- Every MP4 has an H.264 video stream of 124 frames at 24 fps (5.167 s, 1344x768) and an AAC audio stream at 32 kHz, 2 channels, 5.175 s; both streams start at 0, and the audio is 8.3 ms longer than the video, less than one frame. Every pair has the same sample rate, channel count and decoded length (165888 samples), and in every pair the audio waveforms correlate best at a lag of 0 samples (searched within ±100 ms): AITER_MHA_V4 does not shift the audio against FLASH_ATTN.

| pair | video PSNR, all 124 frames: mean / minimum (dB) | frames 0, 40, 80, 120 (dB) | audio SNR (dB) | audio cosine |
|---|---|---|---|---|
| minimax-fa vs minimax-mha | 22.8 / 20.0 | 24.9, 22.8, 23.0, 20.6 | 9.45 | 0.942 |
| minimax-fa vs minimax-fa-eager (`torch.compile` on and off, a rounding-only change) | 22.6 / 19.2 | 23.3, 23.1, 23.0, 20.2 | 9.68 | 0.946 |
| minimax-fa vs minimax-fa-earlier (the same command at `906c7685b`) | identical | identical | 16.96 | 0.990 |
| minimax-mha vs minimax-mha-earlier (the same command at `906c7685b`) | identical | identical | 16.48 | 0.989 |

- FLASH_ATTN against AITER_MHA_V4 differs as much as the same FLASH_ATTN kernel with and without `torch.compile`, in the frames and in the audio. The videos show the same scene and motion.
- Each backend gives the same frames, bit for bit, at both revisions. The audio differs between the two runs of each command (SNR 16.5 to 17.0 dB, cosine 0.99), also with FLASH_ATTN, whose code and the MiniMax-H3 code are the same at both revisions: the audio is not bit-identical from run to run. So two audio tracks of the same command already differ at about 17 dB SNR; the difference between the backends and the difference between compile modes are both larger (about 9.5 dB SNR each) and of the same size.

## Operand formats

`format_check.py` runs the backend once in every operand format that gfx950 supports, on random bf16 q/k/v of shape (1, 4096, 8, 128), non-causal, and compares each output with fp32 SDPA (`format_check.txt`, one GPU). It gave the same output at `577c13086` as at `906c7685b`. Every format runs and gives finite output, and the error grows as the operand precision drops: cosine similarity 0.999997 for `bf16`, 0.998 to 0.999 for `fp8`, `i8fp8`, `mxfp8`, `mxfp6` and `f8f6`, 0.992 for `f6f4` and 0.979 for `mxfp4`. Random inputs without structure are a hard case for low-bit formats; this check shows that each format runs, not its quality on a model.

## Files

- `qwen-*.png`, `minimax-*.mp4`: the outputs.
- `timings-*.json`: every request of a run (warm-up first): the server's stage durations, peak memory and the client's wall time; `timed_gen_seconds` holds the server time of the timed requests, and `code` the revision.
- `log-*.txt`: server command, compile, graph and backend-path messages, and the per-request result lines, filtered from the full run logs.
- `av_check.py`, `av_check.txt`: the MiniMax-H3 stream facts and the video and audio comparisons above (needs ffmpeg and numpy).
- `format_check.py`, `format_check.txt`: the per-format check and its output.
- `tests.txt`: at `577c13086`, `test_aiter_mha_v4.py`, `test_aiter_mha_v4_masks.py` (1 GPU) and `test_sp_plan_hooks.py`: 155 passed.
- `cpu_suite.txt`: the `tests/diffusion/attention` CPU suite with the GPUs hidden: at `577c13086` 1732 passed and 157 errors, at `ccb8246ef` 1662 passed and the same 157 errors in this container.
- `pre-commit.txt`: the repository's `pre-commit` hooks on the files that `075a4ba3e..670d0d872` changes: all pass.
