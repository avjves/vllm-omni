# MiniMax-H3 evidence at base d896cbaea

8x AMD Instinct MI355X, one node (vLLM 0.34.0, torch 2.13.0, HIP 7.18). All runs used the same command, node and GPUs.

Run identities (run id, commit, GPUs, exact client command): `run-identity.txt`. The client is our benchmark script; the server command and request below are what it sends.

Server (as logged): `vllm-omni serve MiniMaxAI/MiniMax-H3 --omni --task-type fl2va --usp 8 --text-encoder-tp-size 8 --vae-patch-parallel-size 8 --trust-remote-code --diffusion-attention-backend FLASH_ATTN`, without `--enforce-eager` (`torch.compile` on), environment `VLLM_OMNI_PACKED_QKV=1` on every run.

Request: text-to-video-and-audio, prompt "A cat flying through the universe on a broom, playing rap music from his boombox", 1344x768, 124 frames at 24 fps, 50 steps, seed 42. 1 warm-up request, then 5 measured requests (`timings-*.json`, seconds per request, server-reported generation time). Peak memory is the per-request value the server reports.

| Side | Commit | Mean ± stdev (s) | vs base | Peak memory (MB) | Video PSNR vs base (dB) | Files |
|---|---|---|---|---|---|---|
| base (upstream main) | `d896cbaea` | 28.030 ± 0.014 | | 84820 | | `*-base.*` |
| packed-pad-segment | `e73acaa6c` | 27.323 ± 0.026 | −2.5% | 84820 | 46.2 | `*-pad.*` |
| packed-qkv-kernels | `a27ecc65f` | 27.615 ± 0.035 | −1.5% | 84820 | 46.2 | `*-qkv.*` |
| rocm-qknorm-rope | `af6e83fb3` | 27.487 ± 0.006 | −1.9% | 84820 | 25.3 | `*-qknorm.*` |
| isolation: base + ROCm mask-free enable only (packed-pad-segment's `supports_packed_mask_free` line) | `aaba0f1c6` | 27.994 ± 0.016 | −0.1% | 84820 | 46.2 | `*-pad-rocm.*` |
| isolation: base + strided-view return only (packed-qkv-kernels without the kernels) | `33cd3d211` | 27.796 ± 0.025 | −0.8% | 84820 | 46.2 | `*-qkv-views.*` |

The isolation variants are local commits on top of `d896cbaea`; their full diffs are `isolation-pad-rocm-aaba0f1c6.patch` and `isolation-qkv-views-33cd3d211.patch`.

Repeat runs for run-to-run variation: `minimax-base-repeat.mp4` (upstream `4b1406c06`, one commit before `d896cbaea` and identical on this path) and `minimax-qknorm-repeat.mp4` (rocm-qknorm-rope rebased one commit earlier, same change); see `run-identity.txt`.

`output-comparison.txt` has video PSNR and audio SNR/correlation for every pair, produced by `../tools/compare_outputs.py`. Run-to-run variation of this command is about 46 dB video PSNR and 19 to 21 dB audio SNR (correlation 0.994 to 0.996). packed-pad-segment, packed-qkv-kernels and both isolation variants are within that range (46.2 dB, 18.8 to 19.5 dB). rocm-qknorm-rope gives 25.3 dB video PSNR and 12.8 dB audio SNR (correlation 0.974) against the base, while two runs of it agree with each other like two base runs do (46.1 dB, 20.9 dB).

Each video is 1344x768, 124 frames at 24 fps, with a 32 kHz audio track. Run-to-run variation is about 46 dB: two upstream runs of this command (at `4b1406c06` and `d896cbaea`, which do not differ on this path) give 46.2 dB, and two runs of the rocm-qknorm-rope change give 46.1 dB. The fused Q/K norm + RoPE kernel rounds differently from the unfused chain, and the sampled trajectory diverges over 50 steps: the scene, subject and motion match, small details differ (`frames-base-vs-qknorm.png`: frames at 0.5 s, 2.5 s and 4.5 s, base on top).
