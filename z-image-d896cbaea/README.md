# Z-Image evidence at base d896cbaea

8x AMD Instinct MI355X, one node (vLLM 0.34.0, torch 2.13.0, HIP 7.18). All runs used the same command, node and GPUs; two rounds, alternating base and PR.

Server (as logged): `vllm-omni serve Tongyi-MAI/Z-Image --omni --usp 8 --ulysses-mode advanced_uaa --diffusion-attention-backend FLASH_ATTN`, without `--enforce-eager` (`torch.compile` on), environment `VLLM_OMNI_PACKED_QKV=1` on every run.

Request: prompt "A crowded beach", 1920x1088, 50 steps, guidance scale 4.0, seed 42. 2 warm-up requests, then 25 measured requests (`timings-*.json`, seconds per request, server-reported generation time). Peak memory is the per-request value the server reports.

| Round | Side | Commit | Mean ± stdev (s) | Median (s) | Peak memory (MB) | Files |
|---|---|---|---|---|---|---|
| 1 | base | `d896cbaea` | 5.936 ± 0.016 | 5.940 | 25648 | `*-base-a.*` |
| 1 | rocm-qknorm-rope | `af6e83fb3` | 5.931 ± 0.014 | 5.933 | 25648 | `*-qknorm-a.*` |
| 2 | base | `d896cbaea` | 5.941 ± 0.019 | 5.939 | 25648 | `*-base-b.*` |
| 2 | rocm-qknorm-rope | `af6e83fb3` | 6.176 ± 0.735 | 5.940 | 25648 | `*-qknorm-b.*` |

In round 2 the first five measured requests of the PR run took 6.4 to 9.5 s and the remaining twenty 5.90 to 5.98 s; the median is unaffected. There is no measurable latency difference on this configuration.

Images: the two base runs are identical to each other, and the two PR runs are identical to each other (PSNR infinite). Base vs PR gives 29.1 dB: the fused kernel rounds differently from the unfused chain and the sampled trajectory diverges, with the same scene and layout and small differences in detail (`side-by-side-base-a-vs-qknorm-a.png`, base on the left).
