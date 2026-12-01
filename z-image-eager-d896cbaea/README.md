# Z-Image with --enforce-eager at base d896cbaea

8x AMD Instinct MI355X, one node, same command, node and GPUs for both runs (vLLM 0.34.0, torch 2.13.0, HIP 7.18).

Server (as logged): `vllm-omni serve Tongyi-MAI/Z-Image --omni --usp 8 --ulysses-mode advanced_uaa --enforce-eager --diffusion-attention-backend FLASH_ATTN`, environment `VLLM_OMNI_PACKED_QKV=1`. Request: prompt "A crowded beach", 1920x1088, 50 steps, guidance scale 4.0, seed 42; 1 warm-up and 3 measured requests.

| Side | Commit | Per request (s) | Mean ± stdev (s) | Image md5 |
|---|---|---|---|---|
| base | `d896cbaea` | 5.973, 5.970, 5.960 | 5.968 ± 0.007 | `d21fa049b2f384033cb574829d92baad` |
| rocm-qknorm-rope | `2b4e4cdb7` | 5.814, 5.807, 5.786 | 5.802 ± 0.014 | `d21fa049b2f384033cb574829d92baad` |

Without `torch.compile` the two images are byte-identical: the fused kernel reproduces the ROCm unfused chain exactly in this pipeline. The divergence seen with `torch.compile` therefore comes from the compiled unfused chain, which Inductor generates with its own reduction order, and not from the fused kernel. The eager timing (3 requests per side) is indicative only.
