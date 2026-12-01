# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Time the interleaved fused Q/K RMSNorm + RoPE kernel with 4 and 8 heads per program."""

import json
import os
import sys

import torch

from vllm_omni.diffusion.layers import fused_qk_norm_rope as mod

HEAD_DIM = 128
ITERS = 200


def run(tokens: int, heads: int, cuda_rms_norm: bool, heads_per_program: int):
    mod._INTERLEAVED_HEADS_PER_PROGRAM = heads_per_program
    gen = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn(tokens, heads, HEAD_DIM, device="cuda", dtype=torch.bfloat16, generator=gen)
    k = torch.randn(tokens, heads, HEAD_DIM, device="cuda", dtype=torch.bfloat16, generator=gen)
    qw = torch.randn(HEAD_DIM, device="cuda", dtype=torch.bfloat16, generator=gen)
    kw = torch.randn(HEAD_DIM, device="cuda", dtype=torch.bfloat16, generator=gen)
    angles = torch.rand(tokens, HEAD_DIM // 2, device="cuda", generator=gen) * 6.28
    table = torch.cat((angles.cos(), angles.sin()), dim=-1).to(torch.bfloat16)

    def call():
        return mod.fused_qk_norm_rope(q, k, qw, kw, table, 1e-6, interleaved=True, cuda_rms_norm=cuda_rms_norm)

    for _ in range(20):
        out = call()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(ITERS):
        call()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / ITERS, out


def main() -> None:
    assert mod.fused_qk_norm_rope_available(torch.device("cuda"), torch.bfloat16, HEAD_DIM, HEAD_DIM)
    rows = []
    for cuda_rms_norm in (False, True):
        for tokens in (1024, 4096, 8192):
            for heads in (24, 30, 48):
                us4, out4 = run(tokens, heads, cuda_rms_norm, 4)
                us8, out8 = run(tokens, heads, cuda_rms_norm, 8)
                same = all(torch.equal(a, b) for a, b in zip(out4, out8, strict=True))
                rows.append(
                    {
                        "cuda_rms_norm": cuda_rms_norm,
                        "tokens": tokens,
                        "heads": heads,
                        "us_4_heads": round(us4, 2),
                        "us_8_heads": round(us8, 2),
                        "speedup_4_vs_8": round(us8 / us4, 3),
                        "bitwise_equal": same,
                    }
                )
                print(json.dumps(rows[-1]), flush=True)
    out_dir = os.environ.get("FERRY_RUN_DIR", ".")
    with open(os.path.join(out_dir, "heads_per_program.json"), "w") as f:
        json.dump({"device": torch.cuda.get_device_name(0), "iters": ITERS, "rows": rows}, f, indent=1)
    print("device", torch.cuda.get_device_name(0), file=sys.stderr)


if __name__ == "__main__":
    main()
