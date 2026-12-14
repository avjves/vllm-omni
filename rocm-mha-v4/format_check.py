# SPDX-License-Identifier: Apache-2.0
"""Run the AITER MHA v4 backend in every operand format of this GPU and compare each output with fp32 SDPA."""

import torch
import torch.nn.functional as F

from vllm_omni.diffusion.attention.backends import aiter_mha_v4
from vllm_omni.platforms import current_omni_platform

HEADS, HEAD_DIM, SEQ = 8, 128, 4096
FORMATS = {
    "gfx950": ("bf16", "fp8", "i8fp8", "mxfp8", "mxfp4", "mxfp6", "f6f4", "f8f6"),
    "gfx942": ("fp8", "i8fp8"),
}

arch = current_omni_platform.get_gfx_arch()
print(f"arch {arch}, q/k/v (1, {SEQ}, {HEADS}, {HEAD_DIM}) bf16, non-causal")
generator = torch.Generator(device="cuda").manual_seed(0)
query, key, value = (
    torch.randn((1, SEQ, HEADS, HEAD_DIM), device="cuda", dtype=torch.bfloat16, generator=generator) for _ in range(3)
)
reference = F.scaled_dot_product_attention(
    query.transpose(1, 2).float(),
    key.transpose(1, 2).float(),
    value.transpose(1, 2).float(),
    scale=HEAD_DIM**-0.5,
).transpose(1, 2)
for format_name in FORMATS[arch]:
    impl = aiter_mha_v4.AiterMhaV4Impl(
        num_heads=HEADS,
        head_size=HEAD_DIM,
        softmax_scale=HEAD_DIM**-0.5,
        causal=False,
        num_kv_heads=HEADS,
        qkv_layout="BSHD",
        backend_kwargs={"format": format_name},
    )
    with torch.inference_mode():
        out = impl.forward_hip(query, key, value).float()
    error = out - reference
    relative_rms = (error.pow(2).mean().sqrt() / reference.pow(2).mean().sqrt()).item()
    cosine = F.cosine_similarity(out.flatten(), reference.flatten(), dim=0).item()
    print(
        f"{format_name:6s} finite={bool(torch.isfinite(out).all())} relative_rms_error={relative_rms:.4f} "
        f"cosine={cosine:.6f} max_abs_error={error.abs().max().item():.4f}"
    )
