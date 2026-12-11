# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Flux3 under Ulysses SP on two real ranks, with sharded and with replicated text.

A small random-weight ``Flux3Transformer2DModel`` runs once on one rank and once at
Ulysses=2. The image stream is sharded across the ranks; the text is sharded when its
length divides by the SP size and is passed to attention as replicated joint tokens
otherwise. Both outputs must match the single-rank run.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.data import AttentionConfig, AttentionSpec, DiffusionParallelConfig, OmniDiffusionConfig

_TWO_CARD = hardware_marks(res={"cuda": "L4", "rocm": "MI325"}, num_cards=2)

_IMAGE_C = 128
_IMAGE_TOKENS = 8
_NUM_HEADS = 4
_AXES_DIM = (8, 8, 8, 8)
_CONFIG = dict(
    hidden_size=_NUM_HEADS * sum(_AXES_DIM),
    num_heads=_NUM_HEADS,
    depth=1,
    depth_single_blocks=2,
    depth_late_blocks=0,
    context_in_dim=32,
    vec_in_dim=16,
    mlp_ratio=2.0,
    axes_dim=_AXES_DIM,
    theta=100,
)


def _make_inputs(text_len: int, device: torch.device) -> tuple[tuple[torch.Tensor, ...], dict[str, torch.Tensor]]:
    torch.manual_seed(1234)
    ctx = torch.randn(1, text_len, _CONFIG["context_in_dim"], device=device)
    ctx_ids = torch.zeros(1, text_len, 4, device=device, dtype=torch.long)
    ctx_ids[..., 3] = torch.arange(text_len, device=device)
    vector = torch.randn(1, _CONFIG["vec_in_dim"], device=device)
    timesteps_ctx = torch.zeros(1, text_len, device=device)
    image_ids = torch.zeros(1, _IMAGE_TOKENS, 4, device=device, dtype=torch.long)
    image_ids[..., 1] = torch.arange(_IMAGE_TOKENS, device=device) // 4
    image_ids[..., 2] = torch.arange(_IMAGE_TOKENS, device=device) % 4
    streams = dict(
        x_image=torch.randn(1, _IMAGE_TOKENS, _IMAGE_C, device=device),
        x_image_ids=image_ids,
        x_image_timesteps=torch.full((1, _IMAGE_TOKENS), 0.5, device=device),
    )
    return (ctx, ctx_ids, vector, timesteps_ctx), streams


def _worker(rank: int, world_size: int, text_len: int, init_method: str, queue) -> None:
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config

    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.distributed.parallel_state import (
        destroy_distributed_env,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm_omni.diffusion.forward_context import set_forward_context
    from vllm_omni.diffusion.models.flux3.flux3_transformer import Flux3Transformer2DModel
    from vllm_omni.platforms import current_omni_platform

    device = torch.device(f"{current_omni_platform.device_type}:{rank}")
    current_omni_platform.set_device(device)
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device=current_omni_platform.device_type))):
        init_distributed_environment(
            world_size=world_size, rank=rank, local_rank=rank, distributed_init_method=init_method
        )
        try:
            initialize_model_parallel(ulysses_degree=world_size)
            od_config = OmniDiffusionConfig(
                parallel_config=DiffusionParallelConfig(ulysses_degree=world_size),
                diffusion_attention_config=AttentionConfig(default=AttentionSpec(backend="TORCH_SDPA")),
            )
            with set_current_diffusion_config(od_config), set_forward_context(omni_diffusion_config=od_config):
                model = Flux3Transformer2DModel(**_CONFIG, od_config=od_config).to(device).eval()
            torch.manual_seed(7)
            with torch.no_grad():
                for name, param in sorted(model.named_parameters()):
                    if param.ndim > 1:
                        param.normal_(std=0.15)
                    else:
                        param.fill_(0.0 if name.endswith("bias") else 1.0)
            joint_lens: list[int] = []
            hook = model.single_blocks[0].register_forward_pre_hook(
                lambda module, args, kwargs: joint_lens.append(kwargs["hidden_states"].shape[1]), with_kwargs=True
            )
            args, streams = _make_inputs(text_len, device)
            with torch.no_grad(), set_forward_context(omni_diffusion_config=od_config):
                output = model(*args, **streams)["x_image"]
            hook.remove()
            queue.put(dict(rank=rank, output=output.float().cpu().clone(), joint_len=joint_lens[0]))
        finally:
            destroy_distributed_env()


def _run(world_size: int, text_len: int, rendezvous: Path) -> list[dict]:
    ctx = torch.multiprocessing.get_context("spawn")
    with ctx.Manager() as manager:
        queue = manager.Queue()
        torch.multiprocessing.spawn(_worker, args=(world_size, text_len, rendezvous.as_uri(), queue), nprocs=world_size)
        return sorted((queue.get() for _ in range(world_size)), key=lambda report: report["rank"])


@pytest.mark.core_model
@pytest.mark.diffusion
@pytest.mark.parallel
@pytest.mark.parametrize(("text_len", "text_sharded"), [(4, True), (5, False)])
@pytest.mark.parametrize("world_size", [pytest.param(2, marks=_TWO_CARD)])
def test_flux3_ulysses2_matches_one_rank(world_size: int, text_len: int, text_sharded: bool, tmp_path: Path):
    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"needs {world_size} GPUs")
    (baseline,) = _run(1, text_len, tmp_path / "baseline")
    reports = _run(world_size, text_len, tmp_path / "parallel")
    local_text = text_len // world_size if text_sharded else text_len
    for report in reports:
        rank = report["rank"]
        assert report["joint_len"] == _IMAGE_TOKENS // world_size + local_text, f"[rank {rank}] sharding"
        torch.testing.assert_close(report["output"], baseline["output"], rtol=1e-4, atol=1e-4, msg=f"[rank {rank}]")
