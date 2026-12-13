# SPDX-License-Identifier: Apache-2.0
"""Opt-in VSA dispatch scoped to MiniMax-H3 on vLLM-Omni 0.32."""

from __future__ import annotations

import functools
import logging

import torch

logger = logging.getLogger(__name__)
_PROVIDER = "metax_vsa"


def _can_use_native(vsa, device, dtype, head_size):
    if device.type != "cuda" or dtype != torch.bfloat16 or head_size != 128:
        return False
    if torch.compiler.is_compiling():
        return False
    with torch.cuda.device(device):
        return not torch.cuda.is_current_stream_capturing() and vsa.is_available(device)


def _install(h3, vsa, map_to_indices):
    """Wrap the two local imports, leaving the shared provider registry intact."""
    original_resolve = h3.resolve_block_sparse_provider
    original_forward = h3.block_sparse_attn_bshd
    if getattr(original_forward, "_metax_vsa", False) is True:
        return

    @functools.wraps(original_resolve)
    def resolve(provider, precision, device, dtype, head_size):
        if provider == "auto" and precision == "bf16" and _can_use_native(vsa, device, dtype, head_size):
            return _PROVIDER
        return original_resolve(provider, precision, device, dtype, head_size)

    @functools.wraps(original_forward)
    def forward(query, key, value, block_map, block_sizes, softmax_scale, *, provider="fastvideo", precision="bf16"):
        if provider == _PROVIDER:
            # Padded keys must not enter the softmax. Only H3 knows the actual
            # per-tile lengths, so check them before converting the route.
            if block_sizes is not None and (block_sizes == 64).all().item():
                ids, counts = map_to_indices(block_map)
                q, k, v = (t.transpose(1, 2).contiguous() for t in (query, key, value))
                output, _ = vsa.vsa_forward(q, k, v, ids, counts, 64, scale=softmax_scale, check=False)
                return output.transpose(1, 2).contiguous()
            provider = original_resolve("auto", precision, query.device, query.dtype, query.shape[-1])
        return original_forward(
            query, key, value, block_map, block_sizes, softmax_scale, provider=provider, precision=precision
        )

    forward._metax_vsa = True
    h3.block_sparse_attn_bshd = forward
    h3.resolve_block_sparse_provider = resolve


def apply_h3_vsa_patch():
    from vllm_metax import vsa
    from vllm_omni.diffusion.attention.ops.block_sparse import block_map_to_indices
    from vllm_omni.diffusion.models.minimax_h3.attention import fastvideo_h3

    _install(fastvideo_h3, vsa, block_map_to_indices)
    logger.info("Enabled optional MiniMax-H3 VSA dispatch for complete BF16 tiles.")
