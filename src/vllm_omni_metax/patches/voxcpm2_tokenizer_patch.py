# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

import logging
from functools import wraps

logger = logging.getLogger(__name__)


def apply_voxcpm2_tokenizer_patch():
    from transformers import LlamaTokenizerFast

    loader = LlamaTokenizerFast.from_pretrained

    if getattr(loader, "_voxcpm2_patched", False):
        return

    original_load = loader.__func__

    @wraps(original_load, updated=())
    def from_pretrained(cls, *args, **kwargs):
        if cls.__name__ == "VoxCPM2Tokenizer":
            current_init = LlamaTokenizerFast.__init__

            if current_init.__module__ == "vllm_metax.patch.bugfix.tokenizer":
                native_init = getattr(
                    current_init, "__vllm_metax_patch__", {}
                ).get("transformers.LlamaTokenizerFast.__init__")

                if not callable(native_init):
                    raise RuntimeError(
                        "Cannot recover native Llama tokenizer initializer"
                    )

                def __init__(self, *args, **kwargs):
                    native_init(self, *args, **kwargs)
                    self._split_map = self._build_split_map()

                cls.__init__ = __init__

                logger.info(
                    "MetaX Omni: using native Llama tokenizer for VoxCPM2."
                )

        return original_load(cls, *args, **kwargs)

    from_pretrained._voxcpm2_patched = True
    LlamaTokenizerFast.from_pretrained = classmethod(from_pretrained)