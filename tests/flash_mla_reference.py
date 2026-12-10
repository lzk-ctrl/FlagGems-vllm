# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import torch

import flaggems_vllm

SUPPORTS_OUT = flaggems_vllm.vendor_name != "hygon"

try:
    if flaggems_vllm.vendor_name == "hygon":
        # Hygon vLLM binds the standalone provider in its attention backend.
        from flash_mla.flash_mla_interface import (
            flash_mla_with_kvcache,
            get_mla_metadata,
        )
    else:
        from vllm.plugins import load_general_plugins

        load_general_plugins()
        from vllm.v1.attention.ops.flashmla import (
            flash_mla_with_kvcache,
            get_mla_metadata,
        )

    HAS_FLASHMLA = True
except ImportError:
    HAS_FLASHMLA = False


def run_flash_mla_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: torch.Tensor | None,
    cache_seqlens: torch.Tensor | None,
    head_dim_v: int,
    *,
    out: torch.Tensor | None = None,
    **kwargs: torch.Tensor | bool | float | str | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if SUPPORTS_OUT and out is not None:
        kwargs["out"] = out
    else:
        # The DTK provider allocates its output; keep this native cost in timing.
        pass
    metadata, _ = get_mla_metadata()
    return flash_mla_with_kvcache(
        q, k_cache, block_table, cache_seqlens, head_dim_v, metadata, **kwargs
    )
