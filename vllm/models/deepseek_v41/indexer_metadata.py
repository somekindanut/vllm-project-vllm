# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 indexer metadata builder base."""

import torch

from vllm.v1.attention.backend import max_decode_query_len
from vllm.v1.attention.backends.mla import indexer as indexer_backend
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadataBuilder


def v41_indexer_requires_uniform_decodes(vllm_config) -> bool:
    """Whether the V4.1 indexer classifies decodes by a uniform length."""
    return not (
        indexer_backend._use_flattening(vllm_config)
        or indexer_backend._supports_varlen_paged_mqa_logits()
    )


class DeepseekV41IndexerMetadataBuilder(DeepseekV32IndexerMetadataBuilder):
    """V4.1 indexer metadata base, aligned with SWA/ShardQ decode bounds."""

    def __init__(self, *args, block_table_width: int, **kwargs) -> None:
        super().__init__(*args, block_table_width=block_table_width, **kwargs)
        # V4.1 SWA and ShardQ include drafter extra slots in max_decode_query_len.
        self.decode_threshold = max_decode_query_len(self.vllm_config)
        scheduler_config = self.vllm_config.scheduler_config
        self.arange_buffer = torch.arange(
            max(
                scheduler_config.max_num_seqs * self.decode_threshold,
                scheduler_config.max_num_batched_tokens,
            ),
            dtype=torch.int32,
            device=self.device,
        )
        max_decode_tokens = min(
            scheduler_config.max_num_seqs * self.decode_threshold,
            scheduler_config.max_num_batched_tokens,
        )
        self.expanded_block_table_buffer = torch.zeros(
            (max_decode_tokens, block_table_width),
            dtype=torch.int32,
            device=self.device,
        )
