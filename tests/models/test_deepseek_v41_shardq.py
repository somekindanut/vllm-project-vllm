# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 ShardQ run planning (vllm/models/deepseek_v41/shardq.py)."""

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata
from vllm.models.deepseek_v41 import shardq as dsv41_shardq
from vllm.v1.attention.ops import shardq

WORLD = 4
CPU = torch.device("cpu")


def _config(min_tokens: int = 1024, topk: int = 512, num_spec: int = 0):
    speculative_config = (
        SimpleNamespace(
            num_speculative_tokens=num_spec,
            parallel_drafting=False,
            max_num_new_slots_for_drafting=num_spec,
            enable_adaptive_verification=False,
        )
        if num_spec
        else None
    )
    return SimpleNamespace(
        speculative_config=speculative_config,
        num_speculative_tokens=num_spec,
        attention_config=SimpleNamespace(
            sparse_mla_shard_q_min_tokens=min_tokens,
            sparse_mla_shard_q_min_avg_context=None,
            hisparse_config=None,
        ),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(index_topk=topk),
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=None,
            max_prefill_cudagraph_capture_tokens=None,
            max_cudagraph_capture_size=None,
        ),
    )


@pytest.fixture
def tp_rank(monkeypatch):
    state = SimpleNamespace(rank=1)
    monkeypatch.setattr(
        shardq,
        "get_tp_group",
        lambda: SimpleNamespace(world_size=WORLD, rank_in_group=state.rank),
    )
    return state


def _plan_on_rank(cm, config, tp_rank, rank):
    """Rebuild the step's plan as `rank` sees it."""
    tp_rank.rank = rank
    if hasattr(cm, "_dsv41_shardq"):
        delattr(cm, "_dsv41_shardq")
    return dsv41_shardq.build_dsv41_shardq(cm, config, CPU)


def _metadata(seq_lens, query_lens):
    return create_common_attn_metadata(
        BatchSpec(seq_lens=seq_lens, query_lens=query_lens),
        block_size=16,
        device=CPU,
    )


def test_runs_follow_zigzag_chunks(tp_rank):
    """A rank's zigzag chunks become two prefill runs ending at their tokens."""
    seq_len = 32768
    query_len = 8192
    cm = _metadata([seq_len], [query_len])
    plan = dsv41_shardq.build_dsv41_shardq(cm, _config(), CPU)
    assert plan is not None
    sharded = plan.sharded_cm

    # Eight 1024-token chunks: rank 1 owns chunks 1 ([1024, 2048)) and 6
    # ([6144, 7168)).
    assert sharded.num_reqs == 2
    assert sharded.num_actual_tokens == 2048
    assert sharded.max_query_len == 1024
    assert sharded.seq_lens.tolist() == [26624, 31744]
    assert sharded.query_start_loc.tolist() == [0, 1024, 2048]

    expected = np.r_[np.arange(1024, 2048), np.arange(6144, 7168)]
    np.testing.assert_array_equal(
        sharded.slot_mapping.numpy(), cm.slot_mapping.numpy()[expected]
    )
    # The exchange metadata carries the whole step's tokens grouped by rank.
    assert plan.exchange.num_decode_tokens == 0
    assert sum(plan.exchange.num_tokens_per_rank) == query_len
    assert plan.exchange.token_ids.numel() == query_len
    # Every builder builds its own plan for the same step.
    again = dsv41_shardq.build_dsv41_shardq(cm, _config(), CPU)
    assert again is not None and again is not plan
    np.testing.assert_array_equal(
        again.sharded_cm.slot_mapping.numpy(), sharded.slot_mapping.numpy()
    )


def test_decode_prefix_stays_head_sharded(tp_rank):
    """Decode tokens stay in place; only the post-decode tokens are split."""
    cm = _metadata([1, 32768], [1, 4096])
    plan = dsv41_shardq.build_dsv41_shardq(cm, _config(), CPU)
    assert plan is not None
    assert plan.exchange.num_decode_tokens == 1
    # Rank 1 owns chunks 1 and 6 of the second request's eight chunks.
    assert plan.sharded_cm.seq_lens.tolist() == [29696, 32256]
    assert plan.sharded_cm.query_start_loc.tolist() == [0, 512, 1024]


def test_long_context_chunked_prefills_still_split(tp_rank):
    """A step made entirely of long-context chunks can use the lower floor."""
    cm = _metadata([32768] * 8, [1024] * 8)
    for rank in range(WORLD):
        assert _plan_on_rank(cm, _config(), tp_rank, rank) is not None


def test_short_step_stays_head_sharded(tp_rank):
    """Below the V4.1 internal step floor a short-context step does not pay
    back the exchanges."""
    cm = _metadata([2048], [2048])
    assert dsv41_shardq.build_dsv41_shardq(cm, _config(), CPU) is None


def test_16384_ordinary_step_stays_head_sharded(tp_rank):
    """An ordinary 16K prefill stays below the 32768 default step floor."""
    cm = _metadata([16384], [16384])
    assert dsv41_shardq.build_dsv41_shardq(cm, _config(), CPU) is None


def test_two_16k_ordinary_requests_stay_head_sharded(tp_rank):
    """A step made of two 16K requests is still below the 32K context floor."""
    cm = _metadata([16384, 16384], [16384, 16384])
    assert dsv41_shardq.build_dsv41_shardq(cm, _config(), CPU) is None


def test_multiple_long_context_requests_split(tp_rank):
    """Multiple 32K-context requests can split together."""
    cm = _metadata([32768, 32768], [1024, 1024])
    assert dsv41_shardq.build_dsv41_shardq(cm, _config(), CPU) is not None


def test_small_requests_in_a_big_batch_stay_head_sharded(tp_rank):
    """A batch with short requests stays head-sharded even when the step is large."""
    cm = _metadata([512] * 8, [512] * 8)
    assert dsv41_shardq.build_dsv41_shardq(cm, _config(), CPU) is None

    cm = _metadata([32768, 32768, 512], [1024, 1024, 512])
    assert dsv41_shardq.build_dsv41_shardq(cm, _config(), CPU) is None

    cm = _metadata([32768, 32768], [1024, 1024])
    assert dsv41_shardq.build_dsv41_shardq(cm, _config(), CPU) is not None


def test_long_context_tail_chunk_still_splits(tp_rank):
    """A tail chunk made only of long-context requests uses the lower floor."""
    cm = _metadata([32768], [2048])
    plan = dsv41_shardq.build_dsv41_shardq(cm, _config(), CPU)
    assert plan is not None
    assert plan.exchange.num_decode_tokens == 0


def test_long_context_tiny_tail_stays_head_sharded(tp_rank):
    """A 32K-context request still needs its own 1024 query tokens."""
    cm = _metadata([32768], [512])
    config = _config(min_tokens=512)
    assert dsv41_shardq.build_dsv41_shardq(cm, config, CPU) is None


def test_long_context_tail_blocked_by_raised_public_min_tokens(tp_rank):
    """Raising the public floor also blocks shorter long-context tail chunks."""
    cm = _metadata([32768], [1024])
    assert dsv41_shardq.build_dsv41_shardq(cm, _config(), CPU) is not None
    assert dsv41_shardq.build_dsv41_shardq(cm, _config(min_tokens=2048), CPU) is None


def test_long_context_short_chunk_does_not_drag_short_prefills(tp_rank):
    """A mixed long/short batch stays head-sharded."""
    cm = _metadata([33000, 1008], [16, 1008])
    assert dsv41_shardq.build_dsv41_shardq(cm, _config(), CPU) is None

    cm = _metadata([33000, 1008], [1024, 1008])
    assert dsv41_shardq.build_dsv41_shardq(cm, _config(), CPU) is None

    cm = _metadata([33000, 1008], [1024, 2048])
    assert dsv41_shardq.build_dsv41_shardq(cm, _config(), CPU) is None


def test_public_min_tokens_cannot_override_long_context_query_floor(tp_rank):
    """Lowering the public floor does not lower the 1024 query-token floor."""
    short = _metadata([32768], [512])
    assert dsv41_shardq.build_dsv41_shardq(short, _config(min_tokens=512), CPU) is None
    wide = _metadata([32768], [1024])
    assert (
        dsv41_shardq.build_dsv41_shardq(wide, _config(min_tokens=512), CPU) is not None
    )


def test_short_batch_stays_head_sharded(tp_rank):
    cm = _metadata([512], [512])
    assert dsv41_shardq.build_dsv41_shardq(cm, _config(), CPU) is None


def test_single_token_run_stays_head_sharded(tp_rank):
    """Eight tokens over eight chunks are one-token runs, below every floor."""
    cm = _metadata([8], [8])
    plan = dsv41_shardq.build_dsv41_shardq(cm, _config(min_tokens=8, topk=1), CPU)
    assert plan is None


def test_spec_decode_sized_run_stays_head_sharded(tp_rank):
    """A run no wider than a spec-decode request is read as a decode."""
    # 16 tokens over eight zigzag chunks are runs of two tokens; with one
    # speculative token anything up to two tokens is a decode.
    cm = _metadata([16], [16])
    config = _config(min_tokens=16, topk=1, num_spec=1)
    assert dsv41_shardq.build_dsv41_shardq(cm, config, CPU) is None


def test_spec_decode_extra_slots_use_the_shared_decode_boundary(tp_rank):
    """Drafter extra slots are part of max_decode_query_len, so eligibility
    must keep the same decode/prefill boundary as build_shardq_split."""
    cm = _metadata([32768, 32768], [3, 4096])
    config = _config(min_tokens=1024, topk=512, num_spec=1)
    split = shardq.build_shardq_split(cm, config)
    assert split is not None
    assert split.num_decode_tokens == 3
    assert dsv41_shardq.dsv41_shardq_eligible(cm, config, split)
    assert dsv41_shardq.build_dsv41_shardq(cm, config, CPU) is not None


def _indexer_builder_config():
    config = _config(min_tokens=1024, topk=512, num_spec=1)
    config.speculative_config.enable_adaptive_verification = False
    config.num_speculative_tokens = 1
    config.scheduler_config = SimpleNamespace(
        max_num_batched_tokens=16384, max_num_seqs=16
    )
    config.parallel_config = SimpleNamespace(
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
        cp_kv_cache_interleave_size=1,
    )
    config.attention_config.sparse_mla_prefill_workspace_factor = 5
    config.attention_config.resolve_indexer_kv_dtype = lambda _: "fp8"
    config.model_config.max_model_len = 32768
    config.model_config.hf_text_config.index_n_heads = 0
    config.model_config.hf_text_config.index_head_dim = 0
    config.compilation_config.static_forward_context = {}
    return config


def test_indexer_uses_the_shared_decode_boundary(monkeypatch, tp_rank):
    """The shared builder keeps next_n; V4.1 aligns to max_decode_query_len."""
    from vllm.models.deepseek_v41 import indexer_metadata as v41_indexer_mod
    from vllm.v1.attention.backend import max_decode_query_len
    from vllm.v1.attention.backends.mla import indexer as indexer_mod
    from vllm.v1.attention.backends.utils import split_decodes_and_prefills

    config = _indexer_builder_config()
    monkeypatch.setattr(indexer_mod, "num_compute_units", lambda *args: 1)
    monkeypatch.setattr(
        indexer_mod, "use_fused_mqa_topk", lambda *args, **kwargs: False
    )
    shared = indexer_mod.DeepseekV32IndexerMetadataBuilder(
        kv_cache_spec=SimpleNamespace(tokens_per_state=1),
        layer_names=["indexer"],
        vllm_config=config,
        device=CPU,
        block_table_width=16,
    )
    assert shared.decode_threshold == 1 + config.num_speculative_tokens == 2
    assert shared.expanded_block_table_buffer.shape[0] == 16 * 2

    v41 = v41_indexer_mod.DeepseekV41IndexerMetadataBuilder(
        kv_cache_spec=SimpleNamespace(tokens_per_state=1),
        layer_names=["indexer"],
        vllm_config=config,
        device=CPU,
        block_table_width=16,
    )
    assert v41.decode_threshold == max_decode_query_len(config) == 3
    assert v41.expanded_block_table_buffer.shape[0] == 16 * 3
    assert (
        indexer_mod.DeepseekV41IndexerBackend.get_builder_cls()
        is v41_indexer_mod.DeepseekV41IndexerMetadataBuilder
    )

    cm = _metadata([32768, 32768], [3, 4096])
    split = shardq.build_shardq_split(cm, config)
    assert split is not None
    assert split.num_decode_tokens == 3
    assert split_decodes_and_prefills(
        cm,
        decode_threshold=v41.decode_threshold,
        require_uniform=v41_indexer_mod.v41_indexer_requires_uniform_decodes(config),
        treat_short_extends_as_decodes=True,
    ) == (1, 1, 3, 4096)


def test_indexer_uniform_decode_boundary_mismatch_stays_head_sharded(
    monkeypatch, tp_rank
):
    """V4.1 falls back on mixed decode lengths while shared split stays base."""
    from vllm.models.deepseek_v41 import indexer_metadata as v41_indexer_mod

    monkeypatch.setattr(
        v41_indexer_mod, "v41_indexer_requires_uniform_decodes", lambda _: True
    )
    config = _indexer_builder_config()
    config.speculative_config.max_num_new_slots_for_drafting = 0

    mixed = _metadata([32768, 32768, 32768], [2, 1, 4096])
    assert shardq.build_shardq_split(mixed, config) is not None
    assert dsv41_shardq.build_dsv41_shardq(mixed, config, CPU) is None

    uniform = _metadata([32768, 32768, 32768], [2, 2, 4096])
    assert shardq.build_shardq_split(uniform, config) is not None
    assert dsv41_shardq.build_dsv41_shardq(uniform, config, CPU) is not None


def test_shardq_cache_without_eligibility_uses_generic_split(monkeypatch, tp_rank):
    """A cache with only use_shardq keeps the generic shared split."""
    from vllm.v1.attention.backends.mla.indexer import _resolve_shardq_eligibility

    cache = SimpleNamespace(use_shardq=True)
    assert _resolve_shardq_eligibility({"indexer": cache}, ["indexer"]) is None

    config = _indexer_builder_config()
    config.speculative_config.max_num_new_slots_for_drafting = 0
    mixed = _metadata([32768, 32768, 32768], [2, 1, 4096])
    assert shardq.build_shardq_split(mixed, config) is not None


def test_rocm_indexer_shardq_cache_has_no_nvidia_eligibility():
    """ROCm's indexer-only ShardQ cache carries no NVIDIA eligibility hook."""
    from vllm.models.deepseek_v41.attention import DeepseekV4IndexerCache
    from vllm.v1.attention.backends.mla.indexer import _resolve_shardq_eligibility

    cache = object.__new__(DeepseekV4IndexerCache)
    torch.nn.Module.__init__(cache)
    cache.use_shardq = cache.gather_shardq_topk = True
    assert getattr(cache, "shardq_eligibility", None) is None
    assert _resolve_shardq_eligibility({"indexer": cache}, ["indexer"]) is None


def test_every_rank_takes_the_same_decision(tp_rank):
    """Ranks must agree on the shared per-request checks."""
    config = _config()
    wide = _metadata([32768, 32768], [8192, 2048])
    assert shardq.build_shardq_split(wide, config) is not None
    assert all(
        _plan_on_rank(wide, config, tp_rank, rank) is not None for rank in range(WORLD)
    )

    narrow = _metadata([32768, 32768], [8192, 512])
    assert all(
        _plan_on_rank(narrow, config, tp_rank, rank) is None for rank in range(WORLD)
    )


def test_width_check_rejects_narrow_runs(tp_rank):
    """Use a synthetic large TP to isolate the shared width formula; at TP=4
    the per-request floors normally reject narrow runs first."""
    split = SimpleNamespace(num_tokens_per_rank=np.ones(1000, dtype=np.int64))
    config = _config()
    narrow = _metadata([32768], [3500])
    assert not dsv41_shardq.dsv41_shardq_eligible(narrow, config, split)

    wide = _metadata([32768], [4000])
    assert dsv41_shardq.dsv41_shardq_eligible(wide, config, split)


def test_eligibility_requires_long_context_requests(tp_rank):
    """A short-context request in the step rejects ShardQ."""
    config = _config()
    uneven = _metadata([32768, 1008], [1024, 2048])
    split = shardq.build_shardq_split(uneven, config)
    assert split is not None
    assert not dsv41_shardq.dsv41_shardq_eligible(uneven, config, split)

    wide = _metadata([32768, 32768], [1024, 2048])
    split = shardq.build_shardq_split(wide, config)
    assert split is not None
    assert dsv41_shardq.dsv41_shardq_eligible(wide, config, split)


class _FakeShardQCache:
    use_shardq = True
    shardq_eligibility = staticmethod(dsv41_shardq.dsv41_shardq_eligible)


def test_indexer_reads_the_model_eligibility_hook():
    """The indexer and the attention must reject the same splits."""
    from vllm.v1.attention.backends.mla.indexer import _resolve_shardq_eligibility

    layers = {"indexer": _FakeShardQCache()}
    assert (
        _resolve_shardq_eligibility(layers, ["indexer"])
        is dsv41_shardq.dsv41_shardq_eligible
    )
    assert (
        _resolve_shardq_eligibility(
            {"indexer": SimpleNamespace(use_shardq=False)}, ["indexer"]
        )
        is None
    )


class _FakeShardQAttn:
    def __init__(
        self,
        capable: bool,
        *,
        main_batch: bool = True,
        caches: list[Any] | tuple[Any, ...] = (),
    ) -> None:
        self.shardq_capable = capable
        self.shardq_main_batch = main_batch
        self.caches: list[Any] = list(caches)
        self.use_shardq = False
        self.workspace_allocations = 0

    def set_shardq_enabled(self, enabled: bool) -> None:
        self.use_shardq = bool(enabled and self.shardq_capable)
        # Keep the old per-layer publish here so the aggregation test proves
        # the model overrides last-writer-wins state.
        for cache in self.caches:
            cache.use_shardq = self.use_shardq

    def shardq_shared_caches(self) -> list[object]:
        return self.caches

    def allocate_shardq_workspace(self) -> None:
        if self.use_shardq:
            self.workspace_allocations += 1


class _FakeShardQLayer:
    def __init__(self, attn) -> None:
        self.attn = attn if isinstance(attn, _FakeShardQAttn) else _FakeShardQAttn(attn)


def test_candidate_source_and_later_layers_do_not_enable_shardq():
    """Candidate source/consumers keep the batch-order top-k layout."""
    from vllm.models.deepseek_v41.nvidia.flashmla import DeepseekV4FlashMLAAttention

    for layer_id, expected in ((19, True), (20, False), (24, False)):
        attn = SimpleNamespace(
            shardq_capable=True,
            candidate_source_layer=20,
            layer_id=layer_id,
        )
        DeepseekV4FlashMLAAttention.set_shardq_enabled(attn, True)
        assert attn.use_shardq is expected


def test_finalize_shardq_attaches_nvidia_eligibility_only_when_enabled():
    """NVIDIA V4.1 attaches and removes the indexer hook with ShardQ."""
    from vllm.models.deepseek_v41.attention import DeepseekV4IndexerCache
    from vllm.models.deepseek_v41.nvidia import model as dsv41_model

    cache = object.__new__(DeepseekV4IndexerCache)
    torch.nn.Module.__init__(cache)
    cache.use_shardq = False
    attn = _FakeShardQAttn(True, caches=[cache])
    layers = [_FakeShardQLayer(attn)]

    dsv41_model._finalize_shardq(layers, True)
    assert cache.use_shardq is True
    assert cache.shardq_eligibility is dsv41_shardq.dsv41_shardq_eligible

    dsv41_model._finalize_shardq(layers, False)
    assert cache.use_shardq is False
    assert not hasattr(cache, "shardq_eligibility")


def test_finalize_shardq_allocates_once_when_enabled():
    """The model applies its replay decision and allocates one workspace."""
    from vllm.models.deepseek_v41.nvidia import model as dsv41_model

    layers = [_FakeShardQLayer(True), _FakeShardQLayer(True), _FakeShardQLayer(False)]
    dsv41_model._finalize_shardq(layers, True)
    assert [layer.attn.use_shardq for layer in layers] == [True, True, False]
    assert sum(layer.attn.workspace_allocations for layer in layers) == 1


def test_finalize_shardq_allocates_nothing_when_disabled():
    from vllm.models.deepseek_v41.nvidia import model as dsv41_model

    layers = [_FakeShardQLayer(True), _FakeShardQLayer(True)]
    dsv41_model._finalize_shardq(layers, False)
    assert not any(layer.attn.use_shardq for layer in layers)
    assert sum(layer.attn.workspace_allocations for layer in layers) == 0


def test_shared_cache_domain_falls_back_together():
    """One head-sharded consumer of a shared cache decides the whole domain:
    the top-k buffer has one layout, so a mixed group is invalid."""
    from vllm.models.deepseek_v41.nvidia import model as dsv41_model

    cache = SimpleNamespace(use_shardq=False)
    early = _FakeShardQAttn(True, caches=[cache])
    late_main = _FakeShardQAttn(False, caches=[cache])
    dsv41_model._finalize_shardq(
        [_FakeShardQLayer(early), _FakeShardQLayer(late_main)], True
    )
    assert not early.use_shardq and not late_main.use_shardq
    assert cache.use_shardq is False
    assert early.workspace_allocations == 0


def test_replay_only_layer_does_not_disable_shared_cache():
    """A replay-only layer writes the same cache but never consumes the main
    batch's top-k layout, so it must not clear the main-batch decision."""
    from vllm.models.deepseek_v41.nvidia import model as dsv41_model

    cache = SimpleNamespace(use_shardq=False)
    early = _FakeShardQAttn(True, caches=[cache])
    replay = _FakeShardQAttn(False, main_batch=False, caches=[cache])
    dsv41_model._finalize_shardq(
        [_FakeShardQLayer(early), _FakeShardQLayer(replay)], True
    )
    assert early.use_shardq and not replay.use_shardq
    assert cache.use_shardq is True
    assert early.workspace_allocations == 1


def test_shared_cache_disagreement_propagates_across_domains():
    """A layer disabling one cache also disables the caches it shares with
    other layers: the domains are connected through the layers."""
    from vllm.models.deepseek_v41.nvidia import model as dsv41_model

    first, second = SimpleNamespace(use_shardq=False), SimpleNamespace(use_shardq=False)
    left = _FakeShardQAttn(True, caches=[first])
    middle = _FakeShardQAttn(False, caches=[first, second])
    right = _FakeShardQAttn(True, caches=[second])
    dsv41_model._finalize_shardq(
        [_FakeShardQLayer(left), _FakeShardQLayer(middle), _FakeShardQLayer(right)],
        True,
    )
    assert not any(layer.use_shardq for layer in (left, middle, right))
    assert not first.use_shardq and not second.use_shardq


@dataclass(eq=False)
class _FakeAttentionGroup:
    layer_names: list[str]
    kernel_block_size: int | None = None
    metadata_builders: list = field(default_factory=list)

    def create_metadata_builders(
        self, vllm_config, device, kernel_block_size=None, kv_cache_group=None
    ):
        self.metadata_builders = [SimpleNamespace(use_shardq=True), SimpleNamespace()]


def test_replay_builders_stay_head_sharded():
    """Replay is a microbatch for late layers: its builders must not build an
    unused ShardQ view when another layer of the model enables ShardQ."""
    from vllm.models.deepseek_v41.nvidia import model_state as dsv41_model_state

    groups = [
        [
            _FakeAttentionGroup(["main.attn", "late.attn"]),
            _FakeAttentionGroup(["other.attn"]),
        ]
    ]
    state = SimpleNamespace(vllm_config=None, device=None)
    kv_cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace()])
    copies = dsv41_model_state.DeepseekV41ModelState._copy_attn_groups(
        state, groups, kv_cache_config, {"late.attn"}
    )

    assert [group.layer_names for group in copies[0]] == [["late.attn"]]
    assert cast(Any, copies[0][0].metadata_builders[0]).use_shardq is False
    assert not hasattr(copies[0][0].metadata_builders[1], "use_shardq")


def test_short_context_fill_follows_shardq_rows():
    """The short-context top-k fill must write the compact ShardQ rows with
    their own positions, not the batch's leading rows."""
    from vllm.models.deepseek_v41.attention import _short_context_topk_rows

    positions = torch.arange(10, 20)
    metadata = SimpleNamespace(num_decode_tokens=2, num_prefill_tokens=8, prefill=None)
    rows, num_tokens = _short_context_topk_rows(positions, metadata)
    assert num_tokens == 10
    torch.testing.assert_close(rows, positions)

    metadata.prefill = SimpleNamespace(shardq_gather_indices=torch.tensor([0, 1, 5, 6]))
    rows, num_tokens = _short_context_topk_rows(positions, metadata)
    assert num_tokens == 4
    torch.testing.assert_close(rows, torch.tensor([10, 11, 15, 16]))
