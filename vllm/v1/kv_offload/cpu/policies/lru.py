# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable

from vllm.v1.kv_offload.base import OffloadKey
from vllm.v1.kv_offload.cpu.policies.base import BlockStatus, CachePolicy

# Clock source for touch keep-alive pin expiry. Module-level so tests can
# drive expiry deterministically with a fake clock.
_now: Callable[[], float] = time.monotonic


class LRUCachePolicy(CachePolicy):
    """LRU cache policy backed by a single OrderedDict.

    Optionally supports "touch keep-alive": when touch() is called for a
    block that is already resident (a real hit), the block is pinned against
    eviction for `touch_keepalive_s` seconds. This protects an idle but
    recently-hit prefix from being evicted solely because other requests
    keep re-ranking their own histories above it. The total number of pins
    is capped at `touch_keepalive_max_fraction` of the cache capacity
    (oldest pins released first), and eviction never stalls: when fewer
    than the requested number of unpinned victims exist, evict() falls
    back to the plain LRU order. Rank refresh (move-to-MRU on touch) is
    unchanged by this feature.
    """

    def __init__(
        self,
        cache_capacity: int,
        touch_keepalive_s: float | None = None,
        touch_keepalive_max_fraction: float = 0.25,
    ):
        # cache_capacity unused by LRU itself but accepted for a uniform
        # constructor; it sizes the keep-alive pin budget when enabled.
        self.blocks: OrderedDict[OffloadKey, BlockStatus] = OrderedDict()
        # --- touch keep-alive (opt-in; disabled unless touch_keepalive_s > 0)
        self._touch_keepalive_s: float | None = (
            touch_keepalive_s
            if touch_keepalive_s is not None and touch_keepalive_s > 0
            else None
        )
        self._touch_keepalive_max_fraction: float = touch_keepalive_max_fraction
        # key -> pin expiry timestamp, ordered oldest pin first.
        # Always empty when keep-alive is disabled.
        self._pins: OrderedDict[OffloadKey, float] = OrderedDict()
        self._max_pinned: int = (
            max(1, int(cache_capacity * self._touch_keepalive_max_fraction))
            if self._touch_keepalive_s is not None
            else 0
        )

    @property
    def num_pinned(self) -> int:
        """Number of blocks currently protected by an active keep-alive pin."""
        return len(self._pins)

    def get(self, key: OffloadKey) -> BlockStatus | None:
        return self.blocks.get(key)

    def insert(self, key: OffloadKey, block: BlockStatus) -> None:
        self.blocks[key] = block

    def remove(self, key: OffloadKey) -> None:
        del self.blocks[key]
        self._pins.pop(key, None)

    def touch(self, keys: Iterable[OffloadKey]) -> None:
        now = _now() if self._touch_keepalive_s is not None else 0.0
        for key in reversed(list(keys)):
            if key in self.blocks:
                self.blocks.move_to_end(key)
                if self._touch_keepalive_s is not None:
                    # Real hit on a resident block: (re)arm its keep-alive
                    # pin. Re-pinning refreshes the expiry and moves the pin
                    # to the newest position (released last under the cap).
                    self._pins[key] = now + self._touch_keepalive_s
                    self._pins.move_to_end(key)
        if self._touch_keepalive_s is not None:
            self._enforce_pin_cap(now)

    def clear(self) -> None:
        self.blocks.clear()
        self._pins.clear()

    def evict(
        self, n: int, protected: set[OffloadKey]
    ) -> list[tuple[OffloadKey, BlockStatus]] | None:
        if n == 0:
            return []
        now = _now() if self._touch_keepalive_s is not None else 0.0
        self._prune_expired_pins(now)
        candidates = self._collect_victims(n, protected, now)
        if candidates is None and self._pins:
            # Keep-alive pins leave fewer than n unpinned victims. Fall back
            # to the plain LRU order so eviction never stalls.
            candidates = self._collect_victims(n, protected, None)
        if candidates is None:
            return None
        for key, _ in candidates:
            del self.blocks[key]
            self._pins.pop(key, None)
        return candidates

    def _collect_victims(
        self,
        n: int,
        protected: set[OffloadKey],
        now: float | None,
    ) -> list[tuple[OffloadKey, BlockStatus]] | None:
        candidates: list[tuple[OffloadKey, BlockStatus]] = []
        for key, block in self.blocks.items():
            if block.ref_cnt == 0 and key not in protected:
                if now is not None and self._is_pinned(key, now):
                    continue
                candidates.append((key, block))
                if len(candidates) == n:
                    return candidates
        return None

    def _is_pinned(self, key: OffloadKey, now: float) -> bool:
        expiry = self._pins.get(key)
        return expiry is not None and expiry > now

    def _prune_expired_pins(self, now: float) -> None:
        # _pins is ordered by expiry ascending, so expired pins sit at the
        # front and can be popped until the first unexpired one.
        while self._pins:
            key, expiry = next(iter(self._pins.items()))
            if expiry > now:
                break
            del self._pins[key]

    def _enforce_pin_cap(self, now: float) -> None:
        self._prune_expired_pins(now)
        while len(self._pins) > self._max_pinned:
            self._pins.popitem(last=False)  # release the oldest pin first
