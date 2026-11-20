from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Optional

import mlx.core as mx

if TYPE_CHECKING:
    from .paged_kv_cache import PagedKvMetadata


class TinyKvCache(ABC):
    @abstractmethod
    def update_and_fetch(
        self,
        key: mx.array,
        value: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> tuple[mx.array, mx.array, int, Optional[mx.array]]:
        """
        Update the key-value cache and fetch the updated key-value cache.

        Args:
            key: The key to update the cache with.
            value: The value to update the cache with.
            mask_length: The length of the mask (only used in batching mode)
            mask: The mask to use (only used in batching mode)

        Returns:
            The updated keys, updated values, sequence length, and mask. On
            On Week 2 Day 1, the mask is passed through unchanged. Week 3 Day 1
            uses the sequence length and mask to construct a dense batch.
        """

    def release(self):
        pass

    def materialize(self):
        """Evaluate owned K/V storage without changing its logical layout."""
        pass

    def update_and_fetch_paged(
        self,
        key: mx.array,
        value: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> "PagedKvMetadata":
        raise NotImplementedError

    def rewind(self, n: int):
        raise NotImplementedError


class BatchingKvCache(TinyKvCache):
    def __init__(self, max_active_requests: int, max_seq_len: int | None = None):
        self.max_active_requests = max_active_requests
        self.max_seq_len = max_seq_len

    def update_and_fetch(
        self,
        keys: mx.array,
        values: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> tuple[mx.array, mx.array, int, Optional[mx.array]]:
        pass

    def update_and_fetch_paged(
        self,
        keys: mx.array,
        values: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> "PagedKvMetadata":
        pass

    def add_request(self, prefilled: TinyKvCache, id: int):
        pass

    def remove_request(self, id: int):
        pass


class TinyKvFullCache(TinyKvCache):
    """Request-local storage grown in chunks; capacity is an optional bound."""

    def __init__(self, capacity: int | None = None, growth_step: int = 256):
        if capacity is not None and (
            not isinstance(capacity, int) or isinstance(capacity, bool) or capacity < 0
        ):
            raise ValueError("capacity must be a non-negative integer or None")
        if type(growth_step) is not int or growth_step <= 0:
            raise ValueError("growth_step must be a positive integer")
        self.key_values = None
        self.offset = 0
        self.capacity = capacity
        self.growth_step = growth_step
        self.logical_copy_bytes = 0
        self.physical_growth_copy_bytes = 0
        self.slice_write_bytes = 0
        self.growth_copy_bytes = 0

    @property
    def uses_capacity(self) -> bool:
        """Whether the caller supplied a hard bound, not a growth policy."""
        return self.capacity is not None

    @property
    def allocated_capacity(self) -> int:
        """Number of allocated slots; distinct from the optional hard bound."""
        return 0 if self.key_values is None else self.key_values[0].shape[2]

    def _logical_key_values(self) -> tuple[mx.array, mx.array]:
        """Return only initialized tokens, never the unused physical tail."""
        assert self.key_values is not None
        key, value = self.key_values
        return key[:, :, : self.offset, :], value[:, :, : self.offset, :]

    def update_and_fetch(
        self,
        key: mx.array,
        value: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> tuple[mx.array, mx.array, int, Optional[mx.array]]:
        if key.ndim != 4 or key.shape != value.shape or key.dtype != value.dtype:
            raise ValueError(
                "K/V chunks must have matching [B, H, S, D] shapes and dtype"
            )
        B, H, S, D = key.shape
        end = self.offset + S
        if self.capacity is not None and end > self.capacity:
            raise ValueError(
                f"KV cache capacity {self.capacity} exceeded by append ending at {end}"
            )
        if self.key_values is not None:
            keys, values = self.key_values
            if (
                keys.shape != (B, H, self.allocated_capacity, D)
                or keys.dtype != key.dtype
            ):
                raise ValueError("K/V chunk layout differs from the existing cache")
        # All rejected appends above leave storage, offset and counters intact.
        allocated = self.allocated_capacity
        copied_bytes = 0
        if self.key_values is None or end > allocated:
            target = (
                (end + self.growth_step - 1) // self.growth_step
            ) * self.growth_step
            if self.capacity is not None:
                target = min(target, self.capacity)
            zeros = mx.zeros((B, H, target - self.offset, D), dtype=key.dtype)
            if self.key_values is None or self.offset == 0:
                keys, values = zeros, mx.zeros_like(zeros)
            else:
                old_keys, old_values = self._logical_key_values()
                copied_bytes = old_keys.nbytes + old_values.nbytes
                keys = mx.concatenate([old_keys, zeros], axis=2)
                values = mx.concatenate([old_values, mx.zeros_like(zeros)], axis=2)
        else:
            keys, values = self.key_values
        if S:
            start = mx.array([self.offset])
            keys = mx.slice_update(keys, key, start_indices=start, axes=(2,))
            values = mx.slice_update(values, value, start_indices=start, axes=(2,))
        self.key_values = (keys, values)
        self.offset = end
        # These count requested copies/writes, not observed GPU traffic or donation.
        self.logical_copy_bytes += copied_bytes
        self.physical_growth_copy_bytes += copied_bytes
        self.growth_copy_bytes += copied_bytes
        self.slice_write_bytes += key.nbytes + value.nbytes
        keys, values = self._logical_key_values()
        return keys, values, self.offset, mask

    def materialize(self):
        if self.key_values is not None:
            mx.eval(*self.key_values)

    def reset(self):
        """Drop the logical prefix while retaining allocated chunks for reuse."""
        self.offset = 0

    def rewind(self, n: int):
        if type(n) is not int or not 0 <= n <= self.offset:
            raise ValueError("rewind length must be between zero and the cache length")
        self.offset -= n
