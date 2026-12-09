# SPDX-License-Identifier: Apache-2.0
"""Runner-owned state for vLLM's text watermark on the MLX backend.

vLLM marks a sampled token with a keyed draw over the request's last
``context_width`` generated tokens. It samples unkeyed while that context is
incomplete or repeats a window of the request's history. ``gumbel_sample``
draws keyed rows; this module keeps each marked request's history windows, so
the repeat check costs ``context_width`` tokens per step instead of a scan.
"""
# Contexts, repeat search and the keyed draw follow vLLM 0.35:
# https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/watermarking/gpu_sampler.py#L52-L203
# https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/worker/gpu/sample/watermark.py#L231-L270

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import mlx.core as mx
import numpy as np
import torch
from vllm.config.watermarking import WatermarkConfig
from vllm.sampling_params import SamplingParams

from vllm_metal.metal import get_ops
from vllm_metal.tensor_bridge import mlx_to_torch, torch_to_mlx
from vllm_metal.v1.sampling_batch import is_watermarked

if TYPE_CHECKING:
    from vllm_metal.v1.model_runner import RequestState


@dataclass(frozen=True)
class WatermarkRows:
    """Keyed-draw inputs for the rows of one sampling batch."""

    contexts: mx.array  # int32 [rows, context_width]
    keyed: mx.array  # bool [rows]; other rows keep their seeded draw
    key: int = field(repr=False)

    def take(self, rows: Sequence[int]) -> WatermarkRows:
        index = mx.array(rows, dtype=mx.int32)
        return WatermarkRows(self.contexts[index], self.keyed[index], self.key)

    def redraw(self, logits: torch.Tensor, sampled: torch.Tensor) -> torch.Tensor:
        """Replace the keyed rows of ``sampled`` with the keyed draw.

        ``logits`` are the torch sampler's logits after temperature, top-k
        and top-p, the input of vLLM's keyed draw.
        """
        rows = logits.shape[0]
        unused = mx.zeros((rows,), dtype=mx.int64)
        tokens = get_ops().gumbel_sample(
            torch_to_mlx(logits),
            unused,
            unused,
            mx.ones((rows,), dtype=mx.float32),
            contexts=self.contexts,
            keyed=self.keyed,
            watermark_key=self.key,
        )
        mx.eval(tokens, self.keyed)
        keyed = mlx_to_torch(self.keyed, device=sampled.device)
        tokens_torch = mlx_to_torch(tokens, device=sampled.device)
        return torch.where(keyed, tokens_torch.to(sampled.dtype), sampled)


class ContextWindows:
    """History windows of one marked request, as vLLM's repeat search sees them.

    A window is the ``width`` tokens before a history position. vLLM searches
    the windows of the last ``max_history`` positions before the newest token.
    Windows that reach before the history hold padding and never match a
    complete context, so they are not kept.

    Each searched window is one index entry, about 330 bytes at width 4 when
    the windows are distinct: about 2.5 MiB per request, under 3 MiB, at the
    default ``max_history`` of 8192, and 41 MiB for 128K tokens with ``None``. A
    lookup indexes only the windows added since the previous one, so the
    first lookup after admission or readmission walks the whole searched
    history (about 20 ms for 128K tokens); later ones take about 1 us.
    """

    def __init__(
        self,
        history_start: int,
        prompt_len: int,
        width: int,
        max_history: int | None,
        *,
        search_history: bool,
    ) -> None:
        self._first_end = history_start + width
        self._prompt_len = prompt_len
        self._width = width
        self._max_history = max_history
        self._search_history = search_history
        # Window ends held in ``_tails``: [_lo, _hi).
        self._lo = self._hi = self._first_end
        # Window without its last token -> {last token: count}.
        self._tails: dict[tuple[int, ...], dict[int, int]] = {}

    def lookup(self, token_ids: list[int]) -> tuple[list[int], list[int]] | None:
        """Return the context before the newest token and the newest tokens
        that would repeat a window, or ``None`` while the context reaches into
        the prompt.

        ``token_ids`` ends in the newest token, which this method never reads,
        so it may still be pending on the device.
        """
        end = len(token_ids)
        if end - self._prompt_len < self._width:
            return None
        # Only the newest token may be pending; the newest window ends before it.
        if token_ids[end - 2] < 0:
            raise RuntimeError(
                "A watermark window holds a pending token placeholder; the "
                "decode pipeline and request history are out of sync."
            )
        prefix = token_ids[end - self._width : end - 1]
        if not self._search_history:
            return prefix, []
        lo = self._first_end
        if self._max_history is not None:
            lo = max(lo, end - self._max_history)
        for window_end in range(self._lo, min(lo, self._hi)):
            self._count(token_ids, window_end, -1)
        self._lo = max(self._lo, lo)
        for window_end in range(max(self._hi, self._lo), end):
            self._count(token_ids, window_end, 1)
        self._hi = max(self._hi, end)
        return prefix, list(self._tails.get(tuple(prefix), ()))

    def _count(self, token_ids: list[int], window_end: int, delta: int) -> None:
        prefix = tuple(token_ids[window_end - self._width : window_end - 1])
        tail = token_ids[window_end - 1]
        tails = self._tails.setdefault(prefix, {})
        count = tails.get(tail, 0) + delta
        if count:
            tails[tail] = count
            return
        del tails[tail]
        if not tails:
            del self._tails[prefix]


class Watermark:
    """The runner's watermark key, context rules and request windows."""

    def __init__(self, config: WatermarkConfig) -> None:
        self._key = config.key
        self._width = config.context_width
        self._search_history = config.deduplicate_contexts != "none"
        self._search_prompt = config.deduplicate_contexts == "all"
        self._max_history = config.deduplicate_contexts_max_history

    def track(
        self, sampling_params: SamplingParams, prompt_len: int
    ) -> ContextWindows | None:
        """Windows for a request this runner marks, else ``None``."""
        if not is_watermarked(sampling_params):
            return None
        return ContextWindows(
            0 if self._search_prompt else prompt_len,
            prompt_len,
            self._width,
            self._max_history,
            search_history=self._search_history,
        )

    def rows(
        self,
        states: Sequence[RequestState],
        last_tokens: mx.array | None = None,
    ) -> WatermarkRows | None:
        """Keyed-draw inputs for ``states``, or ``None`` if none is marked.

        ``last_tokens`` (int32, one per row) gives each row's newest token
        while it is still pending on the device; otherwise it is read from
        ``token_ids``.
        """
        if all(state.watermark is None for state in states):
            return None
        prefixes = np.full((len(states), self._width - 1), -1, dtype=np.int32)
        marked = np.zeros(len(states), dtype=np.bool_)
        repeats: list[list[int]] = []
        for row, state in enumerate(states):
            windows = state.watermark
            found = None if windows is None else windows.lookup(state.token_ids)
            if found is None:
                repeats.append([])
                continue
            prefixes[row], row_repeats = found
            marked[row] = True
            repeats.append(row_repeats)
        host_contexts = prefixes
        if last_tokens is None:
            newest = np.array(
                [[state.token_ids[-1]] for state in states], dtype=np.int32
            )
            host_contexts = np.concatenate([prefixes, newest], axis=1)
            last_tokens = mx.array(newest[:, 0])
        if (host_contexts[marked] < 0).any():
            raise RuntimeError(
                "A watermark context holds a pending token placeholder; the "
                "decode pipeline and request history are out of sync."
            )
        repeat_ids = np.full(
            (len(states), max(1, *map(len, repeats))), -1, dtype=np.int32
        )
        for row, row_repeats in enumerate(repeats):
            repeat_ids[row, : len(row_repeats)] = row_repeats
        last = last_tokens.astype(mx.int32)[:, None]
        repeated = mx.any(mx.array(repeat_ids) == last, axis=1)
        return WatermarkRows(
            contexts=mx.concatenate([mx.array(prefixes), last], axis=1),
            keyed=mx.array(marked) & ~repeated,
            key=self._key,
        )
