"""Deterministic source-balanced batch sampling."""

from typing import Iterator, List, Sequence

import numpy as np
from torch.utils.data import Sampler


class BalancedSourceBatchSampler(Sampler):
    def __init__(
        self,
        sources: Sequence[str],
        batch_size: int,
        num_batches: int,
        seed: int,
    ) -> None:
        if int(batch_size) not in (1, 2):
            raise ValueError("batch_size must be 1 or 2")
        if int(num_batches) <= 0:
            raise ValueError("num_batches must be positive")
        if set(sources) - {"pre", "ucsf"}:
            raise ValueError("sources must contain only pre and ucsf")
        self.pre_indices = tuple(index for index, source in enumerate(sources) if source == "pre")
        self.ucsf_indices = tuple(index for index, source in enumerate(sources) if source == "ucsf")
        if not self.pre_indices or not self.ucsf_indices:
            raise ValueError("both pre and ucsf sources are required")
        self.batch_size = int(batch_size)
        self.num_batches = int(num_batches)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.num_batches

    @staticmethod
    def _next(index_pool, state, random_state):
        order, position = state
        if position >= len(order):
            order = random_state.permutation(index_pool).tolist()
            position = 0
        value = int(order[position])
        return value, (order, position + 1)

    def __iter__(self) -> Iterator[List[int]]:
        random_state = np.random.RandomState(self.seed + self.epoch)
        pre_state = (random_state.permutation(self.pre_indices).tolist(), 0)
        ucsf_state = (random_state.permutation(self.ucsf_indices).tolist(), 0)
        for batch_index in range(self.num_batches):
            if self.batch_size == 1:
                if batch_index % 2 == 0:
                    index, pre_state = self._next(self.pre_indices, pre_state, random_state)
                else:
                    index, ucsf_state = self._next(self.ucsf_indices, ucsf_state, random_state)
                yield [index]
                continue

            pre_index, pre_state = self._next(self.pre_indices, pre_state, random_state)
            ucsf_index, ucsf_state = self._next(self.ucsf_indices, ucsf_state, random_state)
            if (batch_index + self.epoch) % 2 == 0:
                yield [pre_index, ucsf_index]
            else:
                yield [ucsf_index, pre_index]
