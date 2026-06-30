"""A small bidirectional vocabulary container."""

from __future__ import annotations

import collections
from typing import Any


class Vocabulary:
    def __init__(self) -> None:
        self.frozen: bool = False
        self.values: list[Any] = []
        self.indices: dict[Any, int] = {}
        self.counts: collections.defaultdict[Any, int] = collections.defaultdict(int)

    @property
    def size(self) -> int:
        return len(self.values)

    def value(self, index: int) -> Any:
        assert 0 <= index < len(self.values)
        return self.values[index]

    def index(self, value: Any) -> int:
        if not self.frozen:
            self.counts[value] += 1

        if value in self.indices:
            return self.indices[value]

        if not self.frozen:
            self.values.append(value)
            self.indices[value] = len(self.values) - 1
            return self.indices[value]

        raise ValueError(f"Unknown value: {value}")

    def index_or_unk(self, value: Any, unk_value: Any) -> int:
        assert self.frozen
        if value in self.indices:
            return self.indices[value]
        return self.indices[unk_value]

    def count(self, value: Any) -> int:
        return self.counts[value]

    def freeze(self) -> None:
        self.frozen = True
