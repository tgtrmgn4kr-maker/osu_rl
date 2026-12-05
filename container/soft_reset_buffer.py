from collections.abc import Iterator
from typing import Generic, TypeVar, cast

T = TypeVar("T")


class SoftResetBuffer(Generic[T]):
    def __init__(self, capacity: int = 10) -> None:
        self.capacity = capacity
        self._data: list[T | None] = [None] * 10
        self._cursor = 0

    def collect(self, item: T):
        if self._cursor >= self.capacity:
            raise OverflowError()
        self._data[self._cursor] = item
        self._cursor += 1

    def reset(self):
        self._cursor = 0

    def __iter__(self) -> Iterator[T]:
        for i in range(self._cursor):
            yield cast(T, self._data[i])

    def __len__(self):
        return self._cursor
