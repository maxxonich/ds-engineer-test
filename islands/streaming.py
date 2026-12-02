"""Island counting for maps that don't fit in memory.

Reads the grid row by row and keeps only the previous row, using union-find
over its labels, so memory is O(N) however many rows there are. Same
4-connectivity rule as islands.py.

    python streaming.py < input.txt
"""
from __future__ import annotations

import sys
from collections.abc import Iterable, Sequence


def _find(parent: list[int], x: int) -> int:
    while parent[x] != x:
        parent[x] = parent[parent[x]]  # path halving
        x = parent[x]
    return x


def count_islands_streaming(rows: Iterable[Sequence[int]]) -> int:
    """Count islands from an iterable of rows. O(M*N*alpha) time, O(N) memory."""
    total = 0
    prev: list[int] = []  # label per cell of the previous row, -1 for water
    for row in rows:
        n = len(row)
        # Labels 0..n-1 belong to islands alive in the previous row,
        # labels n.. are opened by this row.
        parent = list(range(2 * n))

        cur = [-1] * n
        for i, cell in enumerate(row):
            if not cell:
                continue
            left = cur[i - 1] if i else -1
            up = prev[i] if prev else -1
            if left < 0 and up < 0:
                cur[i] = n + i
                total += 1
            elif left < 0:
                cur[i] = _find(parent, up)
            else:
                cur[i] = _find(parent, left)
                if up >= 0:
                    other = _find(parent, up)
                    if other != cur[i]:  # two islands turn out to be one
                        parent[other] = cur[i]
                        total -= 1

        # renumber the surviving roots to 0..n-1 for the next row
        ids: dict[int, int] = {}
        prev = [ids.setdefault(_find(parent, label), len(ids)) if label >= 0 else -1 for label in cur]
    return total


def read_rows(stream) -> Iterable[list[int]]:
    """Yield rows one at a time from 'M N' followed by one matrix row per line."""
    m, n = map(int, stream.readline().split())
    for _ in range(m):
        row = [int(v) for v in stream.readline().split()]
        if len(row) != n or any(v not in (0, 1) for v in row):
            raise ValueError(f"expected a row of {n} values 0/1")
        yield row


if __name__ == "__main__":
    print(count_islands_streaming(read_rows(sys.stdin)))
