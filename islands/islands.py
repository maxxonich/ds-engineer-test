"""Count islands in a binary grid.

1 is land, 0 is water. Land cells are in the same island only if they share
a side (4-connectivity); diagonals don't count, see samples 2 and 3.

Usage:
    python islands.py < input.txt

Input format:
    M N
    <M rows of N values>
"""
from __future__ import annotations

import sys
from collections.abc import Sequence


def count_islands(grid: Sequence[Sequence[int]]) -> int:
    """O(M*N) time and memory. Uses an explicit stack instead of recursion
    so big islands don't hit Python's recursion limit."""
    rows = len(grid)
    if rows == 0:
        return 0
    cols = len(grid[0])

    seen = [bytearray(cols) for _ in range(rows)]
    islands = 0

    for r in range(rows):
        for c in range(cols):
            if not grid[r][c] or seen[r][c]:
                continue
            islands += 1
            seen[r][c] = 1
            stack = [(r, c)]
            while stack:
                y, x = stack.pop()
                for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= ny < rows and 0 <= nx < cols and grid[ny][nx] and not seen[ny][nx]:
                        seen[ny][nx] = 1
                        stack.append((ny, nx))
    return islands


def parse(text: str) -> list[list[int]]:
    tokens = text.split()
    if len(tokens) < 2:
        raise ValueError("expected 'M N' on the first line")
    m, n = int(tokens[0]), int(tokens[1])
    values = tokens[2:]
    if len(values) != m * n:
        raise ValueError(f"expected {m * n} cells, got {len(values)}")
    if any(v not in ("0", "1") for v in values):
        raise ValueError("cells must be 0 or 1")
    return [[int(v) for v in values[i * n:(i + 1) * n]] for i in range(m)]


def main() -> None:
    print(count_islands(parse(sys.stdin.read())))


if __name__ == "__main__":
    main()
