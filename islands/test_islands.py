import random

import pytest

from islands import count_islands, parse


@pytest.mark.parametrize(
    "text, expected",
    [
        ("3 3\n0 1 0\n0 0 0\n0 1 1", 2),
        ("3 4\n0 0 0 1\n0 0 1 0\n0 1 0 0", 3),
        ("3 4\n0 0 0 1\n0 0 1 1\n0 1 0 1", 2),
    ],
)
def test_sample_cases(text, expected):
    assert count_islands(parse(text)) == expected


def test_empty_and_all_ocean():
    assert count_islands([]) == 0
    assert count_islands([[0, 0], [0, 0]]) == 0


def test_all_land_is_one_island():
    assert count_islands([[1] * 5 for _ in range(4)]) == 1


def test_checkerboard_has_no_diagonal_links():
    grid = [[(r + c) % 2 for c in range(4)] for r in range(4)]
    assert count_islands(grid) == 8


def test_snake_does_not_overflow_stack():
    # One long winding island, 1000x1000, would break a recursive DFS.
    n = 1000
    grid = [[1 if r % 2 == 0 or (r % 4 == 1 and c == n - 1) or (r % 4 == 3 and c == 0) else 0
             for c in range(n)] for r in range(n)]
    assert count_islands(grid) == 1


def _flood_reference(grid):
    rows, cols = len(grid), len(grid[0])
    seen, n = set(), 0

    def visit(r, c):
        todo = [(r, c)]
        while todo:
            y, x = todo.pop()
            if (y, x) in seen or not (0 <= y < rows and 0 <= x < cols) or not grid[y][x]:
                continue
            seen.add((y, x))
            todo += [(y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)]

    for r in range(rows):
        for c in range(cols):
            if grid[r][c] and (r, c) not in seen:
                n += 1
                visit(r, c)
    return n


def test_random_grids_match_reference():
    rng = random.Random(7)
    for _ in range(200):
        m, n = rng.randint(1, 12), rng.randint(1, 12)
        grid = [[rng.random() < 0.45 for _ in range(n)] for _ in range(m)]
        grid = [[int(v) for v in row] for row in grid]
        assert count_islands(grid) == _flood_reference(grid)


@pytest.mark.parametrize("bad", ["", "3", "2 2\n0 1 0", "1 2\n0 2"])
def test_parse_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        parse(bad)
