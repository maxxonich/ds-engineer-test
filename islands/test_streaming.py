import io
import random

import pytest

from islands import count_islands, parse
from streaming import count_islands_streaming, read_rows

SAMPLES = [
    ("3 3\n0 1 0\n0 0 0\n0 1 1", 2),
    ("3 4\n0 0 0 1\n0 0 1 0\n0 1 0 0", 3),
    ("3 4\n0 0 0 1\n0 0 1 1\n0 1 0 1", 2),
]


@pytest.mark.parametrize("text, expected", SAMPLES)
def test_samples(text, expected):
    assert count_islands_streaming(read_rows(io.StringIO(text))) == expected


def test_u_shape_merges_late():
    # two arms look like separate islands until the bottom row joins them
    assert count_islands_streaming([[1, 0, 1], [1, 0, 1], [1, 1, 1]]) == 1


def test_matches_dfs_on_random_grids():
    rng = random.Random(11)
    for _ in range(3000):
        m, n = rng.randint(1, 14), rng.randint(1, 14)
        p = rng.random()
        grid = [[int(rng.random() < p) for _ in range(n)] for _ in range(m)]
        assert count_islands_streaming(grid) == count_islands(grid) == count_islands(parse(
            f"{m} {n} " + " ".join(str(v) for row in grid for v in row)))


def test_accepts_a_generator():
    assert count_islands_streaming([1, 0, 1] for _ in range(10000)) == 2


def test_bad_row():
    with pytest.raises(ValueError):
        list(read_rows(io.StringIO("1 3\n1 0")))
