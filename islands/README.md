# Task 1: counting islands

Counts connected groups of `1` cells in an M x N grid.

```bash
printf '3 4\n0 0 0 1\n0 0 1 1\n0 1 0 1\n' | python islands.py   # 2
pytest -q
```

## Approach

Walk the grid; each unvisited land cell starts a new island, which gets
flooded with an iterative DFS. Every cell is pushed at most once, so it's
O(M*N). The DFS uses an explicit stack because a recursive one blows Python's
recursion limit on e.g. a 1000x1000 snake-shaped island (there's a test for it).

## Reading the sample cases

Sample 2 gives 3 for a diagonal line of ones, so cells only connect through a
shared side (4-connectivity), not corners. Sample 3 agrees: the `1` at row 3,
column 2 touches the bigger island only diagonally and is counted on its own.

## Maps that don't fit in memory

`streaming.py` solves the same problem reading one row at a time. It keeps only the previous row and merges island labels with union-find, so memory is O(N) instead of O(M*N). A shape like a `U` looks like two islands until its bottom row arrives; the merge takes care of that. It is tested against the DFS version on 3000 random grids.

```bash
printf '3 4\n0 0 0 1\n0 0 1 1\n0 1 0 1\n' | python streaming.py   # 2
```

The streaming reader expects one matrix row per line.
