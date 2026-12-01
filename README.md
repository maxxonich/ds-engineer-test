# DS Engineer test task

Three small tasks, one folder each. Python 3.10+.

| folder | task | how to check |
|---|---|---|
| [`islands/`](islands) | count islands in an M x N grid | `cd islands && pytest -q` |
| [`regression/`](regression) | tabular regression, RMSE | see its README |
| [`mnist/`](mnist) | `DigitClassifier` with cnn / rf / rand models | `cd mnist && pytest -q` |

Each folder has its own README with the details and the decisions behind the solution.

Short version of the results:

- **islands**: iterative DFS, O(M*N). Cells connect only through a shared side, which is what the sample outputs require.
- **regression**: the target is exactly `col6**2 + col7` in both train and the hidden file, so a linear model on those two features gets RMSE ~1e-13. The other 51 columns carry no signal. The README explains why that deserves a second look on a real project.
- **mnist**: a common `DigitClassificationInterface`, three implementations, and a `DigitClassifier` that hides which one is used. Training is not implemented, as requested.

The datasets (`regression/data/*.csv`) are not in git, because `train.csv` is about 76 MB.
