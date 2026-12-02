# DS Engineer test task

Three tasks, one folder each.

| folder | task | details |
|---|---|---|
| [`islands/`](islands) | count islands in an M x N grid | [README](islands/README.md) |
| [`regression/`](regression) | tabular regression, RMSE | [README](regression/README.md), [notebook](regression/analysis.ipynb) |
| [`mnist/`](mnist) | `DigitClassifier` with cnn / rf / rand models | [README](mnist/README.md) |

## Results in short

- **islands**: iterative DFS in O(M*N), plus a streaming union-find version that needs only O(N) memory. Cells connect through shared sides only, as the sample outputs require.
- **regression**: EDA, step-by-step discovery of `target = col6² + col7`, leakage investigation, tuned boosting models with CV and a holdout, interpretability and residual analysis. Final ML model: LightGBM with linear trees, holdout RMSE 1.4e-4 (baseline 29.1).
- **mnist**: a common `DigitClassificationInterface`, three implementations, and a `DigitClassifier` that hides which one is used. Training is not implemented, as requested.

## Checks

Python 3.12. Each folder has its own requirements.

```bash
make test
make lint
```

GitHub Actions runs the linter and the tests of all three folders on every push.

The datasets (`regression/data/*.csv`) are not in git.
