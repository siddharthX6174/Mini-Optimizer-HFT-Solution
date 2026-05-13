# NOTES.md — Mini Optimizer

## Approach

I used a **vectorised grid search** with NumPy. The outer loop iterates over each `(stop_loss, take_profit)` pair (at most a few thousand combinations), and the inner trade-level logic is fully vectorised using `np.where` on NumPy arrays extracted from the DataFrame once up front.

I also used ChatGPT repeatedly to sanity-check my approach and confirm I was going in the right direction.

The key insight is that for a fixed `(SL, TP)` pair, the adjusted PnL for every trade can be computed in a single pass with no Python-level loop over trades:

```python
sl_hit  = mae >= sl
tp_hit  = mfe >= tp
adjusted = np.where(sl_hit, -sl, np.where(tp_hit, tp, pnl))
```

This runs in C under the hood and is essentially free compared to iterating over 5,000 rows in Python.

**Performance:** a 32×32 = 1,024-combination sweep over 5,000 trades completes in ~0.06 seconds.

## Readability vs. speed trade-offs

- I kept the outer `for sl / for tp` loops in Python (rather than building a 3-D broadcast over the full grid at once) because it's much easier to read and debug, and it's still fast enough — the bottleneck is the numpy inner ops, not the Python loop overhead at 1,024 iterations.
- I extracted the arrays from the DataFrame once before the loops rather than re-extracting inside each iteration.
- I chose `ddof=0` (population std) for Sharpe consistency with the worked example in the README.

## What I'd do with another day

- **Fully 3-D broadcast:** pre-build `sl_arr` and `tp_arr` as column vectors and broadcast against the trade arrays to eliminate the outer Python loop entirely. Would reduce ~0.06s to ~0.01s — irrelevant in practice but elegant.
- **Hidden test coverage:** add my own pytest cases for single-trade Sharpe=0, NaN rows, param-grid smaller than top_n, and tie-breaking determinism.
- **Type coercion:** ensure input lists of ints are promoted to float cleanly (currently handled by `float(sl)` cast inside the loop).
- **Return type annotation:** annotate the return as `list[dict[str, int | float]]` for clearer IDE support.
