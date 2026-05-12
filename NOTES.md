# Mini Optimizer Notes

## Approach

The optimizer uses a hybrid grid-search strategy: it loops over `(stop_loss, take_profit)` pairs in ordinary Python, but vectorizes the per-trade calculations with NumPy. This keeps the implementation simple while still pushing the expensive work into fast array operations. After dropping rows with `NaN` in `pnl`, `mae`, or `mfe`, the code extracts those three columns once as NumPy arrays and reuses them for the whole sweep.

For each `(sl, tp)` pair, the adjusted PnL series is computed with a single vectorized expression:

```python
sl_hit = mae >= sl
tp_hit = mfe >= tp
adj = np.where(sl_hit, -sl, np.where(tp_hit, tp, pnl))
```

That nesting is important because it encodes the required stop-loss priority. If both `mae >= sl` and `mfe >= tp` are true, the outer `np.where` chooses `-sl`, so the trade is counted as stopped out and not as take-profit. Once the adjusted series is built, total PnL, counts, and the simplified Sharpe ratio are computed directly from that array using NumPy reductions.

## Trade-Offs

| Decision | Why |
| --- | --- |
| Hybrid loop over parameter grid, vectorized over trades | A full 3-D broadcast across `sl x tp x trades` would be fast but can waste a lot of memory; the hybrid approach is safer and still easily meets the performance target. |
| Python `sort()` with tuple key | It is readable, deterministic, and matches the required tie-break order exactly: Sharpe descending, total PnL descending, then `stop_loss` and `take_profit` ascending. |
| Explicit `float()` / `int()` casts | The public contract requires Python-native scalars, and the tests check for `float` / `int` rather than NumPy scalar types. |

## Edge Cases Handled

1. Empty `trades_df`: return `[]` immediately.
2. Empty `stop_losses`: return `[]`.
3. Empty `take_profits`: return `[]`.
4. Rows with `NaN` in `pnl`, `mae`, or `mfe`: dropped silently before optimization.
5. Single trade after cleaning: Sharpe is forced to `0.0`.
6. All adjusted PnLs identical: population standard deviation is zero, so Sharpe is `0.0` instead of `NaN` or `inf`.
7. Grid smaller than `top_n`: return only the available combinations with no padding.

## What I'd Do With Another Day

1. Add a coarse-to-fine search mode so larger stop-loss / take-profit spaces can be explored more efficiently.
2. Compute bootstrap confidence intervals for Sharpe to make ranking less sensitive to small samples.
3. Surface a Pareto front across Sharpe, total PnL, and drawdown-style counts instead of ranking on one metric alone.
4. Add property-based tests with `hypothesis` to stress invariants around SL priority, sorting, and NaN handling.
