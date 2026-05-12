from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd

from optimizer import optimize


def T(*rows) -> pd.DataFrame:
    """Build trades DataFrame from (pnl, mae, mfe) tuples."""
    data = []
    for index, (pnl, mae, mfe) in enumerate(rows, start=1):
        data.append(
            {
                "trade_id": index,
                "entry_time": pd.Timestamp("2024-01-01 09:30:00") + pd.Timedelta(minutes=index),
                "exit_time": pd.Timestamp("2024-01-01 10:00:00") + pd.Timedelta(minutes=index),
                "pnl": float(pnl),
                "mae": float(mae),
                "mfe": float(mfe),
            }
        )
    return pd.DataFrame(data, columns=["trade_id", "entry_time", "exit_time", "pnl", "mae", "mfe"])


def test_result_structure():
    trades = T((10, 1, 12), (-4, 6, 1), (3, 2, 5))
    results = optimize(trades, stop_losses=[2.0, 5.0], take_profits=[4.0, 8.0], top_n=4)

    assert isinstance(results, list)
    assert results

    expected_keys = {
        "stop_loss",
        "take_profit",
        "sharpe",
        "total_pnl",
        "stopped_out",
        "took_profit",
    }
    for result in results:
        assert set(result.keys()) == expected_keys
        assert type(result["stop_loss"]) is float
        assert type(result["take_profit"]) is float
        assert type(result["sharpe"]) is float
        assert type(result["total_pnl"]) is float
        assert type(result["stopped_out"]) is int
        assert type(result["took_profit"]) is int


def test_sl_tp_applied_correctly():
    trades = T((10, 2, 15), (-8, 10, 1), (3, 6, 20), (4, 1, 3))
    results = optimize(trades, stop_losses=[5.0], take_profits=[12.0], top_n=1)

    assert len(results) == 1
    result = results[0]
    assert result["total_pnl"] == 6.0
    assert result["stopped_out"] == 2
    assert result["took_profit"] == 1
    assert math.isclose(result["sharpe"], 0.2116, abs_tol=0.001)


def test_ordering_best_sharpe_first():
    trades = T(
        (9, 1, 12),
        (8, 2, 10),
        (7, 1, 9),
        (6, 2, 8),
        (5, 1, 7),
        (-4, 5, 1),
        (-5, 6, 2),
        (-6, 7, 1),
        (-7, 8, 2),
        (-8, 9, 1),
    )
    results = optimize(trades, stop_losses=[2.0, 5.0, 8.0], take_profits=[4.0, 7.0, 10.0], top_n=5)

    sharpes = [result["sharpe"] for result in results]
    assert sharpes == sorted(sharpes, reverse=True)


def test_single_trade_degenerate_sharpe():
    trades = T((10, 1, 2))
    results = optimize(trades, stop_losses=[3.0], take_profits=[5.0], top_n=1)

    sharpe = results[0]["sharpe"]
    assert sharpe == 0.0
    assert math.isfinite(sharpe)


def test_zero_std_sharpe():
    trades = T((4, 10, 20), (3, 11, 15), (2, 12, 30))
    results = optimize(trades, stop_losses=[5.0], take_profits=[10.0], top_n=1)

    sharpe = results[0]["sharpe"]
    assert sharpe == 0.0
    assert not math.isnan(sharpe)
    assert math.isfinite(sharpe)


def test_grid_smaller_than_top_n_returns_all():
    trades = T((1, 0.5, 2), (-1, 2, 0))
    results = optimize(trades, stop_losses=[1.0, 2.0], take_profits=[3.0], top_n=5)

    assert len(results) == 2


def test_empty_dataframe_returns_empty():
    empty = pd.DataFrame(columns=["trade_id", "entry_time", "exit_time", "pnl", "mae", "mfe"])
    assert optimize(empty, stop_losses=[1.0], take_profits=[2.0]) == []


def test_empty_stop_losses_returns_empty():
    trades = T((1, 1, 1))
    assert optimize(trades, stop_losses=[], take_profits=[2.0]) == []


def test_empty_take_profits_returns_empty():
    trades = T((1, 1, 1))
    assert optimize(trades, stop_losses=[2.0], take_profits=[]) == []


def test_nan_rows_are_dropped():
    clean = T((5, 1, 8), (-3, 6, 1), (2, 1, 3))
    dirty_row = pd.DataFrame(
        [
            {
                "trade_id": 99,
                "entry_time": pd.Timestamp("2024-01-02 09:30:00"),
                "exit_time": pd.Timestamp("2024-01-02 10:00:00"),
                "pnl": np.nan,
                "mae": 4.0,
                "mfe": 5.0,
            }
        ]
    )
    dirty = pd.concat([clean, dirty_row], ignore_index=True)

    clean_result = optimize(clean, stop_losses=[5.0], take_profits=[7.0], top_n=1)[0]
    dirty_result = optimize(dirty, stop_losses=[5.0], take_profits=[7.0], top_n=1)[0]

    assert dirty_result["total_pnl"] == clean_result["total_pnl"]
    assert dirty_result["stopped_out"] == clean_result["stopped_out"]


def test_performance_1024_trials():
    rng = np.random.default_rng(42)
    n = 5000
    pnl = rng.normal(loc=1.0, scale=10.0, size=n)
    mae = rng.uniform(0.0, 20.0, size=n)
    mfe = rng.uniform(0.0, 25.0, size=n)

    trades = pd.DataFrame(
        {
            "trade_id": np.arange(1, n + 1),
            "entry_time": pd.date_range("2024-01-01", periods=n, freq="min"),
            "exit_time": pd.date_range("2024-01-01 00:01:00", periods=n, freq="min"),
            "pnl": pnl,
            "mae": mae,
            "mfe": mfe,
        }
    )

    sls = [float(value) for value in range(1, 33)]
    tps = [float(value) for value in range(1, 33)]

    start = time.perf_counter()
    results = optimize(trades, stop_losses=sls, take_profits=tps, top_n=5)
    elapsed = time.perf_counter() - start

    assert elapsed < 30.0
    assert len(results) == 5


def test_tie_breakers_are_deterministic():
    trades = T((1, 0, 0), (1, 0, 0), (1, 0, 0))
    results = optimize(trades, stop_losses=[1.0, 2.0], take_profits=[3.0, 4.0], top_n=4)

    pairs = [(result["stop_loss"], result["take_profit"]) for result in results]
    assert pairs == [(1.0, 3.0), (1.0, 4.0), (2.0, 3.0), (2.0, 4.0)]
