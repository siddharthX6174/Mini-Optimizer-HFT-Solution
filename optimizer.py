"""Mini Optimizer — candidate implementation."""

from __future__ import annotations

import numpy as np
import pandas as pd


def optimize(
    trades_df: pd.DataFrame,
    stop_losses: list[float],
    take_profits: list[float],
    top_n: int = 5,
) -> list[dict]:
    """Return the top-N (stop_loss, take_profit) combinations by Sharpe."""

    # Edge cases: empty inputs
    if trades_df.empty or not stop_losses or not take_profits:
        return []

    # Drop rows with NaN in the columns we need
    df = trades_df[["pnl", "mae", "mfe"]].dropna()
    if df.empty:
        return []

    # Extract numpy arrays for fast vectorised work
    pnl = df["pnl"].to_numpy(dtype=float)
    mae = df["mae"].to_numpy(dtype=float)
    mfe = df["mfe"].to_numpy(dtype=float)
    n_trades = len(pnl)

    results = []

    for sl in stop_losses:
        sl = float(sl)
        # Boolean mask: did this trade hit the stop-loss?
        sl_hit = mae >= sl  # shape (n_trades,)

        for tp in take_profits:
            tp = float(tp)
            # Boolean mask: did this trade hit the take-profit?
            tp_hit = mfe >= tp  # shape (n_trades,)

            # Apply rules with SL priority:
            #   SL fires  -> adjusted = -sl
            #   TP fires  -> adjusted = +tp   (only if SL did NOT fire)
            #   neither   -> adjusted = pnl
            adjusted = np.where(sl_hit, -sl,
                        np.where(tp_hit, tp, pnl))

            stopped_out = int(sl_hit.sum())
            took_profit = int((tp_hit & ~sl_hit).sum())
            total_pnl   = float(adjusted.sum())

            # Sharpe: mean / std (ddof=0); degenerate cases -> 0.0
            if n_trades < 2:
                sharpe = 0.0
            else:
                std = float(np.std(adjusted, ddof=0))
                sharpe = float(np.mean(adjusted) / std) if std != 0.0 else 0.0

            results.append({
                "stop_loss":   sl,
                "take_profit": tp,
                "sharpe":      sharpe,
                "total_pnl":   total_pnl,
                "stopped_out": stopped_out,
                "took_profit": took_profit,
            })

    # Sort: sharpe DESC, total_pnl DESC, (sl, tp) ASC
    results.sort(
        key=lambda r: (-r["sharpe"], -r["total_pnl"], r["stop_loss"], r["take_profit"])
    )

    return results[:top_n]
