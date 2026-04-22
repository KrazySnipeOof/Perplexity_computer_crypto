"""
liquidation_feed.py — Free real-time liquidation data via Binance WebSocket.

Source 1: wss://fstream.binance.com/ws/!forceOrder@arr  (no API key)

Logs [timestamp, symbol, side, price, total_usd] filtered by
config.LIQUIDATION_MIN_USD into logs/liquidations_log.csv.

Phase 3 — fully implemented. Here, a stub that documents the interface.
"""
from __future__ import annotations
import asyncio
import json
from pathlib import Path
import pandas as pd
import config as C


async def stream_liquidations(min_usd: float = C.LIQUIDATION_MIN_USD,
                              out_path: Path = C.LIQUIDATIONS_CSV) -> None:
    """
    Async generator that streams Binance forceOrder events and appends any
    event with total notional ≥ min_usd to `out_path`.

    Message format (per Binance docs):
        {
          "e":"forceOrder",
          "o": { "s":"BTCUSDT","S":"SELL","o":"LIMIT","f":"IOC","q":"0.014",
                 "p":"64750.30","ap":"64750.30","X":"FILLED","l":"0.014",
                 "z":"0.014","T":1713800000000 }
        }
    """
    try:
        import websockets
    except ImportError:
        raise RuntimeError("Install `websockets` for live liquidation stream.")

    async with websockets.connect(C.BINANCE_LIQ_WS_URL) as ws:
        async for raw in ws:
            msg = json.loads(raw)
            o = msg.get("o", {})
            qty = float(o.get("q", 0))
            price = float(o.get("ap") or o.get("p") or 0)
            notional = qty * price
            if notional < min_usd:
                continue
            row = {
                "timestamp": pd.Timestamp(o.get("T"), unit="ms", tz="UTC")
                              .tz_convert("America/New_York"),
                "symbol": o.get("s"),
                "side": o.get("S"),
                "price": price,
                "qty": qty,
                "total_usd": notional,
            }
            header = not out_path.exists()
            pd.DataFrame([row]).to_csv(out_path, mode="a", header=header, index=False)
