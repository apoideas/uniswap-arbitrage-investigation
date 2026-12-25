"""Phase 2 · Milestone 1 (Gating Step): Track 4 1-Second / Tick `aggTrades` Realism Audit.

Streams millisecond-timestamped Binance USD-M Futures `aggTrades` (with exact `is_buyer_maker`
bid/ask crossing side!) across 16 balanced days (8 major cascade storm days + 8 calm/normal days)
and 12 perps (BTC, ETH + 10 followers), compacting directly on the fly into 1-second microstructure
bars (`ask_px`, `bid_px`, `last_px`, `vwap_buy`, `vwap_sell`, `buy_vol_usd`, `sell_vol_usd`,
`eff_half_spread_bps`) with < 400 MB peak RAM.

Then runs an uncompromising realism audit crossing REAL Ask on buys & REAL Bid on sells:
  1. Shock-time realized effective half-spread (median / p75 / p95 bps) per follower asset
  2. Exact latency decay curve: 1s, 2s, 3s, 5s, 10s, 15s, 30s, 60s entry delay
     across Active Cascades vs Normal Shocks and Storm Days vs Calm Days
  3. Holding-horizon sweep (30s, 60s, 180s, 300s) + Post-Cascade Exhaustion Fade verification

Usage:
  python 01_track4_tick_realism_audit.py --mode fetch
  python 01_track4_tick_realism_audit.py --mode audit
"""

from __future__ import annotations

import argparse
import io
import json
import math
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import polars as pl

ROOT_DATA = Path(__file__).resolve().parents[1] / "data"
P1_DIR = ROOT_DATA / "phase1_bakeoff"
P2_DIR = ROOT_DATA / "phase2"
RES_DIR = P2_DIR / "results"
P2_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

# 16 balanced days: 8 major cascade storm days (Jun + Nov) & 8 calm/normal days (Sep M5 + Oct M6)
STORM_DAYS = [
    "2026-06-03", "2026-06-04", "2026-06-05", "2026-06-06",
    "2026-11-04", "2026-11-08", "2026-11-13", "2026-11-14",
]
CALM_DAYS = [
    "2026-09-21", "2026-09-22", "2026-09-23", "2026-09-24",
    "2026-10-20", "2026-10-21", "2026-10-22", "2026-10-23",
]
ALL_DAYS = STORM_DAYS + CALM_DAYS

ASSETS = [
    ("BTC", "BTCUSDT"),
    ("ETH", "ETHUSDT"),
    ("SOL", "SOLUSDT"),
    ("UNI", "UNIUSDT"),
    ("LINK", "LINKUSDT"),
    ("ARB", "ARBUSDT"),
    ("AAVE", "AAVEUSDT"),
    ("GMX", "GMXUSDT"),
    ("VIRTUAL", "VIRTUALUSDT"),
    ("SUI", "SUIUSDT"),
    ("DOGE", "DOGEUSDT"),
    ("AVAX", "AVAXUSDT"),
]


def _stream_aggtrades_to_1s(asset: str, sym: str, dt_str: str) -> pl.DataFrame | None:
    """Download one daily aggTrades zip into memory and immediately aggregate to 1-second bid/ask bars."""
    url = f"https://data.binance.vision/data/futures/um/daily/aggTrades/{sym}/{sym}-aggTrades-{dt_str}.zip"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=45) as resp:
            raw_bytes = resp.read()
    except Exception:
        return None

    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            csv_name = zf.namelist()[0]
            csv_bytes = zf.read(csv_name)
    except Exception:
        return None

    # Detect header vs headerless cleanly
    first_line = csv_bytes[:120].decode("utf-8", errors="ignore").splitlines()[0]
    has_header = "price" in first_line.lower() or "transact_time" in first_line.lower()

    if has_header:
        df = pl.read_csv(
            io.BytesIO(csv_bytes),
            columns=["price", "quantity", "transact_time", "is_buyer_maker"],
            schema_overrides={
                "price": pl.Float64,
                "quantity": pl.Float64,
                "transact_time": pl.Int64,
                "is_buyer_maker": pl.Boolean,
            },
        )
    else:
        df = pl.read_csv(
            io.BytesIO(csv_bytes),
            has_header=False,
            columns=[1, 2, 5, 6],
            new_columns=["price", "quantity", "transact_time", "is_buyer_maker"],
            schema_overrides={
                "column_2": pl.Float64,
                "column_3": pl.Float64,
                "column_6": pl.Int64,
                "column_7": pl.Boolean,
            },
        )

    if df.is_empty():
        return None

    # `is_buyer_maker == False` -> taker BUY lifted the ASK!
    # `is_buyer_maker == True`  -> taker SELL hit the BID!
    df1 = (
        df.with_columns(
            (pl.col("transact_time") // 1000).alias("ts"),
            (pl.col("price") * pl.col("quantity")).alias("notional"),
        )
        .group_by("ts")
        .agg(
            pl.col("price").last().alias("last_px"),
            pl.col("price").filter(~pl.col("is_buyer_maker")).last().alias("ask_px"),
            pl.col("price").filter(pl.col("is_buyer_maker")).last().alias("bid_px"),
            (
                (pl.col("notional").filter(~pl.col("is_buyer_maker")).sum())
                / pl.col("quantity").filter(~pl.col("is_buyer_maker")).sum().clip(lower_bound=1e-12)
            ).alias("vwap_ask"),
            (
                (pl.col("notional").filter(pl.col("is_buyer_maker")).sum())
                / pl.col("quantity").filter(pl.col("is_buyer_maker")).sum().clip(lower_bound=1e-12)
            ).alias("vwap_bid"),
            pl.col("notional").filter(~pl.col("is_buyer_maker")).sum().alias("buy_vol_usd"),
            pl.col("notional").filter(pl.col("is_buyer_maker")).sum().alias("sell_vol_usd"),
            pl.len().cast(pl.UInt32).alias("n_trades"),
        )
        .sort("ts")
        .with_columns(
            pl.lit(asset).alias("asset"),
            pl.lit(dt_str).alias("day"),
            pl.col("buy_vol_usd").fill_null(0.0).cast(pl.Float32),
            pl.col("sell_vol_usd").fill_null(0.0).cast(pl.Float32),
            pl.col("last_px").cast(pl.Float64),
            pl.col("ask_px").cast(pl.Float64),
            pl.col("bid_px").cast(pl.Float64),
            pl.col("vwap_ask").cast(pl.Float64),
            pl.col("vwap_bid").cast(pl.Float64),
        )
    )
    return df1


def run_fetch() -> None:
    out_dir = P2_DIR / "aggtrades_1s_by_day"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[Tick Fetch] Streaming {len(ALL_DAYS)} days x {len(ASSETS)} perps = {len(ALL_DAYS)*len(ASSETS)} aggTrades zips (4 workers, low-RAM)...", flush=True)

    for di, dt_str in enumerate(ALL_DAYS, 1):
        day_path = out_dir / f"agg1s_{dt_str}.parquet"
        if day_path.exists() and day_path.stat().st_size > 100_000:
            print(f"  [{di:2d}/{len(ALL_DAYS)}] cached {day_path.name} ({day_path.stat().st_size/1e6:.2f} MB)", flush=True)
            continue
        frames = []
        # Keep concurrency at 4 so peak RAM stays < 400 MB even on BTC/ETH storm days
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(_stream_aggtrades_to_1s, a, s, dt_str): a for a, s in ASSETS}
            for f in as_completed(futs):
                res = f.result()
                if res is not None and not res.is_empty():
                    frames.append(res)
        if not frames:
            raise RuntimeError(f"No aggTrades fetched for {dt_str} (network blocked?)")
        day_df = pl.concat(frames).sort(["asset", "ts"])
        day_df.write_parquet(day_path, compression="zstd")
        print(
            f"  [{di:2d}/{len(ALL_DAYS)}] {dt_str}: {day_df.height:,d} 1s rows across {len(frames)}/12 perps "
            f"-> {day_path.stat().st_size/1e6:.2f} MB ({time.time()-t0:.1f}s elapsed)",
            flush=True,
        )
    print(f"[Tick Fetch Complete] {time.time()-t0:.1f}s", flush=True)


def _load_day_grid(dt_str: str) -> tuple[np.ndarray, dict[str, dict[str, np.ndarray]]]:
    """Load one day's 1s Parquet onto a dense 86,400-second grid per asset (strictly forward-filled!)."""
    day_path = P2_DIR / "aggtrades_1s_by_day" / f"agg1s_{dt_str}.parquet"
    df = pl.read_parquet(day_path)
    ts0 = int(df["ts"].min())
    ts0 = (ts0 // 86400) * 86400
    ts_grid = np.arange(ts0, ts0 + 86400, 1, dtype=np.int64)
    grid_df = pl.DataFrame({"ts": ts_grid})

    data_by_asset: dict[str, dict[str, np.ndarray]] = {}
    for asset, _ in ASSETS:
        sub = df.filter(pl.col("asset") == asset)
        if sub.height < 1000:
            continue
        g = grid_df.join(sub, on="ts", how="left")
        # Raw observed ask/bid (before fill) for exact spread audit when both traded in same second
        raw_ask = g["ask_px"].to_numpy()
        raw_bid = g["bid_px"].to_numpy()
        # Causal forward-fill for executable last-known ask/bid/last prices
        last_s = g["last_px"].forward_fill().backward_fill()
        last_px = last_s.to_numpy()
        ask_px = g["ask_px"].forward_fill().fill_null(last_s).to_numpy()
        bid_px = g["bid_px"].forward_fill().fill_null(last_s).to_numpy()
        # Ensure ask >= bid (in rare stale-tick cross, conservatively widen to max/min of {ask, bid, last})
        eff_ask = np.maximum(ask_px, np.maximum(bid_px, last_px))
        eff_bid = np.minimum(bid_px, np.minimum(ask_px, last_px))
        # When ask == bid (only 1 side traded recently), add conservative minimum 1bp half-spread floor for alts, 0.5bp for majors
        min_hs = 0.00005 if asset in ("BTC", "ETH", "SOL") else 0.00015
        tied = eff_ask <= eff_bid * (1.0 + 1e-9)
        eff_ask = np.where(tied, last_px * (1.0 + min_hs), eff_ask)
        eff_bid = np.where(tied, last_px * (1.0 - min_hs), eff_bid)

        buy_v = g["buy_vol_usd"].fill_null(0.0).to_numpy()
        sell_v = g["sell_vol_usd"].fill_null(0.0).to_numpy()
        data_by_asset[asset] = {
            "last": last_px,
            "ask": eff_ask,
            "bid": eff_bid,
            "raw_ask": raw_ask,
            "raw_bid": raw_bid,
            "vol": buy_v + sell_v,
        }
    return ts_grid, data_by_asset


def run_audit() -> None:
    t0 = time.time()
    # Load causal 1m liquidation cascade panels (Phase 1.5) to align exact Active Cascade / Exhaustion / DeFi state!
    liq_cex = pl.read_parquet(P1_DIR / "liquidation_cex_1m.parquet")
    liq_defi = pl.read_parquet(P1_DIR / "liquidation_defi_1m.parquet")

    # Compute BTC+ETH leader liquidation regime state per minute (thresholds from Phase 1.5 Train M1-M4!)
    btc_l = liq_cex.filter(pl.col("asset") == "BTC").select(["ts", "oi_flush_signed_15m", "wall_below_2pct", "wall_above_2pct", "wall_swept_long_15m", "wall_swept_short_15m"])
    eth_l = liq_cex.filter(pl.col("asset") == "ETH").select(["ts", "oi_flush_signed_15m", "wall_below_2pct", "wall_above_2pct", "wall_swept_long_15m", "wall_swept_short_15m"])
    ldr = (
        btc_l.join(eth_l, on="ts", suffix="_eth")
        .join(liq_defi.select(["ts", "defi_liq_usd_15m", "defi_liq_cnt_15m"]), on="ts", how="left")
        .fill_null(0.0)
        .with_columns(
            (pl.col("oi_flush_signed_15m").abs() + pl.col("oi_flush_signed_15m_eth").abs()).alias("oi_flush_abs"),
            (
                pl.col("wall_swept_long_15m") + pl.col("wall_swept_short_15m")
                + pl.col("wall_swept_long_15m_eth") + pl.col("wall_swept_short_15m_eth")
            ).alias("wall_swept"),
            (
                0.5 * (pl.col("wall_below_2pct") + pl.col("wall_above_2pct") + pl.col("wall_below_2pct_eth") + pl.col("wall_above_2pct_eth"))
            ).alias("wall_2pct"),
        )
        .sort("ts")
    )
    # Train-calibrated thresholds from Phase 1.5
    Q90_FLUSH = 0.1251
    Q90_SWEPT = 0.00061
    Q75_WALL = 0.01611
    DEFI_THR = 50_000.0

    # Precompute trailing 15-45m max flush for post-cascade exhaustion detection
    fl_arr = ldr["oi_flush_abs"].to_numpy()
    fl_prev = np.zeros_like(fl_arr)
    for lk in range(15, 46, 5):
        fl_prev[lk:] = np.maximum(fl_prev[lk:], fl_arr[:-lk])
    ldr = ldr.with_columns(pl.Series("fl_prev_30m", fl_prev))

    # Map minute ts -> (is_cex_cascade, is_high_wall, is_defi_burst, is_exhaustion)
    liq_map: dict[int, tuple[bool, bool, bool, bool]] = {}
    for row in ldr.select(["ts", "oi_flush_abs", "wall_swept", "wall_2pct", "defi_liq_usd_15m", "defi_liq_cnt_15m", "fl_prev_30m"]).iter_rows():
        ts_m, ofl, wsw, w2, dusd, dcnt, fp30 = row
        c_casc = (ofl > Q90_FLUSH) or (wsw > Q90_SWEPT)
        c_wall = w2 > Q75_WALL
        c_defi = (dusd >= DEFI_THR) or (dcnt >= 5.0)
        c_exh = (fp30 > Q90_FLUSH) and (not c_casc)
        liq_map[int(ts_m)] = (c_casc, c_wall, c_defi, c_exh)

    followers = [a for a, _ in ASSETS if a not in ("BTC", "ETH")]

    # Collectors
    spread_stats: dict[str, dict[str, list[float]]] = {a: {"calm": [], "shock": [], "cascade": []} for a in followers}

    # Latency decay matrix: (regime_bucket, shock_window_s, delay_s, hold_s) -> list of (gross_mid_bps, real_cross_bps, spread_cost_bps, asset)
    delays = [1, 2, 3, 5, 10, 15, 30, 60]
    holds = [30, 60, 180, 300]
    shock_windows = [(15, 25.0), (30, 35.0), (60, 35.0)]  # (lookback_s, threshold_bps)

    trade_log: dict[tuple, list[tuple[float, float, float, str]]] = {}
    exhaust_log: dict[int, list[tuple[float, float, float, str]]] = {h: [] for h in [60, 180, 300, 900]}

    for dt_str in ALL_DAYS:
        day_type = "storm" if dt_str in STORM_DAYS else "calm_day"
        ts_grid, dmap = _load_day_grid(dt_str)
        if "BTC" not in dmap or "ETH" not in dmap:
            continue

        btc_p = dmap["BTC"]["last"]
        eth_p = dmap["ETH"]["last"]
        # Minute-aligned liquidation flags per second (strictly causal: minute `ts // 60 * 60` uses already-shifted past 5m bars)
        casc_s = np.zeros(86400, dtype=bool)
        wall_s = np.zeros(86400, dtype=bool)
        defi_s = np.zeros(86400, dtype=bool)
        exh_s = np.zeros(86400, dtype=bool)
        for m_i in range(1440):
            ts_m = int(ts_grid[m_i * 60])
            st = liq_map.get(ts_m)
            if st is not None:
                s0, s1 = m_i * 60, (m_i + 1) * 60
                casc_s[s0:s1] = st[0]
                wall_s[s0:s1] = st[1]
                defi_s[s0:s1] = st[2]
                exh_s[s0:s1] = st[3]

        # 1. Measure exact realized effective half-spread (when BOTH buyer-init & seller-init prints occur in same 1s)
        r15_btc = np.zeros(86400)
        r15_eth = np.zeros(86400)
        r15_btc[15:] = np.log(btc_p[15:] / btc_p[:-15]) * 1e4
        r15_eth[15:] = np.log(eth_p[15:] / eth_p[:-15]) * 1e4
        is_shock_15 = (np.abs(r15_btc) >= 25.0) | (np.abs(r15_eth) >= 25.0)

        for a in followers:
            if a not in dmap:
                continue
            ra = dmap[a]["raw_ask"]
            rb = dmap[a]["raw_bid"]
            both = np.isfinite(ra) & np.isfinite(rb) & (ra > rb)
            hs = 0.5 * (ra[both] - rb[both]) / (0.5 * (ra[both] + rb[both])) * 1e4
            hs = np.clip(hs, 0.0, 200.0)
            b_shock = is_shock_15[both]
            b_casc = casc_s[both]
            if np.any(~b_shock):
                spread_stats[a]["calm"].extend(hs[~b_shock][::10].tolist())
            if np.any(b_shock):
                spread_stats[a]["shock"].extend(hs[b_shock].tolist())
            if np.any(b_shock & b_casc):
                spread_stats[a]["cascade"].extend(hs[b_shock & b_casc].tolist())

        # 2. Sub-second / 1s Latency Decay Sweep across shock windows
        for win_s, thr_bps in shock_windows:
            rb_w = np.zeros(86400)
            re_w = np.zeros(86400)
            rb_w[win_s:] = np.log(btc_p[win_s:] / btc_p[:-win_s]) * 1e4
            re_w[win_s:] = np.log(eth_p[win_s:] / eth_p[:-win_s]) * 1e4
            leader_r = np.where(np.abs(rb_w) >= np.abs(re_w), rb_w, re_w)

            # Non-overlapping event trigger scan (minimum 120s cooldown between distinct shock events)
            t = win_s
            while t < 86400 - 400:
                l_mv = float(leader_r[t])
                if abs(l_mv) < thr_bps:
                    t += 1
                    continue
                sgn = 1.0 if l_mv > 0 else -1.0
                is_c = bool(casc_s[t])
                is_w = bool(wall_s[t])
                is_d = bool(defi_s[t])
                is_e = bool(exh_s[t])

                # Classify regime tags
                tags = ["all", day_type]
                if is_c:
                    tags.append("cex_active_cascade")
                    if day_type == "calm_day":
                        tags.append("calm_day_active_cascade")
                    else:
                        tags.append("storm_day_active_cascade")
                else:
                    tags.append("cex_no_cascade")
                if is_w:
                    tags.append("high_resting_wall_2pct")
                if is_d:
                    tags.append("defi_liq_burst")
                if is_e:
                    tags.append("post_cascade_exhaustion")

                for a in followers:
                    if a not in dmap:
                        continue
                    fp = dmap[a]["last"]
                    fa = dmap[a]["ask"]
                    fb = dmap[a]["bid"]
                    # Check follower lag at trigger t: moved < 40% of leader in [t-win_s, t]
                    f_mv = math.log(fp[t] / fp[t - win_s]) * 1e4
                    if f_mv * sgn >= 0.40 * abs(l_mv):
                        continue

                    for dl in delays:
                        t_ent = t + dl
                        for h_s in holds:
                            t_ext = t_ent + h_s
                            # Mid-to-mid gross return (idealized)
                            gross_mid = sgn * math.log(fp[t_ext] / fp[t_ent]) * 1e4
                            # REAL bid/ask crossing return (buy at Ask, sell at Bid; short at Bid, cover at Ask!)
                            if sgn > 0:
                                real_cross = math.log(fb[t_ext] / fa[t_ent]) * 1e4
                            else:
                                real_cross = math.log(fb[t_ent] / fa[t_ext]) * 1e4
                            sp_cost = gross_mid - real_cross

                            for tg in tags:
                                key = (tg, f"{win_s}s_{int(thr_bps)}bp", dl, h_s)
                                trade_log.setdefault(key, []).append((gross_mid, real_cross, sp_cost, a))

                    # Also record dedicated Post-Cascade Exhaustion FADE (opposite direction, 2s entry delay!)
                    if is_e and win_s == 30:
                        t_ent = t + 2
                        for h_s in [60, 180, 300, 900]:
                            t_ext = min(86399, t_ent + h_s)
                            fade_sgn = -sgn
                            gross_mid = fade_sgn * math.log(fp[t_ext] / fp[t_ent]) * 1e4
                            if fade_sgn > 0:
                                real_cross = math.log(fb[t_ext] / fa[t_ent]) * 1e4
                            else:
                                real_cross = math.log(fb[t_ent] / fa[t_ext]) * 1e4
                            exhaust_log[h_s].append((gross_mid, real_cross, gross_mid - real_cross, a))

                t += 120  # 2-minute non-overlapping event cooldown

    # Summarize Spread Audit
    spread_summary = {}
    for a in followers:
        s_a = {}
        for k_s in ("calm", "shock", "cascade"):
            arr = np.array(spread_stats[a][k_s], dtype=np.float64)
            if len(arr) == 0:
                s_a[k_s] = {"n": 0, "p50_bps": 0.0, "p75_bps": 0.0, "p95_bps": 0.0}
            else:
                s_a[k_s] = {
                    "n": int(len(arr)),
                    "p50_bps": round(float(np.median(arr)), 2),
                    "p75_bps": round(float(np.quantile(arr, 0.75)), 2),
                    "p95_bps": round(float(np.quantile(arr, 0.95)), 2),
                }
        spread_summary[a] = s_a

    # Summarize Latency Curves & Holding Horizons
    def _agg_trades(items: list[tuple[float, float, float, str]]) -> dict:
        if not items:
            return {"n": 0}
        gm = np.array([x[0] for x in items], dtype=np.float64)
        rc = np.array([x[1] for x in items], dtype=np.float64)
        sc = np.array([x[2] for x in items], dtype=np.float64)
        # Note: crossing real Ask/Bid ALREADY pays full bid-ask spread; exchange taker fee is ~5bp/side (10bp RT) on Binance
        # and ~3.5bp/side (7bp RT) on Hyperliquid taker, or ~0-2bp/side maker (plus adverse selection).
        return {
            "n": int(len(items)),
            "hit_mid_pct": round(100.0 * float(np.mean(gm > 0)), 1),
            "hit_cross_pct": round(100.0 * float(np.mean(rc > 0)), 1),
            "gross_mid_bps": round(float(np.mean(gm)), 2),
            "real_cross_bps": round(float(np.mean(rc)), 2),
            "avg_rt_spread_bps": round(float(np.mean(sc)), 2),
            "net_hl_taker_7bp": round(float(np.mean(rc) - 7.0), 2),
            "net_bn_taker_10bp": round(float(np.mean(rc) - 10.0), 2),
            "net_maker_3bp": round(float(np.mean(gm) - 3.0), 2),
        }

    # Organize structured latency decay tables for key triggers & regimes
    latency_tables = {}
    for trig in ["15s_25bp", "30s_35bp", "60s_35bp"]:
        latency_tables[trig] = {}
        for rg in ["all", "cex_active_cascade", "cex_no_cascade", "high_resting_wall_2pct", "defi_liq_burst", "storm_day_active_cascade", "calm_day_active_cascade"]:
            # Best-representative hold = 180s (3m) across all delays, plus 60s & 300s
            latency_tables[trig][rg] = {
                f"hold_{h_s}s": {
                    f"delay_{dl}s": _agg_trades(trade_log.get((rg, trig, dl, h_s), []))
                    for dl in delays
                }
                for h_s in holds
            }

    # Per-asset breakdown at realistic 2s delay, 180s hold, 15s_25bp & 30s_35bp during active cascades
    per_asset_cascade = {}
    for trig in ["15s_25bp", "30s_35bp"]:
        items = trade_log.get(("cex_active_cascade", trig, 2, 180), [])
        by_a: dict[str, list] = {}
        for it in items:
            by_a.setdefault(it[3], []).append(it)
        per_asset_cascade[trig] = {a: _agg_trades(v) for a, v in sorted(by_a.items())}

    exhaust_summary = {f"hold_{h}s": _agg_trades(v) for h, v in exhaust_log.items()}

    out = {
        "audit": "Phase 2 Milestone 1 · Track 4 1-Second / Tick aggTrades Realism Audit",
        "elapsed_sec": round(time.time() - t0, 1),
        "days_audited": {"storm_days": STORM_DAYS, "calm_days": CALM_DAYS},
        "followers_audited": followers,
        "effective_half_spread_bps": spread_summary,
        "latency_decay_tables": latency_tables,
        "per_asset_active_cascade_2s_delay_180s_hold": per_asset_cascade,
        "post_cascade_exhaustion_fade_2s_delay": exhaust_summary,
    }
    out_path = RES_DIR / "track4_tick_realism_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\n=== PHASE 2 MILESTONE 1 · TICK REALISM AUDIT COMPLETE ({out['elapsed_sec']}s) ===", flush=True)
    print("\n--- 1. REALIZED EFFECTIVE HALF-SPREAD (bps: calm vs shock vs cascade) ---")
    for a in followers:
        s = spread_summary[a]
        print(f"  {a:8s} | calm p50={s['calm']['p50_bps']:4.2f} | shock p50={s['shock']['p50_bps']:4.2f} p95={s['shock']['p95_bps']:5.2f} | cascade p50={s['cascade']['p50_bps']:4.2f} p95={s['cascade']['p95_bps']:5.2f}")

    for trig in ["15s_25bp", "30s_35bp"]:
        print(f"\n--- 2. LATENCY DECAY ({trig}, hold=180s, REAL Bid/Ask Crossing) ---")
        for rg in ["cex_active_cascade", "cex_no_cascade", "storm_day_active_cascade", "calm_day_active_cascade"]:
            print(f"  Regime: {rg}")
            row_s = []
            for dl in [1, 2, 5, 15, 30, 60]:
                m = latency_tables[trig][rg]["hold_180s"][f"delay_{dl}s"]
                if m.get("n", 0) > 0:
                    row_s.append(f"{dl}s: cross={m['real_cross_bps']:+5.1f}bp (HL7={m['net_hl_taker_7bp']:+5.1f}, sp={m['avg_rt_spread_bps']:.1f}, n={m['n']})")
            print("    " + " | ".join(row_s))

    print("\n--- 3. POST-CASCADE EXHAUSTION FADE (2s delay, REAL Bid/Ask Crossing) ---")
    for hk, hv in exhaust_summary.items():
        print(f"  {hk:10s}: {hv}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fetch", "audit", "all"], default="all")
    args = ap.parse_args()
    if args.mode in ("fetch", "all"):
        run_fetch()
    if args.mode in ("audit", "all"):
        run_audit()


if __name__ == "__main__":
    main()
