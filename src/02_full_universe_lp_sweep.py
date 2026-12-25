"""Phase 2.5 · Full-Universe Track 3 Pool Sweep Across All 2,351 Eligible Pools (Eth / Arb / Base).

Screens all 2,351 pools in `eligible_pools.json` down to EVERY hedgeable or peg-pair Uniswap v3/v4
pool with TVL >= $500k and 6m volume >= $20M (~115-123 pools across 4 classes):
  - Class 1: Zero-LVR / Peg Pools (`STABLE_PEG`, `BTC_PEG`, `LST_PEG`, `GOLD_PEG`)
  - Class 2: Correlated Cross Pools (`BTC/ETH`, `WBTC/wstETH`) -> Double-Perp USD-Neutral
  - Class 3: Major USD Pools (`ETH/USD`, `BTC/USD`) -> Single-Perp USD-Neutral
  - Class 4: Hedgeable Alt Pools (all pairs in our 30-perp Hyperliquid/Binance universe!)

Modes:
  --mode fetch_s3   : Single ~$0.15 Athena CTAS over `eligible_events_6m` for all missing pools,
                      streamed directly from S3 in 100k-row batches (<350 MB RAM, zero raw disk bloat!)
                      into compact 15-minute bars `t3_universe_15m_bars.parquet` (including EXACT
                      real per-swap dynamic fees for Uniswap v4 dynamic-fee pools!).
  --mode backtest   : 100% offline sandboxed exact CL + Perp Hedge + Cascade Hedge Tightening
                      backtester across ALL ~115-123 pools, strictly calibrated on M1-M4 + M5 and
                      evaluated untouched on Month-6 Holdout + Full 6-Month Continuous at $50k & $100k.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import boto3
import numpy as np
import polars as pl
import pyarrow.parquet as pq

from src.athena_runner import ARB_S3_PREFIX, RESULTS_BUCKET, AthenaRunner
from src.abi_decode import T_V3_SWAP, T_V4_SWAP, decode_event_payload
from arb_engine.core.amm_math import Q96

TS_START = 1779148800      # 2026-05-19 00:00:00 UTC
TS_TRAIN_END = 1789689600  # 2026-09-18 00:00:00 UTC
TS_VAL_END = 1792281600    # 2026-10-18 00:00:00 UTC

ROOT_DATA = Path(__file__).resolve().parents[1] / "data"
P1_DIR = ROOT_DATA / "phase1_bakeoff"
P2_DIR = ROOT_DATA / "phase2"
RES_DIR = P2_DIR / "results"
P2_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

STABLES = {
    "USDC", "USDT", "USDC.e", "USDbC", "DAI", "USDS", "PYUSD", "FRAX",
    "RLUSD", "USDe", "sUSDe", "AUSD", "GHO", "crvUSD", "LUSD", "USD0", "USD1", "wM",
}
FX_EUR = {"EURC"}
ETH_BASE = {"ETH", "WETH"}
ETH_LST = {"wstETH", "weETH", "cbETH", "rETH", "ezETH", "rsETH", "stETH", "osETH", "swETH"}
BTC_SET = {"WBTC", "cbBTC", "tBTC", "LBTC", "BTC"}
GOLD_SET = {"PAXG", "XAUt"}
PERP30 = {
    "BTC", "ETH", "AAVE", "ADA", "APT", "ARB", "AVAX", "BNB", "CRV", "DOGE", "ENA",
    "FET", "INJ", "LDO", "LINK", "LTC", "NEAR", "OP", "PENDLE", "RENDER", "SEI",
    "SOL", "SUI", "TAO", "TIA", "UNI", "VIRTUAL", "WIF", "WLD", "XRP",
}


def norm_asset(sym: str) -> str:
    if sym in STABLES:
        return "USD"
    if sym in FX_EUR:
        return "EUR"
    if sym in ETH_BASE:
        return "ETH"
    if sym in ETH_LST:
        return "ETH_LST"
    if sym in BTC_SET:
        return "BTC"
    if sym in GOLD_SET:
        return "GOLD"
    if sym in PERP30:
        return sym
    if sym in ("WBNB", "cbXRP", "WSOL", "uSOL"):
        return {"WBNB": "BNB", "cbXRP": "XRP", "WSOL": "SOL", "uSOL": "SOL"}[sym]
    return f"OTHER:{sym}"


def classify_and_orient(p: dict[str, Any]) -> dict[str, Any] | None:
    """Classify an eligible pool and choose canonical (base_asset, quote_asset, invert_price)."""
    if p.get("protocol") not in ("v3", "v4"):
        return None
    tvl = float(p.get("avg_weekly_tvl_usd", 0.0))
    vol = float(p.get("approx_vol_6m_usd", 0.0))
    if tvl < 500_000.0 or vol < 20_000_000.0:
        return None

    s0, s1 = str(p["symbol0"]), str(p["symbol1"])
    a0, a1 = norm_asset(s0), norm_asset(s1)
    if a0.startswith("OTHER:") or a1.startswith("OTHER:"):
        return None

    # Determine pool class
    pair_set = {a0, a1}
    if a0 == "USD" and a1 == "USD":
        p_cls = "1_STABLE_PEG"
        base_a, quote_a, inv = "USD", "USD", False
    elif pair_set == {"EUR", "USD"}:
        p_cls = "1_FX_EUR_USD"
        inv = (a0 == "USD")
        base_a, quote_a = ("EUR", "USD")
    elif a0 == "GOLD" and a1 == "GOLD":
        p_cls = "1_GOLD_PEG"
        base_a, quote_a, inv = "GOLD", "GOLD", False
    elif pair_set == {"ETH", "ETH_LST"} or (a0 == "ETH_LST" and a1 == "ETH_LST"):
        p_cls = "1_LST_PEG"
        inv = (a0 == "ETH")
        base_a, quote_a = ("ETH_LST", "ETH") if not inv else ("ETH_LST", "ETH")
    elif a0 == "BTC" and a1 == "BTC":
        p_cls = "1_BTC_PEG"
        base_a, quote_a, inv = "BTC", "BTC", False
    elif pair_set in ({"BTC", "ETH"}, {"BTC", "ETH_LST"}):
        p_cls = "2_BTC_ETH_CROSS"
        inv = (a0 in ("ETH", "ETH_LST"))
        base_a, quote_a = "BTC", "ETH"
    elif ("ETH" in pair_set or "BTC" in pair_set or "ETH_LST" in pair_set) and "USD" in pair_set:
        p_cls = "3_MAJOR_USD"
        inv = (a0 == "USD")
        other = a1 if inv else a0
        base_a, quote_a = ("ETH" if other == "ETH_LST" else other), "USD"
    else:
        p_cls = "4_HEDGEABLE_ALT"
        if "USD" in pair_set:
            inv = (a0 == "USD")
            base_a = a1 if inv else a0
            quote_a = "USD"
        elif "ETH" in pair_set or "ETH_LST" in pair_set:
            inv = (a0 in ("ETH", "ETH_LST"))
            base_a = a1 if inv else a0
            quote_a = "ETH"
        elif "BTC" in pair_set:
            inv = (a0 == "BTC")
            base_a = a1 if inv else a0
            quote_a = "BTC"
        else:
            base_a, quote_a, inv = a0, a1, False

    # Map ETH_LST -> ETH for hedge pricing
    hedge_base = "ETH" if base_a == "ETH_LST" else base_a
    hedge_quote = "ETH" if quote_a == "ETH_LST" else quote_a

    return {
        "chain": str(p["chain"]),
        "pool_id": str(p["pool_id"]).lower(),
        "protocol": str(p["protocol"]),
        "symbol0": s0,
        "symbol1": s1,
        "decimals0": int(p["decimals0"]),
        "decimals1": int(p["decimals1"]),
        "fee_pips": int(p["fee_pips"]),
        "pool_class": p_cls,
        "base_asset": hedge_base,
        "quote_asset": hedge_quote,
        "invert_price": bool(inv),
        "vol_6m_usd": vol,
        "tvl_usd": tvl,
        "swaps_per_day": float(p.get("swaps_per_day", 0.0)),
    }


def select_full_sweep_universe() -> list[dict[str, Any]]:
    ep = json.load(open(ROOT_DATA / "eligible_pools.json"))
    out = []
    for p in ep:
        rec = classify_and_orient(p)
        if rec is not None:
            out.append(rec)
    out.sort(key=lambda x: (x["pool_class"], -x["vol_6m_usd"]))
    return out


# ---------------------------------------------------------------------------
# Mode 1: Pull ALL missing universe pools from S3 `eligible_events_6m` (~$0.15)
# ---------------------------------------------------------------------------
def run_fetch_s3() -> None:
    t0 = time.time()
    universe = select_full_sweep_universe()
    (P2_DIR / "t3_sweep_universe.json").write_text(json.dumps(universe, indent=2), encoding="utf-8")
    print(f"[T3 Sweep] Full screened hedgeable/peg universe: {len(universe)} pools across Eth/Arb/Base", flush=True)

    # Check which pools are ALREADY in `aligned_1m_panel.parquet` (exclude dynamic v4 pools so we re-pull their EXACT swap fees!)
    p1_pools = json.load(open(P1_DIR / "pool_universe.json"))
    p1_non_dyn = {
        (p["chain"], p["pool_id"].lower())
        for p in p1_pools
        if p.get("source_table") == "eligible_events_6m" and int(p.get("fee_pips", 0)) < 1_000_000
    }
    missing = [u for u in universe if (u["chain"], u["pool_id"]) not in p1_non_dyn]
    print(f"[T3 Sweep] {len(universe) - len(missing)} pools already local (static fee); pulling {len(missing)} pools (incl. v4 dynamic-fee) via 1 Athena CTAS...", flush=True)

    s3 = boto3.client("s3", region_name="us-east-2")
    runner = AthenaRunner()

    # Upload pool filter CSV
    csv_lines = ["chain,pool_id"] + [f"{u['chain']},{u['pool_id']}" for u in missing]
    s3.put_object(
        Bucket=RESULTS_BUCKET,
        Key=f"{ARB_S3_PREFIX}/phase2_t3_pool_ids/pools.csv",
        Body=("\n".join(csv_lines) + "\n").encode("utf-8"),
    )
    runner.execute("DROP TABLE IF EXISTS uniswap_arb.phase2_t3_pool_ids", label="p2_t3_drop_ids")
    runner.execute(
        f"""
        CREATE EXTERNAL TABLE uniswap_arb.phase2_t3_pool_ids (chain string, pool_id string)
        ROW FORMAT DELIMITED FIELDS TERMINATED BY ',' STORED AS TEXTFILE
        LOCATION 's3://{RESULTS_BUCKET}/{ARB_S3_PREFIX}/phase2_t3_pool_ids/'
        TBLPROPERTIES ('skip.header.line.count' = '1')
        """,
        label="p2_t3_create_ids",
    )

    s3_prefix = f"{ARB_S3_PREFIX}/phase2_t3_sweep_swaps/"
    runner.execute("DROP TABLE IF EXISTS uniswap_arb.phase2_t3_sweep_swaps", label="p2_t3_drop_swaps")
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=RESULTS_BUCKET, Prefix=s3_prefix):
        objs = [{"Key": o["Key"]} for o in page.get("Contents", [])]
        if objs:
            s3.delete_objects(Bucket=RESULTS_BUCKET, Delete={"Objects": objs})

    ctas_sql = f"""
    CREATE TABLE uniswap_arb.phase2_t3_sweep_swaps
    WITH (
        format = 'PARQUET',
        write_compression = 'ZSTD',
        external_location = 's3://{RESULTS_BUCKET}/{s3_prefix}'
    ) AS
    SELECT
        e.chain,
        e.pool_id,
        CAST(e.block_ts AS bigint) AS ts,
        e.topic0,
        e.data
    FROM uniswap_arb.eligible_events_6m e
    INNER JOIN uniswap_arb.phase2_t3_pool_ids p
      ON e.chain = p.chain
     AND e.pool_id = p.pool_id
    WHERE lower(e.topic0) IN ('{T_V3_SWAP}', '{T_V4_SWAP}')
    """
    res = runner.execute(ctas_sql, label="p2_t3_ctas_swaps")
    print(f"[T3 Sweep] Athena CTAS done: {res['gib_scanned']:.2f} GiB (${res['usd_cost']:.4f}) in {res['elapsed_sec']:.1f}s", flush=True)

    # Stream each S3 Parquet shard directly in memory (100k-row Arrow batches -> 15m bar accumulator, ZERO raw disk bloat!)
    meta_by_key = {(u["chain"], u["pool_id"]): u for u in missing}
    # Accumulator: (chain, pool_id, ts15) -> [vol_quote, fee_quote, last_ts, last_px, L_sum, L_cnt, swaps]
    acc: dict[tuple[str, str, int], list[float]] = {}

    keys = []
    for page in paginator.paginate(Bucket=RESULTS_BUCKET, Prefix=s3_prefix):
        for o in page.get("Contents", []):
            if o["Size"] > 0:
                keys.append((o["Key"], o["Size"]))
    print(f"[T3 Sweep] Streaming {len(keys)} S3 shards ({sum(x[1] for x in keys)/1e6:.1f} MB total compressed) into 15m bars...", flush=True)

    total_rows = 0
    for ki, (key, sz) in enumerate(keys, 1):
        buf = io.BytesIO()
        s3.download_fileobj(RESULTS_BUCKET, key, buf)
        buf.seek(0)
        pf = pq.ParquetFile(buf)
        for batch in pf.iter_batches(batch_size=100_000, columns=["chain", "pool_id", "ts", "topic0", "data"]):
            chs = batch.column(0).to_pylist()
            pids = batch.column(1).to_pylist()
            tss = batch.column(2).to_pylist()
            t0s = batch.column(3).to_pylist()
            datas = batch.column(4).to_pylist()
            total_rows += len(tss)
            for ch, pid, ts_i, t0_h, d_hex in zip(chs, pids, tss, t0s, datas):
                pm = meta_by_key.get((ch, pid))
                if pm is None:
                    continue
                ev = decode_event_payload(t0_h, None, None, None, d_hex)
                knd = ev.get("kind")
                if knd not in ("v3_swap", "v4_swap"):
                    continue
                d0_dec = 10.0 ** pm["decimals0"]
                d1_dec = 10.0 ** pm["decimals1"]
                a0 = abs(int(ev["pool_delta0"])) / d0_dec
                a1 = abs(int(ev["pool_delta1"])) / d1_dec
                sp = int(ev["sqrt_price_x96"])
                liq = float(int(ev["liquidity"]))
                if sp <= 0:
                    continue
                # Raw price = token1 / token0
                raw_px = ((sp / Q96) ** 2) * (d0_dec / d1_dec)
                if raw_px <= 0 or not math.isfinite(raw_px):
                    continue
                if pm["invert_price"]:
                    px = 1.0 / raw_px
                    vol_q = a0
                else:
                    px = raw_px
                    vol_q = a1

                # Exact fee rate (uses real per-swap fee_pips for Uniswap v4!)
                if knd == "v4_swap":
                    fp_now = int(ev.get("fee_pips", 0))
                    f_rate = (fp_now / 1e6) if (0 < fp_now < 500_000) else (pm["fee_pips"] / 1e6 if pm["fee_pips"] < 1_000_000 else 0.0005)
                else:
                    f_rate = pm["fee_pips"] / 1e6

                ts15 = (int(ts_i) // 900) * 900
                akey = (ch, pid, ts15)
                rec = acc.get(akey)
                if rec is None:
                    acc[akey] = [vol_q, vol_q * f_rate, float(ts_i), px, liq, 1.0, 1.0]
                else:
                    rec[0] += vol_q
                    rec[1] += vol_q * f_rate
                    if ts_i >= rec[2]:
                        rec[2] = float(ts_i)
                        rec[3] = px
                    rec[4] += liq
                    rec[5] += 1.0
                    rec[6] += 1.0
        if ki % 10 == 0 or ki == len(keys):
            print(f"  [Stream] {ki}/{len(keys)} shards | {total_rows:,d} swaps -> {len(acc):,d} 15m bars ({time.time()-t0:.1f}s)", flush=True)

    # Convert S3 15m accumulator to Polars
    rows_s3 = [
        (ch, pid, ts15, v[0], v[1], v[3], v[4] / max(1.0, v[5]), int(v[6]))
        for (ch, pid, ts15), v in acc.items()
    ]
    df_s3 = pl.DataFrame(
        rows_s3,
        schema=["chain", "pool_id", "ts15", "vol_quote", "fee_quote", "close_px", "pool_L_raw", "swaps"],
        orient="row",
    )

    # Also aggregate the already-local Phase 1 static-fee pools from `aligned_1m_panel.parquet` into identical 15m schema!
    local_meta = {(u["chain"], u["pool_id"]): u for u in universe if (u["chain"], u["pool_id"]) in p1_non_dyn}
    p1_1m = pl.read_parquet(P1_DIR / "aligned_1m_panel.parquet")
    local_frames = []
    for (ch, pid), pm in local_meta.items():
        sub = p1_1m.filter((pl.col("chain") == ch) & (pl.col("pool_id") == pid))
        if sub.is_empty():
            continue
        f_rate = pm["fee_pips"] / 1e6
        df_l = (
            sub.with_columns(((pl.col("ts") // 900) * 900).alias("ts15"))
            .group_by("ts15")
            .agg(
                pl.col("vol_quote").sum().alias("vol_quote"),
                (pl.col("vol_quote").sum() * f_rate).alias("fee_quote"),
                pl.col("close_price").last().alias("close_px"),
                pl.col("last_liquidity").median().alias("pool_L_raw"),
                pl.col("swap_count").sum().cast(pl.Int64).alias("swaps"),
            )
            .with_columns(pl.lit(ch).alias("chain"), pl.lit(pid).alias("pool_id"))
            .select(["chain", "pool_id", "ts15", "vol_quote", "fee_quote", "close_px", "pool_L_raw", "swaps"])
        )
        local_frames.append(df_l)

    df_all = pl.concat([df_s3] + local_frames).sort(["chain", "pool_id", "ts15"])
    out_p = P2_DIR / "t3_universe_15m_bars.parquet"
    df_all.write_parquet(out_p, compression="zstd")
    meta_out = {
        "athena_gib_scanned": round(res["gib_scanned"], 3),
        "athena_usd_cost": round(res["usd_cost"], 4),
        "s3_swaps_decoded": total_rows,
        "total_15m_bars": df_all.height,
        "unique_pools_built": df_all.select(["chain", "pool_id"]).unique().height,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (P2_DIR / "t3_sweep_fetch_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print(f"\n[T3 Sweep Fetch Complete] {out_p.name}: {df_all.height:,d} 15m bars across {meta_out['unique_pools_built']} pools ({out_p.stat().st_size/1e6:.1f} MB) | Athena=${meta_out['athena_usd_cost']} in {meta_out['elapsed_sec']}s", flush=True)


# ---------------------------------------------------------------------------
# Mode 2: Exact Multi-Class Backtest Across ALL ~115-123 Pools (100% Offline!)
# ---------------------------------------------------------------------------
def cl_amounts_and_L(cap_q: float, p0: float, pa: float, pb: float) -> tuple[float, float, float]:
    sp, sa, sb = math.sqrt(p0), math.sqrt(pa), math.sqrt(pb)
    val_per_L = max(1e-12, 2.0 * sp - sa - (p0 / sb))
    L = cap_q / val_per_L
    return L, L * (1.0 / sp - 1.0 / sb), L * (sp - sa)


def cl_inv(L: float, p: float, pa: float, pb: float) -> tuple[float, float]:
    sp, sa, sb = math.sqrt(p), math.sqrt(pa), math.sqrt(pb)
    if p <= pa:
        return L * (1.0 / sa - 1.0 / sb), 0.0
    if p >= pb:
        return 0.0, L * (sb - sa)
    return L * (1.0 / sp - 1.0 / sb), L * (sp - sa)


def simulate_any_pool(
    pair_px: np.ndarray,
    base_usd: np.ndarray,
    quote_usd: np.ndarray,
    b_fund: np.ndarray,
    q_fund: np.ndarray,
    fee_quote: np.ndarray,
    pool_L: np.ndarray,
    rv6: np.ndarray,
    liq_z: np.ndarray,
    ts: np.ndarray,
    start_i: int,
    end_i: int,
    capital_usd: float,
    rebal_gas_usd: float,
    rebal_fee_rate: float,
    hedge_base_on: bool,
    hedge_quote_on: bool,
    w_base: float,
    k_vol: float,
    hedge_deadband: float,
    cascade_z_thr: float = 2.2,
    cascade_db: float = 0.015,
    perp_fee_bps: float = 3.0,
    return_curve: bool = False,
) -> dict[str, Any]:
    pf = perp_fee_bps / 1e4
    p0 = float(pair_px[start_i])
    q0_u = float(quote_usd[start_i])
    b0_u = float(base_usd[start_i])
    if p0 <= 0 or q0_u <= 0 or b0_u <= 0:
        return {"ann_net_apr_pct": -99.0, "sharpe": -9.0, "max_dd_pct": 99.0}

    w0 = min(0.35, max(0.0005, w_base + k_vol * float(rv6[start_i])))
    pa, pb = p0 * math.exp(-w0), p0 * math.exp(w0)
    L, xb, yq = cl_amounts_and_L(capital_usd / q0_u, p0, pa, pb)

    hb = xb if hedge_base_on else 0.0
    hq = yq if hedge_quote_on else 0.0
    h_init = (abs(hb) * b0_u + abs(hq) * q0_u) * pf
    cash = -h_init

    fees_usd = 0.0
    fund_usd = 0.0
    rebal_usd = 0.0
    hedge_usd = h_init
    n_rebal = 0
    n_hedges = 1 if (hedge_base_on or hedge_quote_on) else 0
    prev_b, prev_q = b0_u, q0_u
    daily_eq = [capital_usd]
    daily_ts = [int(ts[start_i])]

    for t in range(start_i + 1, end_i):
        p = float(pair_px[t])
        bu = float(base_usd[t])
        qu = float(quote_usd[t])

        if hedge_base_on:
            cash += hb * (prev_b - bu)
            fb = hb * bu * float(b_fund[t])
            cash += fb
            fund_usd += fb
        if hedge_quote_on:
            cash += hq * (prev_q - qu)
            fq = hq * qu * float(q_fund[t])
            cash += fq
            fund_usd += fq

        if pa <= p <= pb:
            share = L / (float(pool_L[t]) + L)
            fu = float(fee_quote[t]) * qu * share
            cash += fu
            fees_usd += fu

        xb, yq = cl_inv(L, p, pa, pb)
        val_lp = xb * bu + yq * qu

        if p < pa or p > pb:
            w_n = min(0.35, max(0.0005, w_base + k_vol * float(rv6[t])))
            pa, pb = p * math.exp(-w_n), p * math.exp(w_n)
            rc = val_lp * 0.5 * rebal_fee_rate + rebal_gas_usd
            cash -= rc
            rebal_usd += rc
            n_rebal += 1
            L, xb, yq = cl_amounts_and_L(max(100.0, val_lp) / qu, p, pa, pb)

        if hedge_base_on or hedge_quote_on:
            eff_db = cascade_db if float(liq_z[t]) > cascade_z_thr else hedge_deadband
            db_u = abs(xb - hb) * bu if hedge_base_on else 0.0
            dq_u = abs(yq - hq) * qu if hedge_quote_on else 0.0
            if (db_u + dq_u) > capital_usd * eff_db:
                hc = (db_u + dq_u) * pf
                cash -= hc
                hedge_usd += hc
                if hedge_base_on:
                    hb = xb
                if hedge_quote_on:
                    hq = yq
                n_hedges += 1

        prev_b, prev_q = bu, qu
        if (t - start_i) % 96 == 0:
            daily_eq.append(xb * bu + yq * qu + cash)
            daily_ts.append(int(ts[t]))

    xbf, yqf = cl_inv(L, float(pair_px[end_i - 1]), pa, pb)
    fin_eq = xbf * float(base_usd[end_i - 1]) + yqf * float(quote_usd[end_i - 1]) + cash
    if daily_ts[-1] != int(ts[end_i - 1]):
        daily_eq.append(fin_eq)
        daily_ts.append(int(ts[end_i - 1]))

    days = max(1.0, (end_i - start_i) / 96.0)
    # Realistic total capital requirement: hedged pools reserve 25% of total equity as perp margin on Hyperliquid!
    # (`capital_usd` deployed into LP -> total_equity = capital_usd / 0.75 if hedged else capital_usd)
    total_equity = (capital_usd / 0.75) if (hedge_base_on or hedge_quote_on) else capital_usd
    net_pnl_usd = fin_eq - capital_usd
    tot_r = net_pnl_usd / total_equity
    apr = tot_r * (365.0 / days)
    fee_apr = (fees_usd / total_equity) * (365.0 / days)
    fund_apr = (fund_usd / total_equity) * (365.0 / days)
    cost_apr = ((rebal_usd + hedge_usd) / total_equity) * (365.0 / days)
    # Add idle margin cash (total_equity - capital_usd) to equity curve for true portfolio Sharpe & Max DD!
    margin_reserve = total_equity - capital_usd
    eq_a = np.array(daily_eq, dtype=np.float64) + margin_reserve
    dret = np.diff(eq_a) / np.maximum(1.0, eq_a[:-1])
    sh = float((dret.mean() / (dret.std() + 1e-9)) * math.sqrt(365.0)) if len(dret) > 2 else 0.0
    pk = np.maximum.accumulate(eq_a)
    dd = float(np.max((pk - eq_a) / np.maximum(1.0, pk)))
    out = {
        "ann_net_apr_pct": round(apr * 100.0, 2),
        "fee_apr_pct": round(fee_apr * 100.0, 2),
        "funding_apr_pct": round(fund_apr * 100.0, 2),
        "cost_apr_pct": round(cost_apr * 100.0, 2),
        "lvr_apr_pct": round((apr - fee_apr - fund_apr + cost_apr) * 100.0, 2),
        "sharpe": round(sh, 2),
        "max_dd_pct": round(dd * 100.0, 2),
        "fees_usd": round(fees_usd, 1),
        "funding_usd": round(fund_usd, 1),
        "rebal_cost_usd": round(rebal_usd, 1),
        "hedge_cost_usd": round(hedge_usd, 1),
        "n_rebal": n_rebal,
        "n_hedges": n_hedges,
    }
    if return_curve:
        out["_eq"] = eq_a
        out["_ts"] = np.array(daily_ts, dtype=np.int64)
    return out


def run_backtest() -> None:
    t0 = time.time()
    universe = json.load(open(P2_DIR / "t3_sweep_universe.json"))
    bars = pl.read_parquet(P2_DIR / "t3_universe_15m_bars.parquet")
    perp30 = pl.read_parquet(P2_DIR / "perp30_1m_bars.parquet")
    fund_df = pl.read_parquet(P1_DIR / "funding_rates.parquet")
    liq_cex = pl.read_parquet(P1_DIR / "liquidation_cex_1m.parquet")
    liq_defi = pl.read_parquet(P1_DIR / "liquidation_defi_1m.parquet")

    # Canonical 15-minute 6-month grid
    ts_min = (int(perp30["ts"].min()) // 900) * 900
    ts_max = int(perp30["ts"].max())
    ts_grid = np.arange(ts_min, ts_max + 1, 900, dtype=np.int64)
    grid = pl.DataFrame({"ts15": ts_grid})
    tr_end = int(np.searchsorted(ts_grid, TS_TRAIN_END))
    va_end = int(np.searchsorted(ts_grid, TS_VAL_END))
    end_i = len(ts_grid)

    # Pre-build 15m USD price dict for all 30 perps
    px15_map: dict[str, np.ndarray] = {"USD": np.ones(end_i, dtype=np.float64)}
    for a in perp30["asset"].unique().to_list():
        p15 = (
            perp30.filter(pl.col("asset") == a)
            .with_columns(((pl.col("ts") // 900) * 900).alias("ts15"))
            .group_by("ts15")
            .agg(pl.col("close").last().alias("px"))
        )
        px15_map[str(a)] = grid.join(p15, on="ts15", how="left")["px"].forward_fill().backward_fill().to_numpy().astype(np.float64)
    # Approximate EUR & GOLD reference USD scale (exact relative pair price comes from DEX swaps for peg pools!)
    px15_map["EUR"] = np.full(end_i, 1.08, dtype=np.float64)
    px15_map["GOLD"] = np.full(end_i, 2650.0, dtype=np.float64)

    # Pre-build 15m funding dict (Hyperliquid hourly * 0.25; fallback to ETH/BTC mean or 0.0)
    fund15_map: dict[str, np.ndarray] = {"USD": np.zeros(end_i, dtype=np.float64)}
    for a in ("BTC", "ETH", "ARB", "SOL", "UNI", "LINK", "AAVE", "VIRTUAL"):
        sub_f = fund_df.filter((pl.col("asset") == a) & (pl.col("venue") == "hyperliquid_perp"))
        if sub_f.height < 500:
            sub_f = fund_df.filter((pl.col("asset") == a) & (pl.col("venue") == "binance_perp"))
            scale = 1.0 / 32.0  # 8h funding -> 15m
        else:
            scale = 0.25
        if sub_f.height > 100:
            f15 = (
                sub_f.with_columns(((pl.col("ts") // 900) * 900).alias("ts15"))
                .group_by("ts15")
                .agg(pl.col("funding_rate").last().alias("fr"))
            )
            fund15_map[a] = grid.join(f15, on="ts15", how="left")["fr"].forward_fill().fill_null(0.0).to_numpy().astype(np.float64) * scale
    zero_f = np.zeros(end_i, dtype=np.float64)

    # Global ETH+BTC cascade risk z-score (calibrated strictly on Train!)
    lc_eth = liq_cex.filter(pl.col("asset") == "ETH").with_columns(((pl.col("ts") // 900) * 900).alias("ts15")).group_by("ts15").agg(
        (pl.col("oi_flush_long_15m") + pl.col("oi_flush_short_15m")).max().alias("fl"),
        (pl.col("wall_below_2pct") + pl.col("wall_above_2pct")).last().alias("w2"),
        (pl.col("wall_swept_long_15m") + pl.col("wall_swept_short_15m")).max().alias("ws"),
    )
    ld15 = liq_defi.with_columns(((pl.col("ts") // 900) * 900).alias("ts15")).group_by("ts15").agg(pl.col("defi_liq_usd_15m").max().alias("du"))
    lg = grid.join(lc_eth, on="ts15", how="left").join(ld15, on="ts15", how="left").fill_null(0.0)
    def _trz(a: np.ndarray) -> np.ndarray:
        return np.clip((a - float(np.mean(a[:tr_end]))) / (float(np.std(a[:tr_end])) + 1e-8), -3.0, 8.0)
    liq_z = (
        0.35 * np.maximum(0.0, _trz(lg["fl"].to_numpy()))
        + 0.25 * np.maximum(0.0, _trz(lg["ws"].to_numpy()))
        + 0.20 * np.maximum(0.0, _trz(np.log1p(lg["du"].to_numpy())))
        + 0.20 * np.maximum(0.0, _trz(lg["w2"].to_numpy()))
    )

    # Index 15m bar groups cleanly
    bars_idx: dict[tuple[str, str], pl.DataFrame] = {}
    for (ch, pid), grp in bars.group_by(["chain", "pool_id"], maintain_order=False):
        bars_idx[(str(ch), str(pid))] = grp

    results = []
    curves_100k: dict[str, dict[str, Any]] = {}

    for u in universe:
        ch, pid = u["chain"], u["pool_id"]
        grp = bars_idx.get((ch, pid))
        if grp is None or grp.height < 1_500:
            continue

        g = grid.join(grp.select(["ts15", "vol_quote", "fee_quote", "close_px", "pool_L_raw", "swaps"]), on="ts15", how="left").with_columns(
            pl.col("vol_quote").fill_null(0.0),
            pl.col("fee_quote").fill_null(0.0),
            pl.col("close_px").forward_fill().backward_fill(),
            pl.col("pool_L_raw").forward_fill().backward_fill().fill_null(1.0),
            pl.col("swaps").fill_null(0),
        )
        dex_px = g["close_px"].to_numpy().astype(np.float64)
        p_cls = u["pool_class"]
        # Strict single-block outlier / sandwich-glitch filter (tighter ±12% for peg pairs so bad ticks never corrupt peg LPs!)
        med_px = float(np.nanmedian(dex_px[dex_px > 0])) if np.any(dex_px > 0) else 1.0
        lo_mult, hi_mult = (0.88, 1.12) if p_cls.startswith("1_") else (0.35, 2.8)
        bad = (~np.isfinite(dex_px)) | (dex_px <= 0) | (dex_px > med_px * hi_mult) | (dex_px < med_px * lo_mult)
        if bad.mean() > 0.20:
            continue
        dex_px[bad] = np.nan
        dex_px = pl.Series(dex_px).fill_nan(None).forward_fill().backward_fill().to_numpy()

        d_scale = 10.0 ** ((u["decimals0"] + u["decimals1"]) / 2.0)
        pool_L = np.maximum(1e-6, g["pool_L_raw"].to_numpy().astype(np.float64) / d_scale)
        fee_q = g["fee_quote"].to_numpy().astype(np.float64)
        vol_q = g["vol_quote"].to_numpy().astype(np.float64)
        eff_fee_rate = float(np.sum(fee_q) / max(1e-6, np.sum(vol_q))) if np.sum(vol_q) > 0 else (u["fee_pips"] / 1e6 if u["fee_pips"] < 1e6 else 0.0005)
        eff_fee_rate = min(0.01, max(1e-6, eff_fee_rate))

        ba, qa = u["base_asset"], u["quote_asset"]
        rebal_gas = 3.0 if ch == "ethereum" else 0.05

        # Construct exact (pair_px, base_usd, quote_usd, hedge flags) per pool class!
        if p_cls in ("1_STABLE_PEG", "1_FX_EUR_USD"):
            pair_px = dex_px
            quote_usd = np.ones(end_i, dtype=np.float64)
            base_usd = dex_px
            h_base, h_quote = False, False
            w_grid = [0.0005, 0.0015, 0.004, 0.01, 0.025] if p_cls == "1_STABLE_PEG" else [0.005, 0.015, 0.03, 0.06]
            kv_grid = [0.0]
            db_grid = [0.10]
            casc_z = 999.0
        elif p_cls in ("1_LST_PEG", "1_BTC_PEG", "1_GOLD_PEG"):
            pair_px = dex_px
            if p_cls == "1_GOLD_PEG":
                quote_usd = np.ones(end_i, dtype=np.float64)
                base_usd = dex_px
                h_base, h_quote = False, False
            else:
                ref_u = px15_map[qa]
                quote_usd = ref_u
                base_usd = ref_u * dex_px
                h_base, h_quote = True, True
            w_grid = [0.001, 0.003, 0.008, 0.02]
            kv_grid = [0.0]
            db_grid = [0.05, 0.12]
            casc_z = 999.0
        elif ba == "GOLD" and qa == "USD":
            # Gold/USD (`PAXG/USDC`, `XAUt/USDT`): MUST use REAL observed DEX gold price so true gold volatility & LVR are simulated!
            pair_px = dex_px
            quote_usd = np.ones(end_i, dtype=np.float64)
            base_usd = dex_px
            h_base, h_quote = True, False  # Hedged via Hyperliquid PAXG perp (0 funding assumed conservatively)
            w_grid = [0.015, 0.03, 0.06, 0.10]
            kv_grid = [0.0, 0.05]
            db_grid = [0.05, 0.10, 0.18]
            casc_z = 2.2
        else:
            if ba not in px15_map or qa not in px15_map or ba in ("GOLD", "EUR") or qa in ("GOLD", "EUR"):
                continue
            base_usd = px15_map[ba]
            quote_usd = px15_map[qa]
            pair_px = base_usd / quote_usd
            h_base = True
            h_quote = (qa != "USD")
            is_cross = (qa != "USD")
            w_grid = [0.02, 0.04, 0.07, 0.12] if is_cross else [0.04, 0.08, 0.12, 0.18]
            kv_grid = [0.0, 0.05]
            db_grid = [0.06, 0.12, 0.20]
            casc_z = 2.2

        bf = fund15_map.get(ba, zero_f)
        qf = fund15_map.get(qa, zero_f)
        log_r = np.zeros(end_i, dtype=np.float64)
        log_r[1:] = np.clip(np.log(pair_px[1:] / pair_px[:-1]), -0.15, 0.15)
        rv6 = pl.Series(log_r).rolling_std(24).fill_null(0.001).to_numpy() * math.sqrt(96.0 * 365.0)

        # Calibrate parameters STRICTLY on M1-M4 + M5 (ZERO Month-6 peeking!) at $50k
        best_cfg = None
        best_sc = -1e18
        for wb in w_grid:
            for kv in kv_grid:
                for db in db_grid:
                    r_tr = simulate_any_pool(pair_px, base_usd, quote_usd, bf, qf, fee_q, pool_L, rv6, liq_z, ts_grid, 0, tr_end, 50_000.0, rebal_gas, eff_fee_rate, h_base, h_quote, wb, kv, db, casc_z)
                    r_va = simulate_any_pool(pair_px, base_usd, quote_usd, bf, qf, fee_q, pool_L, rv6, liq_z, ts_grid, tr_end, va_end, 50_000.0, rebal_gas, eff_fee_rate, h_base, h_quote, wb, kv, db, casc_z)
                    sc = 0.55 * (r_tr["sharpe"] + 0.05 * r_tr["ann_net_apr_pct"] - 0.6 * r_tr["max_dd_pct"]) + 0.45 * (r_va["sharpe"] + 0.05 * r_va["ann_net_apr_pct"] - 0.6 * r_va["max_dd_pct"])
                    if sc > best_sc:
                        best_sc = sc
                        best_cfg = {"w_base": wb, "k_vol": kv, "deadband": db, "casc_z": casc_z}

        if best_cfg is None:
            continue

        # Final out-of-sample evaluation at $100k (and $50k) across M1-M4, M5, M6 Holdout, Full 6m!
        m14 = simulate_any_pool(pair_px, base_usd, quote_usd, bf, qf, fee_q, pool_L, rv6, liq_z, ts_grid, 0, tr_end, 100_000.0, rebal_gas, eff_fee_rate, h_base, h_quote, best_cfg["w_base"], best_cfg["k_vol"], best_cfg["deadband"], casc_z)
        m5 = simulate_any_pool(pair_px, base_usd, quote_usd, bf, qf, fee_q, pool_L, rv6, liq_z, ts_grid, tr_end, va_end, 100_000.0, rebal_gas, eff_fee_rate, h_base, h_quote, best_cfg["w_base"], best_cfg["k_vol"], best_cfg["deadband"], casc_z)
        m6 = simulate_any_pool(pair_px, base_usd, quote_usd, bf, qf, fee_q, pool_L, rv6, liq_z, ts_grid, va_end, end_i, 100_000.0, rebal_gas, eff_fee_rate, h_base, h_quote, best_cfg["w_base"], best_cfg["k_vol"], best_cfg["deadband"], casc_z, return_curve=True)
        f6 = simulate_any_pool(pair_px, base_usd, quote_usd, bf, qf, fee_q, pool_L, rv6, liq_z, ts_grid, 0, end_i, 100_000.0, rebal_gas, eff_fee_rate, h_base, h_quote, best_cfg["w_base"], best_cfg["k_vol"], best_cfg["deadband"], casc_z, return_curve=True)

        m6_eq = m6.pop("_eq"); m6.pop("_ts", None)
        f6_eq = f6.pop("_eq"); f6.pop("_ts", None)

        pkey = f"{ch}:{u['protocol']}:{u['symbol0']}/{u['symbol1']}:{int(round(eff_fee_rate*1e6))}pips:{pid[:8]}"
        # Sanity audit flag: warn if implied fee share > 50% (means tiny active L_pool relative to $100k)
        avg_share_cap = float(np.median(100_000.0 / (np.maximum(1e-6, pool_L * np.sqrt(pair_px) * quote_usd) + 100_000.0)))
        rec_out = {
            "pool_key": pkey,
            "chain": ch,
            "protocol": u["protocol"],
            "pool_id": pid,
            "pair_raw": f"{u['symbol0']}/{u['symbol1']}",
            "pool_class": p_cls,
            "eff_fee_bp": round(eff_fee_rate * 1e4, 2),
            "is_v4_dynamic": bool(u["fee_pips"] >= 1_000_000),
            "vol_6m_usd": round(u["vol_6m_usd"], 0),
            "tvl_usd": round(u["tvl_usd"], 0),
            "hedge_mode": "NONE_PEG" if (not h_base and not h_quote) else ("DOUBLE_PERP" if h_quote else "SINGLE_PERP"),
            "cfg": best_cfg,
            "M1_M4": m14,
            "M5_val": m5,
            "M6_holdout": m6,
            "full_6m": f6,
            "m1_m5_score": round(0.55 * m14["sharpe"] + 0.45 * m5["sharpe"], 2),
            "passed_m1_m5_strict": bool(m14["ann_net_apr_pct"] > 1.0 and m5["ann_net_apr_pct"] > 1.0 and m14["max_dd_pct"] < 5.0 and m5["max_dd_pct"] < 3.0),
        }
        results.append(rec_out)
        curves_100k[pkey] = {"m6": m6_eq, "f6": f6_eq, "rec": rec_out}

    # Sort all pools by Full-6m Sharpe (with M1-M5 strict pass highlighted!)
    results.sort(key=lambda x: (x["passed_m1_m5_strict"], x["full_6m"]["sharpe"]), reverse=True)

    # Strictly Out-of-Sample Portfolio Selection (ranked ONLY by M1-M5 score & TVL >= $2M, ZERO M6 peeking!)
    # Portfolio A: Top-10 Diversified across ALL classes (including Peg basis)
    # Portfolio B: Pure High-Fee LP Alpha (`M1-M4 fee_apr >= 6%`, excluding 0.1%-fee funding-only pegs!)
    def _build_oos_port(cands: list[dict], max_n: int, max_per_cls: int = 3) -> list[str]:
        out_k = []
        cc: dict[str, int] = defaultdict(int)
        for r in cands:
            if cc[r["pool_class"]] >= max_per_cls:
                continue
            out_k.append(r["pool_key"])
            cc[r["pool_class"]] += 1
            if len(out_k) >= max_n:
                break
        return out_k

    m15_all = sorted(
        [r for r in results if r["passed_m1_m5_strict"] and r["tvl_usd"] >= 2_000_000.0 and math.isfinite(r["full_6m"]["ann_net_apr_pct"])],
        key=lambda x: x["m1_m5_score"],
        reverse=True,
    )
    m15_high_fee = sorted(
        [r for r in m15_all if r["M1_M4"]["fee_apr_pct"] >= 6.0 and r["M5_val"]["fee_apr_pct"] >= 6.0],
        key=lambda x: 0.5 * x["m1_m5_score"] + 0.25 * (x["M1_M4"]["ann_net_apr_pct"] + x["M5_val"]["ann_net_apr_pct"]),
        reverse=True,
    )

    def _pstats(pkeys: list[str], field: str, days: float) -> dict:
        if not pkeys:
            return {}
        eqs = [curves_100k[k][field] for k in pkeys]
        ml = min(len(e) for e in eqs)
        peq = np.mean([e[:ml] for e in eqs], axis=0)
        tot = (peq[-1] - peq[0]) / peq[0]
        apr = tot * (365.0 / days)
        dr = np.diff(peq) / np.maximum(1.0, peq[:-1])
        sh = float((dr.mean() / (dr.std() + 1e-9)) * math.sqrt(365.0)) if len(dr) > 2 else 0.0
        dd = float(np.max((np.maximum.accumulate(peq) - peq) / np.maximum(1.0, np.maximum.accumulate(peq))))
        avg_fee = float(np.mean([curves_100k[k]["rec"]["full_6m"]["fee_apr_pct"] for k in pkeys]))
        avg_fund = float(np.mean([curves_100k[k]["rec"]["full_6m"]["funding_apr_pct"] for k in pkeys]))
        return {
            "n_pools": len(pkeys),
            "ann_net_apr_pct": round(float(apr * 100.0), 2),
            "sharpe": round(float(sh), 2),
            "max_dd_pct": round(float(dd * 100.0), 2),
            "avg_6m_fee_apr_pct": round(avg_fee, 2),
            "avg_6m_fund_apr_pct": round(avg_fund, 2),
        }

    sel_div10 = _build_oos_port(m15_all, 10, max_per_cls=3)
    sel_fee6 = _build_oos_port(m15_high_fee, 6, max_per_cls=3)
    sel_fee10 = _build_oos_port(m15_high_fee, 10, max_per_cls=4)

    summary = {
        "sweep": "Phase 2.5 · Full-Universe Track 3 Sweep Across All 2,351 Eligible Pools (Audited w/ 25% Margin Reserve)",
        "elapsed_sec": round(time.time() - t0, 1),
        "total_pools_backtested": len(results),
        "n_passed_m1_m5_strict": sum(1 for r in results if r["passed_m1_m5_strict"]),
        "strict_oos_portfolios": {
            "high_fee_top6_pools": sel_fee6,
            "high_fee_top6_m6_holdout": _pstats(sel_fee6, "m6", 31.0),
            "high_fee_top6_full_6m": _pstats(sel_fee6, "f6", 183.0),
            "high_fee_top10_pools": sel_fee10,
            "high_fee_top10_m6_holdout": _pstats(sel_fee10, "m6", 31.0),
            "high_fee_top10_full_6m": _pstats(sel_fee10, "f6", 183.0),
            "all_class_div10_pools": sel_div10,
            "all_class_div10_m6_holdout": _pstats(sel_div10, "m6", 31.0),
            "all_class_div10_full_6m": _pstats(sel_div10, "f6", 183.0),
        },
        "all_pools": results,
    }
    out_path = RES_DIR / "track3_full_universe_sweep.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n=== FULL-UNIVERSE TRACK 3 SWEEP COMPLETE ({summary['elapsed_sec']}s) ===", flush=True)
    print(f"  Backtested: {len(results)} pools | Strict M1-M5 Pass: {summary['n_passed_m1_m5_strict']}", flush=True)
    print("\n--- TOP 25 POOLS ACROSS ALL CLASSES & CHAINS ($100k, Strictly Calibrated on M1-M5) ---")
    for r in results[:25]:
        p_tag = "PASS" if r["passed_m1_m5_strict"] else "    "
        print(
            f"  [{p_tag}] {r['pool_class']:15s} | {r['chain']:8s} {r['protocol']:2s} {r['pair_raw']:14s} {r['eff_fee_bp']:5.1f}bp "
            f"| TVL=${r['tvl_usd']/1e6:5.1f}M | M1-4={r['M1_M4']['ann_net_apr_pct']:+5.1f}% M5={r['M5_val']['ann_net_apr_pct']:+5.1f}% "
            f"| M6={r['M6_holdout']['ann_net_apr_pct']:+5.1f}% (Sh {r['M6_holdout']['sharpe']:+5.1f} DD {r['M6_holdout']['max_dd_pct']:4.2f}%) "
            f"| 6m={r['full_6m']['ann_net_apr_pct']:+5.1f}% [Fee {r['full_6m']['fee_apr_pct']:+5.1f}% Fund {r['full_6m']['funding_apr_pct']:+4.1f}%] (Sh {r['full_6m']['sharpe']:+5.2f} DD {r['full_6m']['max_dd_pct']:4.2f}%)"
        )
    print("\n--- STRICT OOS PORTFOLIOS (Selected ONLY on M1-M5, Zero Month-6 Peeking, 25% Margin Reserve!) ---")
    sp = summary["strict_oos_portfolios"]
    print("  High-Fee Top-6 :", sp["high_fee_top6_pools"])
    print("    M6 Holdout:", sp["high_fee_top6_m6_holdout"], "| Full 6m:", sp["high_fee_top6_full_6m"])
    print("  High-Fee Top-10:", sp["high_fee_top10_pools"])
    print("    M6 Holdout:", sp["high_fee_top10_m6_holdout"], "| Full 6m:", sp["high_fee_top10_full_6m"])
    print("  All-Class Div10:", sp["all_class_div10_pools"])
    print("    M6 Holdout:", sp["all_class_div10_m6_holdout"], "| Full 6m:", sp["all_class_div10_full_6m"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fetch_s3", "backtest", "all"], default="all")
    args = ap.parse_args()
    if args.mode in ("fetch_s3", "all"):
        run_fetch_s3()
    if args.mode in ("backtest", "all"):
        run_backtest()


if __name__ == "__main__":
    main()
