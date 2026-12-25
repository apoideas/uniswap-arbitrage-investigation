"""1-Hour Non-Obvious Correlation Discovery · Step 1: Full Long-Tail 2,351-Pool + 50-Perp 1h Tensor Builder.

Serverless AWS Athena SQL aggregates all 2,351 eligible Uniswap v2/v3/v4 pools across Ethereum,
Base, and Arbitrum directly into 1-hour (`3600s`) bars (~$0.04-$0.06, ~40s, ~50 MB output, <400 MB local RAM).

Merges with:
  - 50 Binance USD-M Perpetual Futures (resampled from 5m -> 1h)
  - $693.2M decoded on-chain DeFi liquidations (resampled 1m -> 1h)
  - Overlapping 5m return correlations for Opportunity 5 (Time-Scale Divergence: 5m vs 1h vs 1d)

Usage:
  python 01_build_hourly_2351_tensor.py --mode fetch_athena
  python 01_build_hourly_2351_tensor.py --mode build_tensor
  python 01_build_hourly_2351_tensor.py --mode upload_s3
"""

from __future__ import annotations

import argparse
import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import boto3
import numpy as np
import polars as pl

from src.athena_runner import ARB_S3_PREFIX, RESULTS_BUCKET, AthenaRunner
from src.abi_decode import T_V2_SWAP, T_V3_SWAP, T_V4_SWAP

ROOT_DATA = Path(__file__).resolve().parents[1] / "data"
P1_DIR = ROOT_DATA / "phase1_bakeoff"
T2_DIR = ROOT_DATA / "tier2_corr"
H1_DIR = ROOT_DATA / "hourly_opp"
H1_DIR.mkdir(parents=True, exist_ok=True)

TS_START = int(datetime(2026, 5, 19, 0, 0, 0, tzinfo=timezone.utc).timestamp())
TS_END = int(datetime(2026, 11, 18, 0, 0, 0, tzinfo=timezone.utc).timestamp())

STABLE_SYMS = {
    "USDC", "USDT", "USDC.e", "USDbC", "DAI", "USDS", "PYUSD", "FRAX",
    "RLUSD", "USDe", "sUSDe", "AUSD", "GHO", "crvUSD", "LUSD", "USD0", "USD1", "wM",
}
ETH_SYMS = {"ETH", "WETH", "wstETH", "cbETH", "rETH", "weETH", "stETH"}
BTC_SYMS = {"WBTC", "cbBTC", "tBTC", "LBTC", "BTC"}


def _canon(sym: str) -> str:
    if sym in STABLE_SYMS:
        return "USD"
    if sym in ETH_SYMS:
        return "ETH"
    if sym in BTC_SYMS:
        return "BTC"
    return sym


def _orient(sym0: str, sym1: str) -> tuple[str, str, bool]:
    """Return `(base_asset, quote_asset, invert_price)`. `invert=False` means `price = tok1/tok0`."""
    a0, a1 = _canon(sym0), _canon(sym1)
    if a1 == "USD" and a0 != "USD":
        return a0, "USD", False
    if a0 == "USD" and a1 != "USD":
        return a1, "USD", True
    if a1 == "ETH" and a0 != "ETH":
        return a0, "ETH", False
    if a0 == "ETH" and a1 != "ETH":
        return a1, "ETH", True
    if a1 == "BTC" and a0 != "BTC":
        return a0, "BTC", False
    if a0 == "BTC" and a1 != "BTC":
        return a1, "BTC", True
    return a0, a1, False


def select_all_2351_pools() -> list[dict[str, Any]]:
    ep = json.load(open(ROOT_DATA / "eligible_pools.json"))
    out = []
    for p in ep:
        if p.get("protocol") not in ("v2", "v3", "v4"):
            continue
        ba, qa, inv = _orient(str(p["symbol0"]), str(p["symbol1"]))
        if qa not in ("USD", "ETH", "BTC"):
            continue
        out.append({
            "chain": str(p["chain"]),
            "pool_id": str(p["pool_id"]).lower(),
            "protocol": str(p["protocol"]),
            "symbol0": str(p["symbol0"]),
            "symbol1": str(p["symbol1"]),
            "decimals0": int(p["decimals0"]),
            "decimals1": int(p["decimals1"]),
            "fee_pips": int(p["fee_pips"]),
            "base_asset": ba,
            "quote_asset": qa,
            "invert_price": bool(inv),
            "vol_6m_usd": float(p.get("approx_vol_6m_usd", 0)),
            "tvl_usd": float(p.get("avg_weekly_tvl_usd", 0)),
            "swaps_per_day": float(p.get("swaps_per_day", 0)),
        })
    out.sort(key=lambda x: x["vol_6m_usd"], reverse=True)
    return out


# ---------------------------------------------------------------------------
# Step 1A: Serverless Athena Trino SQL 1-Hour Aggregator across ALL 2,351 Pools
# ---------------------------------------------------------------------------
def fetch_dex2351_1h_via_athena() -> dict[str, Any]:
    out_path = H1_DIR / "dex2351_1h_bars.parquet"
    pools = select_all_2351_pools()
    (H1_DIR / "dex2351_pool_meta.json").write_text(json.dumps(pools, indent=2), encoding="utf-8")

    if out_path.exists() and out_path.stat().st_size > 5_000_000:
        print(f"[DEX2351-1H] Reusing cached {out_path.name} ({out_path.stat().st_size/1e6:.1f} MB)", flush=True)
        return {"cached": True}

    t0 = time.time()
    s3 = boto3.client("s3", region_name="us-east-2")
    runner = AthenaRunner()

    import gzip
    # Avoid Expect: 100-continue hangs on restrictive proxies & split into small <45KB shards
    def _strip_expect(request, **kw):
        if "Expect" in request.headers:
            del request.headers["Expect"]
    s3.meta.events.register("before-sign.s3.PutObject", _strip_expect)
    meta_prefix = f"{ARB_S3_PREFIX}/hourly_dex2351_meta/"
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=RESULTS_BUCKET, Prefix=meta_prefix):
        objs = [{"Key": o["Key"]} for o in page.get("Contents", [])]
        if objs:
            s3.delete_objects(Bucket=RESULTS_BUCKET, Delete={"Objects": objs})
    chunk_sz = 600
    for ci in range(0, len(pools), chunk_sz):
        chunk = pools[ci : ci + chunk_sz]
        lines = [f"{p['chain']},{p['pool_id']},{p['protocol']},{p['decimals0']},{p['decimals1']},{1 if p['invert_price'] else 0}" for p in chunk]
        gz_body = gzip.compress(("\n".join(lines) + "\n").encode("utf-8"))
        s3.put_object(Bucket=RESULTS_BUCKET, Key=f"{meta_prefix}pools_{ci//chunk_sz}.csv.gz", Body=gz_body)
    print(f"[DEX2351-1H] Uploaded {len(pools)} pools in {(len(pools)+chunk_sz-1)//chunk_sz} tiny shards.", flush=True)
    runner.execute("DROP TABLE IF EXISTS uniswap_arb.hourly_dex2351_meta", label="h1_drop_meta")
    runner.execute(
        f"""
        CREATE EXTERNAL TABLE uniswap_arb.hourly_dex2351_meta (
            chain string, pool_id string, protocol string, d0 int, d1 int, inv int
        )
        ROW FORMAT DELIMITED FIELDS TERMINATED BY ',' STORED AS TEXTFILE
        LOCATION 's3://{RESULTS_BUCKET}/{meta_prefix}'
        """,
        label="h1_create_meta",
    )

    s3_prefix = f"{ARB_S3_PREFIX}/hourly_dex2351_1h_bars/"
    runner.execute("DROP TABLE IF EXISTS uniswap_arb.hourly_dex2351_1h_bars", label="h1_drop_bars")
    for page in paginator.paginate(Bucket=RESULTS_BUCKET, Prefix=s3_prefix):
        objs = [{"Key": o["Key"]} for o in page.get("Contents", [])]
        if objs:
            s3.delete_objects(Bucket=RESULTS_BUCKET, Delete={"Objects": objs})

    def _u256_48x4(offset_char: int) -> str:
        c1, c2, c3, c4 = offset_char + 16, offset_char + 28, offset_char + 40, offset_char + 52
        return (
            f"(CAST(from_base(substr(h, {c1}, 12), 16) AS double) * power(2.0, 144) "
            f"+ CAST(from_base(substr(h, {c2}, 12), 16) AS double) * power(2.0, 96) "
            f"+ CAST(from_base(substr(h, {c3}, 12), 16) AS double) * power(2.0, 48) "
            f"+ CAST(from_base(substr(h, {c4}, 12), 16) AS double))"
        )

    def _i256_abs(offset_char: int) -> str:
        c1, c2, c3, c4 = offset_char + 16, offset_char + 28, offset_char + 40, offset_char + 52
        neg = (
            f"((power(2.0, 48) - 1.0 - CAST(from_base(substr(h, {c1}, 12), 16) AS double)) * power(2.0, 144) "
            f"+ (power(2.0, 48) - 1.0 - CAST(from_base(substr(h, {c2}, 12), 16) AS double)) * power(2.0, 96) "
            f"+ (power(2.0, 48) - 1.0 - CAST(from_base(substr(h, {c3}, 12), 16) AS double)) * power(2.0, 48) "
            f"+ (power(2.0, 48) - CAST(from_base(substr(h, {c4}, 12), 16) AS double)))"
        )
        pos = _u256_48x4(offset_char)
        return f"CASE WHEN substr(h, {offset_char}, 1) IN ('8','9','a','b','c','d','e','f') THEN {neg} ELSE {pos} END"

    def _i256_sgn(offset_char: int) -> str:
        return f"CASE WHEN substr(h, {offset_char}, 1) IN ('8','9','a','b','c','d','e','f') THEN -1.0 ELSE 1.0 END"

    sp_expr = (
        "(CAST(from_base(substr(h, 153, 14), 16) AS double) * power(2.0, 104) "
        "+ CAST(from_base(substr(h, 167, 14), 16) AS double) * power(2.0, 48) "
        "+ CAST(from_base(substr(h, 181, 12), 16) AS double))"
    )
    liq_expr = (
        "(CAST(from_base(substr(h, 225, 10), 16) AS double) * power(2.0, 88) "
        "+ CAST(from_base(substr(h, 235, 11), 16) AS double) * power(2.0, 44) "
        "+ CAST(from_base(substr(h, 246, 11), 16) AS double))"
    )

    ctas_sql = f"""
    CREATE TABLE uniswap_arb.hourly_dex2351_1h_bars
    WITH (
        format = 'PARQUET',
        write_compression = 'ZSTD',
        external_location = 's3://{RESULTS_BUCKET}/{s3_prefix}'
    ) AS
    WITH joined AS (
        SELECT
            e.chain,
            e.pool_id,
            p.protocol,
            p.d0,
            p.d1,
            p.inv,
            (CAST(e.block_ts AS bigint) / 3600) * 3600 AS ts1h,
            CAST(e.block_ts AS bigint) AS block_ts,
            CAST(e.log_index AS bigint) AS log_index,
            lower(e.topic0) AS t0,
            substr(lower(e.data), 3) AS h
        FROM uniswap_arb.eligible_events_6m e
        INNER JOIN uniswap_arb.hourly_dex2351_meta p
          ON e.chain = p.chain
         AND e.pool_id = p.pool_id
        WHERE lower(e.topic0) IN ('{T_V3_SWAP}', '{T_V4_SWAP}', '{T_V2_SWAP}')
          AND length(e.data) >= 258
    ),
    decoded AS (
        SELECT
            chain,
            pool_id,
            ts1h,
            block_ts * 1000000 + log_index AS ord_key,
            CASE
                WHEN t0 IN ('{T_V3_SWAP}', '{T_V4_SWAP}') THEN
                    CASE
                        WHEN {sp_expr} > 0 THEN
                            CASE WHEN inv = 1
                                THEN 1.0 / (power({sp_expr} / power(2.0, 96), 2) * power(10.0, d0 - d1))
                                ELSE power({sp_expr} / power(2.0, 96), 2) * power(10.0, d0 - d1)
                            END
                        ELSE NULL
                    END
                ELSE
                    CASE
                        WHEN ({_u256_48x4(1)} + {_u256_48x4(129)}) > 0 AND ({_u256_48x4(65)} + {_u256_48x4(193)}) > 0 THEN
                            CASE WHEN inv = 1
                                THEN (({_u256_48x4(1)} + {_u256_48x4(129)}) / power(10.0, d0)) / (({_u256_48x4(65)} + {_u256_48x4(193)}) / power(10.0, d1))
                                ELSE (({_u256_48x4(65)} + {_u256_48x4(193)}) / power(10.0, d1)) / (({_u256_48x4(1)} + {_u256_48x4(129)}) / power(10.0, d0))
                            END
                        ELSE NULL
                    END
            END AS px,
            CASE
                WHEN t0 IN ('{T_V3_SWAP}', '{T_V4_SWAP}') THEN
                    CASE WHEN inv = 1 THEN {_i256_abs(1)} / power(10.0, d0) ELSE {_i256_abs(65)} / power(10.0, d1) END
                ELSE
                    CASE WHEN inv = 1
                        THEN ({_u256_48x4(1)} + {_u256_48x4(129)}) / power(10.0, d0)
                        ELSE ({_u256_48x4(65)} + {_u256_48x4(193)}) / power(10.0, d1)
                    END
            END AS vol_quote,
            CASE
                WHEN t0 = '{T_V3_SWAP}' THEN
                    CASE WHEN inv = 1
                        THEN {_i256_sgn(1)} * ({_i256_abs(1)} / power(10.0, d0))
                        ELSE {_i256_sgn(65)} * ({_i256_abs(65)} / power(10.0, d1))
                    END
                WHEN t0 = '{T_V4_SWAP}' THEN
                    CASE WHEN inv = 1
                        THEN -1.0 * {_i256_sgn(1)} * ({_i256_abs(1)} / power(10.0, d0))
                        ELSE -1.0 * {_i256_sgn(65)} * ({_i256_abs(65)} / power(10.0, d1))
                    END
                ELSE
                    CASE WHEN inv = 1
                        THEN ({_u256_48x4(1)} - {_u256_48x4(129)}) / power(10.0, d0)
                        ELSE ({_u256_48x4(65)} - {_u256_48x4(193)}) / power(10.0, d1)
                    END
            END AS signed_quote,
            CASE WHEN t0 IN ('{T_V3_SWAP}', '{T_V4_SWAP}') THEN {liq_expr} ELSE 0.0 END AS liq
        FROM joined
    )
    SELECT
        chain,
        pool_id,
        ts1h,
        max_by(px, ord_key) AS close_px,
        max(px) AS hi_px,
        min(px) AS lo_px,
        sum(vol_quote) AS vol_quote,
        sum(signed_quote) AS signed_quote,
        avg(liq) AS avg_liq,
        CAST(count(*) AS int) AS n_swaps
    FROM decoded
    WHERE px IS NOT NULL AND px > 0 AND is_finite(px)
    GROUP BY chain, pool_id, ts1h
    """

    print(f"[DEX2351-1H] Running serverless Athena 1h aggregation across {len(pools)} pools...", flush=True)
    res = runner.execute(ctas_sql, label="h1_dex2351_1h_ctas")
    print(f"[DEX2351-1H] Athena CTAS done: {res['gib_scanned']:.2f} GiB (${res['usd_cost']:.4f}) in {res['elapsed_sec']:.1f}s", flush=True)

    frames = []
    tot_mb = 0.0
    for page in paginator.paginate(Bucket=RESULTS_BUCKET, Prefix=s3_prefix):
        for o in page.get("Contents", []):
            if o["Size"] == 0:
                continue
            tot_mb += o["Size"] / 1e6
            buf = io.BytesIO()
            s3.download_fileobj(RESULTS_BUCKET, o["Key"], buf)
            buf.seek(0)
            frames.append(pl.read_parquet(buf))
    df = pl.concat(frames).sort(["chain", "pool_id", "ts1h"])
    df.write_parquet(out_path, compression="zstd")
    meta = {
        "pools_queried": len(pools),
        "athena_gib": round(res["gib_scanned"], 3),
        "athena_usd": round(res["usd_cost"], 4),
        "athena_sec": round(res["elapsed_sec"], 1),
        "total_rows": df.height,
        "unique_pools": df.select(["chain", "pool_id"]).unique().height,
        "local_mb": round(out_path.stat().st_size / 1e6, 2),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (H1_DIR / "athena_1h_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[DEX2351-1H] Saved {out_path.name}: {meta['total_rows']:,d} 1h bars across {meta['unique_pools']} pools ({meta['local_mb']} MB, S3={tot_mb:.1f} MB) in {meta['elapsed_sec']}s", flush=True)
    return meta


# ---------------------------------------------------------------------------
# Step 1B: Build Bias-Free 1h Multi-Modal Tensor + Overlapping 5m Return Slice
# ---------------------------------------------------------------------------
def build_hourly_tensor() -> None:
    t0 = time.time()
    perp5 = pl.read_parquet(T2_DIR / "perp50_5m_panel.parquet")
    dex1h = pl.read_parquet(H1_DIR / "dex2351_1h_bars.parquet")
    defi1m = pl.read_parquet(P1_DIR / "liquidation_defi_1m.parquet")
    dex_meta_list = json.load(open(H1_DIR / "dex2351_pool_meta.json"))

    ts_1h = np.arange(TS_START, TS_END, 3600, dtype=np.int64)
    grid = pl.DataFrame({"ts1h": ts_1h})
    T = len(ts_1h)

    # Resample 50 Binance perps from 5m -> 1h
    perp1h = (
        perp5.with_columns(((pl.col("ts5") // 3600) * 3600).alias("ts1h"))
        .sort(["asset", "ts5"])
        .group_by(["asset", "ts1h"])
        .agg(
            pl.col("high").max().alias("high"),
            pl.col("low").min().alias("low"),
            pl.col("close").last().alias("close"),
            pl.col("quote_vol").sum().alias("quote_vol"),
            pl.col("taker_buy_quote_vol").sum().alias("taker_buy_quote_vol"),
            pl.col("oi_usd").last().alias("oi_usd"),
        )
    )

    def _ref_px(asset: str) -> np.ndarray:
        s = perp1h.filter(pl.col("asset") == asset).select(["ts1h", "close"])
        return grid.join(s, on="ts1h", how="left")["close"].forward_fill().backward_fill().to_numpy().astype(np.float64)

    eth_usd = _ref_px("ETH")
    btc_usd = _ref_px("BTC")

    # Resample DeFi liquidations 1m -> 1h
    defi1h = (
        defi1m.with_columns(((pl.col("ts") // 3600) * 3600).alias("ts1h"))
        .group_by("ts1h")
        .agg(
            pl.col("defi_liq_usd_1m").sum().alias("defi_usd_1h"),
            pl.col("defi_eth_chain_usd_1m").sum().alias("defi_eth_1h"),
            pl.col("defi_l2_usd_1m").sum().alias("defi_l2_1h"),
        )
    )
    defi_g = grid.join(defi1h, on="ts1h", how="left").fill_null(0.0)
    defi_usd_1h = defi_g["defi_usd_1h"].to_numpy().astype(np.float32)

    names: list[str] = []
    meta_out: list[dict[str, Any]] = []
    ch_ret, ch_vol, ch_ofi, ch_rv, ch_liq, ch_logpx, ch_act = [], [], [], [], [], [], []

    # 1. Add all 50 Binance USD-M Perps (BTC=0, ETH=1)
    perp_assets = sorted(perp1h["asset"].unique().to_list())
    for ldr in ("ETH", "BTC"):
        if ldr in perp_assets:
            perp_assets.remove(ldr)
            perp_assets.insert(0, ldr)

    for a in perp_assets:
        sub = perp1h.filter(pl.col("asset") == a)
        if sub.height < 3_500:
            continue
        g = grid.join(sub, on="ts1h", how="left").with_columns(
            pl.col("close").forward_fill().backward_fill(),
            pl.col("high").forward_fill().backward_fill(),
            pl.col("low").forward_fill().backward_fill(),
            pl.col("quote_vol").fill_null(0.0),
            pl.col("taker_buy_quote_vol").fill_null(0.0),
            pl.col("oi_usd").forward_fill().backward_fill().fill_null(1e6),
        )
        px = g["close"].to_numpy().astype(np.float64)
        hi = g["high"].to_numpy().astype(np.float64)
        lo = g["low"].to_numpy().astype(np.float64)
        qv = g["quote_vol"].to_numpy().astype(np.float64)
        tbv = g["taker_buy_quote_vol"].to_numpy().astype(np.float64)
        oi = g["oi_usd"].to_numpy().astype(np.float64)

        ret = np.zeros(T, dtype=np.float32)
        valid = (px[1:] > 0) & (px[:-1] > 0)
        ret[1:][valid] = np.clip(np.log(px[1:][valid] / px[:-1][valid]) * 1e4, -2500.0, 2500.0)
        lvol = np.log1p(np.maximum(0.0, qv)).astype(np.float32)
        ofi = np.where(qv > 1.0, (2.0 * tbv - qv) / (qv + 1e-6), 0.0).clip(-1.0, 1.0).astype(np.float32)
        hl_rng = np.where((hi > 0) & (lo > 0) & (hi >= lo), np.log(hi / lo) * 1e4, 0.0)
        rv = np.clip(0.5 * hl_rng + 0.5 * np.abs(ret), 0.0, 3000.0).astype(np.float32)
        oi_chg = np.zeros(T, dtype=np.float32)
        oi_chg[1:] = np.clip((oi[1:] / np.maximum(1e5, oi[:-1]) - 1.0) * 1e4, -1500.0, 1500.0)

        nm = f"cex_perp:{a}"
        names.append(nm)
        meta_out.append({
            "idx": len(names) - 1,
            "name": nm,
            "kind": "cex_perp",
            "chain": "binance",
            "protocol": "perp",
            "pool_id": "",
            "asset": a,
            "quote": "USD",
            "pair": f"{a}/USD",
            "fee_bp": 0.0,
            "tvl_usd": round(float(np.median(oi)), 0),
            "vol_6m_usd": round(float(np.sum(qv)), 0),
            "active_hr_frac": round(float(np.mean(qv > 0)), 3),
        })
        ch_ret.append(ret)
        ch_vol.append(lvol)
        ch_ofi.append(ofi)
        ch_rv.append(rv)
        ch_liq.append(oi_chg)
        ch_logpx.append(np.log(np.maximum(1e-9, px)).astype(np.float32))
        ch_act.append((qv > 0).astype(np.uint8))

    # 2. Add ALL active long-tail DEX pools (require >= 300 active hours across 6m, >= 40 in M6)
    dex_groups = {
        (str(k[0]), str(k[1])): grp
        for k, grp in dex1h.group_by(["chain", "pool_id"], maintain_order=False)
    }
    ts_m6_start = int(datetime(2026, 10, 18, 0, 0, 0, tzinfo=timezone.utc).timestamp())
    kept_dex = 0
    for pm in dex_meta_list:
        ch, pid = pm["chain"], pm["pool_id"]
        grp = dex_groups.get((ch, pid))
        if grp is None or grp.height < 300:
            continue
        # Ensure pool is still alive in M6 Holdout (at least 40 active hours in M6!)
        m6_cnt = grp.filter(pl.col("ts1h") >= ts_m6_start).height
        if m6_cnt < 40:
            continue

        g = grid.join(grp.select(["ts1h", "close_px", "hi_px", "lo_px", "vol_quote", "signed_quote", "avg_liq", "n_swaps"]), on="ts1h", how="left")
        px = g["close_px"].to_numpy().astype(np.float64)
        hi = g["hi_px"].to_numpy().astype(np.float64)
        lo = g["lo_px"].to_numpy().astype(np.float64)
        vq = g["vol_quote"].fill_null(0.0).to_numpy().astype(np.float64)
        sq = g["signed_quote"].fill_null(0.0).to_numpy().astype(np.float64)
        liq = g["avg_liq"].forward_fill().backward_fill().fill_null(0.0).to_numpy().astype(np.float64)
        nsw = g["n_swaps"].fill_null(0).to_numpy()

        pos = px[np.isfinite(px) & (px > 0)]
        if len(pos) < 250:
            continue
        med = float(np.median(pos))
        bad = (~np.isfinite(px)) | (px <= 0) | (px > med * 10.0) | (px < med * 0.1)
        px[bad] = np.nan

        # BIAS-FREE USD CONVERSION: multiply observed swap prices by quote USD BEFORE forward-filling!
        qa = pm["quote_asset"]
        q_mult = eth_usd if qa == "ETH" else (btc_usd if qa == "BTC" else np.ones(T, dtype=np.float64))
        px_usd_raw = px * q_mult
        px_usd = pl.Series(px_usd_raw).fill_nan(None).forward_fill().backward_fill().to_numpy().astype(np.float64)

        hi_valid = np.isfinite(hi) & (hi > med * 0.1) & (hi < med * 10.0)
        lo_valid = np.isfinite(lo) & (lo > med * 0.1) & (lo < med * 10.0)
        hi_usd = np.where(hi_valid, hi * q_mult, px_usd)
        lo_usd = np.where(lo_valid, lo * q_mult, px_usd)
        vol_usd = np.clip(vq * q_mult, 0.0, 5e9)
        sgn_usd = np.clip(sq * q_mult, -5e9, 5e9)

        # Scrub 1-hour sandwich bounce spikes (>600bp immediately reversing >70%)
        ret = np.zeros(T, dtype=np.float64)
        valid = (px_usd[1:] > 0) & (px_usd[:-1] > 0)
        ret[1:][valid] = np.log(px_usd[1:][valid] / px_usd[:-1][valid]) * 1e4
        bounce = (np.abs(ret[:-1]) > 600.0) & ((ret[:-1] * ret[1:]) < 0) & (np.abs(ret[:-1] + ret[1:]) < 0.3 * np.abs(ret[:-1]))
        b_idx = np.where(bounce)[0]
        if len(b_idx) > 0:
            ret[b_idx] = 0.0
            ret[b_idx + 1] = 0.0
        ret = np.clip(ret, -2500.0, 2500.0).astype(np.float32)

        # Skip dead/constant stable-peg series with near-zero std
        if float(np.std(ret)) < 0.5:
            continue

        lvol = np.log1p(np.maximum(0.0, vol_usd)).astype(np.float32)
        ofi = np.where(vol_usd > 1.0, sgn_usd / (vol_usd + 1e-6), 0.0).clip(-1.0, 1.0).astype(np.float32)
        hl_rng = np.where((hi_usd > 0) & (lo_usd > 0) & (hi_usd >= lo_usd), np.log(hi_usd / lo_usd) * 1e4, 0.0)
        rv = np.clip(0.5 * hl_rng + 0.5 * np.abs(ret), 0.0, 3000.0).astype(np.float32)

        l_chg = np.zeros(T, dtype=np.float32)
        lv = (liq[1:] > 0) & (liq[:-1] > 0)
        l_chg[1:][lv] = np.clip(np.log(liq[1:][lv] / liq[:-1][lv]) * 1e4, -1500.0, 1500.0)

        fp_lbl = "dyn" if pm["fee_pips"] >= 1_000_000 else f"{pm['fee_pips']//100}bp"
        nm = f"dex:{ch}:{pm['protocol']}:{pm['symbol0']}/{pm['symbol1']}:{fp_lbl}:{pid[:8]}"
        names.append(nm)
        meta_out.append({
            "idx": len(names) - 1,
            "name": nm,
            "kind": "dex",
            "chain": ch,
            "protocol": pm["protocol"],
            "pool_id": pid,
            "asset": pm["base_asset"],
            "quote": qa,
            "pair": f"{pm['symbol0']}/{pm['symbol1']}",
            "fee_bp": round(pm["fee_pips"] / 100.0, 2) if pm["fee_pips"] < 1_000_000 else -1.0,
            "tvl_usd": round(pm["tvl_usd"], 0),
            "vol_6m_usd": round(pm["vol_6m_usd"], 0),
            "active_hr_frac": round(float(np.mean(nsw > 0)), 3),
        })
        ch_ret.append(ret)
        ch_vol.append(lvol)
        ch_ofi.append(ofi)
        ch_rv.append(rv)
        ch_liq.append(l_chg)
        ch_logpx.append(np.log(np.maximum(1e-9, px_usd)).astype(np.float32))
        ch_act.append((nsw > 0).astype(np.uint8))
        kept_dex += 1

    # Also compute exact 5m correlation matrix on the overlapping ~471 markets from tier2_550_tensor.npz
    # for Opportunity 5 (Time-Scale Divergence: 5m vs 1h vs 1d)!
    t2_meta = json.load(open(T2_DIR / "tier2_market_meta.json"))
    t2_npz = np.load(T2_DIR / "tier2_550_tensor.npz")
    t2_name_to_idx = {m["name"]: i for i, m in enumerate(t2_meta)}
    overlap_h1_idx = []
    overlap_t2_idx = []
    for m in meta_out:
        if m["name"] in t2_name_to_idx:
            overlap_h1_idx.append(m["idx"])
            overlap_t2_idx.append(t2_name_to_idx[m["name"]])

    X_ret_5m_ov = t2_npz["X_ret"][:, overlap_t2_idx]  # [52704, K]
    ts5_ov = t2_npz["ts5"]

    (H1_DIR / "hourly_market_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    out_npz = H1_DIR / "hourly_longtail_tensor.npz"
    np.savez_compressed(
        out_npz,
        ts1h=ts_1h,
        X_ret=np.stack(ch_ret, axis=1),
        X_vol=np.stack(ch_vol, axis=1),
        X_ofi=np.stack(ch_ofi, axis=1),
        X_rv=np.stack(ch_rv, axis=1),
        X_liq=np.stack(ch_liq, axis=1),
        X_logpx=np.stack(ch_logpx, axis=1),
        X_act=np.stack(ch_act, axis=1),
        defi_usd_1h=defi_usd_1h,
        overlap_h1_idx=np.array(overlap_h1_idx, dtype=np.int32),
        X_ret_5m_ov=X_ret_5m_ov.astype(np.float32),
        ts5_ov=ts5_ov,
    )
    print(
        f"[1H Tensor Ready] N={len(names)} markets ({len(names)-kept_dex} CEX + {kept_dex} long-tail DEX) x T={T:,d} 1h bars "
        f"(5m overlap={len(overlap_h1_idx)}) -> {out_npz.name} ({out_npz.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s",
        flush=True,
    )


def upload_s3_and_presign() -> None:
    s3 = boto3.client("s3", region_name="us-east-2")
    prefix = f"{ARB_S3_PREFIX}/hourly_opp/"
    files = ["hourly_longtail_tensor.npz", "hourly_market_meta.json"]
    urls = {}
    for fn in files:
        p = H1_DIR / fn
        print(f"[S3 Upload] Uploading {fn} ({p.stat().st_size/1e6:.1f} MB)...", flush=True)
        s3.upload_file(str(p), RESULTS_BUCKET, prefix + fn)
        urls[fn] = s3.generate_presigned_url("get_object", Params={"Bucket": RESULTS_BUCKET, "Key": prefix + fn}, ExpiresIn=10800)

    pull_py = Path(__file__).resolve().parent / "_colab_pull_hourly.py"
    pull_py.write_text(
        f"""import time, urllib.request
from pathlib import Path
out = Path("/content/hourly_opp")
out.mkdir(parents=True, exist_ok=True)
urls = {json.dumps(urls, indent=2)}
for fn, u in urls.items():
    dst = out / fn
    t0 = time.time()
    urllib.request.urlretrieve(u, dst)
    print(f"  pulled {{fn}} ({{dst.stat().st_size/1e6:.1f}} MB in {{time.time()-t0:.1f}}s)", flush=True)
print("=== HOURLY LONGTAIL TENSOR READY ===", flush=True)
""",
        encoding="utf-8",
    )
    print(f"[S3 Ready] Wrote {pull_py}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fetch_athena", "build_tensor", "upload_s3", "all"], default="all")
    args = ap.parse_args()
    if args.mode in ("fetch_athena", "all"):
        fetch_dex2351_1h_via_athena()
    if args.mode in ("build_tensor", "all"):
        build_hourly_tensor()
    if args.mode in ("upload_s3", "all"):
        upload_s3_and_presign()


if __name__ == "__main__":
    main()
