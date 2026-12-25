"""Phase 3 · Live Shadow Vault Tracker for the High-Fee Top-6 Multi-Chain LP Portfolio.

Tracks a realistic USD market-neutral Uniswap v3/v4 concentrated-liquidity + Hyperliquid perp
delta-hedged shadow vault across the 6 strict out-of-sample winners from the 2,351-pool sweep:
  1. base     v3 WETH/cbBTC  5.0bp  (0x7aea...) — Double-Perp USD-Neutral
  2. base     v3 WETH/cbBTC 30.0bp  (0x8c70...) — Double-Perp USD-Neutral
  3. ethereum v3 WBTC/WETH  30.0bp  (0xcbcd...) — Double-Perp USD-Neutral
  4. arbitrum v3 WETH/USDC  30.0bp  (0xc473...) — Single-Perp USD-Neutral
  5. ethereum v3 WBTC/USDC  30.0bp  (0x99ac...) — Single-Perp USD-Neutral
  6. ethereum v4 USDC/cbBTC 32.3bp  (0x7067...) — Single-Perp USD-Neutral (via v4 StateView)

Key Institutional Features (`$0/mo` — 100% Free Public RPCs + Public Hyperliquid/Binance/Morpho APIs):
  - Zero fee approximation: reads exact live on-chain `slot0()`, `liquidity()`, `feeGrowthGlobal0X128`,
    and `feeGrowthGlobal1X128` (and Uniswap v4 `StateView.getSlot0/getLiquidity/getFeeGrowthGlobals`)
    and applies exact liquidity-dilution scaling `L_pool / (L_pool + L_ours)`!
  - Realistic 25% idle Hyperliquid perp margin reserve (`capital_total = lp_deployed / 0.75`).
  - Netted portfolio-level BTC & ETH perp delta hedging priced against live Hyperliquid `l2Book`
    executable bid/ask prices + exact live hourly Hyperliquid funding accrual.
  - Directly wired to `04_live_liquidation_radar.py` for automatic `z > 2.2` Cascade Hedge Tightening
    (tightening deadband from 6%/12% -> 1.5% automatically during active CEX OI flushes or DeFi cliffs!).
  - Persistent resumable JSON state + append-only JSONL history & trade audit logs.

Usage:
  python phase3_shadow_vault.py --init --capital 100000     # Initialize fresh $100k shadow vault ($75k LP + $25k margin)
  python phase3_shadow_vault.py --step                      # Run one live mark-to-market + fee/funding + cascade-hedge cycle
  python phase3_shadow_vault.py --watch --interval 300      # Run continuously every 5 minutes
  python phase3_shadow_vault.py --status                    # Offline instant dashboard from persisted state
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import resource
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

Q96 = float(1 << 96)
Q128 = float(1 << 128)
UINT256_MOD = 1 << 256

ROOT_DATA = Path(__file__).resolve().parents[1] / "data"
P3_DIR = ROOT_DATA / "phase3"
P3_DIR.mkdir(parents=True, exist_ok=True)

STATE_PATH = P3_DIR / "shadow_vault_state.json"
HIST_PATH = P3_DIR / "shadow_vault_history.jsonl"
TRADES_PATH = P3_DIR / "shadow_vault_trades.jsonl"

# 100% Free Public RPC Endpoints ($0 Alchemy CUs!) with automatic failover
FREE_RPCS: dict[str, list[str]] = {
    "ethereum": [
        "https://ethereum-rpc.publicnode.com",
        "https://eth.llamarpc.com",
        "https://1rpc.io/eth",
        "https://cloudflare-eth.com",
    ],
    "base": [
        "https://base-rpc.publicnode.com",
        "https://mainnet.base.org",
        "https://base.llamarpc.com",
        "https://1rpc.io/base",
    ],
    "arbitrum": [
        "https://arbitrum-one-rpc.publicnode.com",
        "https://arb1.arbitrum.io/rpc",
        "https://arbitrum.llamarpc.com",
        "https://1rpc.io/arb",
    ],
}

# Verified Uniswap v4 StateView contract on Ethereum Mainnet
ETH_V4_STATE_VIEW = "0x7ffe42c4a5deea5b0fec41c94c136cf115597227"

# Verified 4-byte ABI selectors (computed via Crypto.Hash.keccak)
SEL_V3_SLOT0 = "0x3850c7bd"
SEL_V3_LIQUIDITY = "0x1a686502"
SEL_V3_FG0 = "0xf3058399"
SEL_V3_FG1 = "0x46141319"
SEL_V4_GET_SLOT0 = "0xc815641c"
SEL_V4_GET_LIQUIDITY = "0xfa6793d5"
SEL_V4_GET_FG = "0x9ec538c8"

# Calibrated High-Fee Top-6 Multi-Chain LP Portfolio (strictly selected on M1-M5 from 2,351-pool sweep!)
TOP6_POOLS: list[dict[str, Any]] = [
    {
        "pool_key": "base:v3:WETH/cbBTC:5bp",
        "chain": "base",
        "protocol": "v3",
        "pool_id": "0x7aea2e8a3843516afa07293a10ac8e49906dabd1",
        "symbol0": "WETH", "decimals0": 18, "asset0": "ETH",
        "symbol1": "cbBTC", "decimals1": 8, "asset1": "BTC",
        "base_asset": "BTC", "quote_asset": "ETH", "invert_price": True,
        "eff_fee_rate": 0.0005,
        "w_base": 0.12, "k_vol": 0.0, "deadband": 0.06, "casc_z": 2.2, "casc_db": 0.015,
    },
    {
        "pool_key": "base:v3:WETH/cbBTC:30bp",
        "chain": "base",
        "protocol": "v3",
        "pool_id": "0x8c7080564b5a792a33ef2fd473fba6364d5495e5",
        "symbol0": "WETH", "decimals0": 18, "asset0": "ETH",
        "symbol1": "cbBTC", "decimals1": 8, "asset1": "BTC",
        "base_asset": "BTC", "quote_asset": "ETH", "invert_price": True,
        "eff_fee_rate": 0.0030,
        "w_base": 0.12, "k_vol": 0.0, "deadband": 0.06, "casc_z": 2.2, "casc_db": 0.015,
    },
    {
        "pool_key": "ethereum:v3:WBTC/WETH:30bp",
        "chain": "ethereum",
        "protocol": "v3",
        "pool_id": "0xcbcdf9626bc03e24f779434178a73a0b4bad62ed",
        "symbol0": "WBTC", "decimals0": 8, "asset0": "BTC",
        "symbol1": "WETH", "decimals1": 18, "asset1": "ETH",
        "base_asset": "BTC", "quote_asset": "ETH", "invert_price": False,
        "eff_fee_rate": 0.0030,
        "w_base": 0.12, "k_vol": 0.0, "deadband": 0.06, "casc_z": 2.2, "casc_db": 0.015,
    },
    {
        "pool_key": "arbitrum:v3:WETH/USDC:30bp",
        "chain": "arbitrum",
        "protocol": "v3",
        "pool_id": "0xc473e2aee3441bf9240be85eb122abb059a3b57c",
        "symbol0": "WETH", "decimals0": 18, "asset0": "ETH",
        "symbol1": "USDC", "decimals1": 6, "asset1": "USD",
        "base_asset": "ETH", "quote_asset": "USD", "invert_price": False,
        "eff_fee_rate": 0.0030,
        "w_base": 0.18, "k_vol": 0.05, "deadband": 0.12, "casc_z": 2.2, "casc_db": 0.015,
    },
    {
        "pool_key": "ethereum:v3:WBTC/USDC:30bp",
        "chain": "ethereum",
        "protocol": "v3",
        "pool_id": "0x99ac8ca7087fa4a2a1fb6357269965a2014abc35",
        "symbol0": "WBTC", "decimals0": 8, "asset0": "BTC",
        "symbol1": "USDC", "decimals1": 6, "asset1": "USD",
        "base_asset": "BTC", "quote_asset": "USD", "invert_price": False,
        "eff_fee_rate": 0.0030,
        "w_base": 0.18, "k_vol": 0.0, "deadband": 0.12, "casc_z": 2.2, "casc_db": 0.015,
    },
    {
        "pool_key": "ethereum:v4:USDC/cbBTC:32.3bp",
        "chain": "ethereum",
        "protocol": "v4",
        "pool_id": "0x7067a500ad68cf5129b957fa62c97042cddccaa15d16cb91e3720d97971109bb",
        "symbol0": "USDC", "decimals0": 6, "asset0": "USD",
        "symbol1": "cbBTC", "decimals1": 8, "asset1": "BTC",
        "base_asset": "BTC", "quote_asset": "USD", "invert_price": True,
        "eff_fee_rate": 0.003229,
        "w_base": 0.18, "k_vol": 0.0, "deadband": 0.12, "casc_z": 2.2, "casc_db": 0.015,
    },
]

# Hyperliquid taker fee (3.5 bps/side on standard tier)
HL_TAKER_FEE = 0.00035


def _load_radar_module():
    radar_path = Path(__file__).resolve().parents[1] / "phase2" / "04_live_liquidation_radar.py"
    spec = importlib.util.spec_from_file_location("live_liq_radar", radar_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _http_post_json(url: str, payload: Any, timeout: int = 15) -> Any:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _rpc_batch_call(chain: str, calls: list[dict[str, Any]]) -> list[Any]:
    """Execute a JSON-RPC batch call against free public RPCs with automatic failover."""
    last_err = None
    for url in FREE_RPCS[chain]:
        try:
            res = _http_post_json(url, calls, timeout=12)
            if isinstance(res, list) and len(res) == len(calls):
                # Map by id so order is guaranteed
                by_id = {int(item["id"]): item for item in res if isinstance(item, dict) and "id" in item}
                ordered = [by_id[int(c["id"])] for c in calls]
                if all(("result" in o and o["result"] not in (None, "0x")) for o in ordered):
                    return [o["result"] for o in ordered]
                last_err = f"Incomplete RPC results from {url}: {ordered[:2]}"
        except Exception as e:
            last_err = f"{url}: {e}"
            continue
    raise RuntimeError(f"All free RPCs failed for {chain}: {last_err}")


def _u256(hex_str: str, word_idx: int = 0) -> int:
    s = hex_str.lower().removeprefix("0x")
    chunk = s[word_idx * 64 : (word_idx + 1) * 64]
    return int(chunk, 16) if chunk else 0


def _i24_from_word(hex_str: str, word_idx: int = 0) -> int:
    v = _u256(hex_str, word_idx)
    if v >= (1 << 255):
        v -= 1 << 256
    return v


def fetch_all_onchain_pool_states() -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """Read exact live on-chain slot0, liquidity, feeGrowthGlobal0/1, and gas_price across Eth, Base, Arb."""
    pools_by_chain: dict[str, list[dict[str, Any]]] = {"ethereum": [], "base": [], "arbitrum": []}
    for p in TOP6_POOLS:
        pools_by_chain[p["chain"]].append(p)

    states: dict[str, dict[str, Any]] = {}
    gas_wei_by_chain: dict[str, int] = {}

    for ch, plist in pools_by_chain.items():
        if not plist:
            continue
        calls: list[dict[str, Any]] = []
        cid = 1
        # First call: gasPrice
        calls.append({"jsonrpc": "2.0", "id": cid, "method": "eth_gasPrice", "params": []})
        cid += 1

        meta_slots = []
        for p in plist:
            if p["protocol"] == "v3":
                addr = p["pool_id"]
                idx0 = len(calls)
                calls.append({"jsonrpc": "2.0", "id": cid, "method": "eth_call", "params": [{"to": addr, "data": SEL_V3_SLOT0}, "latest"]}); cid += 1
                calls.append({"jsonrpc": "2.0", "id": cid, "method": "eth_call", "params": [{"to": addr, "data": SEL_V3_LIQUIDITY}, "latest"]}); cid += 1
                calls.append({"jsonrpc": "2.0", "id": cid, "method": "eth_call", "params": [{"to": addr, "data": SEL_V3_FG0}, "latest"]}); cid += 1
                calls.append({"jsonrpc": "2.0", "id": cid, "method": "eth_call", "params": [{"to": addr, "data": SEL_V3_FG1}, "latest"]}); cid += 1
                meta_slots.append((p, "v3", idx0))
            else:
                # Uniswap v4 via StateView (poolId is bytes32)
                pid_arg = p["pool_id"].lower().removeprefix("0x").rjust(64, "0")
                idx0 = len(calls)
                calls.append({"jsonrpc": "2.0", "id": cid, "method": "eth_call", "params": [{"to": ETH_V4_STATE_VIEW, "data": SEL_V4_GET_SLOT0 + pid_arg}, "latest"]}); cid += 1
                calls.append({"jsonrpc": "2.0", "id": cid, "method": "eth_call", "params": [{"to": ETH_V4_STATE_VIEW, "data": SEL_V4_GET_LIQUIDITY + pid_arg}, "latest"]}); cid += 1
                calls.append({"jsonrpc": "2.0", "id": cid, "method": "eth_call", "params": [{"to": ETH_V4_STATE_VIEW, "data": SEL_V4_GET_FG + pid_arg}, "latest"]}); cid += 1
                meta_slots.append((p, "v4", idx0))

        raw_res = _rpc_batch_call(ch, calls)
        gas_wei_by_chain[ch] = int(raw_res[0], 16)

        for p, proto, idx0 in meta_slots:
            if proto == "v3":
                sp_x96 = _u256(raw_res[idx0], 0)
                tick = _i24_from_word(raw_res[idx0], 1)
                liq_raw = _u256(raw_res[idx0 + 1], 0)
                fg0 = _u256(raw_res[idx0 + 2], 0)
                fg1 = _u256(raw_res[idx0 + 3], 0)
                lp_fee_pips = int(round(p["eff_fee_rate"] * 1e6))
            else:
                sp_x96 = _u256(raw_res[idx0], 0)
                tick = _i24_from_word(raw_res[idx0], 1)
                lp_fee_pips = _u256(raw_res[idx0], 3)
                liq_raw = _u256(raw_res[idx0 + 1], 0)
                fg0 = _u256(raw_res[idx0 + 2], 0)
                fg1 = _u256(raw_res[idx0 + 2], 1)

            # Exact price token1/token0 in human units
            raw_px_1_per_0 = ((sp_x96 / Q96) ** 2) * (10.0 ** (p["decimals0"] - p["decimals1"]))
            pair_px = (1.0 / raw_px_1_per_0) if p["invert_price"] else raw_px_1_per_0
            states[p["pool_key"]] = {
                "sqrt_price_x96": str(sp_x96),
                "tick": int(tick),
                "pool_L_raw": str(liq_raw),
                "fg0_x128": str(fg0),
                "fg1_x128": str(fg1),
                "lp_fee_pips": int(lp_fee_pips),
                "raw_px_1_per_0": raw_px_1_per_0,
                "pair_px": pair_px,
            }
    return states, gas_wei_by_chain


def _rss_mb() -> float:
    """Return process peak RSS in MB (macOS reports bytes; Linux reports KB)."""
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return round(raw / (1024.0 * 1024.0) if sys.platform == "darwin" else raw / 1024.0, 2)


def fetch_fast_hl_perp_only(cached_mkt: dict[str, Any]) -> dict[str, Any]:
    """Ultra-lightweight 30s tick fetch: ONLY Hyperliquid mark/funding + BTC/ETH l2Book (~0.4s, zero rate-limit risk)."""
    info_url = "https://api.hyperliquid.xyz/info"
    meta_ctxs = _http_post_json(info_url, {"type": "metaAndAssetCtxs"}, timeout=10)
    universe, ctxs = meta_ctxs[0]["universe"], meta_ctxs[1]
    perp_mkt = {}
    for u, c in zip(universe, ctxs):
        coin = str(u["name"])
        if coin in ("BTC", "ETH"):
            mark = float(c.get("markPx") or c.get("midPx") or 0.0)
            bk = _http_post_json(info_url, {"type": "l2Book", "coin": coin}, timeout=10)
            bids, asks = bk["levels"][0], bk["levels"][1]
            b0 = float(bids[0]["px"]) if bids else mark * 0.9999
            a0 = float(asks[0]["px"]) if asks else mark * 1.0001
            mid = 0.5 * (a0 + b0)
            perp_mkt[coin] = {
                "mark_px": mark,
                "bid": b0,
                "ask": a0,
                "half_spread_bps": round(0.5 * (a0 - b0) / max(1e-9, mid) * 1e4, 3),
                "funding_1h": float(c.get("funding") or 0.0),
            }
    out = dict(cached_mkt)
    out["perp_mkt"] = perp_mkt
    return out


def fetch_live_market_and_cascade_state(include_whales: bool = True) -> dict[str, Any]:
    """Fetch live Hyperliquid mark/L2/funding + Binance 5m OI + Morpho live cliffs via 04_live_liquidation_radar."""
    radar = _load_radar_module()
    hl = radar.fetch_hyperliquid_live_walls(max_whales=40 if include_whales else 0)
    bn = radar.fetch_binance_live_oi_state()
    morpho = radar.fetch_morpho_live_cliffs()

    # Compute live Cascade Risk Z-score (aligned with Phase 1.5/2 `z > 2.2` trigger)
    btc_oi_chg = float(bn.get("BTC", {}).get("oi_chg_15m_pct", 0.0))
    eth_oi_chg = float(bn.get("ETH", {}).get("oi_chg_15m_pct", 0.0))
    # Approximate z-components: 0.5% 15m OI drop ≈ 2.5σ; $25M Morpho HF<=1.03 imminent cliff ≈ 2.5σ; $15M HL 2% whale wall ≈ 2.0σ
    oi_flush_z = max(0.0, (-min(btc_oi_chg, eth_oi_chg)) / 0.20)
    imminent_morpho_usd = float(morpho.get("by_health_factor_cliff", {}).get("hf_1.00_1.03_usd", 0.0))
    morpho_z = min(6.0, imminent_morpho_usd / 10_000_000.0)
    hl_w2 = (
        float(hl["whale_liquidation_walls"].get("BTC", {}).get("long_wall_2pct_usd", 0.0))
        + float(hl["whale_liquidation_walls"].get("BTC", {}).get("short_wall_2pct_usd", 0.0))
        + float(hl["whale_liquidation_walls"].get("ETH", {}).get("long_wall_2pct_usd", 0.0))
        + float(hl["whale_liquidation_walls"].get("ETH", {}).get("short_wall_2pct_usd", 0.0))
    )
    hl_wall_z = min(4.0, hl_w2 / 5_000_000.0)
    live_liq_z = round(0.55 * oi_flush_z + 0.30 * morpho_z + 0.15 * hl_wall_z, 3)

    # Extract exact BTC & ETH Hyperliquid mark, executable L2 bid/ask, and hourly funding rate
    perp_mkt = {}
    for coin in ("BTC", "ETH"):
        ctx = hl["asset_contexts"][coin]
        l2 = hl["l2_book_spreads"].get(coin, {})
        mark = float(ctx["mark_px"])
        perp_mkt[coin] = {
            "mark_px": mark,
            "bid": float(l2.get("bid", mark * 0.9999)),
            "ask": float(l2.get("ask", mark * 1.0001)),
            "half_spread_bps": float(l2.get("half_spread_bps", 0.5)),
            "funding_1h": float(ctx["funding_1h_bps"]) / 1e4,  # decimal per hour
        }

    return {
        "perp_mkt": perp_mkt,
        "live_liq_z": live_liq_z,
        "cascade_tight_active": bool(live_liq_z > 2.2 or btc_oi_chg < -0.6 or eth_oi_chg < -0.6 or imminent_morpho_usd > 25_000_000.0),
        "btc_15m_oi_chg_pct": btc_oi_chg,
        "eth_15m_oi_chg_pct": eth_oi_chg,
        "morpho_imminent_usd": imminent_morpho_usd,
        "morpho_total_at_risk_usd": float(morpho.get("total_at_risk_collateral_usd", 0.0)),
        "hl_whale_wall_2pct_usd": hl_w2,
    }


# ---------------------------------------------------------------------------
# Exact Uniswap v3/v4 Token0/Token1 Raw-Unit Inventory Math
# ---------------------------------------------------------------------------
def mint_cl_raw(
    capital_usd: float,
    raw_px_1_per_0: float,
    w_half: float,
    d0: int,
    d1: int,
    p0_usd: float,
    p1_usd: float,
) -> dict[str, float]:
    """Compute exact raw Uniswap v3/v4 liquidity `L_raw` and human token amounts `(amt0, amt1)` for `[Pa, Pb]`."""
    # Price in human token1/token0
    pa_h = raw_px_1_per_0 * math.exp(-w_half)
    pb_h = raw_px_1_per_0 * math.exp(w_half)
    # Convert to raw Uniswap sqrtPrice = sqrt(raw1 / raw0) = sqrt(human1/human0 * 10^(d1-d0))
    dec_ratio = 10.0 ** (d1 - d0)
    sp = math.sqrt(raw_px_1_per_0 * dec_ratio)
    sa = math.sqrt(pa_h * dec_ratio)
    sb = math.sqrt(pb_h * dec_ratio)

    # Per 1 unit of raw L: raw0 = (1/sp - 1/sb), raw1 = (sp - sa)
    amt0_per_L = (1.0 / sp - 1.0 / sb) / (10.0 ** d0)
    amt1_per_L = (sp - sa) / (10.0 ** d1)
    val_usd_per_L = amt0_per_L * p0_usd + amt1_per_L * p1_usd
    L_raw = capital_usd / max(1e-30, val_usd_per_L)
    return {
        "L_raw": L_raw,
        "pa_raw_1_per_0": pa_h,
        "pb_raw_1_per_0": pb_h,
        "amt0": L_raw * amt0_per_L,
        "amt1": L_raw * amt1_per_L,
    }


def eval_cl_inventory(
    L_raw: float,
    raw_px_1_per_0: float,
    pa_h: float,
    pb_h: float,
    d0: int,
    d1: int,
) -> tuple[float, float, bool]:
    """Return `(amt0_human, amt1_human, in_range)` for a CL position with raw liquidity `L_raw`."""
    dec_ratio = 10.0 ** (d1 - d0)
    sa = math.sqrt(pa_h * dec_ratio)
    sb = math.sqrt(pb_h * dec_ratio)
    if raw_px_1_per_0 <= pa_h:
        return L_raw * (1.0 / sa - 1.0 / sb) / (10.0 ** d0), 0.0, False
    if raw_px_1_per_0 >= pb_h:
        return 0.0, L_raw * (sb - sa) / (10.0 ** d1), False
    sp = math.sqrt(raw_px_1_per_0 * dec_ratio)
    return (
        L_raw * (1.0 / sp - 1.0 / sb) / (10.0 ** d0),
        L_raw * (sp - sa) / (10.0 ** d1),
        True,
    )


def _asset_usd(asset: str, perp_mkt: dict[str, dict[str, float]]) -> float:
    if asset == "USD":
        return 1.0
    return float(perp_mkt[asset]["mark_px"])


def _append_jsonl(path: Path, obj: dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj) + "\n")


# ---------------------------------------------------------------------------
# Initialize Fresh Shadow Vault
# ---------------------------------------------------------------------------
def init_vault(total_capital_usd: float, include_whales: bool = True) -> dict[str, Any]:
    now_ts = int(time.time())
    now_iso = datetime.now(timezone.utc).isoformat()
    print(f"[Shadow Vault] Initializing ${total_capital_usd:,.0f} vault (75% LP / 25% Hyperliquid margin) across Top-6 pools...", flush=True)

    onchain, gas_wei = fetch_all_onchain_pool_states()
    mkt = fetch_live_market_and_cascade_state(include_whales=include_whales)
    pm = mkt["perp_mkt"]

    lp_total = total_capital_usd * 0.75
    margin_cash = total_capital_usd * 0.25
    per_pool_cap = lp_total / len(TOP6_POOLS)

    positions: dict[str, dict[str, Any]] = {}
    target_short = {"BTC": 0.0, "ETH": 0.0}

    for p in TOP6_POOLS:
        pk = p["pool_key"]
        oc = onchain[pk]
        p0_u = _asset_usd(p["asset0"], pm)
        p1_u = _asset_usd(p["asset1"], pm)
        minted = mint_cl_raw(per_pool_cap, oc["raw_px_1_per_0"], p["w_base"], p["decimals0"], p["decimals1"], p0_u, p1_u)
        if p["asset0"] in target_short:
            target_short[p["asset0"]] += minted["amt0"]
        if p["asset1"] in target_short:
            target_short[p["asset1"]] += minted["amt1"]

        positions[pk] = {
            "spec": p,
            "L_raw": minted["L_raw"],
            "pa_raw_1_per_0": minted["pa_raw_1_per_0"],
            "pb_raw_1_per_0": minted["pb_raw_1_per_0"],
            "last_fg0_x128": oc["fg0_x128"],
            "last_fg1_x128": oc["fg1_x128"],
            "last_raw_px": oc["raw_px_1_per_0"],
            "last_tick": oc["tick"],
            "last_pool_L_raw": oc["pool_L_raw"],
            "cum_fees_usd": 0.0,
            "cum_rebal_cost_usd": 0.0,
            "n_rebalances": 0,
            "in_range": True,
        }

    # Open netted initial short BTC & ETH perp hedges on Hyperliquid crossing live L2 BID + taker fee!
    init_hedge_cost = 0.0
    hedges = {}
    for coin in ("BTC", "ETH"):
        qty = target_short[coin]
        exec_px = pm[coin]["bid"]  # selling perp crosses real L2 bid!
        mark_px = pm[coin]["mark_px"]
        slip = max(0.0, (mark_px - exec_px) * qty)
        fee = abs(qty) * exec_px * HL_TAKER_FEE
        init_hedge_cost += slip + fee
        hedges[coin] = {
            "short_qty": qty,
            "last_mark_px": mark_px,
            "cum_mtm_usd": 0.0,
            "cum_funding_usd": 0.0,
            "cum_hedge_cost_usd": slip + fee,
        }
        _append_jsonl(TRADES_PATH, {
            "ts": now_ts, "utc": now_iso, "kind": "INIT_SHORT_HEDGE",
            "coin": coin, "delta_short_qty": round(qty, 6), "exec_px": exec_px,
            "mark_px": mark_px, "cost_usd": round(slip + fee, 4),
        })

    # Idle cash buffer holds 25% margin minus initial hedge cost
    cash_usd = margin_cash - init_hedge_cost

    state = {
        "version": "phase3_v1",
        "created_ts": now_ts,
        "created_utc": now_iso,
        "last_ts": now_ts,
        "last_utc": now_iso,
        "initial_capital_usd": total_capital_usd,
        "lp_alloc_ratio": 0.75,
        "cash_usd": cash_usd,
        "peak_nav_usd": total_capital_usd - init_hedge_cost,
        "max_dd_pct": 0.0,
        "n_cycles": 0,
        "n_net_hedges": 1,
        "n_cascade_hedges": 0,
        "positions": positions,
        "hedges": hedges,
        "last_market": mkt,
        "last_gas_wei": gas_wei,
    }
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")

    snap = _summarize_state(state, onchain, mkt)
    _append_jsonl(HIST_PATH, snap)
    _print_dashboard(snap)
    return state


# ---------------------------------------------------------------------------
# Run One Live Mark-to-Market + Exact Fee Accrual + Cascade Hedge Cycle
# ---------------------------------------------------------------------------
def step_vault(include_whales: bool = True, refresh_radar: bool = True, quiet: bool = False) -> dict[str, Any]:
    if not STATE_PATH.exists():
        raise FileNotFoundError(f"No initialized vault at {STATE_PATH}. Run with --init first.")

    t_step = time.time()
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    now_ts = int(time.time())
    now_iso = datetime.now(timezone.utc).isoformat()
    dt_sec = max(1.0, float(now_ts - int(state["last_ts"])))

    onchain, gas_wei = fetch_all_onchain_pool_states()
    if refresh_radar or "last_market" not in state:
        mkt = fetch_live_market_and_cascade_state(include_whales=include_whales)
    else:
        mkt = fetch_fast_hl_perp_only(state["last_market"])
    pm = mkt["perp_mkt"]

    # 1. Perp MtM + Real Prorata Hyperliquid Funding Accrual
    for coin in ("BTC", "ETH"):
        h = state["hedges"][coin]
        qty = float(h["short_qty"])
        prev_m = float(h["last_mark_px"])
        cur_m = float(pm[coin]["mark_px"])
        mtm = qty * (prev_m - cur_m)
        # Positive funding rate means longs pay shorts -> short receives `qty * cur_m * funding_1h * (dt/3600)`
        fund_pnl = qty * cur_m * float(pm[coin]["funding_1h"]) * (dt_sec / 3600.0)
        state["cash_usd"] += mtm + fund_pnl
        h["cum_mtm_usd"] += mtm
        h["cum_funding_usd"] += fund_pnl
        h["last_mark_px"] = cur_m

    # 2. Exact On-Chain Fee Accrual + Out-of-Range Rebalances Across All 6 Pools
    target_short = {"BTC": 0.0, "ETH": 0.0}
    total_lp_val = 0.0

    for pk, pos in state["positions"].items():
        p = pos["spec"]
        oc = onchain[pk]
        p0_u = _asset_usd(p["asset0"], pm)
        p1_u = _asset_usd(p["asset1"], pm)

        amt0, amt1, in_range = eval_cl_inventory(
            float(pos["L_raw"]), oc["raw_px_1_per_0"], float(pos["pa_raw_1_per_0"]), float(pos["pb_raw_1_per_0"]),
            p["decimals0"], p["decimals1"],
        )
        val_lp = amt0 * p0_u + amt1 * p1_u

        # Exact on-chain feeGrowthGlobal delta (only accrued if in range!)
        fg0_prev, fg0_now = int(pos["last_fg0_x128"]), int(oc["fg0_x128"])
        fg1_prev, fg1_now = int(pos["last_fg1_x128"]), int(oc["fg1_x128"])
        dfg0 = (fg0_now - fg0_prev) % UINT256_MOD
        dfg1 = (fg1_now - fg1_prev) % UINT256_MOD

        if in_range and (dfg0 > 0 or dfg1 > 0):
            L_ours = float(pos["L_raw"])
            L_pool = max(1.0, float(int(oc["pool_L_raw"])))
            # Exact dilution scaling: if we were live in-pool, total active L would be (L_pool + L_ours)
            dilution = L_pool / (L_pool + L_ours)
            f0_human = (L_ours * (dfg0 / Q128) / (10.0 ** p["decimals0"])) * dilution
            f1_human = (L_ours * (dfg1 / Q128) / (10.0 ** p["decimals1"])) * dilution
            fee_usd = f0_human * p0_u + f1_human * p1_u
            # Guard against extreme single-poll uint glitch (> 2% of pool position in 1 step)
            if 0.0 <= fee_usd <= val_lp * 0.02:
                state["cash_usd"] += fee_usd
                pos["cum_fees_usd"] += fee_usd

        # Update feeGrowth checkpoints unconditionally
        pos["last_fg0_x128"] = oc["fg0_x128"]
        pos["last_fg1_x128"] = oc["fg1_x128"]
        pos["last_raw_px"] = oc["raw_px_1_per_0"]
        pos["last_tick"] = oc["tick"]
        pos["last_pool_L_raw"] = oc["pool_L_raw"]
        pos["in_range"] = in_range

        # Out-of-range rebalance
        if not in_range:
            eth_u = float(pm["ETH"]["mark_px"])
            gas_usd = max(0.05 if p["chain"] != "ethereum" else 0.50, (350_000.0 * gas_wei[p["chain"]] / 1e18) * eth_u)
            swap_cost = val_lp * 0.5 * float(p["eff_fee_rate"])
            r_cost = gas_usd + swap_cost
            state["cash_usd"] -= r_cost
            pos["cum_rebal_cost_usd"] += r_cost
            pos["n_rebalances"] += 1
            minted = mint_cl_raw(max(100.0, val_lp), oc["raw_px_1_per_0"], p["w_base"], p["decimals0"], p["decimals1"], p0_u, p1_u)
            pos["L_raw"] = minted["L_raw"]
            pos["pa_raw_1_per_0"] = minted["pa_raw_1_per_0"]
            pos["pb_raw_1_per_0"] = minted["pb_raw_1_per_0"]
            pos["in_range"] = True
            amt0, amt1 = minted["amt0"], minted["amt1"]
            val_lp = amt0 * p0_u + amt1 * p1_u
            _append_jsonl(TRADES_PATH, {
                "ts": now_ts, "utc": now_iso, "kind": "REBALANCE_LP",
                "pool": pk, "val_lp_usd": round(val_lp, 2), "cost_usd": round(r_cost, 4),
            })

        total_lp_val += val_lp
        if p["asset0"] in target_short:
            target_short[p["asset0"]] += amt0
        if p["asset1"] in target_short:
            target_short[p["asset1"]] += amt1

    # 3. Portfolio-Netted Hyperliquid Delta Hedge with Automatic Cascade Hedge Tightening (`z > 2.2`)!
    casc_active = bool(mkt["cascade_tight_active"])
    # Effective portfolio deadband: 1.5% of LP equity during active liquidation cascades, else 6% normal!
    eff_port_db = 0.015 if casc_active else 0.06
    lp_ref_cap = float(state["initial_capital_usd"]) * float(state["lp_alloc_ratio"])

    hedged_this_cycle = False
    for coin in ("BTC", "ETH"):
        h = state["hedges"][coin]
        cur_s = float(h["short_qty"])
        tgt_s = float(target_short[coin])
        diff_s = tgt_s - cur_s  # >0 -> sell more perp (increase short); <0 -> buy back perp (reduce short)
        mark_px = float(pm[coin]["mark_px"])
        drift_usd = abs(diff_s) * mark_px
        if drift_usd > lp_ref_cap * eff_port_db:
            exec_px = float(pm[coin]["bid"]) if diff_s > 0 else float(pm[coin]["ask"])
            slip = max(0.0, (mark_px - exec_px) * diff_s)
            fee = abs(diff_s) * exec_px * HL_TAKER_FEE
            cost = slip + fee
            state["cash_usd"] -= cost
            h["cum_hedge_cost_usd"] += cost
            h["short_qty"] = tgt_s
            hedged_this_cycle = True
            _append_jsonl(TRADES_PATH, {
                "ts": now_ts, "utc": now_iso, "kind": "CASCADE_HEDGE" if casc_active else "DELTA_HEDGE",
                "coin": coin, "delta_short_qty": round(diff_s, 6), "new_short_qty": round(tgt_s, 6),
                "exec_px": exec_px, "mark_px": mark_px, "cost_usd": round(cost, 4),
                "live_liq_z": mkt["live_liq_z"],
            })

    if hedged_this_cycle:
        state["n_net_hedges"] += 1
        if casc_active:
            state["n_cascade_hedges"] += 1

    # 4. Update NAV, Peak, Drawdown, Persist State & History
    nav_usd = total_lp_val + float(state["cash_usd"])
    state["peak_nav_usd"] = max(float(state["peak_nav_usd"]), nav_usd)
    cur_dd_pct = ((float(state["peak_nav_usd"]) - nav_usd) / max(1.0, float(state["peak_nav_usd"]))) * 100.0
    state["max_dd_pct"] = max(float(state["max_dd_pct"]), cur_dd_pct)
    state["last_ts"] = now_ts
    state["last_utc"] = now_iso
    state["n_cycles"] += 1
    state["last_market"] = mkt
    state["last_gas_wei"] = gas_wei

    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")
    snap = _summarize_state(state, onchain, mkt)
    snap["step_ms"] = round((time.time() - t_step) * 1000.0, 1)
    snap["rss_mb"] = _rss_mb()
    snap["radar_refreshed"] = bool(refresh_radar)
    _append_jsonl(HIST_PATH, snap)
    if quiet:
        print(
            f"[C#{snap['cycle']:03d} {snap['utc'][11:19]}Z] NAV=${snap['nav_usd']:,.2f} | "
            f"Fees=${snap['cum_fees_usd']:+.4f} ({snap['ann_fee_apr_pct']:+.1f}%) | "
            f"Fund=${snap['cum_funding_usd']:+.4f} ({snap['ann_fund_apr_pct']:+.1f}%) | "
            f"Mode={snap['hedge_mode']} z={snap['live_liq_z']:.2f} | "
            f"dBTC=${snap['net_unhedged_delta_usd']['BTC']:+.0f} dETH=${snap['net_unhedged_delta_usd']['ETH']:+.0f} | "
            f"{snap['step_ms']:.0f}ms RSS={snap['rss_mb']:.1f}MB",
            flush=True,
        )
    else:
        _print_dashboard(snap)
    return snap


def _summarize_state(state: dict[str, Any], onchain: dict[str, dict] | None, mkt: dict[str, Any]) -> dict[str, Any]:
    pm = mkt["perp_mkt"]
    lp_val_total = 0.0
    cum_fees = 0.0
    cum_rebal = 0.0
    pool_rows = []
    net_delta_usd = {"BTC": 0.0, "ETH": 0.0}

    for pk, pos in state["positions"].items():
        p = pos["spec"]
        raw_px = onchain[pk]["raw_px_1_per_0"] if (onchain and pk in onchain) else float(pos["last_raw_px"])
        p0_u = _asset_usd(p["asset0"], pm)
        p1_u = _asset_usd(p["asset1"], pm)
        amt0, amt1, in_r = eval_cl_inventory(
            float(pos["L_raw"]), raw_px, float(pos["pa_raw_1_per_0"]), float(pos["pb_raw_1_per_0"]),
            p["decimals0"], p["decimals1"],
        )
        v_lp = amt0 * p0_u + amt1 * p1_u
        lp_val_total += v_lp
        cum_fees += float(pos["cum_fees_usd"])
        cum_rebal += float(pos["cum_rebal_cost_usd"])
        if p["asset0"] in net_delta_usd:
            net_delta_usd[p["asset0"]] += amt0 * p0_u
        if p["asset1"] in net_delta_usd:
            net_delta_usd[p["asset1"]] += amt1 * p1_u
        pool_rows.append({
            "pool": pk,
            "in_range": in_r,
            "val_lp_usd": round(v_lp, 2),
            "cum_fees_usd": round(float(pos["cum_fees_usd"]), 4),
            "n_rebal": int(pos["n_rebalances"]),
        })

    cum_fund = sum(float(h["cum_funding_usd"]) for h in state["hedges"].values())
    cum_hcost = sum(float(h["cum_hedge_cost_usd"]) for h in state["hedges"].values())
    for coin in ("BTC", "ETH"):
        net_delta_usd[coin] -= float(state["hedges"][coin]["short_qty"]) * float(pm[coin]["mark_px"])

    nav = lp_val_total + float(state["cash_usd"])
    init_cap = float(state["initial_capital_usd"])
    net_pnl = nav - init_cap
    elapsed_days = max(1e-6, (int(state["last_ts"]) - int(state["created_ts"])) / 86400.0)
    ann_fee_apr = (cum_fees / init_cap) * (365.0 / elapsed_days) * 100.0 if elapsed_days > 1e-4 else 0.0
    ann_fund_apr = (cum_fund / init_cap) * (365.0 / elapsed_days) * 100.0 if elapsed_days > 1e-4 else 0.0
    ann_net_apr = (net_pnl / init_cap) * (365.0 / elapsed_days) * 100.0 if elapsed_days > 1e-4 else 0.0

    return {
        "ts": int(state["last_ts"]),
        "utc": state["last_utc"],
        "cycle": int(state["n_cycles"]),
        "elapsed_hours": round(elapsed_days * 24.0, 3),
        "nav_usd": round(nav, 2),
        "lp_val_usd": round(lp_val_total, 2),
        "cash_and_margin_usd": round(float(state["cash_usd"]), 2),
        "net_pnl_usd": round(net_pnl, 4),
        "cum_fees_usd": round(cum_fees, 4),
        "cum_funding_usd": round(cum_fund, 4),
        "cum_hedge_cost_usd": round(cum_hcost, 4),
        "cum_rebal_cost_usd": round(cum_rebal, 4),
        "ann_fee_apr_pct": round(ann_fee_apr, 2),
        "ann_fund_apr_pct": round(ann_fund_apr, 2),
        "ann_net_apr_pct": round(ann_net_apr, 2),
        "max_dd_pct": round(float(state["max_dd_pct"]), 4),
        "net_unhedged_delta_usd": {k: round(v, 2) for k, v in net_delta_usd.items()},
        "hedge_mode": "CASCADE_TIGHT_1.5pct" if mkt["cascade_tight_active"] else "NORMAL_6pct",
        "live_liq_z": mkt["live_liq_z"],
        "morpho_imminent_cliff_usd": mkt["morpho_imminent_usd"],
        "btc_mark": pm["BTC"]["mark_px"],
        "eth_mark": pm["ETH"]["mark_px"],
        "pools": pool_rows,
    }


def _print_dashboard(snap: dict[str, Any]) -> None:
    print(f"\n=== PHASE 3 SHADOW VAULT · CYCLE #{snap['cycle']} ({snap['utc']}) ===", flush=True)
    print(
        f"  NAV: ${snap['nav_usd']:,.2f} (LP=${snap['lp_val_usd']:,.2f} | Margin/Cash=${snap['cash_and_margin_usd']:,.2f}) | "
        f"Net PnL: ${snap['net_pnl_usd']:+.4f} | MaxDD: {snap['max_dd_pct']:.4f}%"
    )
    print(
        f"  Exact On-Chain Fees: ${snap['cum_fees_usd']:+.4f} ({snap['ann_fee_apr_pct']:+.2f}% ann) | "
        f"HL Funding: ${snap['cum_funding_usd']:+.4f} ({snap['ann_fund_apr_pct']:+.2f}% ann) | "
        f"Hedge+Rebal Costs: ${snap['cum_hedge_cost_usd'] + snap['cum_rebal_cost_usd']:.2f}"
    )
    print(
        f"  Cascade Radar: mode={snap['hedge_mode']} | liq_z={snap['live_liq_z']:.2f} | "
        f"Morpho Imminent(HF<=1.03)=${snap['morpho_imminent_cliff_usd']/1e6:.2f}M | "
        f"Residual Delta: BTC=${snap['net_unhedged_delta_usd']['BTC']:+.1f}, ETH=${snap['net_unhedged_delta_usd']['ETH']:+.1f}"
    )
    for pr in snap["pools"]:
        st = "IN " if pr["in_range"] else "OUT"
        print(f"    [{st}] {pr['pool']:30s} | LP=${pr['val_lp_usd']:9,.2f} | Exact Fees=${pr['cum_fees_usd']:+8.4f} | rebal={pr['n_rebal']}")


def show_status() -> None:
    if not STATE_PATH.exists():
        print(f"No shadow vault initialized yet at {STATE_PATH}.")
        return
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    snap = _summarize_state(state, None, state["last_market"])
    _print_dashboard(snap)


def _set_run_dir(out_dir: str | None) -> None:
    global P3_DIR, STATE_PATH, HIST_PATH, TRADES_PATH
    if out_dir:
        P3_DIR = Path(out_dir).resolve()
        P3_DIR.mkdir(parents=True, exist_ok=True)
        STATE_PATH = P3_DIR / "shadow_vault_state.json"
        HIST_PATH = P3_DIR / "shadow_vault_history.jsonl"
        TRADES_PATH = P3_DIR / "shadow_vault_trades.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", action="store_true", help="Initialize fresh shadow vault state")
    ap.add_argument("--capital", type=float, default=100_000.0, help="Total vault capital USD (75% LP + 25% perp margin)")
    ap.add_argument("--step", action="store_true", help="Run one live mark-to-market & exact fee accrual cycle")
    ap.add_argument("--watch", action="store_true", help="Run continuously on interval (optionally bounded by --duration-sec)")
    ap.add_argument("--fresh", action="store_true", help="Reset state/history in --out-dir before starting --watch")
    ap.add_argument("--interval", type=int, default=300, help="Seconds between live fast-tick cycles in --watch mode")
    ap.add_argument("--radar-interval", type=int, default=300, help="Seconds between full Morpho/HL-whale/Binance radar refreshes")
    ap.add_argument("--duration-sec", type=int, default=0, help="Optional max runtime in seconds (0 = infinite)")
    ap.add_argument("--out-dir", type=str, default=None, help="Optional isolated output directory for state & JSONL logs")
    ap.add_argument("--status", action="store_true", help="Print current persisted shadow vault dashboard (offline)")
    ap.add_argument("--fast", action="store_true", help="Skip 40-whale HL clearinghouse poll for faster testing")
    args = ap.parse_args()

    _set_run_dir(args.out_dir)

    if args.status:
        show_status()
        return
    if args.init:
        init_vault(args.capital, include_whales=not args.fast)
        return
    if args.step:
        step_vault(include_whales=not args.fast, refresh_radar=True)
        return
    if args.watch:
        if args.fresh:
            for p in (STATE_PATH, HIST_PATH, TRADES_PATH):
                if p.exists():
                    p.unlink()
        t_start = time.time()
        if not STATE_PATH.exists():
            init_vault(args.capital, include_whales=not args.fast)
        last_radar_t = time.time()
        n_err = 0
        next_tick = time.time() + args.interval
        while True:
            if args.duration_sec > 0 and (time.time() - t_start) >= args.duration_sec:
                # Final full radar + on-chain closing snapshot at exact test boundary
                try:
                    step_vault(include_whales=not args.fast, refresh_radar=True, quiet=False)
                except Exception as e:
                    print(f"[Shadow Vault WARN] final cycle error: {e}", flush=True)
                print(
                    f"\n=== BOUNDED TEST RUN COMPLETE ({(time.time()-t_start)/3600.0:.2f}h, errors={n_err}, peak_RSS={_rss_mb():.1f}MB) ===",
                    flush=True,
                )
                return

            sleep_s = max(1.0, next_tick - time.time())
            if args.duration_sec > 0:
                rem = args.duration_sec - (time.time() - t_start)
                if rem <= 0:
                    continue
                sleep_s = min(sleep_s, rem)
            time.sleep(sleep_s)
            next_tick = time.time() + args.interval

            do_radar = (time.time() - last_radar_t) >= args.radar_interval
            try:
                step_vault(include_whales=not args.fast, refresh_radar=do_radar, quiet=not do_radar)
                if do_radar:
                    last_radar_t = time.time()
                    gc.collect()
            except Exception as e:
                n_err += 1
                print(f"[Shadow Vault WARN #{n_err}] cycle error: {e}", flush=True)
                _append_jsonl(P3_DIR / "shadow_vault_errors.jsonl", {"ts": int(time.time()), "err": str(e)})
        return
    show_status()


if __name__ == "__main__":
    main()
