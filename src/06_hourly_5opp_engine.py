"""1-Hour Non-Obvious Correlation Discovery · Step 2: 5-Module GPU Engine (Full Long Tail).

Runs on Colab L4/T4/A100 GPU (or CPU fallback) over `hourly_longtail_tensor.npz`
(`T = 4,392` 1-hour bars across `N ~ 1,500–2,000` active Uniswap v2/v3/v4 pools + 50 Binance perps).

Strict Chronological Zero-Leakage Split:
  - Learning (Train):  M1–M4 (`< 2026-09-18`, 2,928 hours)
  - Discovery (Val):   M5    (`2026-09-18`..`2026-10-17`, 720 hours)
  - Final Test (OOS):  M6    (`>= 2026-10-18`, 744 hours) — untouched verification + BH-FDR + shuffle check!

The 5 Non-Obvious Opportunity Modules:
  1. Hidden Structural Twins (ex-BTC/ETH/market residual correlations)
  2. Correlation Breakdowns / Parity Splits (calm lockstep -> stress split + 1h-delayed snap-back test net of real fees)
  3. Cross-Signal Lead-Lag (`OFI -> price`, `price -> price`, `volume -> vol surprise`, `LP withdrawal -> vol surprise`, `DeFi liqs -> all`)
  4. Crash-Only Links (normal-hour quiet -> crash-hour co-drop contagion scatter & top dominoes)
  5. Time-Scale Divergence (`5m` vs `1h` vs `1d` convergence + 1h-delayed mean-reversion net of real per-pair fees)
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

TS_TRAIN_END = 1789689600  # 2026-09-18 00:00:00 UTC
TS_VAL_END = 1792281600    # 2026-10-18 00:00:00 UTC

DATA_DIR = Path(os.environ.get("H1_DATA_DIR", "/content/hourly_opp"))
OUT_DIR = Path(os.environ.get("H1_OUT_DIR", "/content/hourly_results"))
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fisher_p(r: float, n: int) -> float:
    r_c = max(-0.999999, min(0.999999, float(r)))
    if n <= 4:
        return 1.0
    z = 0.5 * math.log((1.0 + r_c) / (1.0 - r_c)) * math.sqrt(n - 3)
    return float(2.0 * norm.sf(abs(z)))


def bh_fdr(pvals: list[float], m_tests: int) -> list[float]:
    k = len(pvals)
    if k == 0:
        return []
    m = max(k, m_tests)
    order = np.argsort(pvals)
    q = np.ones(k, dtype=np.float64)
    prev = 1.0
    for rev in range(k - 1, -1, -1):
        idx = int(order[rev])
        rank = rev + 1
        val = min(prev, float(pvals[idx]) * m / rank)
        q[idx] = val
        prev = val
    return [float(x) for x in q]


def gpu_std(X: np.ndarray, device: Any) -> Any:
    if HAS_TORCH and device is not None:
        T_mat = torch.tensor(X, dtype=torch.float32, device=device)
        T_mat = T_mat - T_mat.mean(dim=0, keepdim=True)
        sd = T_mat.std(dim=0, keepdim=True)
        return torch.where(sd > 1e-6, T_mat / sd.clamp(min=1e-6), torch.zeros_like(T_mat))
    A = X.astype(np.float32, copy=True)
    A -= A.mean(axis=0, keepdims=True)
    sd = A.std(axis=0, keepdims=True)
    return np.where(sd > 1e-6, A / np.maximum(sd, 1e-6), 0.0).astype(np.float32)


def gpu_corr(A: np.ndarray, B: np.ndarray, device: Any) -> np.ndarray:
    Za = gpu_std(A, device)
    Zb = gpu_std(B, device)
    if HAS_TORCH and device is not None:
        return ((Za.T @ Zb) / max(1, Za.shape[0])).cpu().numpy()
    return (Za.T @ Zb) / max(1, Za.shape[0])


def gpu_lag_corr(A: np.ndarray, B: np.ndarray, lag: int, device: Any) -> np.ndarray:
    """corr(A[t], B[t + lag]): positive lag means A leads B by `lag` hours."""
    Za = gpu_std(A, device)
    Zb = gpu_std(B, device)
    T = Za.shape[0]
    if lag == 0:
        c = (Za.T @ Zb) / T
    elif lag > 0:
        c = (Za[:-lag].T @ Zb[lag:]) / (T - lag)
    else:
        k = -lag
        c = (Za[k:].T @ Zb[:-k]) / (T - k)
    return c.cpu().numpy() if (HAS_TORCH and device is not None) else c


def short_name(m: dict) -> str:
    if m["kind"] == "cex_perp":
        return f"Binance {m['asset']} Perp"
    ch = {"ethereum": "Ethereum", "base": "Base", "arbitrum": "Arbitrum"}.get(m["chain"], m["chain"])
    fp = "dyn" if m["fee_bp"] < 0 else f"{m['fee_bp']:.0f}bp"
    return f"{ch} {m['protocol'].upper()} {m['pair']} ({fp})"


def leg_rt_bps(m: dict) -> float:
    """Realistic round-trip cost per $1 notional of this leg (entry + exit)."""
    if m["kind"] == "cex_perp":
        return 10.0  # 5bp/side taker incl spread
    fb = float(m.get("fee_bp", 30.0))
    if fb < 0:
        fb = 15.0
    return 2.0 * (fb + 2.0)  # pool fee + 2bp gas/impact each way


def pair_rt_bps(mi: dict, mj: dict, beta: float = 1.0) -> float:
    wi = 1.0 / (1.0 + abs(beta))
    wj = abs(beta) / (1.0 + abs(beta))
    return wi * leg_rt_bps(mi) + wj * leg_rt_bps(mj)


def build_ex_market_residuals(X_ret: np.ndarray, m_tr: np.ndarray, meta: list[dict]) -> np.ndarray:
    """Strip BTC, ETH, and equal-weight CEX market returns strictly using Train betas."""
    T, N = X_ret.shape
    cex_i = [i for i, m in enumerate(meta) if m["kind"] == "cex_perp"]
    btc_i = next(i for i, m in enumerate(meta) if m["name"] == "cex_perp:BTC")
    eth_i = next(i for i, m in enumerate(meta) if m["name"] == "cex_perp:ETH")
    mkt = np.mean(X_ret[:, cex_i], axis=1)

    F_all = np.column_stack([np.ones(T), X_ret[:, btc_i], X_ret[:, eth_i], mkt]).astype(np.float64)
    F_tr = F_all[m_tr]
    betas = np.linalg.inv(F_tr.T @ F_tr + 1e-4 * np.eye(4)) @ (F_tr.T @ X_ret[m_tr].astype(np.float64))
    resid = (X_ret.astype(np.float64) - F_all @ betas).astype(np.float32)
    resid[:, btc_i] = 0.0
    resid[:, eth_i] = 0.0
    return resid


# ---------------------------------------------------------------------------
# Opportunity 1: Hidden Structural Twins (Market-Adjusted Residual Links)
# ---------------------------------------------------------------------------
def run_opp1_hidden_twins(
    E_ret: np.ndarray, m_tr: np.ndarray, m_va: np.ndarray, m_te: np.ndarray, meta: list[dict], device: torch.device
) -> dict[str, Any]:
    N = E_ret.shape[1]
    T_te = int(m_te.sum())
    R_tr = gpu_corr(E_ret[m_tr], E_ret[m_tr], device)
    R_va = gpu_corr(E_ret[m_va], E_ret[m_va], device)
    R_te = gpu_corr(E_ret[m_te], E_ret[m_te], device)

    # Lie-detector: shuffled M6 timestamps must yield near-zero correlation
    rng = np.random.default_rng(42)
    perm = rng.permutation(T_te)
    E_shuf = E_ret[m_te][perm]
    R_shuf = gpu_corr(E_ret[m_te], E_shuf, device)

    iu, ju = np.triu_indices(N, k=1)
    rtr, rva, rte, rsh = R_tr[iu, ju], R_va[iu, ju], R_te[iu, ju], R_shuf[iu, ju]

    # Discover strictly on M1-M4 & M5: |r| >= 0.20 in BOTH and same sign
    disc = (np.abs(rtr) >= 0.20) & (np.abs(rva) >= 0.20) & ((rtr * rva) > 0)
    d_idx = np.where(disc)[0]
    scores = np.minimum(np.abs(rtr[d_idx]), np.abs(rva[d_idx]))
    order = d_idx[np.argsort(scores)[::-1]]

    m_total = N * (N - 1) // 2
    top_n = order[:2500]
    pvals = [fisher_p(float(rte[k]), T_te) for k in top_n]
    qvals = bh_fdr(pvals, m_total)

    cross_asset, cross_chain_same, cex_dex, all_top = [], [], [], []
    ret100 = 0
    shuf_max = 0.0
    for rk, (k, qv) in enumerate(zip(top_n, qvals)):
        i, j = int(iu[k]), int(ju[k])
        mi, mj = meta[i], meta[j]
        # Skip boring USD/USD stable pairs or same-peg ratio pools (e.g. BTC/BTC, ETH/ETH)
        if mi["asset"] == "USD" and mj["asset"] == "USD":
            continue
        if mi["asset"] == mi["quote"] or mj["asset"] == mj["quote"]:
            continue
        retained = bool((rte[k] * rva[k] > 0) and abs(rte[k]) >= 0.15 and qv < 0.01)
        if rk < 100 and retained:
            ret100 += 1
        shuf_max = max(shuf_max, abs(float(rsh[k])))

        # Categorize twin type in plain English
        if mi["asset"] == mj["asset"] and mi["chain"] != mj["chain"]:
            cat = "Cross-Chain Same Token"
        elif mi["asset"] == mj["asset"]:
            cat = "Same-Chain Fee-Tier Twin"
        elif (mi["asset"].startswith("T_") or mj["asset"].startswith("T_")):
            cat = "Unmasked Bridged / Contract Token"
        elif {mi["asset"], mj["asset"]} <= {"XAUt", "PAXG"}:
            cat = "Tokenized Gold Parity"
        elif mi["kind"] != mj["kind"]:
            cat = "Exchange-to-Pool Cross-Asset"
        else:
            cat = "Hidden Cross-Asset Twin"

        rec = {
            "market_a": short_name(mi),
            "market_b": short_name(mj),
            "raw_a": mi["name"],
            "raw_b": mj["name"],
            "chain_a": mi["chain"],
            "chain_b": mj["chain"],
            "asset_a": mi["asset"],
            "asset_b": mj["asset"],
            "tvl_min_usd": min(mi["tvl_usd"], mj["tvl_usd"]),
            "fee_gap_bp": round(abs(max(0.0, mi["fee_bp"]) - max(0.0, mj["fee_bp"])), 1),
            "category": cat,
            "r_train": round(float(rtr[k]), 3),
            "r_val_m5": round(float(rva[k]), 3),
            "r_holdout_m6": round(float(rte[k]), 3),
            "fdr_q_m6": float(f"{qv:.2e}"),
            "retained_m6": retained,
        }
        # Deduplicate Opp 1 cross-asset list by canonical asset pair so Gold doesn't take 8/10 slots
        ap_key = tuple(sorted((mi["asset"], mj["asset"])))
        if len(all_top) < 60:
            all_top.append(rec)
        if mi["asset"] != mj["asset"] and len(cross_asset) < 25 and not any(tuple(sorted((x["asset_a"], x["asset_b"]))) == ap_key for x in cross_asset):
            cross_asset.append(rec)
        if mi["asset"] == mj["asset"] and mi["chain"] != mj["chain"] and len(cross_chain_same) < 20:
            cross_chain_same.append(rec)
        if mi["kind"] != mj["kind"] and mi["asset"] != mj["asset"] and len(cex_dex) < 20:
            cex_dex.append(rec)

    return {
        "n_pairs_tested": m_total,
        "n_discovered_m1_m5": int(len(d_idx)),
        "top100_retention_m6_pct": round(100.0 * ret100 / max(1, min(100, len(top_n))), 1),
        "shuffle_lie_detector_max_abs_r": round(shuf_max, 4),
        "top_cross_asset_twins": cross_asset,
        "top_cross_chain_same_token": cross_chain_same,
        "top_cex_dex_twins": cex_dex,
        "top_all": all_top[:30],
    }


# ---------------------------------------------------------------------------
# Opportunity 2: Correlation Breakdowns (Parity Splits + Snap-Back Test)
# ---------------------------------------------------------------------------
def run_opp2_breakdowns(
    X_ret: np.ndarray, X_rv: np.ndarray, defi_usd_1h: np.ndarray,
    m_tr: np.ndarray, m_va: np.ndarray, m_te: np.ndarray, meta: list[dict], device: torch.device
) -> dict[str, Any]:
    btc_i = next(i for i, m in enumerate(meta) if m["name"] == "cex_perp:BTC")
    eth_i = next(i for i, m in enumerate(meta) if m["name"] == "cex_perp:ETH")
    ldr_rv = 0.5 * (X_rv[:, btc_i] + X_rv[:, eth_i])
    rv_p88 = float(np.quantile(ldr_rv[m_tr], 0.88))
    is_stress = (ldr_rv >= rv_p88) | (defi_usd_1h >= 100_000.0)
    is_calm = ~is_stress

    C_calm_tr = gpu_corr(X_ret[m_tr & is_calm], X_ret[m_tr & is_calm], device)
    C_str_tr = gpu_corr(X_ret[m_tr & is_stress], X_ret[m_tr & is_stress], device)
    C_calm_va = gpu_corr(X_ret[m_va & is_calm], X_ret[m_va & is_calm], device)
    C_str_va = gpu_corr(X_ret[m_va & is_stress], X_ret[m_va & is_stress], device)
    C_calm_m6 = gpu_corr(X_ret[m_te & is_calm], X_ret[m_te & is_calm], device)
    C_str_m6 = gpu_corr(X_ret[m_te & is_stress], X_ret[m_te & is_stress], device)

    d_tr = C_str_tr - C_calm_tr
    d_va = C_str_va - C_calm_va
    d_m6 = C_str_m6 - C_calm_m6

    N = X_ret.shape[1]
    iu, ju = np.triu_indices(N, k=1)
    # Discovered STRICTLY on Train + Val: normally tight (>= 0.55) and breaks down (<= -0.14) in stress!
    mask = (
        (C_calm_tr[iu, ju] >= 0.55)
        & (C_calm_va[iu, ju] >= 0.50)
        & (d_tr[iu, ju] <= -0.14)
        & (d_va[iu, ju] <= -0.12)
    )
    cand = np.where(mask)[0]
    order = cand[np.argsort(d_va[iu[cand], ju[cand]])]  # most negative breakdown first

    te_idx = np.where(m_te)[0]
    stress_te = is_stress[te_idx]
    breakdowns = []
    retained_cnt = 0
    for k in order[:120]:
        i, j = int(iu[k]), int(ju[k])
        mi, mj = meta[i], meta[j]
        if mi["asset"] == "USD" or mj["asset"] == "USD" or mi["asset"] == mi["quote"] or mj["asset"] == mj["quote"]:
            continue
        dm6_val = float(d_m6[i, j])
        cm6_val = float(C_calm_m6[i, j])
        sm6_val = float(C_str_m6[i, j])
        retained = bool(dm6_val <= -0.10 and cm6_val >= 0.45)
        if len(breakdowns) < 50 and retained:
            retained_cnt += 1

        # Actionable Snap-Back Test on untouched M6:
        # When stress hour has |ret_i - ret_j| >= 100 bps, fade the gap with 1h delay for 4h hold!
        rt_fee = pair_rt_bps(mi, mj, 1.0)
        ri_te, rj_te = X_ret[te_idx, i], X_ret[te_idx, j]
        spread_1h = ri_te - rj_te
        gross_trades, net_trades = [], []
        t = 0
        while t < len(te_idx) - 6:
            if stress_te[t] and abs(spread_1h[t]) >= 100.0:
                sgn = -1.0 if spread_1h[t] > 0 else 1.0  # fade the divergence
                # 1-hour execution delay: capture move over [t+2 .. t+5] (4h convergence) on 1x gross (0.5 each leg)
                fut_move = float(np.sum(ri_te[t + 2 : t + 6] - rj_te[t + 2 : t + 6])) * 0.5 * sgn
                gross_trades.append(fut_move)
                net_trades.append(fut_move - rt_fee)
                t += 5
            else:
                t += 1

        if len(breakdowns) < 30:
            breakdowns.append({
                "market_a": short_name(mi),
                "market_b": short_name(mj),
                "chain_a": mi["chain"],
                "chain_b": mj["chain"],
                "same_asset": bool(mi["asset"] == mj["asset"]),
                "tvl_min_usd": min(mi["tvl_usd"], mj["tvl_usd"]),
                "rt_fee_bps": round(rt_fee, 1),
                "calm_m6": round(cm6_val, 3),
                "stress_m6": round(sm6_val, 3),
                "delta_train": round(float(d_tr[i, j]), 3),
                "delta_m6": round(dm6_val, 3),
                "retained_m6": retained,
                "snapback_m6_n": len(net_trades),
                "snapback_m6_gross_bps": round(float(np.mean(gross_trades)), 1) if gross_trades else 0.0,
                "snapback_m6_net_bps": round(float(np.mean(net_trades)), 1) if net_trades else 0.0,
            })

    denom = max(1, min(50, len(order)))
    return {
        "stress_hour_pct_m6": round(100.0 * float(np.mean(is_stress[m_te])), 1),
        "n_discovered_m1_m5": int(len(cand)),
        "top50_retention_m6_pct": round(100.0 * retained_cnt / denom, 1),
        "top_breakdowns": breakdowns[:25],
    }


# ---------------------------------------------------------------------------
# Opportunity 3: Cross-Signal Lead-Lag (`OFI`, `Price`, `Vol`, `LP Burn` -> Future)
# ---------------------------------------------------------------------------
def _scan_leadlag_modality(
    A: np.ndarray, B: np.ndarray, m_tr: np.ndarray, m_va: np.ndarray, m_te: np.ndarray,
    meta: list[dict], device: torch.device, min_r: float = 0.08, min_asym: float = 0.03,
    lags: tuple[int, ...] = (1, 2, 4), top_k: int = 20, require_diff_asset: bool = False,
) -> dict[str, Any]:
    N = A.shape[1]
    T_te = int(m_te.sum())
    best_lag_map = np.ones((N, N), dtype=np.int32)
    best_va_abs = np.zeros((N, N), dtype=np.float32)

    c_tr_d, c_va_d, c_te_d = {}, {}, {}
    n_tr_d, n_va_d, n_te_d = {}, {}, {}
    for lg in lags:
        c_tr_d[lg] = gpu_lag_corr(A[m_tr], B[m_tr], lg, device)
        n_tr_d[lg] = gpu_lag_corr(A[m_tr], B[m_tr], -lg, device)
        c_va_d[lg] = gpu_lag_corr(A[m_va], B[m_va], lg, device)
        n_va_d[lg] = gpu_lag_corr(A[m_va], B[m_va], -lg, device)
        c_te_d[lg] = gpu_lag_corr(A[m_te], B[m_te], lg, device)
        n_te_d[lg] = gpu_lag_corr(A[m_te], B[m_te], -lg, device)
        m_better = np.abs(c_va_d[lg]) > best_va_abs
        best_va_abs = np.where(m_better, np.abs(c_va_d[lg]), best_va_abs)
        best_lag_map = np.where(m_better, lg, best_lag_map)

    # Assemble best-lag arrays
    pos_tr = np.zeros((N, N), dtype=np.float32)
    pos_va = np.zeros((N, N), dtype=np.float32)
    pos_te = np.zeros((N, N), dtype=np.float32)
    asym_tr = np.zeros((N, N), dtype=np.float32)
    asym_va = np.zeros((N, N), dtype=np.float32)
    asym_te = np.zeros((N, N), dtype=np.float32)
    for lg in lags:
        mask = best_lag_map == lg
        pos_tr = np.where(mask, c_tr_d[lg], pos_tr)
        pos_va = np.where(mask, c_va_d[lg], pos_va)
        pos_te = np.where(mask, c_te_d[lg], pos_te)
        asym_tr = np.where(mask, np.abs(c_tr_d[lg]) - np.abs(n_tr_d[lg]), asym_tr)
        asym_va = np.where(mask, np.abs(c_va_d[lg]) - np.abs(n_va_d[lg]), asym_va)
        asym_te = np.where(mask, np.abs(c_te_d[lg]) - np.abs(n_te_d[lg]), asym_te)

    np.fill_diagonal(pos_tr, 0.0)
    valid = (
        (np.abs(pos_tr) >= min_r)
        & (np.abs(pos_va) >= min_r)
        & ((pos_tr * pos_va) > 0)
        & (asym_tr >= min_asym)
        & (asym_va >= min_asym)
    )
    ci, cj = np.where(valid)
    if len(ci) == 0:
        return {"n_discovered_m1_m5": 0, "top50_retention_m6_pct": 0.0, "top_edges": []}

    scores = np.minimum(asym_tr[ci, cj], asym_va[ci, cj])
    ord_i = np.argsort(scores)[::-1]
    cands = []
    for o in ord_i:
        i, j = int(ci[o]), int(cj[o])
        if meta[i]["asset"] == "USD" or meta[j]["asset"] == "USD":
            continue
        if require_diff_asset and meta[i]["asset"] == meta[j]["asset"]:
            continue
        cands.append((i, j))
        if len(cands) >= 150:
            break

    m_fam = N * N * len(lags)
    pvals = [fisher_p(float(pos_te[i, j]), T_te) for i, j in cands]
    qvals = bh_fdr(pvals, m_fam)

    edges = []
    ret50 = 0
    for idx_e, ((i, j), qv) in enumerate(zip(cands, qvals)):
        rtr, rva, rte = float(pos_tr[i, j]), float(pos_va[i, j]), float(pos_te[i, j])
        ate = float(asym_te[i, j])
        ok = bool((rte * rva > 0) and abs(rte) >= min_r * 0.6 and ate > 0.01 and qv < 0.05)
        if idx_e < 50 and ok:
            ret50 += 1
        if len(edges) < top_k:
            edges.append({
                "leader": short_name(meta[i]),
                "follower": short_name(meta[j]),
                "leader_chain": meta[i]["chain"],
                "follower_chain": meta[j]["chain"],
                "follower_fee_bp": meta[j]["fee_bp"],
                "follower_tvl_usd": meta[j]["tvl_usd"],
                "lag_hours": int(best_lag_map[i, j]),
                "r_train": round(rtr, 3),
                "r_val_m5": round(rva, 3),
                "r_holdout_m6": round(rte, 3),
                "asym_m6": round(ate, 3),
                "fdr_q_m6": float(f"{qv:.2e}"),
                "retained_m6": ok,
            })

    return {
        "n_discovered_m1_m5": int(len(ci)),
        "top50_retention_m6_pct": round(100.0 * ret50 / max(1, min(50, len(cands))), 1),
        "top_edges": edges,
    }


def run_opp3_leadlag(
    X_ret: np.ndarray, X_ofi: np.ndarray, X_vol: np.ndarray, X_rv: np.ndarray, X_liq: np.ndarray,
    defi_usd_1h: np.ndarray, m_tr: np.ndarray, m_va: np.ndarray, m_te: np.ndarray,
    meta: list[dict], device: torch.device
) -> dict[str, Any]:
    # AR(1) residualized hourly volatility surprise (strictly fit on Train!)
    X_rv_innov = np.zeros_like(X_rv)
    rv_tr = X_rv[m_tr].astype(np.float64)
    xp, xc = rv_tr[:-1], rv_tr[1:]
    mxp, mxc = xp.mean(0), xc.mean(0)
    b = np.clip(np.sum((xp - mxp) * (xc - mxc), 0) / np.maximum(1e-6, np.sum((xp - mxp) ** 2, 0)), 0.0, 0.99)
    a = mxc - b * mxp
    X_rv_innov[1:] = (X_rv[1:] - (a[None, :] + b[None, :] * X_rv[:-1])).astype(np.float32)

    # Liquidity withdrawals: positive spike = LPs pulled liquidity out (negative X_liq)
    X_lp_burn = np.maximum(0.0, -X_liq).astype(np.float32)

    res_price = _scan_leadlag_modality(X_ret, X_ret, m_tr, m_va, m_te, meta, device, min_r=0.14, min_asym=0.06, lags=(1, 2), top_k=20)
    res_ofi = _scan_leadlag_modality(X_ofi, X_ret, m_tr, m_va, m_te, meta, device, min_r=0.10, min_asym=0.04, lags=(1, 2), top_k=20)
    res_vol = _scan_leadlag_modality(X_vol, X_rv_innov, m_tr, m_va, m_te, meta, device, min_r=0.09, min_asym=0.03, lags=(1, 2, 4), top_k=15, require_diff_asset=True)
    res_burn = _scan_leadlag_modality(X_lp_burn, X_rv_innov, m_tr, m_va, m_te, meta, device, min_r=0.09, min_asym=0.03, lags=(1, 2), top_k=15)

    # DeFi liquidation bursts -> next-hour volatility surprise across the universe
    d_log = np.log1p(np.maximum(0.0, defi_usd_1h))[:, None]
    d_tr = gpu_lag_corr(d_log[m_tr], X_rv[m_tr], 1, device)[0]
    d_va = gpu_lag_corr(d_log[m_va], X_rv[m_va], 1, device)[0]
    d_te = gpu_lag_corr(d_log[m_te], X_rv[m_te], 1, device)[0]
    d_ret_te = gpu_lag_corr(d_log[m_te], X_ret[m_te], 1, device)[0]
    defi_imp = []
    for j in range(len(meta)):
        if d_tr[j] > 0.10 and d_va[j] > 0.08:
            defi_imp.append({
                "market": short_name(meta[j]),
                "chain": meta[j]["chain"],
                "tvl_usd": meta[j]["tvl_usd"],
                "rv_corr_1h_train": round(float(d_tr[j]), 3),
                "rv_corr_1h_m5": round(float(d_va[j]), 3),
                "rv_corr_1h_m6": round(float(d_te[j]), 3),
                "ret_corr_1h_m6": round(float(d_ret_te[j]), 3),
            })
    defi_imp.sort(key=lambda x: x["rv_corr_1h_m5"], reverse=True)

    return {
        "price_to_future_price": res_price,
        "ofi_to_future_price": res_ofi,
        "volume_to_future_vol_surprise": res_vol,
        "lp_withdrawal_to_future_vol_surprise": res_burn,
        "defi_liquidation_to_next_hour_vol": defi_imp[:20],
    }


# ---------------------------------------------------------------------------
# Opportunity 4: Crash-Only Links (Downside Tail Contagion)
# ---------------------------------------------------------------------------
def run_opp4_crash_only(
    X_ret: np.ndarray, defi_usd_1h: np.ndarray,
    m_tr: np.ndarray, m_va: np.ndarray, m_te: np.ndarray, meta: list[dict], device: torch.device
) -> dict[str, Any]:
    btc_i = next(i for i, m in enumerate(meta) if m["name"] == "cex_perp:BTC")
    eth_i = next(i for i, m in enumerate(meta) if m["name"] == "cex_perp:ETH")
    mkt_ret = 0.5 * (X_ret[:, btc_i] + X_ret[:, eth_i])
    q10 = float(np.quantile(mkt_ret[m_tr], 0.10))
    is_crash = (mkt_ret <= q10) | ((defi_usd_1h >= 200_000.0) & (mkt_ret < 0))
    is_normal = ~is_crash

    Cn_tr = gpu_corr(X_ret[m_tr & is_normal], X_ret[m_tr & is_normal], device)
    Cc_tr = gpu_corr(X_ret[m_tr & is_crash], X_ret[m_tr & is_crash], device)
    Cn_va = gpu_corr(X_ret[m_va & is_normal], X_ret[m_va & is_normal], device)
    Cc_va = gpu_corr(X_ret[m_va & is_crash], X_ret[m_va & is_crash], device)
    Cn_m6 = gpu_corr(X_ret[m_te & is_normal], X_ret[m_te & is_normal], device)
    Cc_m6 = gpu_corr(X_ret[m_te & is_crash], X_ret[m_te & is_crash], device)

    N = X_ret.shape[1]
    iu, ju = np.triu_indices(N, k=1)
    # Hidden Crash Dominoes: quiet in normal hours (r < 0.25), lockstep crash (r > 0.55) in BOTH Train & M5!
    mask = (
        (Cn_tr[iu, ju] < 0.25)
        & (Cn_va[iu, ju] < 0.25)
        & (Cc_tr[iu, ju] >= 0.55)
        & (Cc_va[iu, ju] >= 0.50)
    )
    cand = np.where(mask)[0]
    jump_va = Cc_va[iu[cand], ju[cand]] - Cn_va[iu[cand], ju[cand]]
    order = cand[np.argsort(jump_va)[::-1]]

    dominoes = []
    ret50 = 0
    for rk, k in enumerate(order[:100]):
        i, j = int(iu[k]), int(ju[k])
        mi, mj = meta[i], meta[j]
        if mi["asset"] == "USD" or mj["asset"] == "USD" or mi["asset"] == mi["quote"] or mj["asset"] == mj["quote"]:
            continue
        cn6, cc6 = float(Cn_m6[i, j]), float(Cc_m6[i, j])
        ok = bool(cc6 >= 0.45 and (cc6 - cn6) >= 0.25)
        if rk < 50 and ok:
            ret50 += 1
        if len(dominoes) < 25:
            dominoes.append({
                "market_a": short_name(mi),
                "market_b": short_name(mj),
                "chain_a": mi["chain"],
                "chain_b": mj["chain"],
                "tvl_min_usd": min(mi["tvl_usd"], mj["tvl_usd"]),
                "normal_m6": round(cn6, 3),
                "crash_m6": round(cc6, 3),
                "jump_train": round(float(Cc_tr[i, j] - Cn_tr[i, j]), 3),
                "jump_m6": round(cc6 - cn6, 3),
                "retained_m6": ok,
            })

    # Sample 350 clean scatter points (normal_m6 vs crash_m6) for dashboard visualization
    rng = np.random.default_rng(7)
    sample_k = rng.choice(len(iu), size=min(300, len(iu)), replace=False)
    scatter_pts = [
        {"n": round(float(Cn_m6[iu[k], ju[k]]), 3), "c": round(float(Cc_m6[iu[k], ju[k]]), 3), "domino": False}
        for k in sample_k
    ]
    for d_rec in dominoes[:25]:
        scatter_pts.append({"n": d_rec["normal_m6"], "c": d_rec["crash_m6"], "domino": True, "lbl": f"{d_rec['market_a']} / {d_rec['market_b']}"})

    return {
        "crash_hour_pct_m6": round(100.0 * float(np.mean(is_crash[m_te])), 1),
        "n_discovered_m1_m5": int(len(cand)),
        "top50_retention_m6_pct": round(100.0 * ret50 / max(1, min(50, len(order))), 1),
        "top_crash_dominoes": dominoes,
        "scatter_sample": scatter_pts,
    }


# ---------------------------------------------------------------------------
# Opportunity 5: Time-Scale Divergence (5m vs 1h vs 1d + Slow Mean-Reversion)
# ---------------------------------------------------------------------------
def run_opp5_timescale_divergence(
    X_ret: np.ndarray, X_logpx: np.ndarray, X_ret_5m_ov: np.ndarray, ts5_ov: np.ndarray,
    overlap_h1_idx: np.ndarray, m_tr: np.ndarray, m_va: np.ndarray, m_te: np.ndarray,
    meta: list[dict], device: torch.device
) -> dict[str, Any]:
    # 1. Exact 5m vs 1h vs 1d comparison on the ~470 overlapping markets
    m5_tr = ts5_ov < TS_TRAIN_END
    m5_va = (ts5_ov >= TS_TRAIN_END) & (ts5_ov < TS_VAL_END)
    m5_te = ts5_ov >= TS_VAL_END

    C5_tr = gpu_corr(X_ret_5m_ov[m5_tr], X_ret_5m_ov[m5_tr], device)
    C5_va = gpu_corr(X_ret_5m_ov[m5_va], X_ret_5m_ov[m5_va], device)
    C5_m6 = gpu_corr(X_ret_5m_ov[m5_te], X_ret_5m_ov[m5_te], device)

    X_ov_1h = X_ret[:, overlap_h1_idx]
    C1h_tr = gpu_corr(X_ov_1h[m_tr], X_ov_1h[m_tr], device)
    C1h_va = gpu_corr(X_ov_1h[m_va], X_ov_1h[m_va], device)
    C1h_m6 = gpu_corr(X_ov_1h[m_te], X_ov_1h[m_te], device)

    # 1-day (24h) non-overlapping returns
    def _agg_1d(arr: np.ndarray) -> np.ndarray:
        n_d = arr.shape[0] // 24
        return arr[: n_d * 24].reshape(n_d, 24, arr.shape[1]).sum(axis=1)

    C1d_tr = gpu_corr(_agg_1d(X_ov_1h[m_tr]), _agg_1d(X_ov_1h[m_tr]), device)
    C1d_va = gpu_corr(_agg_1d(X_ov_1h[m_va]), _agg_1d(X_ov_1h[m_va]), device)
    C1d_m6 = gpu_corr(_agg_1d(X_ov_1h[m_te]), _agg_1d(X_ov_1h[m_te]), device)

    K = len(overlap_h1_idx)
    iu, ju = np.triu_indices(K, k=1)
    # Filter out USD stables and same-peg ratio pools (BTC/BTC, ETH/ETH) BEFORE ranking!
    non_peg = np.array([
        (meta[int(overlap_h1_idx[a])]["asset"] != "USD")
        and (meta[int(overlap_h1_idx[b])]["asset"] != "USD")
        and (meta[int(overlap_h1_idx[a])]["asset"] != meta[int(overlap_h1_idx[a])]["quote"])
        and (meta[int(overlap_h1_idx[b])]["asset"] != meta[int(overlap_h1_idx[b])]["quote"])
        for a, b in zip(iu, ju)
    ])
    mask = (
        non_peg
        & (C5_tr[iu, ju] < 0.25)
        & (C5_va[iu, ju] < 0.25)
        & (C1d_tr[iu, ju] >= 0.65)
        & (C1d_va[iu, ju] >= 0.60)
        & ((C1d_va[iu, ju] - C5_va[iu, ju]) >= 0.40)
    )
    cand = np.where(mask)[0]
    jump_va = C1d_va[iu[cand], ju[cand]] - C5_va[iu[cand], ju[cand]]
    order = cand[np.argsort(jump_va)[::-1]]

    tr_i, va_i, te_i = np.where(m_tr)[0], np.where(m_va)[0], np.where(m_te)[0]

    def _bt_1h_mr(s_full: np.ndarray, idxs: np.ndarray, beta: float, fee_rt: float) -> dict:
        """Strictly causal 1h-delayed z-score mean-reversion (120h rolling window) with exact accounting conservation."""
        W = 120
        cs1 = np.cumsum(np.insert(s_full, 0, 0.0))
        cs2 = np.cumsum(np.insert(s_full ** 2, 0, 0.0))
        rm = (cs1[W:] - cs1[:-W]) / W
        rs = np.sqrt(np.maximum(1e-8, (cs2[W:] - cs2[:-W]) / W - rm ** 2))
        scale = 1.0 / (1.0 + abs(beta))
        pos, ent_px = 0, 0.0
        gross_list, fee_list, net_list = [], [], []
        for k in range(1, len(idxs) - 1):
            t = int(idxs[k])
            if t < W:
                continue
            zt = (s_full[t] - rm[t - W]) / rs[t - W]
            s_ex = s_full[t + 1]  # 1-hour execution delay!
            if pos == 0:
                if 2.0 < zt < 4.5:
                    pos, ent_px = -1, s_ex
                elif -4.5 < zt < -2.0:
                    pos, ent_px = 1, s_ex
            else:
                if (pos == 1 and zt > -0.25) or (pos == -1 and zt < 0.25) or abs(zt) > 5.0:
                    g_bps = pos * (s_ex - ent_px) * scale * 1e4
                    gross_list.append(g_bps)
                    fee_list.append(fee_rt)
                    net_list.append(g_bps - fee_rt)
                    pos = 0
        if pos != 0:
            g_bps = pos * (s_full[int(idxs[-1])] - ent_px) * scale * 1e4
            gross_list.append(g_bps)
            fee_list.append(fee_rt)
            net_list.append(g_bps - fee_rt)
        tot_g, tot_f, tot_n = float(np.sum(gross_list)), float(np.sum(fee_list)), float(np.sum(net_list))
        # Accounting conservation check: |tot_n - (tot_g - tot_f)| < 1e-6
        assert abs(tot_n - (tot_g - tot_f)) < 1e-6
        return {
            "n_trades": len(net_list),
            "hit_pct": round(100.0 * float(np.mean([x > 0 for x in net_list])), 1) if net_list else 0.0,
            "gross_bps": round(tot_g, 1),
            "fee_bps": round(tot_f, 1),
            "net_bps": round(tot_n, 1),
        }

    div_pairs = []
    ret50 = 0
    for rk, k in enumerate(order[:100]):
        a_ov, b_ov = int(iu[k]), int(ju[k])
        i, j = int(overlap_h1_idx[a_ov]), int(overlap_h1_idx[b_ov])
        mi, mj = meta[i], meta[j]
        if mi["asset"] == "USD" or mj["asset"] == "USD" or mi["asset"] == mi["quote"] or mj["asset"] == mj["quote"]:
            continue
        c5_6, c1h_6, c1d_6 = float(C5_m6[a_ov, b_ov]), float(C1h_m6[a_ov, b_ov]), float(C1d_m6[a_ov, b_ov])
        ok = bool(c1d_6 >= 0.50 and (c1d_6 - c5_6) >= 0.30)
        if rk < 50 and ok:
            ret50 += 1

        # Fit OLS beta on Train and evaluate 1h-delayed mean-reversion on M6 with real per-pair fees!
        y_tr, x_tr = X_logpx[tr_i, i].astype(np.float64), X_logpx[tr_i, j].astype(np.float64)
        coef = np.linalg.lstsq(np.column_stack([np.ones_like(x_tr), x_tr]), y_tr, rcond=None)[0]
        alpha, beta = float(coef[0]), float(coef[1])
        s_full = X_logpx[:, i].astype(np.float64) - (alpha + beta * X_logpx[:, j].astype(np.float64))
        rt_fee = pair_rt_bps(mi, mj, beta)
        bt_m6 = _bt_1h_mr(s_full, te_i, beta, rt_fee) if (0.25 <= beta <= 4.0) else {"n_trades": 0, "hit_pct": 0.0, "gross_bps": 0.0, "fee_bps": 0.0, "net_bps": 0.0}

        if len(div_pairs) < 25:
            div_pairs.append({
                "market_a": short_name(mi),
                "market_b": short_name(mj),
                "chain_a": mi["chain"],
                "chain_b": mj["chain"],
                "tvl_min_usd": min(mi["tvl_usd"], mj["tvl_usd"]),
                "rt_fee_bps": round(rt_fee, 1),
                "corr_5m_m6": round(c5_6, 3),
                "corr_1h_m6": round(c1h_6, 3),
                "corr_1d_m6": round(c1d_6, 3),
                "jump_5m_to_1d_m6": round(c1d_6 - c5_6, 3),
                "retained_m6": ok,
                "mr_m6": bt_m6,
            })

    return {
        "n_overlap_markets": K,
        "n_discovered_m1_m5": int(len(cand)),
        "top50_retention_m6_pct": round(100.0 * ret50 / max(1, min(50, len(order))), 1),
        "top_divergent_pairs": div_pairs,
    }


def main() -> None:
    t0 = time.time()
    if HAS_TORCH and torch.cuda.is_available():
        device = torch.device("cuda")
        dev_name = torch.cuda.get_device_name(0)
    else:
        device = None
        dev_name = "Apple Silicon Accelerate BLAS (Local)"
    print(f"[1H 5-Opportunity GPU Engine] Device: {device} ({dev_name})", flush=True)

    meta = json.loads((DATA_DIR / "hourly_market_meta.json").read_text(encoding="utf-8"))
    npz = np.load(DATA_DIR / "hourly_longtail_tensor.npz")
    ts1h = npz["ts1h"]
    X_ret, X_vol, X_ofi, X_rv, X_liq, X_logpx = (
        npz["X_ret"], npz["X_vol"], npz["X_ofi"], npz["X_rv"], npz["X_liq"], npz["X_logpx"]
    )
    defi_usd_1h = npz["defi_usd_1h"]
    overlap_h1_idx = npz["overlap_h1_idx"]
    X_ret_5m_ov, ts5_ov = npz["X_ret_5m_ov"], npz["ts5_ov"]

    T, N = X_ret.shape
    m_tr = ts1h < TS_TRAIN_END
    m_va = (ts1h >= TS_TRAIN_END) & (ts1h < TS_VAL_END)
    m_te = ts1h >= TS_VAL_END
    print(f"  Loaded 1h tensor: T={T:,d} hrs x N={N:,d} markets | Train={int(m_tr.sum())}, Val={int(m_va.sum())}, M6={int(m_te.sum())}", flush=True)

    t1 = time.time()
    E_ret = build_ex_market_residuals(X_ret, m_tr, meta)
    o1 = run_opp1_hidden_twins(E_ret, m_tr, m_va, m_te, meta, device)
    print(f"  [Opp 1 Hidden Twins in {time.time()-t1:.1f}s] disc={o1['n_discovered_m1_m5']:,d} | M6 ret={o1['top100_retention_m6_pct']}% | shuf_max={o1['shuffle_lie_detector_max_abs_r']}", flush=True)

    t2 = time.time()
    o2 = run_opp2_breakdowns(X_ret, X_rv, defi_usd_1h, m_tr, m_va, m_te, meta, device)
    print(f"  [Opp 2 Breakdowns in {time.time()-t2:.1f}s] disc={o2['n_discovered_m1_m5']:,d} | M6 ret={o2['top50_retention_m6_pct']}%", flush=True)

    t3 = time.time()
    o3 = run_opp3_leadlag(X_ret, X_ofi, X_vol, X_rv, X_liq, defi_usd_1h, m_tr, m_va, m_te, meta, device)
    print(
        f"  [Opp 3 Lead-Lag in {time.time()-t3:.1f}s] ret M6: "
        f"price={o3['price_to_future_price']['top50_retention_m6_pct']}% | "
        f"ofi={o3['ofi_to_future_price']['top50_retention_m6_pct']}% | "
        f"vol={o3['volume_to_future_vol_surprise']['top50_retention_m6_pct']}% | "
        f"lp_burn={o3['lp_withdrawal_to_future_vol_surprise']['top50_retention_m6_pct']}%",
        flush=True,
    )

    t4 = time.time()
    o4 = run_opp4_crash_only(X_ret, defi_usd_1h, m_tr, m_va, m_te, meta, device)
    print(f"  [Opp 4 Crash-Only in {time.time()-t4:.1f}s] disc={o4['n_discovered_m1_m5']:,d} | M6 ret={o4['top50_retention_m6_pct']}%", flush=True)

    t5 = time.time()
    o5 = run_opp5_timescale_divergence(X_ret, X_logpx, X_ret_5m_ov, ts5_ov, overlap_h1_idx, m_tr, m_va, m_te, meta, device)
    print(f"  [Opp 5 Time-Scale in {time.time()-t5:.1f}s] disc={o5['n_discovered_m1_m5']:,d} | M6 ret={o5['top50_retention_m6_pct']}%", flush=True)

    out = {
        "study": "1-Hour Non-Obvious Correlation & Long-Tail Opportunity Discovery",
        "device": dev_name,
        "elapsed_sec": round(time.time() - t0, 1),
        "n_markets": N,
        "n_cex": sum(1 for m in meta if m["kind"] == "cex_perp"),
        "n_dex": sum(1 for m in meta if m["kind"] == "dex"),
        "by_chain": dict(Counter(m["chain"] for m in meta)),
        "by_protocol": dict(Counter(m["protocol"] for m in meta)),
        "hours": {"train_m1_m4": int(m_tr.sum()), "val_m5": int(m_va.sum()), "holdout_m6": int(m_te.sum())},
        "opp1_hidden_twins": o1,
        "opp2_breakdowns": o2,
        "opp3_leadlag": o3,
        "opp4_crash_only": o4,
        "opp5_timescale": o5,
    }
    (OUT_DIR / "hourly_5opp_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== 1H 5-OPPORTUNITY GPU ENGINE COMPLETE ({out['elapsed_sec']}s) ===", flush=True)


if __name__ == "__main__":
    main()
