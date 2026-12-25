# Agentic Handoff Document · `uniswap-arbitrage-investigation`

*Purpose: Enable any fresh AI coding/research agent with zero prior context to immediately understand what has been proven, what is off-limits, what invariants must never be broken, and how to execute the highest-leverage next steps.*

---

## 1. North Star & Proven Empirical Reality

We investigated whether the long tail of multi-chain Uniswap pools still offers actionable low-latency arbitrage. Every claim below is verified on an **untouched 31-day chronological holdout (Month 6: `2026-10-18` – `2026-11-17`)** after discovery strictly on Months 1–5 (`2026-05-19` – `2026-10-17`):

- **Proven Dead Ends (Do NOT waste compute re-testing):**
  1. **Residential atomic on-chain MEV:** Local Rust detection (`15 µs`) + air-gapped signing (`1.24 ms`) is completely overshadowed by public network round-trips (`423 ms` p50, `1.18 s` p95) vs. `200 ms–1,000 ms` blocks → `0 / 37` live wins. Do not optimize local code to chase residential atomic arb.
  2. **1-minute bar cross-asset momentum:** Decays to `-12.7 bps` net by `60s` (`-2.80` Sharpe on 30-perp walk-forward). Real cascade continuation exists **only at `1s–2s` execution** via dedicated WebSocket feeds on liquid tight-spread followers (`AVAX`, `DOGE`, `SOL`, `UNI`, `LINK`, `ARB`; hard-exclude illiquid `GMX`-tier assets).
  3. **Concentrated `0.05%` L2 LPing & current live v4 dynamic hooks:** Fast L2 block times let arbitrageurs extract LVR faster than `0.05%` fees accrue (`-18%` to `-32%` APR). Existing live Uniswap v4 dynamic pools averaged only `4.2–7.5 bps` decoded fees (`0 / 4` passed).
  4. **Paying `0.30%–1.00%` DEX swap fees on slow mean-reversion / stress-split taker trades:** Gross convergence is real (`100%` daily catch-up across `491` non-peg pairs), but `0.64%–2.00%` round-trip pool fees wipe out nearly all taker profits.

- **Proven Actionable Tracks (Focus Future Work Here):**
  1. **Pillar 1 — Multi-Chain `0.30%` & BTC/ETH Delta-Hedged LP Vault (`src/02_full_universe_lp_sweep.py`, `src/04_live_shadow_vault.py`):**
     - `High-Fee Top-6` delivered **`+5.84%` annualized net APR (`6.17` Sharpe, `0.34%` max DD)** over 6 months (including `25%` idle Hyperliquid margin reserve and surviving both `$342M` June and `$227M` November crashes).
     - Verified live on-chain over 4 hours (`477/477` cycles, `0` errors, flat `377 MB` RSS, **`+19.67%` annualized live exact `feeGrowthGlobal` / v4 `StateView` fees**).
  2. **Pillar 2 — Low-Fee Futures Statistical Arbitrage (Maker-First):**
     - Strict `|ADF t| ≥ 4.5` cointegrated pairs (`ALGO/HBAR`, `IMX/RENDER`, `RENDER/SEI`) went **`3 / 3`** in Month 6 averaging `+326 bps` taker / `+371 bps` maker — **mandatory guardrail:** hard per-pair stop-loss (`-150 bps`) + rolling cointegration kill-switch to prevent regime-break outliers (`OP/RENDER -1,747 bps`).
  3. **Shared Signal Layer (`src/03_live_liquidation_radar.py`):**
     - Free `$0/mo` live feed polling Hyperliquid whale `liquidationPx` walls, Binance 5m OI, and Morpho Blue on-chain health-factor cliffs (`$77M+` at-risk collateral) to trigger automatic `z > 2.2` hedge tightening (`6% → 1.5%` deadband, cutting LP drawdown `3×` without forfeiting `5×` cascade swap fees).

---

## 2. Hard Invariants (NEVER Break These)

1. **Zero-Leakage Chronological Split:** Always fit regressions, beta/hedge ratios, regime thresholds, and rankings strictly on `ts < 1789689600` (Train M1–M4) and `1789689600 <= ts < 1792281600` (Val M5). Never peek at `ts >= 1792281600` (Holdout M6) during selection.
2. **Bias-Free USD Price Conversion for ETH/BTC-Quoted DEX Pools:**
   - **Pitfall already fixed:** Forward-filling `px_in_eth` *before* multiplying by `eth_usd` fabricates 100% synthetic ETH returns on zero-swap bars (numeraire-conversion bias).
   - **Rule:** Compute `px_usd = close_px * quote_usd` strictly on bars with observed swaps (`n_swaps > 0`), and **only then** forward-fill `px_usd`.
3. **Exclude Same-Peg Ratio Pools from Cross-Asset Spread Backtests:** Pools where `base_asset == quote_asset` (e.g., `tBTC/cbBTC`, `WBTC/LBTC`, `wstETH/WETH`) inherit asynchronous `btc_usd`/`eth_usd` timestamps if compared against each other; always filter `asset != quote` before mean-reversion screening.
4. **Uniswap v3 vs. v4 Swap Sign Convention (`src/abi_decode.py`):**
   - In v3 `Swap`, `amount > 0` means the **pool received** tokens.
   - In v4 `Swap`, `BalanceDelta` is caller-perspective (`amount < 0` means the **pool received** tokens) — always negate v4 deltas when computing signed buying pressure.
5. **Exact Accounting Conservation & Realistic Friction:**
   - Every backtest must satisfy `Net PnL == Gross PnL - Swap/Taker Fees - Gas - Funding - LVR` to machine precision.
   - Every hedged LP backtest must include a `25%` idle perp margin denominator (`$100k` LP = `$133.3k` total equity).
   - Every DEX leg must charge `2 * (actual_pool_fee_bp + 2bp)` round-trip, never a flat CEX fee assumption.
6. **Operational & Security Guardrails:**
   - **Never commit** `.env`, API keys, private keys, wallet addresses, raw `.sqlite` databases, or presigned S3 URLs.
   - Use `uv` for Python environments; never use `rm -rf` (use `trash`); keep local RAM `< 1 GB` via streaming Polars/Athena SQL aggregation rather than downloading multi-GB raw log shards.
   - If running live capital later, preserve dual-user air-gapped signing (`mlock`, `to == Executor`, `value == 0`, immutable hardware cold treasury, daily gas/drawdown circuit breakers).

---

## 3. Exact Entrypoints & Artifact Contracts

| Script | Inputs | Output | Runtime / Cost |
| :--- | :--- | :--- | :--- |
| `src/07_build_blogpost.py` | `data/results/*.json` | `docs/index.html` | `< 1s`, `$0` offline |
| `src/03_live_liquidation_radar.py` | Public HL / Binance / Morpho APIs | Live JSON snapshot | `~16s`, `$0` |
| `src/04_live_shadow_vault.py` | Public Eth / Base / Arb RPCs + HL | Live JSONL ledger & summary | Configurable, `$0`, `~377 MB` RAM |
| `src/01_tick_realism_audit.py` | Public Binance Vision `aggTrades` | `track4_tick_realism_audit.json` | `~3m`, `$0` |
| `src/02_full_universe_lp_sweep.py` | AWS Athena (`eligible_pools.json`) | `track3_full_universe_sweep.json` | `~60s`, `~$0.04` Athena |
| `src/05_build_hourly_longtail_tensor.py` | AWS Athena + 50-perp 5m panel | `hourly_longtail_tensor.npz` | `~70s`, `~$0.04` Athena |
| `src/06_hourly_5opp_engine.py` | `hourly_longtail_tensor.npz` | `hourly_5opp_results.json` | `~1s` local BLAS / `< 5s` GPU |

---

## 4. Recommended Next Agentic Missions (Priority Order)

1. **Mission A — 7-Day Unattended Shadow Vault v2 (`src/04_live_shadow_vault.py`):**
   - Swap out underperforming `base v3 WETH/cbBTC 5bp` (`+6.4%` live fee APR) for `ethereum v3 WBTC/USDT 30bp` or `WETH/USDT 30bp`.
   - Tighten normal portfolio delta-hedge deadband from `6% → 3%` (`$2,250` on `$100k` equity) to cap trending-market drift.
   - Wire in our verified `DeFi liquidation -> +1h volatility` and `5bp L2 buying pressure -> +1h DEX move` early-warning signals to pre-tighten hedges before cascades.
2. **Mission B — Hardened 6-Month Walk-Forward CEX Stat-Arb Backtest:**
   - Build a clean rolling-refit backtest over the 50 Binance/Hyperliquid perps with: (a) strict `|ADF t| ≥ 4.5` & half-life `12–60h` entry gate, (b) **exact historical 8h/1h funding-rate drag**, (c) `-150 bps` per-pair stop-loss + rolling cointegration kill-switch, and (d) Hyperliquid maker-limit fill simulation.
3. **Mission C — GitHub Pages Publication:**
   - Enable GitHub Pages on `main` → `/docs` so `docs/index.html` serves cleanly at `https://<owner>.github.io/uniswap-arbitrage-investigation/`.
