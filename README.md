# Does the Long Tail Still Hide Low-Hanging Fruit?

**An empirical analysis of low-latency on-chain arbitrage, multi-chain Uniswap market structure, and delta-hedged liquidity provision.**

- **Read the full interactive research writeup:** [`docs/index.html`](docs/index.html) *(open directly in any browser or enable GitHub Pages on `/docs`)*
- **For AI agents picking up this project:** [`AGENT_HANDOFF.md`](AGENT_HANDOFF.md)

---

## Executive Summary

Over a 6-month empirical window (`2026-05-19` – `2026-11-17`, 183 days), we combined a **live 6-chain arbitrage canary** (`2,452` evaluated candidates across Ethereum, Base, Arbitrum, Polygon, Unichain, and Hyperliquid) with a **full-universe historical study** across **2,321 Uniswap v2/v3/v4 pools** (`160M+` swaps), **50 liquid Binance futures markets**, **11.6 million one-second order-book trades**, and **44,188 decoded on-chain lending liquidations** (`$693.2M` across Morpho, Aave, and Compound).

| Approach Tested | Audited Out-of-Sample Result | Bottom Line |
| :--- | :--- | :--- |
| **Instant atomic on-chain arbitrage** | `0 / 37` live broadcasts won (`423 ms` residential wire lag vs. `200 ms` blocks; `$0.56` total gas) | Not viable without colocation |
| **Sub-2s liquidation-wave futures** | `+0.07%` to `+0.25%` net at `1–2s` on liquid coins; negative by `15s` (`-0.13%` at `60s`) | Viable only via fast WebSocket feeds |
| **Long-tail on-chain convergence** | Real gaps exist (`96%` hidden twins, `100%` daily catch-up), but `0.64%–2.00%` pool fees eat taker trades | Fee-blocked for taker bots |
| **Hedged `0.30%` & BTC/ETH liquidity pools** | `+5.84%` net annualized (`6.17` Sharpe, `0.34%` max drawdown, `25%` margin); `+19.67%` live on-chain fees | Actionable, scalable, latency-insensitive |
| **Low-fee futures stat-arb (`|ADF| ≥ 4.5`)** | Strict pairs went `3/3` (`+3.26%` net in unseen final month), requires hard per-pair stop-loss | Actionable with strict risk limits |

---

## Repository Structure

```text
uniswap-arbitrage-investigation/
├── docs/
│   └── index.html                        # Publication HTML research blog post (Light/Dark + Print/PDF)
├── data/results/                         # Sanitized aggregate JSON outputs (< 750 KB; zero keys/wallets)
│   ├── metabot_telemetry_summary.json    # Live 6-chain latency & arrival-lag summary
│   ├── track4_tick_realism_audit.json    # 11.6M 1-second Binance Futures bid/ask decay results
│   ├── track3_full_universe_sweep.json   # 2,351 -> 116 pool delta-hedged LP sweep results
│   ├── run_4h_audit_summary.json         # 477-cycle live 4-hour shadow vault summary
│   └── hourly_5opp_results.json          # 1,089-market 1-hour 5-opportunity study results
├── src/
│   ├── athena_runner.py                  # Cost-guarded AWS Athena helper (env-configured)
│   ├── abi_decode.py                     # Uniswap v2/v3/v4 canonical topic hashes & ABI decoders
│   ├── 01_tick_realism_audit.py          # 1s Binance Vision aggTrades real bid/ask crossing audit
│   ├── 02_full_universe_lp_sweep.py      # 2,351-pool Athena CTAS + 116-pool hedged LP backtest
│   ├── 03_live_liquidation_radar.py      # Free live Hyperliquid + Binance + Morpho cascade radar
│   ├── 04_live_shadow_vault.py           # Live 30s multi-chain Uniswap v3/v4 + Hyperliquid shadow vault
│   ├── 05_build_hourly_longtail_tensor.py# Serverless Athena 2,321-pool 1h aggregator + bias-free tensor
│   ├── 06_hourly_5opp_engine.py          # 5-module 1h correlation engine (GPU / Accelerate BLAS)
│   └── 07_build_blogpost.py              # Regenerates `docs/index.html` cleanly from `data/results/`
├── AGENT_HANDOFF.md                      # Zero-context onboarding guide for AI coding agents
├── pyproject.toml                        # Python 3.12 / uv dependencies
├── .env.example                          # Blank configuration template (no secrets committed)
└── LICENSE                               # MIT License
```

---

## Quick Replication Guide

### 1. Instant Offline Verification & Writeup Rebuild (No API Keys Required)
Regenerates `docs/index.html` and all 5 vector charts directly from the committed sanitized result files in `< 1 second`:

```bash
uv sync
uv run python src/07_build_blogpost.py
open docs/index.html
```

### 2. Free Live On-Chain Experiments (No API Keys Required)
Both live monitoring tools use free public endpoints (Hyperliquid public API, Binance Futures public API, Morpho GraphQL, and public Ethereum/Base/Arbitrum RPCs):

```bash
# Snapshot live Hyperliquid whale walls, Binance 5m OI, and Morpho Blue health-factor cliffs
uv run python src/03_live_liquidation_radar.py

# Run a 5-minute live on-chain shadow test of the High-Fee Top-6 delta-hedged LP vault
uv run python src/04_live_shadow_vault.py --duration-sec 300 --interval-sec 30
```

### 3. Full Historical Replication (Optional · AWS Athena + Binance Vision)
1. Copy `.env.example` to `.env` and fill in your own `ATHENA_RESULTS_BUCKET` and AWS credentials (via `aws configure` — never commit credentials).
2. Run `src/01_tick_realism_audit.py` (streams public Binance Vision daily `aggTrades` zips directly; `$0`).
3. Run `src/02_full_universe_lp_sweep.py` and `src/05_build_hourly_longtail_tensor.py` (serverless AWS Athena CTAS queries cost `~$0.04` each against `aws-public-blockchain` Parquet tables).
4. Run `src/06_hourly_5opp_engine.py` (uses PyTorch CUDA if available, otherwise falls back cleanly to local NumPy/BLAS in `~1s`).

---

## Security & Privacy Notice

This repository contains **zero API keys, zero private keys, zero wallet addresses, zero transaction hashes, and zero private infrastructure endpoints**. All live bot telemetry is published strictly as sanitized aggregate distributions.
