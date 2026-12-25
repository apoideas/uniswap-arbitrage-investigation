"""Cost-guarded AWS Athena execution helper (environment-configured; zero hardcoded keys or buckets)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import boto3
from botocore.config import Config

ATHENA_USD_PER_TIB = 5.0
TIB_BYTES = float(1024**4)
GIB_BYTES = float(1024**3)

DEFAULT_REGION = os.environ.get("AWS_REGION", "us-east-2")
DEFAULT_WORKGROUP = os.environ.get("ATHENA_WORKGROUP", "primary")
DEFAULT_DATABASE = os.environ.get("ATHENA_DATABASE", "uniswap_arb")
RESULTS_BUCKET = os.environ.get("ATHENA_RESULTS_BUCKET", "your-athena-results-bucket")
ARB_S3_PREFIX = os.environ.get("ATHENA_S3_PREFIX", "uniswap_investigation")

MAX_SINGLE_QUERY_GIB = float(os.environ.get("ATHENA_MAX_SINGLE_GIB", "450.0"))
MAX_CUMULATIVE_USD = float(os.environ.get("ATHENA_MAX_CUMULATIVE_USD", "25.0"))

RAW_TABLE_PATTERNS = (
    "eth_logs", "eth_blocks", "eth_transactions",
    "arb_logs", "arb_blocks", "arb_transactions", "arb_receipts",
    "base_logs", "base_blocks", "base_transactions", "base_receipts",
)
DATE_PREDICATE_RE = re.compile(r"\bdate\s*(?:=|>|<|>=|<=|between|in)\s*'", re.IGNORECASE)
CAST_DATE_RE = re.compile(r"cast\s*\(\s*date\b", re.IGNORECASE)


class BudgetExceededError(RuntimeError):
    """Raised when cumulative Athena spend reaches MAX_CUMULATIVE_USD."""


class UnsafeQueryError(ValueError):
    """Raised when a query against raw blockchain tables omits a partition predicate."""


@dataclass(frozen=True)
class QueryRecord:
    timestamp_utc: str
    label: str
    query_id: str
    state: str
    bytes_scanned: int
    gib_scanned: float
    usd_cost: float
    cumulative_usd: float
    elapsed_sec: float
    sql_sha256: str
    sql_preview: str


class AthenaRunner:
    def __init__(
        self,
        ledger_path: Path | None = None,
        *,
        region: str = DEFAULT_REGION,
        workgroup: str = DEFAULT_WORKGROUP,
        database: str = DEFAULT_DATABASE,
        max_cumulative_usd: float = MAX_CUMULATIVE_USD,
        max_single_query_gib: float = MAX_SINGLE_QUERY_GIB,
    ) -> None:
        root = Path(__file__).resolve().parents[1]
        self.ledger_path = ledger_path or (root / "data" / "athena_ledger.jsonl")
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.region = region
        self.workgroup = workgroup
        self.database = database
        self.max_cumulative_usd = max_cumulative_usd
        self.max_single_query_gib = max_single_query_gib
        self._athena = boto3.client("athena", region_name=region)
        self._s3 = boto3.client("s3", region_name=region, config=Config(max_pool_connections=16))

    def cumulative_spend(self) -> tuple[int, float]:
        if not self.ledger_path.exists():
            return 0, 0.0
        total_bytes = 0
        with self.ledger_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    total_bytes += int(json.loads(line).get("bytes_scanned", 0))
        return total_bytes, (total_bytes / TIB_BYTES) * ATHENA_USD_PER_TIB

    @staticmethod
    def validate_sql(sql: str) -> None:
        stripped = sql.strip().upper()
        if stripped.startswith(("CREATE EXTERNAL TABLE", "CREATE DATABASE", "DROP TABLE", "DROP VIEW", "SHOW", "DESCRIBE")):
            return
        lower = sql.lower()
        if any(tbl in lower for tbl in RAW_TABLE_PATTERNS):
            if CAST_DATE_RE.search(sql):
                raise UnsafeQueryError("Compare ISO YYYY-MM-DD partition strings directly; do not CAST(date ...).")
            if not DATE_PREDICATE_RE.search(sql):
                raise UnsafeQueryError("Query touches raw blockchain tables without an explicit `date` partition filter.")

    def execute(self, sql: str, *, label: str = "query", database: str | None = None, poll_sec: float = 1.5) -> dict[str, Any]:
        self.validate_sql(sql)
        _, spent_usd = self.cumulative_spend()
        if spent_usd >= self.max_cumulative_usd:
            raise BudgetExceededError(f"Athena budget cap reached (${spent_usd:.2f} >= ${self.max_cumulative_usd:.2f})")
        db = database or self.database
        t0 = time.monotonic()
        start_kwargs: dict[str, Any] = {"QueryString": sql, "WorkGroup": self.workgroup}
        if db:
            start_kwargs["QueryExecutionContext"] = {"Database": db}
        qid = self._athena.start_query_execution(**start_kwargs)["QueryExecutionId"]
        while True:
            ex = self._athena.get_query_execution(QueryExecutionId=qid)["QueryExecution"]
            state = ex["Status"]["State"]
            scanned = int(ex.get("Statistics", {}).get("DataScannedInBytes", 0) or 0)
            if scanned / GIB_BYTES > self.max_single_query_gib and state in {"QUEUED", "RUNNING"}:
                self._athena.stop_query_execution(QueryExecutionId=qid)
                state = "CANCELLED_BY_GUARDRAIL"
                break
            if state in {"SUCCEEDED", "FAILED", "CANCELLED"}:
                break
            time.sleep(poll_sec)
        elapsed = time.monotonic() - t0
        gib = scanned / GIB_BYTES
        cost = (scanned / TIB_BYTES) * ATHENA_USD_PER_TIB
        _, prev_usd = self.cumulative_spend()
        rec = QueryRecord(
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            label=label,
            query_id=qid,
            state=state,
            bytes_scanned=scanned,
            gib_scanned=round(gib, 4),
            usd_cost=round(cost, 5),
            cumulative_usd=round(prev_usd + cost, 5),
            elapsed_sec=round(elapsed, 2),
            sql_sha256=hashlib.sha256(sql.encode("utf-8")).hexdigest()[:16],
            sql_preview=" ".join(sql.split())[:200],
        )
        with self.ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(rec)) + "\n")
        if state != "SUCCEEDED":
            raise RuntimeError(f"Athena {state} [{label} / {qid}]: {ex['Status'].get('StateChangeReason', state)}")
        return {"query_id": qid, "bytes_scanned": scanned, "gib_scanned": gib, "usd_cost": cost, "elapsed_sec": elapsed}
