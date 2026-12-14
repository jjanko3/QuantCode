#!/usr/bin/env python3
"""
FINRA OTC Transparency (ATS) weekly data -> Parquet.

Pulls the same data that backs https://otctransparency.finra.org/otctransparency/AtsDownload
from the FINRA Query API (group "otcMarket"):

  * weeklySummary          - recent weeks (rolling window)
  * weeklySummaryHistoric  - older weeks (rolling multi-year window, limited filtering)

Both datasets are partitioned by (weekStartDate, tierIdentifier). This script lists the
available partitions from each dataset, fetches every (week, tier) partition with paged
POST requests, and writes one Parquet file per partition:

    <out>/weekly/<tier>/<weekStartDate>.parquet

A small state file (<out>/_state.json) records what has been fetched, so runs are
resumable and incremental.

Commands
--------
    backfill     Fetch every available partition not already on disk (resumable).
                 --force re-downloads everything.
    update       Fetch new partitions, re-fetch the most recent N weeks (FINRA revises
                 recent weeks), and optionally --verify older ones by comparing record
                 counts against the API.
    consolidate  Combine all partition files into a single <out>/ats_weekly.parquet.

Authentication
--------------
Set FINRA_CLIENT_ID and FINRA_CLIENT_SECRET (API credentials from the FINRA API Console;
the otcMarket datasets are available with free "Public" credentials). If they are not
set, requests are sent without an Authorization header.

Requires: requests, pandas, pyarrow
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import logging
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
API_BASE = os.environ.get("FINRA_API_BASE", "https://api.finra.org")
TOKEN_URL = os.environ.get(
    "FINRA_TOKEN_URL",
    "https://ews.fip.finra.org/fip/rest/ews/oauth2/access_token?grant_type=client_credentials",
)
GROUP = "otcMarket"
DS_CURRENT = "weeklySummary"
DS_HISTORIC = "weeklySummaryHistoric"
PAGE_SIZE = 5000            # sync max is 5,000 records / 3 MB per response
MAX_OFFSET = 500_000        # API hard limit on offset
TIERS = ("T1", "T2", "OTC")
FIRST_WEEK = dt.date(2014, 5, 26)  # fallback start if the partitions endpoint is unavailable

DATE_COLS = ["summaryStartDate", "weekStartDate", "lastUpdateDate",
             "initialPublishedDate", "lastReportedDate"]
INT_COLS = ["firmCRDNumber", "totalWeeklyTradeCount", "totalWeeklyShareQuantity"]
FLOAT_COLS = ["totalNotionalSum"]

log = logging.getLogger("finra_ats")


# --------------------------------------------------------------------------------------
# HTTP client
# --------------------------------------------------------------------------------------
class FinraClient:
    def __init__(self, client_id: str | None = None, client_secret: str | None = None,
                 max_retries: int = 8, timeout: int = 120):
        self.client_id = client_id or os.environ.get("FINRA_CLIENT_ID")
        self.client_secret = client_secret or os.environ.get("FINRA_CLIENT_SECRET")
        self.max_retries = max_retries
        self.timeout = timeout
        self._token: str | None = None
        self._token_expiry = 0.0
        self._token_lock = threading.Lock()
        self._local = threading.local()
        if not (self.client_id and self.client_secret):
            log.warning("FINRA_CLIENT_ID / FINRA_CLIENT_SECRET not set - sending unauthenticated requests.")

    # one requests.Session per thread
    @property
    def session(self) -> requests.Session:
        s = getattr(self._local, "session", None)
        if s is None:
            s = requests.Session()
            s.headers.update({"Accept": "application/json", "Content-Type": "application/json"})
            self._local.session = s
        return s

    def _auth_header(self) -> dict:
        if not (self.client_id and self.client_secret):
            return {}
        with self._token_lock:
            if self._token is None or time.time() > self._token_expiry - 60:
                basic = base64.b64encode(f"{self.client_id}:{self.client_secret}".encode()).decode()
                r = requests.post(TOKEN_URL, headers={"Authorization": f"Basic {basic}"}, timeout=60)
                r.raise_for_status()
                body = r.json()
                self._token = body["access_token"]
                self._token_expiry = time.time() + int(body.get("expires_in", 1800))
                log.debug("Obtained new access token")
            return {"Authorization": f"Bearer {self._token}"}

    def request(self, method: str, path: str, json_body: dict | None = None) -> requests.Response:
        url = f"{API_BASE}{path}"
        for attempt in range(self.max_retries):
            try:
                r = self.session.request(method, url, json=json_body,
                                         headers=self._auth_header(), timeout=self.timeout)
            except (requests.ConnectionError, requests.Timeout) as e:
                wait = min(2 ** attempt, 60)
                log.warning("%s %s failed (%s); retry in %ss", method, path, e, wait)
                time.sleep(wait)
                continue
            if r.status_code == 401 and self.client_id:
                with self._token_lock:
                    self._token = None       # force refresh
                continue
            if r.status_code == 429 or r.status_code >= 500:
                wait = float(r.headers.get("Retry-After", min(2 ** attempt, 60)))
                log.warning("%s %s -> HTTP %s; retry in %ss", method, path, r.status_code, wait)
                time.sleep(wait)
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"{method} {url} -> HTTP {r.status_code}: {r.text[:500]}")
            return r
        raise RuntimeError(f"{method} {url} failed after {self.max_retries} retries")

    # ---- API helpers ---------------------------------------------------------------
    def partitions(self, dataset: str) -> list[dict]:
        """Return [{'weekStartDate': ..., 'tierIdentifier': ...}, ...] for a dataset."""
        r = self.request("GET", f"/partitions/group/{GROUP}/name/{dataset}")
        body = r.json()
        fields = body["partitionFields"]
        out = []
        for p in body.get("availablePartitions", []):
            vals = p["partitions"]
            out.append(dict(zip(fields, vals)))
        return out

    @staticmethod
    def _partition_body(week: str, tier: str, limit: int, offset: int) -> dict:
        return {
            "limit": limit,
            "offset": offset,
            "compareFilters": [
                {"compareType": "EQUAL", "fieldName": "weekStartDate", "fieldValue": week},
                {"compareType": "EQUAL", "fieldName": "tierIdentifier", "fieldValue": tier},
            ],
        }

    @staticmethod
    def _parse(r: requests.Response) -> list[dict]:
        if r.status_code == 204 or not r.content.strip():
            return []
        data = r.json()
        return data if isinstance(data, list) else data.get("data", [])

    def count(self, dataset: str, week: str, tier: str) -> int | None:
        """Cheap probe: total records in a partition (from the Record-Total header)."""
        r = self.request("POST", f"/data/group/{GROUP}/name/{dataset}",
                         self._partition_body(week, tier, 1, 0))
        total = r.headers.get("Record-Total")
        return int(total) if total is not None else None

    def fetch_partition(self, dataset: str, week: str, tier: str) -> tuple[list[dict], int]:
        """Page through one (week, tier) partition. Returns (rows, api_total)."""
        rows: list[dict] = []
        offset, total = 0, None
        while True:
            r = self.request("POST", f"/data/group/{GROUP}/name/{dataset}",
                             self._partition_body(week, tier, PAGE_SIZE, offset))
            page = self._parse(r)
            if total is None and r.headers.get("Record-Total") is not None:
                total = int(r.headers["Record-Total"])
            rows.extend(page)
            offset += len(page)
            if not page or len(page) < PAGE_SIZE or (total is not None and offset >= total):
                break
            if offset >= MAX_OFFSET:
                raise RuntimeError(f"{dataset} {week} {tier}: exceeded max offset {MAX_OFFSET}; "
                                   "switch this partition to an async request")
        if total is not None and len(rows) != total:
            log.warning("%s %s %s: got %d rows but Record-Total=%d", dataset, week, tier, len(rows), total)
        return rows, (total if total is not None else len(rows))


# --------------------------------------------------------------------------------------
# Storage
# --------------------------------------------------------------------------------------
class Store:
    def __init__(self, out_dir: Path, ats_only: bool):
        self.root = Path(out_dir)
        self.weekly = self.root / "weekly"
        self.weekly.mkdir(parents=True, exist_ok=True)
        self.state_path = self.root / "_state.json"
        self._lock = threading.Lock()
        self.state = self._load_state()
        prev = self.state.get("ats_only")
        if prev is not None and prev != ats_only:
            log.warning("Existing data was written with ats_only=%s but this run uses ats_only=%s. "
                        "Use --force to rebuild consistently.", prev, ats_only)
        self.state["ats_only"] = ats_only
        self.state.setdefault("partitions", {})

    def _load_state(self) -> dict:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text())
        return {}

    def _save_state(self):
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1, sort_keys=True))
        tmp.replace(self.state_path)

    @staticmethod
    def key(week: str, tier: str) -> str:
        return f"{tier}|{week}"

    def path(self, week: str, tier: str) -> Path:
        return self.weekly / tier / f"{week}.parquet"

    def has(self, week: str, tier: str) -> bool:
        return self.key(week, tier) in self.state["partitions"] and self.path(week, tier).exists()

    def info(self, week: str, tier: str) -> dict | None:
        return self.state["partitions"].get(self.key(week, tier))

    def write(self, week: str, tier: str, df: pd.DataFrame, meta: dict):
        p = self.path(week, tier)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".parquet.tmp")
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), tmp, compression="zstd")
        tmp.replace(p)
        with self._lock:
            self.state["partitions"][self.key(week, tier)] = meta
            self.state["last_run"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
            self._save_state()


def to_frame(rows: list[dict], dataset: str) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for c in DATE_COLS:
        if c in df:
            df[c] = pd.to_datetime(df[c], errors="coerce").dt.date
    for c in INT_COLS:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    for c in FLOAT_COLS:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    df["sourceDataset"] = dataset
    df["fetchedAt"] = pd.Timestamp.now(tz="UTC")
    return df


# --------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------
def discover_partitions(client: FinraClient, tiers: set[str], start: dt.date | None,
                        end: dt.date | None) -> dict[tuple[str, str], str]:
    """Map (weekStartDate, tier) -> dataset to pull it from. Current dataset wins over historic."""
    plan: dict[tuple[str, str], str] = {}
    for ds in (DS_HISTORIC, DS_CURRENT):          # current last so it overrides
        try:
            parts = client.partitions(ds)
            log.info("%s: %d partitions available", ds, len(parts))
        except Exception as e:                   # noqa: BLE001
            log.warning("Could not list partitions for %s (%s)", ds, e)
            continue
        for p in parts:
            plan[(p["weekStartDate"], p["tierIdentifier"])] = ds
    if not plan:
        log.warning("Partition listing unavailable; probing every Monday since %s", FIRST_WEEK)
        d = FIRST_WEEK
        today = dt.date.today()
        while d <= today:
            for t in TIERS:
                plan[(d.isoformat(), t)] = "auto"
            d += dt.timedelta(days=7)
    return {
        k: v for k, v in plan.items()
        if k[1] in tiers
        and (start is None or dt.date.fromisoformat(k[0]) >= start)
        and (end is None or dt.date.fromisoformat(k[0]) <= end)
    }


def fetch_one(client: FinraClient, store: Store, week: str, tier: str, dataset: str,
              ats_only: bool) -> tuple[str, str, int]:
    candidates = [dataset] if dataset != "auto" else [DS_CURRENT, DS_HISTORIC]
    rows, total, used = [], 0, candidates[0]
    for ds in candidates:
        rows, total = client.fetch_partition(ds, week, tier)
        used = ds
        if rows:
            break
    raw_n = len(rows)
    if ats_only:
        rows = [r for r in rows if str(r.get("summaryTypeCode", "")).upper().startswith("ATS")]
    df = to_frame(rows, used) if rows else pd.DataFrame()
    max_upd = None
    if not df.empty and "lastUpdateDate" in df:
        max_upd = str(df["lastUpdateDate"].max())
    store.write(week, tier, df, {
        "dataset": used,
        "api_total": total,
        "raw_rows": raw_n,
        "rows": len(df),
        "max_lastUpdateDate": max_upd,
        "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    })
    return week, tier, len(df)


def run_jobs(client, store, jobs, ats_only, workers):
    if not jobs:
        log.info("Nothing to fetch.")
        return
    log.info("Fetching %d partitions with %d workers", len(jobs), workers)
    done = failed = rows = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch_one, client, store, w, t, ds, ats_only): (w, t) for (w, t), ds in jobs}
        for f in as_completed(futs):
            w, t = futs[f]
            try:
                _, _, n = f.result()
                done += 1
                rows += n
                log.info("[%d/%d] %s %s: %d rows", done + failed, len(jobs), t, w, n)
            except Exception as e:               # noqa: BLE001
                failed += 1
                log.error("[%d/%d] %s %s FAILED: %s", done + failed, len(jobs), t, w, e)
    log.info("Done: %d partitions OK (%d rows), %d failed%s", done, rows, failed,
             " - re-run to retry failures" if failed else "")


def cmd_backfill(args, client, store):
    plan = discover_partitions(client, set(args.tiers), args.start, args.end)
    jobs = sorted(((k, ds) for k, ds in plan.items() if args.force or not store.has(*k)), reverse=True)
    log.info("%d partitions available, %d to fetch", len(plan), len(jobs))
    run_jobs(client, store, jobs, store.state["ats_only"], args.workers)


def cmd_update(args, client, store):
    plan = discover_partitions(client, set(args.tiers), args.start, args.end)
    cutoff = dt.date.today() - dt.timedelta(weeks=args.refresh_weeks)
    jobs = {}
    for (w, t), ds in plan.items():
        if not store.has(w, t):
            jobs[(w, t)] = ds                               # new
        elif dt.date.fromisoformat(w) >= cutoff:
            jobs[(w, t)] = ds                               # recent: may be revised
    if args.verify:
        to_check = [(k, ds) for k, ds in plan.items() if k not in jobs and ds != "auto"]
        log.info("Verifying %d stored partitions against API record counts", len(to_check))

        def check(item):
            (w, t), ds = item
            info = store.info(w, t) or {}
            n = client.count(ds, w, t)
            return item, (n is not None and n != info.get("api_total"))

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for (k, ds), changed in ex.map(check, to_check):
                if changed:
                    log.info("Count changed for %s %s; will re-fetch", k[1], k[0])
                    jobs[k] = ds
    log.info("Update: %d partitions to fetch (new + last %d weeks%s)", len(jobs), args.refresh_weeks,
             " + changed" if args.verify else "")
    run_jobs(client, store, sorted(jobs.items(), reverse=True), store.state["ats_only"], args.workers)


def cmd_consolidate(args, store):
    files = sorted(store.weekly.glob("*/*.parquet"))
    if not files:
        log.error("No partition files found under %s", store.weekly)
        return
    tables = [pq.read_table(f) for f in files]
    tables = [t for t in tables if t.num_rows]
    combined = pa.concat_tables(tables, promote_options="default")
    out = store.root / "ats_weekly.parquet"
    pq.write_table(combined, out, compression="zstd")
    log.info("Wrote %s (%d rows from %d files)", out, combined.num_rows, len(tables))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["backfill", "update", "consolidate"])
    ap.add_argument("--out", default="finra_ats_data", type=Path, help="output directory")
    ap.add_argument("--tiers", nargs="+", default=list(TIERS), choices=TIERS)
    ap.add_argument("--start", type=dt.date.fromisoformat, help="earliest weekStartDate (YYYY-MM-DD)")
    ap.add_argument("--end", type=dt.date.fromisoformat, help="latest weekStartDate (YYYY-MM-DD)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--include-non-ats", action="store_true",
                    help="also keep OTC (non-ATS) summary rows; default keeps ATS rows only")
    ap.add_argument("--force", action="store_true", help="backfill: re-download partitions already on disk")
    ap.add_argument("--refresh-weeks", type=int, default=8,
                    help="update: always re-fetch partitions from the last N weeks (default 8)")
    ap.add_argument("--verify", action="store_true",
                    help="update: probe older partitions' record counts and re-fetch any that changed")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    store = Store(args.out, ats_only=not args.include_non_ats)
    if args.command == "consolidate":
        cmd_consolidate(args, store)
        return
    client = FinraClient()
    if args.command == "backfill":
        cmd_backfill(args, client, store)
    else:
        cmd_update(args, client, store)


if __name__ == "__main__":
    sys.exit(main())
