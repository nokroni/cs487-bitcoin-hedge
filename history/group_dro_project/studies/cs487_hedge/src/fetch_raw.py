"""Download the raw snapshots for a cs487_hedge data run.

Every response is saved as received, with its URL, UTC retrieval time and
SHA-256 in a per-source fetch log. Nothing is overwritten: each source folder
must not exist when its download starts.

Usage:
    python -I -B fetch_raw.py --data-dir <dir> --run-id cs487_data_YYYYMMDD_NN all
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
import time
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script folder
import common as C  # noqa: E402

CFTC_URL = "https://publicreporting.cftc.gov/resource/gpe5-46if.json"
CFTC_MARKET = "133741"
LAST_REPORT_DATE = "2025-12-31"
SCHEDULE_PAGE = "https://www.cftc.gov/MarketReports/CommitmentsofTraders/ReleaseSchedule/index.htm"
WAYBACK = "https://web.archive.org/web/{ts}id_/{url}"
FIXED_PAGES = {
    "notices_20260417202949": (
        "20260417202949",
        "https://www.cftc.gov/MarketReports/CommitmentsofTraders/HistoricalSpecialAnnouncements/index.htm",
    ),
    "pr9147_20260417205843": ("20260417205843", "https://www.cftc.gov/PressRoom/PressReleases/9147-25"),
}
CDX_URL = (
    "https://web.archive.org/cdx/search/cdx?url=cftc.gov/MarketReports/CommitmentsofTraders/ReleaseSchedule/index.htm"
    "&output=json&from=2019&to=2026&filter=statuscode:200&fl=timestamp,digest,length"
)
COINBASE_URL = "https://api.exchange.coinbase.com/products/{product}/candles"
COINBASE_PRODUCTS = ("BTC-USD", "ETH-USD")
FIRST_CANDLE = dt.datetime(2019, 12, 25, 0, tzinfo=dt.timezone.utc)
LAST_CANDLE = dt.datetime(2026, 1, 1, 11, tzinfo=dt.timezone.utc)  # closes at 12:00 UTC
BINANCE_URL = "https://data.binance.vision/data/spot/monthly/klines/{symbol}/1h/{symbol}-1h-{ym}.zip"
BINANCE_SYMBOLS = ("BTCUSDT", "ETHUSDT")
BINANCE_MONTHS = ((2019, 12), (2026, 1))


def save(folder: Path, name: str, url: str, **get_kwargs) -> bytes:
    status, headers, body = C.http_get(url, **get_kwargs)
    C.write_new_bytes(folder / name, body)
    C.append_jsonl(
        folder / "fetch_log.jsonl",
        {
            "url": url,
            "saved_as": name,
            "retrieved_utc": C.utc_now(),
            "http_status": status,
            "bytes": len(body),
            "sha256": C.sha256_bytes(body),
            "content_type": headers.get("Content-Type"),
            "content_encoding": headers.get("Content-Encoding"),
        },
    )
    return body


def new_folder(raw: Path, name: str) -> Path:
    folder = raw / name
    folder.mkdir(parents=True, exist_ok=False)  # refuses to reuse an earlier download
    return folder


def fetch_cftc(raw: Path) -> None:
    folder = new_folder(raw, "cftc")
    query = {
        "cftc_contract_market_code": CFTC_MARKET,
        "$where": f"report_date_as_yyyy_mm_dd <= '{LAST_REPORT_DATE}T00:00:00.000'",
        "$order": "report_date_as_yyyy_mm_dd",
        "$limit": "5000",
    }
    body = save(folder, "tff_futures_only_133741.json", CFTC_URL + "?" + urllib.parse.urlencode(query))
    rows = json.loads(body)
    dates = [r["report_date_as_yyyy_mm_dd"][:10] for r in rows]
    assert rows and len(set(dates)) == len(dates), "duplicate or missing report dates"
    assert dates == sorted(dates) and dates[-1] <= LAST_REPORT_DATE
    assert {r["cftc_contract_market_code"] for r in rows} == {CFTC_MARKET}
    assert {r["futonly_or_combined"] for r in rows} == {"FutOnly"}
    assert all("lev_money_positions_long" in r and "lev_money_positions_short" in r for r in rows)
    print(f"cftc: {len(rows)} reports, {dates[0]} to {dates[-1]}")


def fetch_cftc_times(raw: Path) -> None:
    """Row creation and update times in the CFTC API: when each report entered the public dataset."""
    folder = new_folder(raw, "cftc_row_times")
    query = {
        "cftc_contract_market_code": CFTC_MARKET,
        "$select": "report_date_as_yyyy_mm_dd,:id,:created_at,:updated_at",
        "$where": f"report_date_as_yyyy_mm_dd <= '{LAST_REPORT_DATE}T00:00:00.000'",
        "$order": "report_date_as_yyyy_mm_dd",
        "$limit": "5000",
    }
    body = save(folder, "tff_133741_row_times.json", CFTC_URL + "?" + urllib.parse.urlencode(query))
    rows = json.loads(body)
    assert rows and all(r[":created_at"].endswith("Z") and r[":updated_at"].endswith("Z") for r in rows)
    print(f"cftc_times: {len(rows)} rows")


def fetch_pages(raw: Path) -> None:
    folder = new_folder(raw, "cftc_pages")
    for name, (ts, url) in FIXED_PAGES.items():
        body = save(folder, name + ".html", WAYBACK.format(ts=ts, url=url), timeout=120)
        print(f"pages: {name} {len(body)} bytes")
        time.sleep(1.0)
    listing = json.loads(save(folder, "cdx_release_schedule.json", CDX_URL, timeout=180))[1:]
    by_year: dict[str, list[str]] = {}
    for ts, _digest, _length in listing:
        by_year.setdefault(ts[:4], []).append(ts)
    picks = sorted({v for stamps in by_year.values() for v in (min(stamps), max(stamps))})
    for ts in picks:
        body = save(folder, f"schedule_{ts}.html", WAYBACK.format(ts=ts, url=SCHEDULE_PAGE), timeout=120)
        print(f"pages: schedule capture {ts} {len(body)} bytes")
        time.sleep(1.0)
    print(f"pages: {len(picks)} schedule captures across years {sorted(by_year)}")


def iso(value: dt.datetime) -> str:
    return value.strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch_coinbase(raw: Path, limit: int | None) -> None:
    step = dt.timedelta(hours=300)
    for product in COINBASE_PRODUCTS:
        folder = new_folder(raw / "coinbase", product)
        start, pages, candles = FIRST_CANDLE, 0, 0
        while start <= LAST_CANDLE and (limit is None or pages < limit):
            end = min(start + step - dt.timedelta(hours=1), LAST_CANDLE)
            query = urllib.parse.urlencode({"start": iso(start), "end": iso(end), "granularity": "3600"})
            body = save(folder, start.strftime("%Y%m%dT%H") + ".json", COINBASE_URL.format(product=product) + "?" + query)
            rows = json.loads(body)
            assert isinstance(rows, list), f"unexpected response for {product} {iso(start)}"
            stamps = [r[0] for r in rows]
            assert all(len(r) == 6 and r[0] % 3600 == 0 for r in rows)
            assert len(set(stamps)) == len(stamps)
            assert all(start.timestamp() <= s <= end.timestamp() for s in stamps), "candle outside the requested window"
            pages, candles = pages + 1, candles + len(rows)
            start += step
            time.sleep(0.25)
        print(f"coinbase: {product} {pages} pages, {candles} candles")


def months(first: tuple[int, int], last: tuple[int, int]):
    year, month = first
    while (year, month) <= last:
        yield f"{year:04d}-{month:02d}"
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)


def fetch_binance(raw: Path, limit: int | None) -> None:
    for symbol in BINANCE_SYMBOLS:
        folder = new_folder(raw / "binance", symbol)
        count = 0
        for ym in months(*BINANCE_MONTHS):
            if limit is not None and count >= limit:
                break
            url = BINANCE_URL.format(symbol=symbol, ym=ym)
            name = url.rsplit("/", 1)[1]
            archive = save(folder, name, url)
            published = save(folder, name + ".CHECKSUM", url + ".CHECKSUM").decode("ascii").split()[0]
            assert C.sha256_bytes(archive) == published, f"checksum mismatch for {name}"
            count += 1
            time.sleep(0.1)
        print(f"binance: {symbol} {count} monthly files, checksums match")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--limit", type=int, default=None, help="testing only: cap pages or months per source")
    ap.add_argument("what", choices=["cftc", "cftc_times", "pages", "coinbase", "binance", "all"])
    args = ap.parse_args()

    official = re.fullmatch(r"cs487_data_(\d{8})_\d{2}", args.run_id)
    raw = args.data_dir / "raw"
    log = args.data_dir / "RUN_LOG.jsonl"
    if official:
        assert args.limit is None, "an official run downloads everything"
        if log.exists():  # a further step of a run that already started
            first = json.loads(log.read_text(encoding="utf-8").splitlines()[0])
            assert first["run_id"] == args.run_id, "this folder belongs to another run"
        else:  # a new run carries its own UTC start date
            today = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")
            assert official.group(1) == today, f"run ID date {official.group(1)} is not today's UTC date {today}"
    todo = ["cftc", "cftc_times", "pages", "coinbase", "binance"] if args.what == "all" else [args.what]
    for step in todo:
        C.append_jsonl(log, {"run_id": args.run_id, "utc": C.utc_now(), "step": "fetch_" + step, "state": "running"})
        try:
            if step == "cftc":
                fetch_cftc(raw)
            elif step == "cftc_times":
                fetch_cftc_times(raw)
            elif step == "pages":
                fetch_pages(raw)
            elif step == "coinbase":
                fetch_coinbase(raw, args.limit)
            else:
                fetch_binance(raw, args.limit)
        except BaseException as exc:
            C.append_jsonl(log, {"run_id": args.run_id, "utc": C.utc_now(), "step": "fetch_" + step, "state": "failed", "error": repr(exc)})
            raise
        C.append_jsonl(log, {"run_id": args.run_id, "utc": C.utc_now(), "step": "fetch_" + step, "state": "completed"})


if __name__ == "__main__":
    main()
