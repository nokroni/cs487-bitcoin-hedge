"""Archive the five public Coinbase responses needed to fill the release-window price histories."""
import argparse
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


HOUR = timedelta(hours=1)
HERE = Path(__file__).resolve().parent
# Bounds are inclusive close times. Each request includes an existing boundary close.
PAGES = [
    ("oct25_eth", "ETH-USD", "2025-10-25T16:00:00Z", "2025-10-25T22:00:00Z"),
    ("jan05_btc", "BTC-USD", "2026-01-01T12:00:00Z", "2026-01-05T20:00:00Z"),
    ("jan05_eth", "ETH-USD", "2026-01-01T12:00:00Z", "2026-01-05T20:00:00Z"),
    ("nov30_btc", "BTC-USD", "2026-11-26T12:00:00Z", "2026-11-30T20:00:00Z"),
    ("nov30_eth", "ETH-USD", "2026-11-26T12:00:00Z", "2026-11-30T20:00:00Z"),
]


def utc(t):
    return t.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00","Z")


def fetch(out, item):
    name, product, first, last = item
    body_path, meta_path = out/(name+".json"), out/(name+".source.json")
    if body_path.exists() and meta_path.exists():
        assert hashlib.sha256(body_path.read_bytes()).hexdigest() == json.loads(meta_path.read_bytes())["sha256"]
        print("Already archived", name)
        return
    if body_path.exists() or meta_path.exists():
        raise RuntimeError(f"Incomplete archive pair for {name}; inspect before re-fetching")
    opens = [datetime.fromisoformat(t)-HOUR for t in (first,last)]
    query = urlencode({"start":utc(opens[0]),"end":utc(opens[1]),"granularity":3600})
    url = f"https://api.exchange.coinbase.com/products/{product}/candles?{query}"
    req = Request(url, headers={"User-Agent":"CS487-historical-price-replay/1.0","Accept":"application/json"})
    for attempt in range(3):
        try:
            with urlopen(req, timeout=20) as response:
                raw=response.read()
                meta={"product":product,"granularity_seconds":3600,"requested_first_close_utc":first,
                      "requested_last_close_utc":last,"request_url":url,"response_url":response.geturl(),
                      "retrieved_utc":utc(datetime.now(timezone.utc)),"status":response.status,
                      "http_date":response.headers.get("Date"),"last_modified":response.headers.get("Last-Modified"),
                      "content_type":response.headers.get("Content-Type"),"bytes":len(raw),
                      "sha256":hashlib.sha256(raw).hexdigest()}
            break
        except (HTTPError,URLError,TimeoutError) as exc:
            if attempt==2 or (isinstance(exc,HTTPError) and exc.code not in (429,500,502,503,504)):
                raise
            time.sleep(1.5*(attempt+1))
    rows=json.loads(raw,parse_float=Decimal)
    assert isinstance(rows,list) and all(len(r)==6 and r[0]%3600==0 and 0<r[1]<=r[4]<=r[2] for r in rows)
    stamps={r[0] for r in rows}
    needed=set(range(int(opens[0].timestamp()),int(opens[1].timestamp())+1,3600))
    assert len(stamps)==len(rows) and needed<=stamps, (name,sorted(needed-stamps))
    meta.update(returned_candles=len(rows),required_candles=len(needed))
    body_path.write_bytes(raw)
    meta_path.write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    print(name, len(rows), meta["sha256"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE/"inputs/coinbase")
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for page in PAGES:
        fetch(args.out,page)
