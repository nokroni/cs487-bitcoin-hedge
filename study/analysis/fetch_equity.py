"""Archive the inputs for the equity illustration. Analysis uses the pinned local responses."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent / "inputs"


def fetch(pair):
    name, url = pair
    data = ROOT / (name + ".json")
    meta = ROOT / (name + ".source.json")
    if data.exists() and meta.exists():
        assert sha256(data.read_bytes()).hexdigest() == json.loads(meta.read_bytes())["sha256"]
        return name, data.stat().st_size
    with urlopen(Request(url, headers={"User-Agent":"Mozilla/5.0"}), timeout=28) as response:
        payload = response.read()
        info = dict(request=url, response=response.url, status=response.status,
                    server_date=response.headers.get("Date"), retrieved_utc=datetime.now(timezone.utc).isoformat(),
                    sha256=sha256(payload).hexdigest(), bytes=len(payload))
    parsed = json.loads(payload)
    if name == "emini":
        assert len(parsed)>300 and all(r["cftc_contract_market_code"]=="13874A" for r in parsed)
    else:
        assert len(parsed["chart"]["result"][0]["timestamp"])>1400
    data.write_bytes(payload)
    meta.write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
    return name, len(payload)


if __name__=="__main__":
    ROOT.mkdir(exist_ok=True)
    query={"cftc_contract_market_code":"13874A",
           "$select":"report_date_as_yyyy_mm_dd,cftc_contract_market_code,market_and_exchange_names,futonly_or_combined,lev_money_positions_long,lev_money_positions_short,:created_at,:updated_at",
           "$where":"report_date_as_yyyy_mm_dd between '2019-10-01T00:00:00.000' and '2026-11-25T00:00:00.000'",
           "$order":"report_date_as_yyyy_mm_dd","$limit":1000}
    urls={"emini":"https://publicreporting.cftc.gov/resource/gpe5-46if.json?"+urlencode(query)}
    for name,symbol in (("SPY","SPY"),("QQQ","QQQ"),("SPX","%5EGSPC")):
        urls[name]=f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval=1d&range=10y"
    with ThreadPoolExecutor(4) as pool:
        for received in pool.map(fetch,urls.items()):
            print(received)
