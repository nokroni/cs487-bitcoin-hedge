"""Retrospective mathematical check for report v21. Standard library, Python 3.11+.
Read the two calibrated intervals and the archived hourly changes. Find every
stress radius where a coverage disagreement coincides with a trade disagreement.
Use exact rational arithmetic for all comparisons, including the tie rule.
"""
import csv
import gzip
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KNOTS = [F(j, 7) for j in range(7)]
GRID = ("0", "1/14", "1/7", "2/7", "3/7", "6/7")
PROBES = {"2024-01-10": (F(1, 28), 0), "2024-10-16": (F(47, 100), 30)}


def read(name):
    with (ROOT / "baseline" / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def at_knots(values):
    # Multiply all risks by the same constant. Prices are in cents, orders
    # in millibitcoin. Drop the 24-hour and 7-day divisors throughout.
    days = sorted(sum(x*x for x in values[j:j+24]) for j in range(0, 168, 24))
    out = [sum(days)]
    for y in days[:-1]:
        out.append(out[-1] + days[-1] - y)
    return out


def value(v, rho):
    i = min(5, int(7 * rho))
    return v[i] + (7*rho - i) * (v[i+1] - v[i])


def currency(xs):
    assert len(xs) >= 168 and all((F(y)*100).denominator == 1 for y in xs[:168])
    return [int(F(y)*100) for y in xs[:168]]


def check(row, data, archived, plots):
    t = row["date"]
    assert data["pre"] == 168
    b, e = (currency(data[k]) for k in ("b", "e"))
    intervals = [tuple(F(row[k+"_"+side]) for side in ("low", "high")) for k in "LP"]
    assert all(lo <= hi < 0 for lo, hi in intervals)
    hits = [lo <= int(row["actual"]) <= hi for lo, hi in intervals]
    assert hits[0] != hits[1]
    far = [-lo for lo, hi in intervals]
    # One order tick corresponds to 200 contracts. Beyond this data-dependent
    # search range both C endpoint risks increase and H cannot fall.
    n = math.ceil(max(far) / 200)
    btc = at_knots(b)
    eth = {j: [at_knots([j*u + s*1000*v for u, v in zip(b, e)]) for s in (-1, 1)]
           for j in range(-n, n+1)}
    # The tick test is strict. Find roots separately for A and B rather
    # than linearly interpolating their maximum across a change of client.
    cuts = set(KNOTS)
    for N in far:
        for j in range(math.ceil(N/200)):
            for client in eth[j+1]:
                m = [(N/200-j)**2 * u - v for u, v in zip(btc, client)]
                for i, (left, right) in enumerate(zip(m, m[1:])):
                    if left*right < 0:
                        cuts.add((i + left/(left-right))/7)
    cuts = sorted(cuts)
    mids = [(x+y)/2 for x, y in zip(cuts, cuts[1:])]
    test = set(cuts + mids + [F(g) for g in GRID])
    if t in PROBES:
        test.add(PROBES[t][0])
    orders = {}
    examples = {}
    for r in sorted(test):
        B = value(btc, r)
        H = {j: max(value(v, r) for v in clients) for j, clients in eth.items()}
        assert B > 0 and all(H[j] == H[-j] and H[j+1] > H[j] for j in range(n))
        pair = []
        for N, iv in zip(far, intervals):
            # Directly minimize the two-sided objective at *both* endpoints.
            def score(j):
                return max(H[j], max((j+y/200)**2 * B for y in iv))
            q = min(eth, key=lambda j: (score(j), abs(j), j))
            # Independently count the tick thresholds exceeded at the far end.
            tick = sum((N/200-j)**2 * B > H[j+1] for j in range(math.ceil(N/200)))
            assert q == tick, (t, r, q, tick)
            pair.append(q)
        orders[r] = tuple(pair)
        if str(r) in GRID:
            assert orders[r] == archived[t, str(r)] and pair[0] == pair[1]
        if t in PROBES and r in (F(1, 7), PROBES[t][0]):
            j = PROBES[t][1]
            examples[str(r)] = dict(next_buy_ticks=j+1,
                cutoff_contracts=200*(j + math.sqrt(H[j+1]/B)), LP_ticks=pair)
    # Treat every boundary as its own atom. Merge only if the same orders
    # persist across a shared boundary, so an isolated tie cannot disappear.
    pieces = []
    for i, a in enumerate(cuts):
        pieces.append((a, a, True, True, orders[a]))
        if i < len(mids):
            pieces.append((a, cuts[i+1], False, False, orders[mids[i]]))
    combined = []
    for a, b1, incl, incl_b, qs in pieces:
        if combined and combined[-1][-1] == qs:
            a, _, incl, _, _ = combined.pop()
        combined.append((a, b1, incl, incl_b, qs))
    bands = []
    for a, b1, incl, incl_b, qs in combined:
        if qs[0] != qs[1]:
            bands.append(dict(low=str(a), high=str(b1), low_closed=incl, high_closed=incl_b,
                rounded=("[" if incl else "(") + f"{float(a):.6f}, {float(b1):.6f}" +
                        ("]" if incl_b else ")"), LP_ticks=qs))
    if t in PROBES:
        # Draw the actual cutoff from the hourly data. The y-axis labels give
        # the two constant far endpoints. Plot the precise roots as markers.
        i = list(PROBES).index(t)
        j = PROBES[t][1]
        r0, r1, y0, y1 = [(F(0), F(1, 14), 11240, 11595),
                          (F(44, 100), F(51, 100), 20310, 20435)][i]
        def xcoord(r):
            return float((r-r0)/(r1-r0))*5.35
        def ycoord(y):
            return (float(y)-y0)/(y1-y0)*2.55
        points = []
        for u in range(101):
            r = r0+(r1-r0)*u/100
            cutoff = 200*(j+math.sqrt(max(value(z, r) for z in eth[j+1])/value(btc, r)))
            points.append(f"({xcoord(r):.5f},{ycoord(cutoff):.5f})")
        name = ["Jan", "Oct"][i]
        def macro(key, val):
            plots.append(r"\def\plot"+name+key+"{"+val+"}")
        macro("Curve", " ".join(points))
        for tag, N in zip("LP", far):
            macro(tag, f"{ycoord(N):.5f}")
        for tag, key in (("Left","low"),("Right","high")):
            macro(tag, f"{xcoord(F(bands[0][key])):.5f}")
    return dict(date=t, truth_short=-int(row["actual"]), covered_by="LP"[hits.index(True)],
                far_LP_contracts=[str(v) for v in far], signed_checks=2*len(test),
                primary_ticks=orders[F(1, 7)], examples=examples, overlap=bands)


def main():
    rows = read("forecasts.csv")
    assert len(rows) == len(set(r["date"] for r in rows)) == 252
    dates = [r for r in rows if r["L_hit"] != r["P_hit"]]
    assert len(dates) == 5
    saved = {(r["date"], r["rho"]): tuple(F(r[k+"_q"])*1000 for k in "LP")
             for r in read("weekly.csv") if r["design"] == "one_eth"}
    assert len(saved) == 252*6
    changed = sum(a != b for (t, rho), (a, b) in saved.items() if rho == "1/7")
    assert changed == 28
    inputs = ["data/panels.json.gz", "baseline/forecasts.csv", "baseline/weekly.csv"]
    panels = json.loads(gzip.decompress((ROOT / inputs[0]).read_bytes()), parse_float=str)
    prices = {p["t"][:10]: p for p in panels["crypto"]["rows"]}
    plots = []
    tests = [check(row, prices[row["date"]], saved, plots) for row in dates]
    bands = sorted((F(b["low"]), F(b["high"])) for item in tests for b in item["overlap"])
    assert len(bands) == 2 and bands[0][1] < bands[1][0]
    out = dict(type="Post hoc sensitivity of a matched comparison, no new weeks or refitting",
               parent="cs487_calibrated_last_20261211_01", grid=GRID, dates=len(rows),
               primary_switches=changed, coverage_disagreements=len(dates),
               signed_checks=sum(x["signed_checks"] for x in tests),
               illustrative_zero_probability=math.comb(252-changed, len(dates))/math.comb(252, len(dates)),
               input_sha256={k: hashlib.sha256((ROOT / k).read_bytes()).hexdigest() for k in inputs},
               analysis=tests)
    (ROOT/"generated/stress_overlap.json").write_text(json.dumps(out, indent=2)+"\n",
                                                      encoding="utf-8", newline="\n")
    (ROOT/"generated/cutoff_curves.tex").write_text("\n".join(plots)+"\n", encoding="utf-8", newline="\n")
    for item in tests:
        print(item["date"], item["overlap"], item["examples"])
    print(out["signed_checks"], "exact signed-order checks, including ties.")


if __name__ == "__main__":
    main()
