"""Replay the fixed half-order comparison and verify the zero-trade inequality.

python -I -B hedge_controls.py <report root> <new results folder>
Requires Python 3.11+ with NumPy and assertions enabled.
"""
from datetime import date
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
import csv
import gzip
import hashlib
import json
import math
import sys

import numpy as np

if not __debug__:
    raise SystemExit("Use assertions.")

src, target = map(Path, sys.argv[1:])
freeze = json.loads((src / 'controls/freeze.json').read_bytes())
for name, expected in freeze['sha256'].items():
    assert hashlib.sha256((src / name).read_bytes()).hexdigest() == expected, name
assert not target.exists(), 'Use a new output directory.'


def rows(name):
    with (src / name).open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def primary(name):
    return [r for r in rows('accounts/' + name + '.csv')
            if r['rho'] == '1/7' and r['window'] == 'risk']


def close(x, y):
    assert math.isclose(float(x), float(y), rel_tol=1e-10, abs_tol=1e-7), (x, y)


def save_csv(name, data):
    with (target / name).open('x', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)


def save_json(name, data):
    with (target / name).open('x', encoding='utf8', newline='\n') as f:
        f.write(json.dumps(data, indent=2) + '\n')


def tick_count(q):
    ticks = Decimal(q) * 1000
    assert ticks == int(ticks)
    return int(ticks)


def half(ticks):
    return (1 if ticks >= 0 else -1) * (abs(ticks) // 2)


def energies(values):
    # Work in cents. At k/7 move k days' mass to the largest daily sum.
    cents = [Fraction(x) * 100 for x in values[:168]]
    assert len(cents) == 168 and all(x.denominator == 1 for x in cents)
    days = sorted(sum(int(v)**2 for v in cents[i:i+24]) for i in range(0, 168, 24))
    assert days[0] > 0
    return [sum(days[k:]) + k * days[-1] for k in range(7)]


def planning(p, f, q):
    # At 1/7 replace a lowest-score day by a highest-score day.
    def stress(hourly):
        days = hourly.reshape(7, 24).mean(axis=1)
        return float((days.sum() + days.max() - days.min()) / 7)
    b, e = (np.array(p[k][:168], dtype=float) for k in ('b', 'e'))
    a, d = (e + q*b)**2, (-e + q*b)**2
    residual = max(abs(q + float(f[k])/200000) for k in ('P_low', 'P_high'))
    c = (residual*b)**2
    scores = [stress(x) for x in (a, d, c)]
    return dict(A=scores[0], B=scores[1], C=scores[2],
                worst=max(scores), average=stress((a + d + c)/3))


assert [half(t) for t in [-37, -36, -1, 0, 1, 36, 37]] == [-18, -18, 0, 0, 0, 18, 18]
stored = primary('account_weeks')
original = {r['metric']: r for r in primary('account_summary')}
forecasts = {r['date']: r for r in rows('baseline/forecasts.csv')}
raw = gzip.decompress((src / 'data/panels.json.gz').read_bytes())
tape = {r['t'][:10]: r for r in json.loads(raw, parse_float=str)['crypto']['rows']}
assert [r['date'] for r in stored] == sorted(forecasts) and len(stored) == 252

policies = ['equal', 'half', 'group', 'zero']
records, knots, january = [], [], {}
for w in stored:
    dt = w['date']
    p, f = tape[dt], forecasts[dt]
    n = int(w['hours'])
    assert n == p['n'] and p['pre'] == 168 and 55 <= n <= 168
    assert int(p['actual']) == int(f['actual']) and float(p['scale']) == 1/200000
    lo, hi = (Fraction(f[k]) for k in ('P_low', 'P_high'))
    pair = sorted((Fraction(f['last']), Fraction(f['weekly'])))
    assert lo <= pair[0] <= pair[1] <= hi
    B = energies(p['b'])
    if lo < 0 < hi:
        N = max(-lo, hi)
        for k, (b2, e2) in enumerate(zip(B, energies(p['e']))):
            assert N**2 * b2 < 200000**2 * e2
            knots.append(dict(date=dt, k=k, rho=f'{k}/7', BTC_integer=b2,
                              ETH_integer=e2, largest_contracts=float(N),
                              equivalent_contracts=200000*math.sqrt(e2/b2)))
    else:
        assert hi < 0

    b, e = (np.array(p[k][168:168+n], dtype=float) for k in ('b', 'e'))
    assert len(b) == len(e) == n
    c = int(p['actual']) / 200000
    m = tick_count(w['mean_q'])
    orders = (m, half(m), tick_count(w['max_q']), 0)
    record = {'date': dt}
    for rule, ticks in zip(policies, orders):
        q = ticks / 1000
        record[rule + '_q'] = q
        scores = [float(np.mean(x*x)) for x in (e + q*b, -e + q*b, (q+c)*b)]
        values = dict(zip('ABC', scores), worst=max(scores), average=sum(scores)/3)
        for key, value in values.items():
            record[rule + '_' + key] = value
            if rule in ('equal', 'group'):
                close(value, w[('mean_' if rule == 'equal' else 'max_') + key])
        if dt == '2025-01-08':
            january[rule] = planning(p, f, q)
            if rule in ('equal', 'group'):
                for metric in ('average', 'worst'):
                    close(january[rule][metric], w[('mean_' if rule == 'equal' else 'max_') + 'plan_' + metric])
    records.append(record)

assert len(knots) == 42 and len(january) == 4
# Draw blocks from the full calendar first. Then remove the four gaps.
ix = np.array([(date.fromisoformat(t['date'])-date(2022, 1, 5)).days//7 for t in records])
assert ix[-1] == 255 and len(set(ix)) == 252
draws = np.random.default_rng(20261130).integers(0, 253, (10000, 64))
starts = np.zeros((10000, 253), dtype=np.int16)
np.add.at(starts, (np.arange(10000)[:, None], draws), 1)
weights = sum(np.pad(starts, ((0, 0), (a, 3-a))) for a in range(4))[:, ix].astype(float)
weights /= weights.sum(1, keepdims=True)


def col(key):
    return np.array([r[key] for r in records])


by = {}
for rule in policies:
    q = col(rule + '_q')
    by[rule] = dict(mean_abs_q=float(abs(q).mean()), trades=int((q != 0).sum()),
                    **{k: float(col(rule + '_' + k).mean()) for k in ('A', 'B', 'C', 'worst', 'average')})
assert round(by['zero']['worst'], 2) == 824.33
differences = {}
for comparator in ('equal', 'half', 'zero'):
    table = {}
    for metric in ('worst', 'average'):
        d = col('group_' + metric) - col(comparator + '_' + metric)
        ci = np.quantile(weights @ d, [.025, .975])
        s = dict(mean=float(d.mean()), ci95=[float(x) for x in ci],
                 lower=int((d < -1e-8).sum()), ties=int((abs(d) <= 1e-8).sum()),
                 higher=int((d > 1e-8).sum()))
        if comparator == 'equal':
            for num, field in ((d.mean(), 'difference'), (ci[0], 'ci_low'), (ci[1], 'ci_high')):
                close(num, original[metric][field])
            assert all(s[key] == int(original[metric][key]) for key in ('lower', 'ties', 'higher'))
        table[metric] = s
    differences['group_minus_' + comparator] = table
report = dict(methods=by, comparisons=differences, weeks=len(records), client_checks=3*len(records)*4,
              description='Post hoc fixed multiplier, integer ticks rounded toward zero on a tie. No selection of a best multiplier. Four-week paired calendar resampling.')
target.mkdir()
save_csv('weeks.csv', records)
save_csv('knots.csv', knots)
save_json('summary.json', report)
save_json('january.json', january)
print(f'Computed {len(records)} weeks, {len(knots)} zero-order inequalities, and {len(differences)*2} paired intervals.')
