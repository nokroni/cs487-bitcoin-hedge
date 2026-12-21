"""Check the v23 replay via integer price moments, explicit weights and calendar sums.

python -I -B check_hedge_controls.py <report root> <results folder>
"""
from datetime import date, datetime
from decimal import Decimal
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
import csv
import gzip
import hashlib
import json
import math
import sys

import numpy as np

if not __debug__:
    raise SystemExit('Use assertions.')

root, out = map(Path, sys.argv[1:])


def load(f):
    return json.loads(f.read_bytes())


def rows(f):
    with f.open(encoding='utf8', newline='') as handle:
        return list(csv.DictReader(handle))


def equal(x, y):
    assert math.isclose(float(x), float(y), abs_tol=1e-7, rel_tol=1e-10), (x, y)


def moments(b, e):
    # All moves in whole cents.
    return sum(x*x for x in b), sum(y*y for y in e), sum(x*y for x, y in zip(b, e))


def daily(x):
    return [sum(x[i:i+24]) for i in range(0, 168, 24)]


def weights(k):
    for j in range(7):
        for omitted in combinations([i for i in range(7) if i != j], k):
            yield tuple(1+k if i == j else 0 if i in omitted else 1 for i in range(7))


vertices = [list(weights(k)) for k in range(7)]


def adverse(x, k):
    return max(sum(wj * zj for wj, zj in zip(w, x)) for w in vertices[k])


def daily_risk(b, e, q, lo, hi):
    # Enumerate the two endpoints and each of the 42 day-weight transfers.
    a, h = [daily([(q*x + sign*y)**2 for x, y in zip(b, e)]) for sign in (1, -1)]
    btc = daily([x*x for x in b])
    answers = []
    for f in (lo, hi):
        c = [t * (q + f/200000)**2 for t in btc]
        avg = [(x+y+z)/3 for x, y, z in zip(a, h, c)]
        answers.append([adverse(vec, 1)/(168*10000) for vec in (a, h, c, avg)])
    aa, bb, cc, av = (max(pair) for pair in zip(*answers))
    return dict(A=aa, B=bb, C=cc, average=av, worst=max(aa, bb, cc))


def realized(m, n, ticks, actual):
    b, e, k = m
    q = F(ticks, 1000)
    d = n * 10000
    a = (e + b*q*q + 2*q*k)/d
    h = (e + b*q*q - 2*q*k)/d
    c = b * (q + F(actual, 200000))**2 / d
    return dict(A=a, B=h, C=c, worst=max(a, h, c), average=(a+h+c)/3)


for name, prior in load(root/'controls/freeze.json')['sha256'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest() == prior, name

tape = {p['t'][:10]: p for p in json.loads(gzip.decompress((root/'data/panels.json.gz').read_bytes()),
                                           parse_float=Decimal)['crypto']['rows']}
forecasts = {f['date']: f for f in rows(root/'baseline/forecasts.csv')}
archived = {r['date']: r for r in rows(root/'accounts/account_weeks.csv')
            if r['rho'] == '1/7' and r['window'] == 'risk'}
records = rows(out/'weeks.csv')
assert [r['date'] for r in records] == sorted(forecasts) == sorted(archived)
assert len(records) == 252
report, january = load(out/'summary.json'), load(out/'january.json')
knots = {(r['date'], int(r['k'])): r for r in rows(out/'knots.csv')}
assert len(knots) == len(rows(out/'knots.csv')) == 42
methods = ('equal', 'group', 'half', 'zero')
crossing, narrow_crossing = set(), set()
ticks_checked = 0
for row in records:
    dt = row['date']
    w, f, t = archived[dt], forecasts[dt], tape[dt]
    n = min(168, (datetime.fromisoformat(t['release']) - datetime.fromisoformat(t['t'])).total_seconds()//3600)
    assert n == t['n'] == int(w['hours'])
    n = int(n)
    assert t['t'] == f['issue'] and int(t['actual']) == int(f['actual'])
    cents = [[p*100 for p in t[key][:168+n]] for key in ('b', 'e')]
    assert all(len(v) == 168+n and all(y == int(y) for y in v) for v in cents)
    b, e = [list(map(int, amounts)) for amounts in cents]
    b2, e2 = [daily([x*x for x in v[:168]]) for v in (b, e)]
    assert min(b2) > 0
    lo, hi = F(f['P_low']), F(f['P_high'])
    small = sorted([F(f['last']), F(f['weekly'])])
    assert lo <= small[0] <= small[1] <= hi
    if small[0] < 0 < small[1]:
        narrow_crossing.add(dt)
    if lo < 0 < hi:
        crossing.add(dt)
        N = max(abs(lo), abs(hi))
        for k in range(7):
            z = knots[dt, k]
            B, E = adverse(b2, k), adverse(e2, k)
            assert int(z['BTC_integer']) == B and int(z['ETH_integer']) == E
            assert B * N**2 < E * 200000**2
            equal(z['largest_contracts'], N)
            equal(z['equivalent_contracts'], 200000 * math.sqrt(E/B))
    else:
        assert hi < 0

    post = moments(b[168:], e[168:])
    full = F(w['mean_q']) * 1000
    group = F(w['max_q']) * 1000
    assert full.denominator == group.denominator == 1
    # int(Fraction) truncates toward zero, which breaks half-tick ties as specified.
    for name, tick in zip(methods, (int(full), int(group), int(full/2), 0)):
        q = F(row[name+'_q'])
        assert 1000*q == tick
        for key, value in realized(post, n, tick, int(f['actual'])).items():
            equal(value, row[name+'_'+key])
        if dt == '2025-01-08':
            for key, value in daily_risk(b[:168], e[:168], q, lo, hi).items():
                equal(value, january[name][key])
        ticks_checked += 1
assert len(crossing) == 6 and len(narrow_crossing) == 4 and narrow_crossing <= crossing
assert ticks_checked == len(records)*4
assert report['weeks'] == len(records) and report['client_checks'] == 3*ticks_checked

# Each sampled row compares a range with its own endpoint.
archive = rows(root/'generated/endpoint_tests.csv')
assert len(archive) == len({(a['date'], a['rho'], a['method']) for a in archive}) == 3024
assert {r['rho'] for r in archive} == {'0', '1/14', '1/7', '2/7', '3/7', '6/7'}
assert {r['method'] for r in archive} == {'joint', 'expanded'}
for r in archive:
    dt = r['date']
    f = forecasts[dt]
    pair = r['method'] == 'joint'
    lo, hi = sorted(F(f[name]) for name in (('last', 'weekly') if pair else ('P_low', 'P_high')))
    equal(lo/200000, r['exposure_low'])
    equal(hi/200000, r['exposure_high'])
    equal(max((lo, hi), key=abs)/200000, r['c_far'])
    assert int(r['sign_crossing']) == int(dt in (narrow_crossing if pair else crossing))
    equal(r['order'], r['far_order_given_neighbor_check'])
    if dt in crossing:
        assert F(r['order']) == 0

# Independent calculation using sums of the sampled blocks, including calendar gaps.
index = np.array([(date.fromisoformat(r['date']) - date(2022, 1, 5)).days//7 for r in records])
starts = np.random.default_rng(20261130).integers(0, 253, (10000, 64))


def sample_totals(x):
    calendar = np.zeros(256)
    calendar[index] = x
    return np.convolve(calendar, np.ones(4), 'valid')[starts].sum(axis=1)


counts = sample_totals(np.ones(len(records)))
assert counts.min() > 0
for m in methods:
    summary = report['methods'][m]
    sizes = [abs(F(row[m+'_q'])) for row in records]
    assert summary['trades'] == sum(q > 0 for q in sizes)
    equal(summary['mean_abs_q'], sum(sizes)/len(sizes))
    for k in ('A', 'B', 'C', 'worst', 'average'):
        equal(summary[k], math.fsum(float(row[m+'_'+k]) for row in records)/len(records))

checked = 0
for other in ('half', 'equal', 'zero'):
    for metric in ('worst', 'average'):
        summary = report['comparisons']['group_minus_'+other][metric]
        delta = np.array([float(row['group_'+metric]) - float(row[other+'_'+metric]) for row in records])
        equal(summary['mean'], math.fsum(delta)/len(delta))
        for value, saved in zip(np.percentile(sample_totals(delta)/counts, [2.5, 97.5]), summary['ci95']):
            equal(value, saved)
        assert [summary[key] for key in ['lower', 'ties', 'higher']] == [
            sum(delta < -1e-8), sum(abs(delta) <= 1e-8), sum(delta > 1e-8)]
        checked += 1
verification = dict(weeks=len(records), hours_checked=len(records), order_values_checked=ticks_checked,
                    realized_client_scores_checked=ticks_checked*3, january_planning_values_checked=20,
                    resampled_intervals_checked=checked, sampled_range_endpoint_pairs=len(archive),
                    all_short_dates=len(records)-len(crossing), crossing_pair_dates=sorted(narrow_crossing),
                    crossing_P_dates=sorted(crossing), strict_zero_order_checks=len(knots),
                    knots_per_date=7, day_weight_transfers_at_primary=len(vertices[1]))
with (out/'verification.json').open('x', encoding='utf8', newline='\n') as handle:
    handle.write(json.dumps(verification, indent=2) + '\n')
print('Verified', json.dumps(verification))
