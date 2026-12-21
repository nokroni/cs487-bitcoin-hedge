"""Make both account tables. Optional arguments specify results and output folders."""
from pathlib import Path
import csv
import json
import sys

here = Path(__file__).resolve().parent
inputs = Path(sys.argv[1]) if len(sys.argv) > 1 else here / 'accounts'
output = Path(sys.argv[2]) if len(sys.argv) > 2 else here / 'generated'
output.mkdir(exist_ok=True, parents=True)

def primary(name):
    with (inputs / name).open(encoding='utf8', newline='') as src:
        return [r for r in csv.DictReader(src) if r['window'] == 'risk' and r['rho'] == '1/7']

def num(x, signed=False):
    return f"{float(x):+,.2f}" if signed else f"{float(x):,.2f}"

def save(name, lines):
    content = '\n'.join(lines) + '\n'
    target = output / name
    if target.exists() and target.read_text(encoding='utf8') != content:
        raise ValueError(f'Different existing exhibit at {target}. Generate in a new directory.')
    if not target.exists():
        target.write_text(content, encoding='utf8', newline='\n')

weekly = primary('account_weeks.csv')
assert len(weekly) == 252
example = next(row for row in weekly if row['date'] == '2025-01-08')
assert int(example['hours']) == 128
rows = []
for key, title in [('mean', 'Average'), ('max', 'Group DRO')]:
    cols = [title, '$' + format(float(example[key + '_q']), '+.3f') + '$']
    for metric in ['plan_average', 'plan_worst', 'A', 'B', 'C', 'average']:
        score = example[key + '_' + metric]
        text = num(score)
        if metric in ('A', 'B', 'C') and score == example[key + '_worst']:
            text = r'\textbf{' + text + '}'
        cols.append(text)
    rows.append(' & '.join(cols) + r'\\')
save('account_january.tex', rows)
summary = {r['metric']: r for r in primary('account_summary.csv')}
rows = []
for k, title in [('worst', 'Highest'), ('average', 'Mean'), ('A', 'A (long ETH)'),
                 ('B', 'B (short ETH)'), ('C', 'C (funds)')]:
    r = summary[k]
    assert int(r['n']) == sum(int(r[z]) for z in ('lower','ties','higher')) == len(weekly)
    ci = '$[' + num(r['ci_low'], True) + r',\, ' + num(r['ci_high'], True) + ']$'
    cols = [title, num(r['mean_order_score']), num(r['worst_order_score']),
            '$' + num(r['difference'], True) + '$', ci, r['lower'], r['ties'], r['higher']]
    rows.append(' & '.join(cols) + r'\\' + (r'\midrule' if k == 'average' else ''))
save('account_outcomes.tex', rows)
audit = json.loads((inputs / 'account_verification.json').read_bytes())
assert audit['orders_checked'] == 1008 and audit['verification']['account_comparisons'] == 20
print('Wrote or verified both account exhibits.')
