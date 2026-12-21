"""Make v23 Tables 6 and 7 from the fixed-comparison output folder."""
from pathlib import Path
import csv
import json
import sys

base = Path(__file__).resolve().parent
src = Path(sys.argv[1]) if len(sys.argv) > 1 else base/'controls'
out = Path(sys.argv[2]) if len(sys.argv) > 2 else base/'generated'
out.mkdir(exist_ok=True, parents=True)
data = json.loads((src/'summary.json').read_bytes())
plan = json.loads((src/'january.json').read_bytes())
with (src/'weeks.csv').open(encoding='utf8', newline='') as handle:
    weeks = list(csv.DictReader(handle))
assert len(weeks) == data['weeks'] == 252
jan = next(r for r in weeks if r['date'] == '2025-01-08')
names = {'zero': 'No trade', 'equal': 'Average risk', 'group': 'Group DRO', 'half': 'Half order'}


def emit(filename, rows):
    f = out/filename
    text = '\n'.join(' & '.join(row) + r'\\' for row in rows) + '\n'
    if not f.exists():
        f.write_text(text, encoding='utf8', newline='\n')
    if f.read_text(encoding='utf8') != text:
        raise ValueError(f'Use a clean folder for changed outputs. Existing exhibit at {f}.')


def num(x):
    return f'{float(x):,.2f}'


example = []
for m in ('equal', 'group', 'half'):
    q = float(jan[m+'_q'])
    row = [names[m], '$' + format(q, '+.3f') + '$',
           num(plan[m]['average']), num(plan[m]['worst'])]
    for key in ('A', 'B', 'C', 'average'):
        value = jan[m+'_'+key]
        high = key != 'average' and value == jan[m+'_worst']
        row.append(r'\textbf{' + num(value) + '}' if high else num(value))
    example.append(row)
emit('client_example.tex', example)

by_rule = []
for m in ('zero', 'equal', 'half', 'group'):
    r = data['methods'][m]
    row = [names[m], str(r['trades']), f"{r['mean_abs_q']:.5f}"]
    for key in ('A', 'B', 'C', 'worst', 'average'):
        show = num(r[key])
        if (m, key) in (('group', 'worst'), ('equal', 'average')):
            show = r'\textbf{' + show + '}'
        row.append(show)
    by_rule.append(row)
emit('client_rules.tex', by_rule)

deltas = []
for m in ('equal', 'half'):
    for key, title in (('worst', 'Highest'), ('average', 'Mean')):
        r = data['comparisons']['group_minus_'+m][key]
        assert sum(r[k] for k in ('lower', 'ties', 'higher')) == 252
        lo, hi = r['ci95']
        ci = f'$[{lo:+,.2f},' + r'\,' + f'{hi:+,.2f}]$'
        deltas.append([names[m] if key == 'worst' else '', title, f"${r['mean']:+,.2f}$", ci,
                       str(r['lower']), str(r['ties']), str(r['higher'])])
emit('client_changes.tex', deltas)
print('Reconstructed the January example, realized weekly scores and paired comparisons.')
