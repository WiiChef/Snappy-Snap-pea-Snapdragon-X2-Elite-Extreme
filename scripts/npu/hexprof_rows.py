# NPU time by op/weight split by activation rows (1-row draft/decode vs n-row verify). Usage: python hexprof_rows.py LOG [top]
import re, sys
from collections import defaultdict
agg = defaultdict(lambda: [0, 0]); heads = defaultdict(int)
for line in open(sys.argv[1], encoding='utf-8', errors='replace'):
    if 'profile-op' not in line: continue
    f = line.split('|'); op = f[0].split('profile-op')[1].strip()
    if op == 'OPBATCH' or len(f) < 3: continue
    us = int(re.search(r'usec (\d+)', line).group(1))
    names = f[1].split('->')[0].strip(); w = names.split(' x ')[0].strip()
    if not op.startswith('MUL_MAT'): continue
    a = f[2].split('->')[0].split(' x ')
    act = a[-1] if not op.startswith('MUL_MAT_ID') else a[-2] if len(a) > 2 else a[-1]
    d = [int(x) for x in re.findall(r'\d+', act)]; rows = d[1] if len(d) > 1 else 1
    if rows > 8: continue
    nm = re.sub(r'blk\.\d+\.', '', re.sub(r'-\d+\b', '', w))
    if nm == 'output.weight' or nm.endswith('output.weight'): heads[(w, rows)] += 1
    agg[(rows, op.split('+')[0], nm)][0] += us; agg[(rows, op.split('+')[0], nm)][1] += 1
print('head calls by (weight, rows):', dict(heads))
for k, v in sorted(agg.items(), key=lambda kv: -kv[1][0])[:int(sys.argv[2]) if len(sys.argv) > 2 else 30]:
    print(f'rows {k[0]}  {v[0]/1000:8.1f} ms total {v[1]:5d}x {v[0]/v[1]:7.1f} us/op  {k[1]:14s} {k[2]}')
