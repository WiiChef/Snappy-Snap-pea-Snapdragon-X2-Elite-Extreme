# Per-token NPU time by op and weight name, decode ops only (dst with 1 token). Usage: python hexprof_tensor.py LOG [top]
import re, sys
from collections import defaultdict
agg = defaultdict(lambda: [0, 0]); steps = 0
for line in open(sys.argv[1], encoding='utf-8', errors='replace'):
    if 'profile-op' not in line: continue
    f = line.split('|'); op = f[0].split('profile-op')[1].strip()
    if op == 'OPBATCH' or len(f) < 3: continue
    dst = f[2].split('->')[-1].split(' x ')[0].strip()
    d = [int(x) for x in re.findall(r'\d+', dst)]
    if not d or any(x > 8 for x in d[1:]): continue
    us = int(re.search(r'usec (\d+)', line).group(1))
    names = f[1].split('->')[0].strip()
    nm = re.sub(r'blk\.\d+\.', '', re.sub(r'-\d+\b', '', names.split(' x ')[0].strip()))
    if op.startswith('MUL_MAT') and nm == 'output.weight': steps += 1
    agg[(op, nm)][0] += us; agg[(op, nm)][1] += 1
steps = max(steps, 1); tot = sum(v[0] for v in agg.values()) / steps
print(f'decode steps {steps}, NPU op time {tot/1000:.2f} ms/token')
for (op, nm), v in sorted(agg.items(), key=lambda kv: -kv[1][0])[:int(sys.argv[2]) if len(sys.argv) > 2 else 25]:
    print(f'{v[0]/steps/1000:7.2f} ms {v[1]/steps:5.0f}x {op:14s} {nm}')
