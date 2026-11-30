# Per-token decode breakdown from a GGML_HEXAGON_PROFILE=1 llama-cli -v log.
# Only graphs whose inp_tokens count is 1 are counted. Groups by (op, weight name pattern) with avg usec.
# Usage: python hexprof_tok.py <log> [top]
import re, sys
from collections import defaultdict
log, top = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 40
ntok, ngraph = 0, 0
agg = defaultdict(lambda: [0, 0])
batch_us = 0
pend = None
for line in open(log, encoding='utf-8', errors='replace'):
    if 'profile-op' not in line:
        continue
    f = line.rstrip('\n').split('|')
    name = f[0].split('profile-op')[1].strip()
    us = int(re.search(r'usec (\d+)', line).group(1))
    if name == 'OPBATCH':
        pend = us
        continue
    if name == 'GET_ROWS' and 'inp_tokens' in f[1]:
        ntok = int(re.search(r'x (\d+):', f[2]).group(1))
        if ntok >= 64:
            ngraph += 1
    if ntok < 64:
        pend = None
        continue
    if pend is not None:
        batch_us += pend; pend = None
    desc = re.sub(r'blk\.\d+\.', '', f[1].split(' -> ')[0])
    desc = re.sub(r'-\d+', '', desc)[:60]
    agg[(name, desc)][0] += us
    agg[(name, desc)][1] += 1
tot = sum(v[0] for v in agg.values())
print(f'decode graphs {ngraph}: op-sum {tot/ngraph:.0f} us/token, opbatch {batch_us/ngraph:.0f} us/token, ops/token {sum(v[1] for v in agg.values())/ngraph:.0f}')
small = sum(v[0] for v in agg.values() if v[0] / v[1] < 12)
print(f'ops averaging <12us: {small/ngraph:.0f} us/token')
for k, v in sorted(agg.items(), key=lambda kv: -kv[1][0])[:top]:
    print(f'{v[0]/ngraph:8.0f} us/tok {100*v[0]/tot:5.1f}% {v[1]/ngraph:5.0f}x {v[0]/v[1]:7.1f}us  {k[0]:<26} {k[1]}')

