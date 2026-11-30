import re, sys, os
from collections import defaultdict
# Per-op phase breakdown for ops matching pat at token count NTOK.
# usage: hextrace_phase.py log pat [maxops]
log = sys.argv[1]; pat = sys.argv[2]; maxops = int(sys.argv[3]) if len(sys.argv) > 3 else 4
want = int(os.environ.get('NTOK', '2048'))
mhz = 2200.0
ops = []; evts = []; ntok = 0
for line in open(log, encoding='utf-8', errors='replace'):
    if 'profile-op' in line:
        f = line.split('|'); name = f[0].split('profile-op')[1].strip()
        if name == 'GET_ROWS' and 'inp_tokens' in f[1]:
            ntok = int(re.search(r'x (\d+):', f[2]).group(1))
        m = re.search(r'usec (\d+) cycles (\d+) start (\d+)', line)
        if m: ops.append((name, ntok, int(m.group(2)), int(m.group(3)), f[1][:70]))
    elif 'trace-evt' in line:
        m = re.search(r'trace-evt (\S+): thread (\d+) info (\d+) (start|stop) (\d+)', line)
        if m: evts.append((m.group(1), int(m.group(2)), int(m.group(3)), m.group(4), int(m.group(5))))
evts.sort(key=lambda e: e[4])
sel = [o for o in ops if o[1] == want and pat in (o[0] + '|' + o[4])][:maxops]
import bisect
cys = [e[4] for e in evts]
for o in sel:
    st = o[3]; en = st + o[2]
    i0 = bisect.bisect_left(cys, st); i1 = bisect.bisect_right(cys, en)
    open_ = {}; iv = defaultdict(list); cnt = defaultdict(int)
    for e, t, i, k, cy in evts[i0:i1]:
        key = (e, t, i)
        if k == 'start': open_[key] = cy
        else:
            s = open_.pop(key, None)
            if s is not None:
                iv[(e, t)].append((s, cy)); cnt[e] += 1
    print(f'== {o[0]} {o[4]}  op {o[2]/mhz:.1f} us')
    per = defaultdict(dict)
    for (e, t), lst in iv.items():
        per[e][t] = sum(b - a for a, b in lst) / mhz
    for e in sorted(per):
        th = per[e]
        print(f'  {e:16s} n={cnt[e]:6d} thr={sorted(th)} max {max(th.values()):9.1f} us  sum {sum(th.values()):9.1f}')
    # wall-clock union of each event on all threads
    for e in ('HVX_W_DEQUANT', 'HMX_COMP', 'HVX_A_QUANT', 'HVX_O_PROC'):
        lst = sorted(x for (ee, t), l in iv.items() if ee == e for x in l)
        tot = 0; cs = ce = None
        for a, b in lst:
            if cs is None or a > ce:
                if cs is not None: tot += ce - cs
                cs, ce = a, b
            else: ce = max(ce, b)
        if cs is not None: tot += ce - cs
        print(f'  union {e:16s} {tot/mhz:9.1f} us')
    # W_DEQUANT call durations on thread 0
    d = [(b - a) / mhz for a, b in iv.get(('HVX_W_DEQUANT', 0), [])]
    if d: print(f'  W_DEQUANT thr0 calls {len(d)} mean {sum(d)/len(d):.2f} us min {min(d):.2f} max {max(d):.2f}')
    h = [(b - a) / mhz for a, b in iv.get(('HMX_COMP', 0), [])] or [(b - a) / mhz for (ee, t), l in iv.items() if ee == 'HMX_COMP' for a, b in l]
    if h: print(f'  HMX_COMP calls {len(h)} mean {sum(h)/len(h):.2f} us')
