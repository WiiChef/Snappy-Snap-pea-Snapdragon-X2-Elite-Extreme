import re, sys, os
from collections import defaultdict
log=sys.argv[1]; pat=sys.argv[2]; nth=int(sys.argv[3]); lo=float(sys.argv[4]); hi=float(sys.argv[5]); thrs=[int(x) for x in sys.argv[6].split(',')]
mhz=2200.0; ops=[]; evts=[]; ntok=0
for line in open(log,encoding='utf-8',errors='replace'):
    if 'profile-op' in line:
        f=line.split('|'); name=f[0].split('profile-op')[1].strip()
        if name=='GET_ROWS' and 'inp_tokens' in f[1]: ntok=int(re.search(r'x (\d+):',f[2]).group(1))
        m=re.search(r'usec (\d+) cycles (\d+) start (\d+)',line)
        if m: ops.append((name,ntok,int(m.group(2)),int(m.group(3)),f[1][:90]))
    elif 'trace-evt' in line:
        m=re.search(r'trace-evt (\S+): thread (\d+) info (\d+) (start|stop) (\d+)',line)
        if m: evts.append((m.group(1),int(m.group(2)),int(m.group(3)),m.group(4),int(m.group(5))))
c=[o for o in ops if o[1]==int(os.environ.get('NTOK','512')) and pat in o[4]][-nth]
st=c[3]; en=st+c[2]; op={}; out=[]
for e,t,i,k,cy in evts:
    if cy<st or cy>en or t not in thrs: continue
    if k=='start': op[(e,t,i)]=cy
    else:
        s=op.pop((e,t,i),None)
        if s is not None:
            a=(s-st)/mhz; b=(cy-st)/mhz
            if b>=lo and a<=hi: out.append((a,b,t,e,i))
for a,b,t,e,i in sorted(out): print(f'{a:8.2f} {b:8.2f} thr{t} {e} {i}')
