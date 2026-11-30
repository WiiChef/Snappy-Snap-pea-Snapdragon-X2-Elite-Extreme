import re, sys
from collections import defaultdict
log=sys.argv[1]; ntok=0; ng=0; agg=defaultdict(lambda:[0,0])
for line in open(log,encoding='utf-8',errors='replace'):
    if 'profile-op' not in line: continue
    f=line.split('|'); name=f[0].split('profile-op')[1].strip()
    us=int(re.search(r'usec (\d+)',line).group(1))
    if name=='OPBATCH': continue
    if name=='GET_ROWS' and 'inp_tokens' in f[1]:
        ntok=int(re.search(r'x (\d+):',f[2]).group(1))
        if ntok==1: ng+=1
    if ntok!=1: continue
    agg[name][0]+=us; agg[name][1]+=1
for k,v in sorted(agg.items(), key=lambda kv:-kv[1][1])[:30]:
    print(f'{v[1]/ng:6.0f}x {v[0]/ng:8.0f}us/tok {v[0]/v[1]:6.1f}us  {k}')
