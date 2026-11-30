import re,sys,os
log=sys.argv[1]; pat=sys.argv[2]; want=int(os.environ.get('NTOK','512'))
ops=[];ntok=0
for line in open(log,encoding='utf-8',errors='replace'):
    if 'profile-op' not in line: continue
    f=line.split('|'); name=f[0].split('profile-op')[1].strip()
    if name=='GET_ROWS' and 'inp_tokens' in f[1]: ntok=int(re.search(r'x (\d+):',f[2]).group(1))
    m=re.search(r'usec (\d+) cycles (\d+) start (\d+)',line)
    if m and ntok==want: ops.append((int(m.group(3)),int(m.group(2)),name,f[1][:60]))
ops.sort()
idx=[i for i,o in enumerate(ops) if pat in o[3]][0]
st,cy=ops[idx][0],ops[idx][1]
for o in ops[max(0,idx-12):idx+12]:
    print(f'{(o[0]-st)/2200:10.1f} {o[1]/2200:9.1f} {o[2]:20s} {o[3]}')
