import csv,sys,collections
rows=list(csv.reader(open(sys.argv[1])))[1:]
# token boundaries: occurrences of first op name
first=rows[0][0]
idx=[i for i,r in enumerate(rows) if r[0]==first]
toks=[(idx[i],idx[i+1]) for i in range(0,len(idx)-1) if rows[idx[i]][5].split('x')[1]=='1']
agg=collections.defaultdict(lambda:[0,0.0]); busy=0; wall=0
for a,b in toks:
    st=int(rows[a][8]); en=int(rows[b-1][9]); wall+=en-st
    for r in rows[a:b]:
        k=r[1]; d=float(r[2]); agg[k][0]+=1; agg[k][1]+=d; busy+=d
n=len(toks)
print(f"tokens {n} wall {wall/n/1e6:.2f} ms busy {busy/n:.2f} ms  ops/tok {sum(v[0] for v in agg.values())/n:.0f}")
for k,(c,d) in sorted(agg.items(),key=lambda kv:-kv[1][1])[:25]:
    print(f"{c/n:6.0f}x {d/n*1000:8.0f}us/tok {d/c*1000:7.1f}us  {k}")
