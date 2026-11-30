import csv,sys,collections,re
rows=list(csv.reader(open(sys.argv[1])))[1:]
first=rows[0][0]
idx=[i for i,r in enumerate(rows) if r[0]==first]
toks=[(idx[i],idx[i+1]) for i in range(0,len(idx)-1) if rows[idx[i]][5].split('x')[1]=='1']
agg=collections.defaultdict(lambda:[0,0.0])
for a,b in toks:
    for r in rows[a:b]:
        k=re.sub(r'-\d+','',r[0])[:40]+' | '+r[1][:40]+' | '+r[3]+' | '+r[4]
        agg[k][0]+=1; agg[k][1]+=float(r[2])
n=len(toks)
for k,(c,d) in sorted(agg.items(),key=lambda kv:-kv[1][1])[:int(sys.argv[2]) if len(sys.argv)>2 else 20]:
    print(f"{c/n:5.0f}x {d/n*1000:7.0f}us {d/c*1000:7.1f}us  {k}")
