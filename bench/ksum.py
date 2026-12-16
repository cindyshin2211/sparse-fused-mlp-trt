#!/usr/bin/env python3
# ksum.py <nsys sqlite> <iterations> <out.json> — sum GPU kernel time by kernel name from an nsys export.
#   (original development notes below, in Korean)
# ksum.py <nsys.sqlite> <N 반복> <out.json> — 11/24: nsys 의 MEASURE NVTX 구간 안 커널을 이름별로 합쳐 추론 1회당 개수 · µs 로. (cfd.sh 용)
import sqlite3,sys,json,collections as C
db,N,out=sys.argv[1],int(sys.argv[2]),sys.argv[3]; c=sqlite3.connect(db)
r=c.execute("select start,end from NVTX_EVENTS where text='MEASURE'").fetchone()
if r is None: r=c.execute("select e.start,e.end from NVTX_EVENTS e join StringIds s on s.id=e.textId where s.value='MEASURE'").fetchone()
st,en=r
q="select s.value,k.end-k.start,k.gridX*k.gridY*k.gridZ from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName where k.start>=? and k.end<=?"
A=C.defaultdict(lambda:[0,0.0,set()])
for n,d,g in c.execute(q,(st,en)): a=A[n[:220]]; a[0]+=1; a[1]+=d; a[2].add(g)
R=sorted(([n,round(v[0]/N,3),round(v[1]/1e3/N,3),sorted(v[2])[:4]] for n,v in A.items()),key=lambda r:-r[2])
json.dump(dict(n=N,total_us=round(sum(r[2] for r in R),2),rows=R),open(out,"w"),ensure_ascii=False)
