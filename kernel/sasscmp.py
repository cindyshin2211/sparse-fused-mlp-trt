# sasscmp.py a.o b.o — compare two object files by the hash of each function body (SASS). Same set of bodies = same machine code.
#   (original development notes below, in Korean)
# sasscmp.py a.o b.o — 함수별 SASS 본문 (이름 제외) 해시를 비교. 같은 본문 집합이면 기계어 동일. (uni-a6000-1120/sasscmp.py 복사, cuobjdump 경로 CUOBJDUMP)
import sys,subprocess,hashlib,re,collections,os
CU=os.environ.get("CUOBJDUMP","cuobjdump")
def fns(o):
  t=subprocess.run([CU,"-sass",o],capture_output=True,text=True).stdout
  r={}; cur=None; buf=[]
  for l in t.splitlines():
    m=re.match(r"\s*Function : (\S+)",l)
    if m:
      if cur: r[cur]=buf
      cur=m.group(1); buf=[]; continue
    if cur and "/*" in l: buf.append(l.strip())
  if cur: r[cur]=buf
  return {k:(hashlib.md5("\n".join(v).encode()).hexdigest()[:10],len(v)) for k,v in r.items()}
a,b=fns(sys.argv[1]),fns(sys.argv[2])
ca=collections.Counter(a.values()); cb=collections.Counter(b.values())
same=sum((ca&cb).values()); print("함수 수",len(a),len(b),"| 본문 같은 함수",same,"| 판정","같음" if same==len(a)==len(b) and len(a)>0 else "다름")
for h in (ca-cb): print("  a 에만",h,[k[:90] for k,v in a.items() if v==h])
for h in (cb-ca): print("  b 에만",h,[k[:90] for k,v in b.items() if v==h])
