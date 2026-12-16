# sasscmp.py a.o b.o - compare two object files by the hash of each function body (SASS, names excluded).
#   The same set of bodies means the same machine code. Set CUOBJDUMP to override the cuobjdump path.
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
same=sum((ca&cb).values()); print("functions",len(a),len(b),"| identical bodies",same,"| verdict","same" if same==len(a)==len(b) and len(a)>0 else "different")
for h in (ca-cb): print("  only in a",h,[k[:90] for k,v in a.items() if v==h])
for h in (cb-ca): print("  only in b",h,[k[:90] for k,v in b.items() if v==h])
