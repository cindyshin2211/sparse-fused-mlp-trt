# sparse_gain_model.py — gain prediction model. Modes: (no argument) fit and validate on batch-1 cells; score <prereg.json>; reduced <prereg_v1.json> <prereg_v3.json>. See README.
#   (original development notes below, in Korean)
# sparse_gain_model.py — "sparse (+GELU 융합) 를 쓰면 우리 dense 대비 얼마나 빨라지는가" 예측 모델 (11/26).
#   TRT 대비가 아니라 같은 커널의 dense 대비 sparse 자체의 이득을 예측한다. 승패가 아니라 크기 (µs, %).
#
#   모델 (칩마다 한 번 보정, 합성 Mixer 14 shape 의 커널 측정만 사용):
#     ① GEMM 시간, 설정 k (층 · dense/sparse · 타일 BM×BN · stage · BK · split-K s) 마다
#          T_k = a_k + b_k · R · K/s ,   R = ⌈ ⌈M/BM⌉·⌈N/BN⌉·s / SM ⌉  (M = 출력 특징, N = 토큰, K = 입력 특징)
#     ② GELU 융합 절감 (양수 = 융합이 빠름)
#          ΔF = (α + β·H) − γ · R·BM·BN ,  H = N·4d·2 바이트 (fc1 출력).  첫 항 = 별도 GELU 커널, 둘째 항 = 에필로그 GELU 추가 시간
#     ③ MLP 블록: T_SF = T_s(fc1) + T_s(fc2),  T_DU = T_d(fc1) + ΔF_d + T_d(fc2),   E2E 절감 = 층 수 L × (T_DU − T_SF)
#   보정 자료: data/calib/gemm_<칩>.jsonl · gemm_k32_<칩>.jsonl (설정별 fc1 · fc2 µs), data/calib/fusion_<칩>.jsonl (SF · SU)
#   검증 자료: ../results/ablation_2x2.json + data/e2e/<칩>/*.fcn3.jsonl (최종 k5 실모델 5개 × 4칩 E2E 2×2, b1)
#   출력: sparse_model.json, fig_gain_model.png · fig_gain_map.png, 표는 stdout
import json,math,os,statistics as st,collections as C
import numpy as np
IH=os.path.dirname(os.path.abspath(__file__)); SA=os.path.join(IH,'data/calib'); RAW=os.path.join(IH,'data/e2e')
CH={'orin':16,'ada':22,'a6000':84,'5090':170}; NAME={'orin':'Orin','ada':'Ada','a6000':'A6000','5090':'5090'}
SH=[(49,768),(121,768),(196,768),(324,768),(400,768),(784,768),(196,384),(196,512),(196,640),(196,896),(196,1024),(196,1152),(196,1280),(196,1536)]
F1=["128x128:3","128x64:3","128x32:3","64x64:3","128x64:4","128x32:4","64x64:4","128x128:3","128x128:4","128x64:3"]
F2=["64x64_s3","64x32_s3","128x64_s3","128x128_s3","256x64_s3","64x64_s4","64x32_s4","128x64_s4","128x128_s4","256x64_s4"]
F1k=["128x128:4","128x128:5","128x64:4","128x64:5","128x32:4","64x64:4","64x64:5"]; F2k=["128x128_s4","128x128_s5","128x64_s4","128x64_s5","64x64_s4","64x32_s4","256x64_s4"]
MOD={'deitS':(197,384,12),'deitB':(197,768,12),'vitL':(197,1024,24),'vitH':(257,1280,32),'mixerL':(196,1024,24)}   # 토큰 · d · 블록 수 (b1)
NEAR={'deitS':(196,384),'deitB':(196,768),'vitL':(196,1024),'vitH':(196,1280),'mixerL':(196,1024)}               # 검증 때 빼는 가장 가까운 합성 shape
DK=[(128,64,4,32),(128,64,5,32),(128,128,4,32),(64,64,4,32)]   # 실모델에서 잰 공정 dense 후보 (fcn3 DK1–4)
FTILE={'orin':(128,128),'ada':(128,128),'a6000':(128,128),'5090':(128,64)}   # nsys_pk 의 고정 타일
npad=lambda N:(N+7)//8*8
def cfg(s):
    s=s.replace('_s',':'); t,g=s.split(':'); bm,bn=map(int,t.split('x')); return bm,bn,int(g)

# ── 보정 자료 ──
def load(chip):
    D=C.defaultdict(lambda:C.defaultdict(list))
    for fn in (f'{SA}/gemm_{chip}.jsonl',f'{SA}/gemm_k32_{chip}.jsonl'):
        for l in open(fn):
            r=json.loads(l); D[r['model']][r['path']].append(r['us_per_block'])
    U={}
    def add(N,d,layer,mode,c,bk,sk,t):
        bm,bn,g=cfg(c); M,K=(4*d,d) if layer=='fc1' else (d,4*d); k=(N,d,layer,mode,bm,bn,g,bk,sk)
        if k not in U or t<U[k]['t']: U[k]=dict(N=N,d=d,layer=layer,mode=mode,bm=bm,bn=bn,stg=g,bk=bk,sk=sk,M=M,K=K,t=t)
    for N,d in SH:
        x=D.get(f'syn_n{N}_d{d}')
        if not x: continue
        med=lambda p,k:st.median(u[k] for u in x[p])
        for i in range(10):
            if f's{i}' in x: add(N,d,'fc1','s',F1[i],64,1,med(f's{i}','fc1')); add(N,d,'fc2','s',F2[i],64,1,med(f's{i}','fc2'))
            if f'd{i}' in x: add(N,d,'fc1','d',F1[i],64,1,med(f'd{i}','fc1'))
            if f'e{i}' in x: add(N,d,'fc2','d',F2[i],64,1,med(f'e{i}','fc2'))
            p=f'k{i}_u'
            if p in x and all('gelu' in u for u in x[p]): add(N,d,'fc2','s',F2[i],64,2,med(p,'gelu')+med(p,'fc2'))   # split-K 2: 부분합 + 합산 커널
        for i in range(7):
            if f'dq{i}' in x: add(N,d,'fc1','d',F1k[i],32,1,med(f'dq{i}','fc1'))
            if f'eq{i}' in x: add(N,d,'fc2','d',F2k[i],32,1,med(f'eq{i}','fc2'))
    return list(U.values())
def load_fus(chip):
    D=C.defaultdict(lambda:C.defaultdict(list))
    for l in open(f'{SA}/fusion_{chip}.jsonl'):
        r=json.loads(l); D[r['model']][r['path']].append(r['us_per_block'])
    o=[]
    for N,d in SH:
        x=D.get(f'syn_n{N}_d{d}')
        if not x or 's_u' not in x: continue
        m=lambda p,k:st.median(u[k] for u in x[p])
        o.append(dict(N=N,d=d,gelu=m('s_u','gelu'),epi=m('s','fc1')-m('s_u','fc1'),dF=m('s_u','fc1')+m('s_u','gelu')-m('s','fc1')))
    return o

# ── ① GEMM 시간 모델 ──
def RK(r,chip):
    R=math.ceil(math.ceil(r['M']/r['bm'])*math.ceil(npad(r['N'])/r['bn'])*r['sk']/CH[chip]); return R,R*r['K']/r['sk']/1e3
key=lambda r:(r['layer'],r['mode'],r['bm'],r['bn'],r['stg'],r['bk'],r['sk'])
def fit(rows,chip):
    G=C.defaultdict(list)
    for r in rows: G[key(r)].append(r)
    P={}
    for k,s in G.items():
        y=np.array([r['t'] for r in s]); A=np.array([[1,RK(r,chip)[1]] for r in s]); w=1/y   # 상대오차 최소제곱
        P[k]=np.linalg.lstsq(A*w[:,None],y*w,rcond=None)[0]
    return P
def pred(P,r,chip): a,b=P[key(r)]; return max(a+b*RK(r,chip)[1],0.5)
def q(layer,mode,N,d,bm,bn,g,bk=64,sk=1):
    M,K=(4*d,d) if layer=='fc1' else (d,4*d); return dict(layer=layer,mode=mode,bm=bm,bn=bn,stg=g,bk=bk,sk=sk,M=M,K=K,N=N)
def best(P,chip,layer,mode,N,d):
    c=[pred(P,q(layer,mode,N,d,*k[2:]),chip) for k in P if k[0]==layer and k[1]==mode]; return min(c)

# ── ② 융합 모델 ──
H_MB=lambda N,d:N*4*d*2/1e6
def epiw(N,d,bm,bn,chip): R=math.ceil(math.ceil(4*d/bm)*math.ceil(npad(N)/bn)/CH[chip]); return R*bm*bn/1e3
def fit_fus(rows,chip):
    bm,bn=FTILE[chip]; A=np.array([[1,H_MB(r['N'],r['d'])] for r in rows]); ab=np.linalg.lstsq(A,[r['gelu'] for r in rows],rcond=None)[0]
    e=np.array([epiw(r['N'],r['d'],bm,bn,chip) for r in rows]); return dict(a=float(ab[0]),b=float(ab[1]),c=float(np.dot(e,[r['epi'] for r in rows])/np.dot(e,e)))
dFus=lambda F,N,d,bm,bn,chip:F['a']+F['b']*H_MB(N,d)-F['c']*epiw(N,d,bm,bn,chip)

# ── 검증 1: 커널 단위, shape 하나 빼기 ──
def kernel_loso(chip,R,FR):
    o=[]
    for N,d in SH:
        te=[r for r in R if (r['N'],r['d'])==(N,d)]
        if not te: continue
        P=fit([r for r in R if (r['N'],r['d'])!=(N,d)],chip)
        for lay in ('fc1','fc2'):
            m={md:min(r['t'] for r in te if r['layer']==lay and r['mode']==md) for md in 'sd'}
            p={md:min(pred(P,r,chip) for r in te if r['layer']==lay and r['mode']==md) for md in 'sd'}
            o.append(dict(N=N,d=d,layer=lay,meas=m['d']/m['s'],pred=p['d']/p['s'],Ts=(m['s'],p['s']),Td=(m['d'],p['d'])))
    for x in o:   # 기준선: 같은 칩 · 같은 층의 나머지 shape 측정 평균
        x['base']=np.mean([y['meas'] for y in o if y['layer']==x['layer'] and y is not x])
    fo=[]
    for r in FR:
        F=fit_fus([z for z in FR if z is not r],chip); fo.append((dFus(F,r['N'],r['d'],*FTILE[chip],chip),r['dF']))
    return o,fo

# ── 검증 2: 실모델 E2E (가장 가까운 합성 shape 를 보정에서 뺌) ──
def tile(chip,m):
    t=json.loads(open(f'{RAW}/{chip}/{m}_b1.fcn3.jsonl').readline())['tile']; f1=t.split('_')[0]; g=3
    if 's' in f1: f1,g=f1.split('s'); g=int(g)
    bm,bn=map(int,f1.split('x')); return bm,bn,g
def e2e(chip,R,FR,AG,hold=True):
    o=[]
    for m,(N,d,L) in MOD.items():
        k=f'{chip}/{m}_b1'
        if 'ms' not in AG.get(k,{}): continue
        ex=NEAR[m] if hold else None
        P=fit([r for r in R if (r['N'],r['d'])!=ex],chip); F=fit_fus([r for r in FR if (r['N'],r['d'])!=ex],chip)
        bm,bn,g=tile(chip,m)
        Ts=pred(P,q('fc1','s',N,d,bm,bn,g),chip); Td=pred(P,q('fc1','d',N,d,bm,bn,g),chip)
        Tdb=min([Td]+[pred(P,q('fc1','d',N,d,*c),chip) for c in DK if ('fc1','d',*c,1) in P])
        ms=AG[k]['ms']; T=ms['DU']*1e3
        x=dict(chip=chip,m=m,T=T,pS=L*(Td-Ts),pF=L*dFus(F,N,d,bm,bn,chip),pSf=L*(Tdb-Ts),
               mS=((ms['DF']-ms['SF'])+(ms['DU']-ms['SU']))/2*1e3,mF=((ms['SU']-ms['SF'])+(ms['DU']-ms['DF']))/2*1e3,
               mSf=(min([ms['DF']]+[ms[c] for c in ms if c.startswith('DK')])-ms['SF'])*1e3,mtot=(ms['DU']-ms['SF'])*1e3)
        x['ptot']=x['pS']+x['pF']
        # 전체 MLP (fc2 까지 sparse) 예측: 각 쪽 최적 설정. 분모 = 완전 dense 모델 시간 (측정 DU + 예측 fc2 dense−sparse)
        P2=fit(R,chip); F2_=fit_fus(FR,chip)
        s1,d1=best(P2,chip,'fc1','s',N,d),best(P2,chip,'fc1','d',N,d); s2,d2=best(P2,chip,'fc2','s',N,d),best(P2,chip,'fc2','d',N,d)
        fF=dFus(F2_,N,d,bm,bn,chip)
        Tfull=T+L*(d2-s2)   # DU 는 fc2 sparse 였으므로 fc2 를 dense 로 바꾼 시간을 더한다
        x.update(full=dict(fc1_S=L*(d1-s1),fc2_S=L*(d2-s2),F=L*fF,Tdense=Tfull,pct=-L*(d1-s1+d2-s2+fF)/Tfull*100,
                           g1=d1/s1,g2=d2/s2))
        o.append(x)
    return o

if __name__=='__main__' and len(__import__('sys').argv)==1:
    AG=json.load(open(f'{IH}/../results/ablation_2x2.json')); OUT={}
    KL,EE=[],[]
    for chip in CH:
        R=load(chip); FR=load_fus(chip); ko,fo=kernel_loso(chip,R,FR); ee=e2e(chip,R,FR,AG)
        P=fit(R,chip); F=fit_fus(FR,chip)
        OUT[chip]=dict(n_cal=len(R),fusion=F,kernel_loso=ko,fusion_loso=fo,e2e=ee,
                       params={'|'.join(map(str,k)):[float(v) for v in c] for k,c in P.items()})
        KL.append((chip,ko,fo)); EE+=ee
    pc=lambda x,a:-x[a]/x['T']*100
    print('## 커널 단위 (shape 하나 빼기): 층별 sparse 배율 (dense 최적 ÷ sparse 최적) 의 절대오차')
    print('| 칩 | 보정 측정 수 | fc1 모델 | fc1 기준선 | fc2 모델 | fc2 기준선 | 측정 배율 범위 | 융합 절감 MAE (µs) | 융합 측정 범위 (µs) |'); print('|'+'---|'*9)
    for chip,ko,fo in KL:
        f=lambda lay,k:np.mean([abs(x[k]-x['meas']) for x in ko if x['layer']==lay])
        print(f"| {NAME[chip]} | {OUT[chip]['n_cal']} | {f('fc1','pred'):.3f} | {f('fc1','base'):.3f} | {f('fc2','pred'):.3f} | {f('fc2','base'):.3f} | ×{min(x['meas'] for x in ko):.2f} ~ {max(x['meas'] for x in ko):.2f} | {np.mean([abs(a-b) for a,b in fo]):.2f} | {min(b for a,b in fo):.1f} ~ {max(b for a,b in fo):.1f} |")
    print('\n## 실모델 E2E (최종 k5, b1, 가장 가까운 합성 shape 를 보정에서 뺌). µs = 추론 1회, % = DU (dense + 별도 GELU) 대비')
    print('| 칩 | 모델 | DU µs | fc1 sparse 절감 예측/측정 µs | 융합 절감 예측/측정 µs | 합 예측/측정 µs | 합 % 예측/측정 | 공정 sparse 몫 % 예측/측정 |'); print('|'+'---|'*8)
    for x in EE:
        print(f"| {NAME[x['chip']]} | {x['m']} | {x['T']:.0f} | {x['pS']:.0f} / {x['mS']:.0f} | {x['pF']:.0f} / {x['mF']:.0f} | {x['ptot']:.0f} / {x['mtot']:.0f} | {-x['ptot']/x['T']*100:.1f} / {-x['mtot']/x['T']*100:.1f} | {-x['pSf']/x['T']*100:.1f} / {-x['mSf']/x['T']*100:.1f} |")
    E=lambda a,b,xs:np.array([pc(x,a)-pc(x,b) for x in xs])
    B=lambda b,xs:np.array([pc(x,b)-np.mean([pc(y,b) for y in xs if y['chip']==x['chip'] and y is not x]) for x in xs])
    print('\n| 칩 | 합 (S+F) MAE %p | fc1 sparse MAE | 융합 MAE | 공정 sparse 몫 MAE | 기준선 합 | 기준선 공정 |'); print('|'+'---|'*7)
    for c in list(CH)+['전체']:
        xs=[x for x in EE if c=='전체' or x['chip']==c]; ys=EE
        Bt=B('mtot',ys); Bf=B('mSf',ys); idx=[i for i,x in enumerate(ys) if c=='전체' or x['chip']==c]
        print(f"| {NAME.get(c,c)} | {np.abs(E('ptot','mtot',xs)).mean():.2f} (최대 {np.abs(E('ptot','mtot',xs)).max():.2f}) | {np.abs(E('pS','mS',xs)).mean():.2f} | {np.abs(E('pF','mF',xs)).mean():.2f} | {np.abs(E('pSf','mSf',xs)).mean():.2f} | {np.abs(Bt[idx]).mean():.2f} | {np.abs(Bf[idx]).mean():.2f} |")
    # 보정 shape 수를 줄이면
    print('\n## 보정 shape 수 (실모델 E2E 합 MAE %p, 가장 가까운 shape 포함 여부 무관하게 부분집합만 사용)')
    SUBS={'4 (꼭짓점)':[(49,768),(784,768),(196,384),(196,1536)],'5 (꼭짓점+가운데)':[(196,384),(196,768),(196,1536),(49,768),(400,768)],'5 (가운데만)':[(196,512),(196,896),(196,1152),(121,768),(400,768)],'14 (전체)':SH}
    for n,S in SUBS.items():
        e=[]
        for chip in CH:
            R=[r for r in load(chip) if (r['N'],r['d']) in S]; FR=[r for r in load_fus(chip) if (r['N'],r['d']) in S]
            e+=list(E('ptot','mtot',e2e(chip,R,FR,AG,hold=False)))
        print(f"| {n} | {np.abs(e).mean():.2f} (최대 {np.abs(e).max():.2f}) |")
    print('\n## 전체 MLP (fc1 · fc2 모두 sparse + 융합) 예측, 실모델 b1. 각 쪽 예측 최적 설정. % = 완전 dense (fc1 · fc2 dense + 별도 GELU) 모델 대비')
    print('| 칩 | 모델 | fc1 배율 | fc2 배율 | fc1 sparse µs | fc2 sparse µs | 융합 µs | 합 % |'); print('|'+'---|'*8)
    for x in EE:
        f=x['full']; print(f"| {NAME[x['chip']]} | {x['m']} | ×{f['g1']:.2f} | ×{f['g2']:.2f} | {f['fc1_S']:.0f} | {f['fc2_S']:.0f} | {f['F']:.0f} | {f['pct']:.1f} |")
    # 이득 지도: MLP 블록 배율 T_DU / T_SF (각 쪽 예측 최적), 보정 범위 안 (N 49 ~ 784, d 384 ~ 1536)
    NG=[49,98,147,197,257,394,577,784]; DG=[384,512,640,768,1024,1280,1536]; MAP={}
    for chip in CH:
        R=load(chip); P=fit(R,chip); F=fit_fus(load_fus(chip),chip); M=np.zeros((len(DG),len(NG)))
        for i,d in enumerate(DG):
            for j,N in enumerate(NG):
                s=best(P,chip,'fc1','s',N,d)+best(P,chip,'fc2','s',N,d)
                du=best(P,chip,'fc1','d',N,d)+best(P,chip,'fc2','d',N,d)+dFus(F,N,d,*FTILE[chip],chip)
                M[i,j]=du/s
        MAP[chip]=M.tolist()
    OUT['map']=dict(N=NG,d=DG,gain=MAP)
    json.dump(OUT,open(f'{IH}/sparse_model.json','w'),indent=1,default=float)
    print('\n## 이득 지도 (MLP 블록 T_DU ÷ T_SF), 칩별 범위:',{NAME[c]:f"×{np.min(m):.2f} ~ {np.max(m):.2f}" for c,m in MAP.items()})
    # ── 그림 ──
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    FN='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'; KR='DejaVu Sans'
    if os.path.exists(FN): fm.fontManager.addfont(FN); KR=fm.FontProperties(fname=FN).get_name()   # figure labels are Korean; install Noto Sans CJK to render them
    plt.rcParams.update({'font.family':KR,'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#8a8984','axes.grid':True,'grid.color':'#e6e5e0','axes.axisbelow':True,'figure.facecolor':'#fcfcfb','axes.facecolor':'#fcfcfb','savefig.dpi':150})
    COL={'orin':'#2a78d6','ada':'#eb6834','a6000':'#1baf7a','5090':'#6250d6'}
    f,(a1,a2)=plt.subplots(1,2,figsize=(11,4.3))
    for a,(p,m,t) in zip((a1,a2),(('ptot','mtot','(a) sparse fc1 + GELU 융합: DU 대비 E2E 지연 변화 %'),('pSf','mSf','(b) 공정 sparse 몫: 가장 빠른 dense 대비 %'))):
        for c in CH:
            xs=[x for x in EE if x['chip']==c]; a.scatter([pc(x,m) for x in xs],[pc(x,p) for x in xs],s=30,color=COL[c],edgecolor='#fcfcfb',lw=1,zorder=3,
                      label=f"{NAME[c]} (MAE {np.abs(E(p,m,xs)).mean():.2f}%p)")
        v=[pc(x,k) for x in EE for k in (p,m)]; lim=(min(v)-1,max(v)+1); a.plot(lim,lim,color='#222',lw=.8); a.set_xlim(lim); a.set_ylim(lim)
        a.set_xlabel('측정 %'); a.set_ylabel('예측 %'); a.set_title(t,fontsize=9.5,loc='left'); a.legend(fontsize=7.5,frameon=False)
    f.suptitle('sparse 이득 예측 모델: 합성 14 shape 로 보정, 실모델 5개 × 4칩 E2E (b1) 로 검증. 가장 가까운 합성 shape 는 보정에서 뺌',fontsize=9,x=0.01,ha='left')
    f.tight_layout(); f.savefig(f'{IH}/fig_gain_model.png'); plt.close(f)
    f,ax=plt.subplots(1,4,figsize=(14,3.4),sharey=True); vmax=max(np.max(m) for m in MAP.values())
    for a,c in zip(ax,CH):
        M=np.array(MAP[c]); im=a.imshow(M,origin='lower',cmap='Blues',vmin=1.0,vmax=vmax,aspect='auto')
        for i in range(len(DG)):
            for j in range(len(NG)): a.text(j,i,f'{M[i,j]:.2f}',ha='center',va='center',fontsize=6.5,color='#fff' if M[i,j]>1+0.6*(vmax-1) else '#222')
        a.set_xticks(range(len(NG))); a.set_xticklabels(NG,fontsize=7); a.set_yticks(range(len(DG))); a.set_yticklabels(DG,fontsize=7); a.grid(False)
        a.set_title(NAME[c],fontsize=9.5,loc='left'); a.set_xlabel('토큰 수 N')
    ax[0].set_ylabel('d (hidden = 4d)'); f.colorbar(im,ax=ax,fraction=0.015,label='MLP 블록 배율 (dense+별도 GELU ÷ sparse+융합)')
    f.suptitle('예측 이득 지도 (커널 단위, 각 쪽 예측 최적 설정, 보정 범위 N 49 ~ 784 · d 384 ~ 1536)',fontsize=9,x=0.01,ha='left')
    f.savefig(f'{IH}/fig_gain_map.png',bbox_inches='tight'); plt.close(f)

# ── 사전 등록 예측 (11/26): 측정 전에 µs 절감 예측을 파일로 고정한다 ──
#   python3 sparse_gain_model.py prereg <tiles.json> <out.json>
#   tiles.json = {칩: {키 (모델_b배치): 그리드 1위 타일}}. 보정은 합성 14 shape 전체 (v1 모델 그대로, 실모델 측정 안 씀).
SPEC={'deitS':(197,384,12),'deitB':(197,768,12),'vitL':(197,1024,24),'vitH':(257,1280,32),'mixerL':(196,1024,24),
      'beitB':(197,768,11),'deit3S':(197,384,12),'deit3L':(197,1024,24),'caitS24':(197,384,23)}   # 토큰/이미지, d, 플러그인 블록 수 (prep.log 의 '교체 n 블록')
def parse_tile(t):
    f1=t.split('_')[0]; g=3
    if 's' in f1: f1,g=f1.split('s'); g=int(g)
    bm,bn=map(int,f1.split('x')); return bm,bn,g
def predict_cell(P,F,chip,key,t):
    m,b=key.rsplit('_b',1); T,d,L=SPEC[m]; N=T*int(b); bm,bn,g=parse_tile(t)
    Ts=pred(P,q('fc1','s',N,d,bm,bn,g),chip); Td=pred(P,q('fc1','d',N,d,bm,bn,g),chip); dF=dFus(F,N,d,bm,bn,chip)
    return dict(N=N,d=d,L=L,tile=t,S_us=L*(Td-Ts),F_us=L*dF,SF_us=L*(Td-Ts+dF),in_range=N<=784)
if __name__=='__main__' and len(__import__('sys').argv)>1 and __import__('sys').argv[1]=='prereg':
    import sys,datetime,hashlib
    tiles=json.load(open(sys.argv[2])); out=dict(made=datetime.datetime.now().isoformat(timespec='seconds'),
        model='sparse_gain_model.py v1 (합성 14 shape 보정, 실모델 미사용)',script_md5=hashlib.md5(open(__file__,'rb').read()).hexdigest(),cells={})
    for chip,cs in tiles.items():
        P=fit(load(chip),chip); F=fit_fus(load_fus(chip),chip)
        out['cells'][chip]={k:predict_cell(P,F,chip,k,t) for k,t in cs.items()}
    json.dump(out,open(sys.argv[3],'w'),indent=1)
    for chip,cs in out['cells'].items(): print(chip,' '.join(f"{k}:{v['SF_us']:.0f}" for k,v in cs.items()))

# ── 사전 등록 채점: python3 sparse_gain_model.py score <prereg.json> ──
#   측정 = data/e2e/<칩>/<키>.fcn3.jsonl, 판마다 3빌드 중 최속. S+F = T(DU) − T(SF), S = T(DF) − T(SF), F = T(DU) − T(DF). % 는 측정 T(DU) 대비.
def measured(chip,key):
    f=f'{RAW}/{chip}/{key}.fcn3.jsonl'
    if not os.path.exists(f): return None
    D=C.defaultdict(dict)
    for l in open(f):
        r=json.loads(l); g=r.get('g')
        if isinstance(g,dict): D[r['c']][r['b']]=g['med']
    if not all(len(D[c])==3 for c in ('SF','DF','DU')): return None   # 11/26: 사전 등록 측정은 SF · DF · DU 세 판 (SU 없음)
    m={c:min(D[c].values())*1e3 for c in ('SF','DF','DU')}
    return dict(T=m['DU'],SF=m['DU']-m['SF'],S=m['DF']-m['SF'],F=m['DU']-m['DF'],
                spread=max((D['DU'][b]-D['SF'][b])/D['DU'][b]*100 for b in (1,2,3))-min((D['DU'][b]-D['SF'][b])/D['DU'][b]*100 for b in (1,2,3)))
if __name__=='__main__' and len(__import__('sys').argv)>2 and __import__('sys').argv[1]=='score':
    import sys
    PR=json.load(open(sys.argv[2])); rows=[]
    for chip,cs in PR['cells'].items():
        for k,p in cs.items():
            m=measured(chip,k)
            if m: rows.append(dict(chip=chip,key=k,b=int(k.rsplit('_b',1)[1]),p=p,m=m,pe=-p['SF_us']/m['T']*100,me=-m['SF']/m['T']*100))
    print(f'채점된 칸 {len(rows)} / {sum(len(c) for c in PR["cells"].values())}')
    if rows:
        e=lambda rs:np.array([r['pe']-r['me'] for r in rs])
        print('| 묶음 | 칸 | MAE %p | 최대 | 편향 (예측−측정) | 측정 빌드 폭 중앙 |'); print('|'+'---|'*6)
        groups=[('전체',rows)]+[(NAME[c],[r for r in rows if r['chip']==c]) for c in CH]+[(f'b{b}',[r for r in rows if r['b']==b]) for b in (1,2,4,8,16)]+[('보정 범위 안 (N≤784)',[r for r in rows if r['p']['in_range']]),('보정 범위 밖',[r for r in rows if not r['p']['in_range']])]
        for n,rs in groups:
            if rs: x=e(rs); print(f"| {n} | {len(rs)} | {np.abs(x).mean():.2f} | {np.abs(x).max():.2f} | {x.mean():+.2f} | {np.median([r['m']['spread'] for r in rs]):.2f} |")
        print('\n| 칩 | 키 | N | 예측 S+F µs | 측정 µs | 예측 % | 측정 % | S 예측/측정 µs | F 예측/측정 µs |'); print('|'+'---|'*9)
        for r in sorted(rows,key=lambda r:(r['chip'],r['key'])):
            print(f"| {NAME[r['chip']]} | {r['key']} | {r['p']['N']} | {r['p']['SF_us']:.0f} | {r['m']['SF']:.0f} | {r['pe']:.1f} | {r['me']:.1f} | {r['p']['S_us']:.0f}/{r['m']['S']:.0f} | {r['p']['F_us']:.0f}/{r['m']['F']:.0f} |")

# ── v2 (11/26): 최종 k5 로 계수 맞추기. 6.1 절에서 측정 전에 고정한 방식 그대로 ──
#   python3 sparse_gain_model.py calib <prereg_v1.json> <out_v2.json>
#   보정 전용 모델 (검증에 안 쓴 모델) 의 k5 측정 (SF · DF · DU) 으로 칩마다 κ_S · κ_F 를 최소제곱으로 구하고, v1 예측에 곱해 v2 를 만든다.
CAL={'deit3B':(197,768,12),'mixerB':(196,768,12),'vitB384':(577,768,12),'vitL384':(577,1024,24)}
if __name__=='__main__' and len(__import__('sys').argv)>3 and __import__('sys').argv[1]=='calib':
    import sys,datetime,hashlib
    SPEC.update(CAL); PR=json.load(open(sys.argv[2])); out=dict(made=datetime.datetime.now().isoformat(timespec='seconds'),
        model='v2 = v1 × κ (칩별 κ_S · κ_F, 보정 전용 모델 k5 측정으로 최소제곱)',kappa={},calib={},cells={})
    for chip in CH:
        P=fit(load(chip),chip); F=fit_fus(load_fus(chip),chip); rows=[]
        for m in CAL:
            for b in (1,2,4):
                k=f'{m}_b{b}'; mm=measured(chip,k)
                f=f'{RAW}/{chip}/{k}.fcn3.jsonl'
                if not mm or not os.path.exists(f): continue
                t=json.loads(open(f).readline())['tile']; p=predict_cell(P,F,chip,k,t); rows.append((k,p,mm))
        if not rows: continue
        vS=np.array([p['S_us'] for _,p,_ in rows]); Sm=np.array([m['S'] for *_,m in rows]); vF=np.array([p['F_us'] for _,p,_ in rows]); Fm=np.array([m['F'] for *_,m in rows])
        kS=float(np.dot(vS,Sm)/np.dot(vS,vS)); kF=float(np.dot(vF,Fm)/np.dot(vF,vF))
        out['kappa'][chip]=dict(S=kS,F=kF,n=len(rows)); out['calib'][chip]={k:dict(S_v1=p['S_us'],F_v1=p['F_us'],S_m=m['S'],F_m=m['F']) for k,p,m in rows}
        out['cells'][chip]={}
        for k,p in PR['cells'][chip].items():
            c2=dict(p); c2['S_us']=kS*p['S_us']; c2['F_us']=kF*p['F_us']; c2['SF_us']=c2['S_us']+c2['F_us']; out['cells'][chip][k]=c2
        print(f"{NAME[chip]}: κ_S {kS:.3f} κ_F {kF:.3f} (보정 {len(rows)}칸)")
    json.dump(out,open(sys.argv[3],'w'),indent=1)

# ── 구조식 (12/15, 사후 분석): 1/2 을 식에 직접 넣은 3계수 판 ──
#   python3 sparse_gain_model.py reduced <prereg_v1.json> <prereg_v3.json>
#   fc1 커널 시간 (칩마다 a · t · m 세 계수, 모든 타일 · stage 공통, 합성 14 shape 의 BK 64 설정으로 맞춤):
#     T_dense  = a + R·K·( t·BM·BN       + m·(BM+BN) )      t 항 = 텐서 연산 (SM 당 곱셈 수 R·BM·BN·K 에 비례), m 항 = 데이터 이동
#     T_sparse = a + R·K·( (t/2)·BM·BN   + m·(BM+BN) )      2:4 는 텐서 항만 절반으로 줄인다. a · m 은 그대로
#     → fc1 sparse 절감 (블록당) = (t/2) · R·K·BM·BN
#   단위: t = µs / 10^7 (R·K·BM·BN),  m = µs / 10^5 (R·K·(BM+BN)).  융합 항은 기존 판 (v1 · v3) 을 그대로 쓴다.
def red_feat(r,chip):
    R=math.ceil(math.ceil(r['M']/r['bm'])*math.ceil(npad(r['N'])/r['bn'])/CH[chip]); return [1,R*r['K']*r['bm']*r['bn']/1e7*(0.5 if r['mode']=='s' else 1),R*r['K']*(r['bm']+r['bn'])/1e5]
def red_fit(chip,shapes=None):
    R=[r for r in load(chip) if r['layer']=='fc1' and r['bk']==64 and r['sk']==1 and (shapes is None or (r['N'],r['d']) in shapes)]
    A=np.array([red_feat(r,chip) for r in R]); y=np.array([r['t'] for r in R]); w=1/y; c=np.linalg.lstsq(A*w[:,None],y*w,rcond=None)[0]
    return c,float(np.abs((A@c-y)/y).mean())
def red_S(c,chip,key,t):
    m,b=key.rsplit('_b',1); T,d,L=SPEC[m]; N=T*int(b); bm,bn,g=parse_tile(t)
    return L*(float(np.dot(c,red_feat(q('fc1','d',N,d,bm,bn,g),chip)))-float(np.dot(c,red_feat(q('fc1','s',N,d,bm,bn,g),chip))))
if __name__=='__main__' and len(__import__('sys').argv)>3 and __import__('sys').argv[1]=='reduced':
    import sys
    SPEC.update(CAL); V1=json.load(open(sys.argv[2])); V3=json.load(open(sys.argv[3])); rows=[]; print('| 칩 | a (µs) | t | m | 합성 설정별 시간 MAPE % | κ (보정 전용 12칸) |'); print('|'+'---|'*6)
    for chip in CH:
        c,mape=red_fit(chip); pr=[]
        for m in CAL:
            for b in (1,2,4):
                k=f'{m}_b{b}'; mm=measured(chip,k)
                if mm: pr.append((red_S(c,chip,k,json.loads(open(f'{RAW}/{chip}/{k}.fcn3.jsonl').readline())['tile']),mm['S']))
        p,s=np.array(pr).T; kap=float(p@s/(p@p)); print(f'| {NAME[chip]} | {c[0]:.2f} | {c[1]:.2f} | {c[2]:.2f} | {mape*100:.1f} | {kap:.2f} |')
        for k,p1 in V1['cells'][chip].items():
            mm=measured(chip,k)
            if not mm: continue
            p3=V3['cells'].get(chip,{}).get(k); clean=p3 is not None and k not in V3['already_measured'][chip]
            rows.append(dict(chip=chip,S=red_S(c,chip,k,p1['tile']),kap=kap,p1=p1,p3=p3,m=mm,clean=clean,narrow=p1['tile'].startswith('128x32')))
    E=lambda rs,f:np.mean([abs(f(r)-r['m']['SF'])/r['m']['T']*100 for r in rs]); cl=[r for r in rows if r['clean']]
    print(f"\n| 채점 | 칸 | 설정별 계수 (기존) | 구조식 3계수 |\n|---|---|---|---|")
    print(f"| 합성 보정만, S+F (융합 = v1) | {len(rows)} | {E(rows,lambda r:r['p1']['SF_us']):.2f} | {E(rows,lambda r:r['S']+r['p1']['F_us']):.2f} |")
    for nm,rs in (('  그중 fc1 타일 128x32 아닌 칸',[r for r in rows if not r['narrow']]),('  그중 fc1 타일 128x32',[r for r in rows if r['narrow']])):
        print(f"| {nm} | {len(rs)} | {E(rs,lambda r:r['p1']['SF_us']):.2f} | {E(rs,lambda r:r['S']+r['p1']['F_us']):.2f} |")
    print(f"| 고정 뒤 측정 칸, κ 적용, S+F (융합 = v3) | {len(cl)} | {E(cl,lambda r:r['p3']['SF_us']):.2f} | {E(cl,lambda r:r['kap']*r['S']+r['p3']['F_us']):.2f} |")
    print(f"| 같은 칸, κ 없이 | {len(cl)} | – | {E(cl,lambda r:r['S']+r['p3']['F_us']):.2f} |")
