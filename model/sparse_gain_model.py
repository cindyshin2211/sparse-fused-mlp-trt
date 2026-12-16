# sparse_gain_model.py — predicts how much faster the kernel gets with sparse fc1 (and GELU fusion) than its own dense, unfused version.
#   It predicts the size of the gain (us, %) against the dense version of the same kernel, not the win or loss against TensorRT.
#   Modes: (no argument) fit and validate on batch-1 cells; prereg <tiles.json> <out.json>; score <prereg.json>; calib <prereg_v1.json> <out_v2.json>;
#          reduced <prereg_v1.json> <prereg_v3.json>.
#
#   Model (calibrated once per GPU, using only kernel measurements on 14 synthetic MLP shapes):
#     (1) GEMM time, one line per configuration k (layer, dense/sparse, tile BMxBN, stages, BK, split-K s)
#          T_k = a_k + b_k * R * K/s ,   R = ceil( ceil(M/BM) * ceil(N/BN) * s / #SM )   (M = output features, N = tokens, K = input features)
#     (2) GELU fusion saving (positive = fused is faster)
#          dF = (alpha + beta*H) - gamma * R*BM*BN ,  H = N*4d*2 bytes (fc1 output).  First term = separate GELU kernel, second term = extra time of the GELU epilogue
#     (3) MLP block: T_SF = T_s(fc1) + T_s(fc2),  T_DU = T_d(fc1) + dF + T_d(fc2),   end-to-end saving = L blocks x (T_DU - T_SF)
#   Calibration data: data/calib/gemm_<gpu>.jsonl, gemm_k32_<gpu>.jsonl (fc1 / fc2 us per configuration), data/calib/fusion_<gpu>.jsonl (SF, SU)
#   Validation data: ../results/ablation_2x2.json + data/e2e/<gpu>/*.fcn3.jsonl (end-to-end 2x2 of five models on four GPUs, batch 1)
#   Output: sparse_model.json, fig_gain_model.png, fig_gain_map.png; tables on stdout
import json,math,os,statistics as st,collections as C
import numpy as np
IH=os.path.dirname(os.path.abspath(__file__)); SA=os.path.join(IH,'data/calib'); RAW=os.path.join(IH,'data/e2e')
CH={'orin':16,'ada':22,'a6000':84,'5090':170}; NAME={'orin':'Orin','ada':'Ada','a6000':'A6000','5090':'5090'}
SH=[(49,768),(121,768),(196,768),(324,768),(400,768),(784,768),(196,384),(196,512),(196,640),(196,896),(196,1024),(196,1152),(196,1280),(196,1536)]
F1=["128x128:3","128x64:3","128x32:3","64x64:3","128x64:4","128x32:4","64x64:4","128x128:3","128x128:4","128x64:3"]
F2=["64x64_s3","64x32_s3","128x64_s3","128x128_s3","256x64_s3","64x64_s4","64x32_s4","128x64_s4","128x128_s4","256x64_s4"]
F1k=["128x128:4","128x128:5","128x64:4","128x64:5","128x32:4","64x64:4","64x64:5"]; F2k=["128x128_s4","128x128_s5","128x64_s4","128x64_s5","64x64_s4","64x32_s4","256x64_s4"]
MOD={'deitS':(197,384,12),'deitB':(197,768,12),'vitL':(197,1024,24),'vitH':(257,1280,32),'mixerL':(196,1024,24)}   # tokens, d, number of blocks (batch 1)
NEAR={'deitS':(196,384),'deitB':(196,768),'vitL':(196,1024),'vitH':(196,1280),'mixerL':(196,1024)}               # nearest synthetic shape, held out during validation
DK=[(128,64,4,32),(128,64,5,32),(128,128,4,32),(64,64,4,32)]   # fair-dense candidates measured on the real models (DK1-DK4)
FTILE={'orin':(128,128),'ada':(128,128),'a6000':(128,128),'5090':(128,64)}   # fixed tile of the fusion calibration data
npad=lambda N:(N+7)//8*8
def cfg(s):
    s=s.replace('_s',':'); t,g=s.split(':'); bm,bn=map(int,t.split('x')); return bm,bn,int(g)

# -- calibration data --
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
            if p in x and all('gelu' in u for u in x[p]): add(N,d,'fc2','s',F2[i],64,2,med(p,'gelu')+med(p,'fc2'))   # split-K 2: partial sums + reduction kernel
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

# -- (1) GEMM time model --
def RK(r,chip):
    R=math.ceil(math.ceil(r['M']/r['bm'])*math.ceil(npad(r['N'])/r['bn'])*r['sk']/CH[chip]); return R,R*r['K']/r['sk']/1e3
key=lambda r:(r['layer'],r['mode'],r['bm'],r['bn'],r['stg'],r['bk'],r['sk'])
def fit(rows,chip):
    G=C.defaultdict(list)
    for r in rows: G[key(r)].append(r)
    P={}
    for k,s in G.items():
        y=np.array([r['t'] for r in s]); A=np.array([[1,RK(r,chip)[1]] for r in s]); w=1/y   # least squares on relative error
        P[k]=np.linalg.lstsq(A*w[:,None],y*w,rcond=None)[0]
    return P
def pred(P,r,chip): a,b=P[key(r)]; return max(a+b*RK(r,chip)[1],0.5)
def q(layer,mode,N,d,bm,bn,g,bk=64,sk=1):
    M,K=(4*d,d) if layer=='fc1' else (d,4*d); return dict(layer=layer,mode=mode,bm=bm,bn=bn,stg=g,bk=bk,sk=sk,M=M,K=K,N=N)
def best(P,chip,layer,mode,N,d):
    c=[pred(P,q(layer,mode,N,d,*k[2:]),chip) for k in P if k[0]==layer and k[1]==mode]; return min(c)

# -- (2) fusion model --
H_MB=lambda N,d:N*4*d*2/1e6
def epiw(N,d,bm,bn,chip): R=math.ceil(math.ceil(4*d/bm)*math.ceil(npad(N)/bn)/CH[chip]); return R*bm*bn/1e3
def fit_fus(rows,chip):
    bm,bn=FTILE[chip]; A=np.array([[1,H_MB(r['N'],r['d'])] for r in rows]); ab=np.linalg.lstsq(A,[r['gelu'] for r in rows],rcond=None)[0]
    e=np.array([epiw(r['N'],r['d'],bm,bn,chip) for r in rows]); return dict(a=float(ab[0]),b=float(ab[1]),c=float(np.dot(e,[r['epi'] for r in rows])/np.dot(e,e)))
dFus=lambda F,N,d,bm,bn,chip:F['a']+F['b']*H_MB(N,d)-F['c']*epiw(N,d,bm,bn,chip)

# -- validation 1: kernel level, leave one shape out --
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
    for x in o:   # baseline: mean measurement of the other shapes on the same GPU and layer
        x['base']=np.mean([y['meas'] for y in o if y['layer']==x['layer'] and y is not x])
    fo=[]
    for r in FR:
        F=fit_fus([z for z in FR if z is not r],chip); fo.append((dFus(F,r['N'],r['d'],*FTILE[chip],chip),r['dF']))
    return o,fo

# -- validation 2: real models end to end (the nearest synthetic shape is held out of the calibration) --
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
        # Full MLP (fc2 sparse as well): best configuration on each side. Denominator = time of the fully dense model (measured DU + predicted fc2 dense - sparse)
        P2=fit(R,chip); F2_=fit_fus(FR,chip)
        s1,d1=best(P2,chip,'fc1','s',N,d),best(P2,chip,'fc1','d',N,d); s2,d2=best(P2,chip,'fc2','s',N,d),best(P2,chip,'fc2','d',N,d)
        fF=dFus(F2_,N,d,bm,bn,chip)
        Tfull=T+L*(d2-s2)   # DU was measured with a sparse fc2, so add the time of making fc2 dense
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
    print('## Kernel level (leave one shape out): absolute error of the per-layer sparse speedup (best dense / best sparse)')
    print('| GPU | calibration points | fc1 model | fc1 baseline | fc2 model | fc2 baseline | measured speedup range | fusion saving MAE (us) | measured fusion range (us) |'); print('|'+'---|'*9)
    for chip,ko,fo in KL:
        f=lambda lay,k:np.mean([abs(x[k]-x['meas']) for x in ko if x['layer']==lay])
        print(f"| {NAME[chip]} | {OUT[chip]['n_cal']} | {f('fc1','pred'):.3f} | {f('fc1','base'):.3f} | {f('fc2','pred'):.3f} | {f('fc2','base'):.3f} | ×{min(x['meas'] for x in ko):.2f} ~ {max(x['meas'] for x in ko):.2f} | {np.mean([abs(a-b) for a,b in fo]):.2f} | {min(b for a,b in fo):.1f} ~ {max(b for a,b in fo):.1f} |")
    print('\n## Real models end to end (batch 1, nearest synthetic shape held out). us = one inference, % = relative to DU (dense + separate GELU)')
    print('| GPU | model | DU us | fc1 sparse saving pred/meas us | fusion saving pred/meas us | sum pred/meas us | sum % pred/meas | fair sparse share % pred/meas |'); print('|'+'---|'*8)
    for x in EE:
        print(f"| {NAME[x['chip']]} | {x['m']} | {x['T']:.0f} | {x['pS']:.0f} / {x['mS']:.0f} | {x['pF']:.0f} / {x['mF']:.0f} | {x['ptot']:.0f} / {x['mtot']:.0f} | {-x['ptot']/x['T']*100:.1f} / {-x['mtot']/x['T']*100:.1f} | {-x['pSf']/x['T']*100:.1f} / {-x['mSf']/x['T']*100:.1f} |")
    E=lambda a,b,xs:np.array([pc(x,a)-pc(x,b) for x in xs])
    B=lambda b,xs:np.array([pc(x,b)-np.mean([pc(y,b) for y in xs if y['chip']==x['chip'] and y is not x]) for x in xs])
    print('\n| GPU | sum (S+F) MAE pp | fc1 sparse MAE | fusion MAE | fair sparse share MAE | baseline sum | baseline fair |'); print('|'+'---|'*7)
    for c in list(CH)+['All']:
        xs=[x for x in EE if c=='All' or x['chip']==c]; ys=EE
        Bt=B('mtot',ys); Bf=B('mSf',ys); idx=[i for i,x in enumerate(ys) if c=='All' or x['chip']==c]
        print(f"| {NAME.get(c,c)} | {np.abs(E('ptot','mtot',xs)).mean():.2f} (max {np.abs(E('ptot','mtot',xs)).max():.2f}) | {np.abs(E('pS','mS',xs)).mean():.2f} | {np.abs(E('pF','mF',xs)).mean():.2f} | {np.abs(E('pSf','mSf',xs)).mean():.2f} | {np.abs(Bt[idx]).mean():.2f} | {np.abs(Bf[idx]).mean():.2f} |")
    # fewer calibration shapes
    print('\n## Number of calibration shapes (real-model end-to-end sum MAE pp, using only the listed subset)')
    SUBS={'4 (corners)':[(49,768),(784,768),(196,384),(196,1536)],'5 (corners + center)':[(196,384),(196,768),(196,1536),(49,768),(400,768)],'5 (center only)':[(196,512),(196,896),(196,1152),(121,768),(400,768)],'14 (all)':SH}
    for n,S in SUBS.items():
        e=[]
        for chip in CH:
            R=[r for r in load(chip) if (r['N'],r['d']) in S]; FR=[r for r in load_fus(chip) if (r['N'],r['d']) in S]
            e+=list(E('ptot','mtot',e2e(chip,R,FR,AG,hold=False)))
        print(f"| {n} | {np.abs(e).mean():.2f} (max {np.abs(e).max():.2f}) |")
    print('\n## Full MLP (fc1 and fc2 sparse + fusion) prediction, real models, batch 1. Best predicted configuration on each side. % = relative to the fully dense model (dense fc1 and fc2 + separate GELU)')
    print('| GPU | model | fc1 speedup | fc2 speedup | fc1 sparse us | fc2 sparse us | fusion us | sum % |'); print('|'+'---|'*8)
    for x in EE:
        f=x['full']; print(f"| {NAME[x['chip']]} | {x['m']} | ×{f['g1']:.2f} | ×{f['g2']:.2f} | {f['fc1_S']:.0f} | {f['fc2_S']:.0f} | {f['F']:.0f} | {f['pct']:.1f} |")
    # gain map: MLP block speedup T_DU / T_SF (best predicted configuration on each side), inside the calibration range (N 49 to 784, d 384 to 1536)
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
    print('\n## Gain map (MLP block T_DU / T_SF), range per GPU:',{NAME[c]:f"x{np.min(m):.2f} to {np.max(m):.2f}" for c,m in MAP.items()})
    # -- figures --
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#8a8984','axes.grid':True,'grid.color':'#e6e5e0','axes.axisbelow':True,'figure.facecolor':'#fcfcfb','axes.facecolor':'#fcfcfb','savefig.dpi':150})
    COL={'orin':'#2a78d6','ada':'#eb6834','a6000':'#1baf7a','5090':'#6250d6'}
    f,(a1,a2)=plt.subplots(1,2,figsize=(11,4.3))
    for a,(p,m,t) in zip((a1,a2),(('ptot','mtot','(a) sparse fc1 + GELU fusion: end-to-end latency change vs DU, %'),('pSf','mSf','(b) fair sparse share: vs the fastest dense, %'))):
        for c in CH:
            xs=[x for x in EE if x['chip']==c]; a.scatter([pc(x,m) for x in xs],[pc(x,p) for x in xs],s=30,color=COL[c],edgecolor='#fcfcfb',lw=1,zorder=3,
                      label=f"{NAME[c]} (MAE {np.abs(E(p,m,xs)).mean():.2f}%p)")
        v=[pc(x,k) for x in EE for k in (p,m)]; lim=(min(v)-1,max(v)+1); a.plot(lim,lim,color='#222',lw=.8); a.set_xlim(lim); a.set_ylim(lim)
        a.set_xlabel('measured %'); a.set_ylabel('predicted %'); a.set_title(t,fontsize=9.5,loc='left'); a.legend(fontsize=7.5,frameon=False)
    f.suptitle('Sparse gain model: calibrated on 14 synthetic shapes, validated end to end on 5 models x 4 GPUs (batch 1). Nearest synthetic shape held out',fontsize=9,x=0.01,ha='left')
    f.tight_layout(); f.savefig(f'{IH}/fig_gain_model.png'); plt.close(f)
    f,ax=plt.subplots(1,4,figsize=(14,3.4),sharey=True); vmax=max(np.max(m) for m in MAP.values())
    for a,c in zip(ax,CH):
        M=np.array(MAP[c]); im=a.imshow(M,origin='lower',cmap='Blues',vmin=1.0,vmax=vmax,aspect='auto')
        for i in range(len(DG)):
            for j in range(len(NG)): a.text(j,i,f'{M[i,j]:.2f}',ha='center',va='center',fontsize=6.5,color='#fff' if M[i,j]>1+0.6*(vmax-1) else '#222')
        a.set_xticks(range(len(NG))); a.set_xticklabels(NG,fontsize=7); a.set_yticks(range(len(DG))); a.set_yticklabels(DG,fontsize=7); a.grid(False)
        a.set_title(NAME[c],fontsize=9.5,loc='left'); a.set_xlabel('tokens N')
    ax[0].set_ylabel('d (hidden = 4d)'); f.colorbar(im,ax=ax,fraction=0.015,label='MLP block speedup (dense + separate GELU / sparse + fused)')
    f.suptitle('Predicted gain map (kernel level, best predicted configuration on each side, calibration range N 49 to 784, d 384 to 1536)',fontsize=9,x=0.01,ha='left')
    f.savefig(f'{IH}/fig_gain_map.png',bbox_inches='tight'); plt.close(f)

# -- pre-registered predictions: freeze the predicted savings (us) in a file before measuring --
#   python3 sparse_gain_model.py prereg <tiles.json> <out.json>
#   tiles.json = {gpu: {key (model_b<batch>): tile chosen by the grid search}}. Calibration uses all 14 synthetic shapes and no real-model measurement.
SPEC={'deitS':(197,384,12),'deitB':(197,768,12),'vitL':(197,1024,24),'vitH':(257,1280,32),'mixerL':(196,1024,24),
      'beitB':(197,768,11),'deit3S':(197,384,12),'deit3L':(197,1024,24),'caitS24':(197,384,23)}   # tokens per image, d, number of blocks replaced by the plugin (the 'replaced n blocks' line of surg_res3.py)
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
        model='sparse_gain_model.py v1 (calibrated on 14 synthetic shapes, no real-model measurement)',script_md5=hashlib.md5(open(__file__,'rb').read()).hexdigest(),cells={})
    for chip,cs in tiles.items():
        P=fit(load(chip),chip); F=fit_fus(load_fus(chip),chip)
        out['cells'][chip]={k:predict_cell(P,F,chip,k,t) for k,t in cs.items()}
    json.dump(out,open(sys.argv[3],'w'),indent=1)
    for chip,cs in out['cells'].items(): print(chip,' '.join(f"{k}:{v['SF_us']:.0f}" for k,v in cs.items()))

# -- scoring of pre-registered predictions: python3 sparse_gain_model.py score <prereg.json> --
#   Measurement = data/e2e/<gpu>/<key>.fcn3.jsonl, fastest of three builds per variant. S+F = T(DU) - T(SF), S = T(DF) - T(SF), F = T(DU) - T(DF). % is relative to the measured T(DU).
def measured(chip,key):
    f=f'{RAW}/{chip}/{key}.fcn3.jsonl'
    if not os.path.exists(f): return None
    D=C.defaultdict(dict)
    for l in open(f):
        r=json.loads(l); g=r.get('g')
        if isinstance(g,dict): D[r['c']][r['b']]=g['med']
    if not all(len(D[c])==3 for c in ('SF','DF','DU')): return None   # these cells are measured with the three variants SF, DF, DU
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
    print(f'scored cells {len(rows)} / {sum(len(c) for c in PR["cells"].values())}')
    if rows:
        e=lambda rs:np.array([r['pe']-r['me'] for r in rs])
        print('| group | cells | MAE pp | max | bias (pred - meas) | median build spread |'); print('|'+'---|'*6)
        groups=[('All',rows)]+[(NAME[c],[r for r in rows if r['chip']==c]) for c in CH]+[(f'b{b}',[r for r in rows if r['b']==b]) for b in (1,2,4,8,16)]+[('inside calibration range (N<=784)',[r for r in rows if r['p']['in_range']]),('outside calibration range',[r for r in rows if not r['p']['in_range']])]
        for n,rs in groups:
            if rs: x=e(rs); print(f"| {n} | {len(rs)} | {np.abs(x).mean():.2f} | {np.abs(x).max():.2f} | {x.mean():+.2f} | {np.median([r['m']['spread'] for r in rs]):.2f} |")
        print('\n| GPU | key | N | predicted S+F us | measured us | predicted % | measured % | S pred/meas us | F pred/meas us |'); print('|'+'---|'*9)
        for r in sorted(rows,key=lambda r:(r['chip'],r['key'])):
            print(f"| {NAME[r['chip']]} | {r['key']} | {r['p']['N']} | {r['p']['SF_us']:.0f} | {r['m']['SF']:.0f} | {r['pe']:.1f} | {r['me']:.1f} | {r['p']['S_us']:.0f}/{r['m']['S']:.0f} | {r['p']['F_us']:.0f}/{r['m']['F']:.0f} |")

# -- v2: scale the v1 predictions to the final kernel --
#   python3 sparse_gain_model.py calib <prereg_v1.json> <out_v2.json>
#   End-to-end measurements (SF, DF, DU) of calibration-only models (not used for validation) give one least-squares scale per GPU for S (kappa_S) and one for F (kappa_F);
#   v2 = v1 times these scales.
CAL={'deit3B':(197,768,12),'mixerB':(196,768,12),'vitB384':(577,768,12),'vitL384':(577,1024,24)}
if __name__=='__main__' and len(__import__('sys').argv)>3 and __import__('sys').argv[1]=='calib':
    import sys,datetime,hashlib
    SPEC.update(CAL); PR=json.load(open(sys.argv[2])); out=dict(made=datetime.datetime.now().isoformat(timespec='seconds'),
        model='v2 = v1 x kappa (kappa_S and kappa_F per GPU, least squares on calibration-only models)',kappa={},calib={},cells={})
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
        print(f"{NAME[chip]}: κ_S {kS:.3f} κ_F {kF:.3f} ({len(rows)} calibration cells)")
    json.dump(out,open(sys.argv[3],'w'),indent=1)

# -- structural form (post-hoc analysis): three coefficients, with the factor 1/2 written into the equation --
#   python3 sparse_gain_model.py reduced <prereg_v1.json> <prereg_v3.json>
#   fc1 kernel time (three coefficients a, t, m per GPU, shared by all tiles and stage counts, fitted on the BK 64 configurations of the 14 synthetic shapes):
#     T_dense  = a + R*K*( t*BM*BN       + m*(BM+BN) )      t term = tensor-core work (proportional to the multiplications per SM, R*BM*BN*K), m term = data movement
#     T_sparse = a + R*K*( (t/2)*BM*BN   + m*(BM+BN) )      2:4 halves only the tensor term; a and m are unchanged
#     -> fc1 sparse saving per block = (t/2) * R*K*BM*BN
#   Units: t = us / 10^7 (R*K*BM*BN),  m = us / 10^5 (R*K*(BM+BN)).  The fusion term is taken from the existing predictions (v1, v3).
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
    SPEC.update(CAL); V1=json.load(open(sys.argv[2])); V3=json.load(open(sys.argv[3])); rows=[]; print('| GPU | a (us) | t | m | per-configuration time MAPE % (synthetic) | kappa (12 calibration-only cells) |'); print('|'+'---|'*6)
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
    print(f"\n| scoring | cells | per-configuration coefficients | structural form, 3 coefficients |\n|---|---|---|---|")
    print(f"| synthetic calibration only, S+F (fusion = v1) | {len(rows)} | {E(rows,lambda r:r['p1']['SF_us']):.2f} | {E(rows,lambda r:r['S']+r['p1']['F_us']):.2f} |")
    for nm,rs in (('  of which fc1 tile is not 128x32',[r for r in rows if not r['narrow']]),('  of which fc1 tile is 128x32',[r for r in rows if r['narrow']])):
        print(f"| {nm} | {len(rs)} | {E(rs,lambda r:r['p1']['SF_us']):.2f} | {E(rs,lambda r:r['S']+r['p1']['F_us']):.2f} |")
    print(f"| cells measured after freezing, with kappa, S+F (fusion = v3) | {len(cl)} | {E(cl,lambda r:r['p3']['SF_us']):.2f} | {E(cl,lambda r:r['kap']*r['S']+r['p3']['F_us']):.2f} |")
    print(f"| same cells, without kappa | {len(cl)} | - | {E(cl,lambda r:r['S']+r['p3']['F_us']):.2f} |")
