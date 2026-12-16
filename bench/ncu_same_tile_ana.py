# ncu_same_tile_ana.py <res dir> <key> — summarize the two CSV files written by ncu_same_tile.sh.
#   (original development notes below, in Korean)
# ncst_ana.py <res 폴더> <키> — dense fc1 = DenseGemmWithEpilogueVisitor, sparse fc1 = 같은 grid 의 SparseGemm 커널. 두 번째 추론 (뒤 절반) 의 중앙값.
import csv,io,sys,statistics as st,re
def load(f):
    L=open(f,errors='ignore').read().splitlines(); i=[n for n,l in enumerate(L) if l.startswith('"ID"')][0]
    R=list(csv.DictReader(io.StringIO('\n'.join(L[i:])))); R=[r for r in R if r.get('ID','').isdigit()]
    return R[len(R)//2:]
num=lambda s: float(s.replace(',','')) if s and re.match(r'^-?[\d.,]+$',s) else None
d,k=sys.argv[1:3]; S=load(f'{d}/{k}.ncst.SF.csv'); D=load(f'{d}/{k}.ncst.DF.csv')
fd=[r for r in D if 'DenseGemmWithEpilogueVisitor' in r['Kernel Name']]; gd={r['launch__grid_size'] for r in fd}
fs=[r for r in S if 'SparseGemm' in r['Kernel Name'] and r['launch__grid_size'] in gd]   # sparse fc1 = dense fc1 과 grid 가 같은 sparse 커널 (fc2 는 grid 가 다름)
M={'t':'gpu__time_duration.sum','tc':'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active','l2':'lts__t_sectors_srcunit_tex_op_read.sum',
   'ls':'smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct','bar':'smsp__warp_issue_stalled_barrier_per_warp_active.pct','mt':'smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct',
   'act':'sm__cycles_active.avg','el':'sm__cycles_elapsed.avg','grid':'launch__grid_size','tinst':'sm__inst_executed_pipe_tensor.sum','inst':'smsp__inst_executed.sum'}
def med(R,key): v=[num(r.get(M[key],'')) for r in R]; v=[x for x in v if x is not None]; return st.median(v) if v else float('nan')
a={x:med(fs,x) for x in M}; b={x:med(fd,x) for x in M}
u=1e-3 if a['t']>1e3 else 1
ts,td=a['t']*u,b['t']*u; bs,bd=ts*a['tc']/100,td*b['tc']/100
print(f"{k}: fc1 커널 수 sparse {len(fs)} dense {len(fd)} | 시간 µs sparse {ts:.1f} dense {td:.1f} (×{td/ts:.2f}) | 텐서 바쁜 {bs:.1f} / {bd:.1f} (×{bs/bd:.2f}) | 나머지 {ts-bs:.1f} / {td-bd:.1f} | "
      f"텐서 명령 수 비 ×{a['tinst']/b['tinst']:.2f} | L2 읽기 비 ×{a['l2']/b['l2']:.2f} | long-sb {a['ls']:.1f} / {b['ls']:.1f}% | barrier {a['bar']:.1f} / {b['bar']:.1f}% | math-throttle {a['mt']:.1f} / {b['mt']:.1f}% | grid {a['grid']:.0f} / {b['grid']:.0f} | SM 활성 {a['act']/a['el']*100:.0f} / {b['act']/b['el']*100:.0f}%")
