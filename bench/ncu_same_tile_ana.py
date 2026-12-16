# ncu_same_tile_ana.py <res dir> <key> — summarize the two CSV files written by ncu_same_tile.sh.
#   Dense fc1 = DenseGemmWithEpilogueVisitor kernels, sparse fc1 = SparseGemm kernels with the same grid. Median over the second inference (last half of the rows).
import csv,io,sys,statistics as st,re
def load(f):
    L=open(f,errors='ignore').read().splitlines(); i=[n for n,l in enumerate(L) if l.startswith('"ID"')][0]
    R=list(csv.DictReader(io.StringIO('\n'.join(L[i:])))); R=[r for r in R if r.get('ID','').isdigit()]
    return R[len(R)//2:]
num=lambda s: float(s.replace(',','')) if s and re.match(r'^-?[\d.,]+$',s) else None
d,k=sys.argv[1:3]; S=load(f'{d}/{k}.ncst.SF.csv'); D=load(f'{d}/{k}.ncst.DF.csv')
fd=[r for r in D if 'DenseGemmWithEpilogueVisitor' in r['Kernel Name']]; gd={r['launch__grid_size'] for r in fd}
fs=[r for r in S if 'SparseGemm' in r['Kernel Name'] and r['launch__grid_size'] in gd]   # sparse fc1 = sparse kernels whose grid equals the dense fc1 grid (fc2 has a different grid)
M={'t':'gpu__time_duration.sum','tc':'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active','l2':'lts__t_sectors_srcunit_tex_op_read.sum',
   'ls':'smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct','bar':'smsp__warp_issue_stalled_barrier_per_warp_active.pct','mt':'smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct',
   'act':'sm__cycles_active.avg','el':'sm__cycles_elapsed.avg','grid':'launch__grid_size','tinst':'sm__inst_executed_pipe_tensor.sum','inst':'smsp__inst_executed.sum'}
def med(R,key): v=[num(r.get(M[key],'')) for r in R]; v=[x for x in v if x is not None]; return st.median(v) if v else float('nan')
a={x:med(fs,x) for x in M}; b={x:med(fd,x) for x in M}
u=1e-3 if a['t']>1e3 else 1
ts,td=a['t']*u,b['t']*u; bs,bd=ts*a['tc']/100,td*b['tc']/100
print(f"{k}: fc1 kernels sparse {len(fs)} dense {len(fd)} | time us sparse {ts:.1f} dense {td:.1f} (×{td/ts:.2f}) | tensor busy {bs:.1f} / {bd:.1f} (×{bs/bd:.2f}) | rest {ts-bs:.1f} / {td-bd:.1f} | "
      f"tensor inst ratio ×{a['tinst']/b['tinst']:.2f} | L2 read ratio ×{a['l2']/b['l2']:.2f} | long-sb {a['ls']:.1f} / {b['ls']:.1f}% | barrier {a['bar']:.1f} / {b['bar']:.1f}% | math-throttle {a['mt']:.1f} / {b['mt']:.1f}% | grid {a['grid']:.0f} / {b['grid']:.0f} | SM active {a['act']/a['el']*100:.0f} / {b['act']/b['el']*100:.0f}%")
