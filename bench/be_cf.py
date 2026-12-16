#!/usr/bin/env python3
# be_cf.py <in.onnx> <out.plan> [plugin.so] — build a TensorRT engine (FP16, SPARSE_WEIGHTS).
#   BREAK=1: also mark each fc1 output (bias Add, or MatMul if there is none) as a network output, which breaks the GELU fusion.
#   SPJ=<path>: write one JSON line with the (Sparsity) Found/Chose lines of the build log and the number of sparse kernels in the engine inspector.
#   NOSPARSE=1: do not set SPARSE_WEIGHTS (dense TensorRT). TensorRT 11 has no FP16 flag, so the graph is converted with fp16_graph.py first.
import ctypes, os, re, json, subprocess, sys
import tensorrt as trt
src, dst = sys.argv[1:3]; so = sys.argv[3] if len(sys.argv) > 3 else None
use_flag = hasattr(trt.BuilderFlag, "FP16") and os.environ.get("NO_FP16_FLAG") != "1"
if not use_flag:
    h = src + ".h16.onnx"
    if not os.path.exists(h): subprocess.check_call([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "fp16_graph.py"), src, h])
    src = h
class L(trt.ILogger):
    def __init__(s): super().__init__(); s.sp = []
    def log(s, sev, msg):
        if "(Sparsity)" in msg: s.sp.append(msg.strip())
        elif sev <= trt.ILogger.Severity.ERROR: print(msg, file=sys.stderr)
lg = L()
if so: ctypes.CDLL(so)
trt.init_libnvinfer_plugins(lg, "")
b = trt.Builder(lg); net = b.create_network(0); p = trt.OnnxParser(net, lg)
if not p.parse_from_file(src):
    [print(p.get_error(i)) for i in range(p.num_errors)]; raise SystemExit(1)
marked = []
if os.environ.get("BREAK") == "1":
    pat = re.compile(r'(?:^|/)(?:mlp(?:_channels)?/fc1)/(Add|MatMul)(?:_\d+)?$'); best = {}
    for i in range(net.num_layers):
        ly = net.get_layer(i); m = pat.search(ly.name)
        if m:
            k = ly.name[:m.start()]; pri = 1 if m.group(1) == "Add" else 0
            if k not in best or pri > best[k][0]: best[k] = (pri, ly.get_output(0))
    for k, (_, t) in best.items(): net.mark_output(t); marked.append(t.name)
c = b.create_builder_config()
if use_flag: c.set_flag(trt.BuilderFlag.FP16)
if os.environ.get("NOSPARSE") != "1": c.set_flag(trt.BuilderFlag.SPARSE_WEIGHTS)
c.avg_timing_iterations = int(os.environ.get("AVG", 8)); c.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
pr = b.create_optimization_profile(); i = net.get_input(0); s = tuple(1 if d < 0 else d for d in i.shape); pr.set_shape(i.name, s, s, s); c.add_optimization_profile(pr)
pl = b.build_serialized_network(net, c); assert pl is not None
open(dst, "wb").write(pl)
if os.environ.get("SPJ"):
    en = trt.Runtime(lg).deserialize_cuda_engine(bytes(pl)); js = json.loads(en.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
    K = [str(l.get("TacticName", "")) + " " + str(l.get("Name", "")) if isinstance(l, dict) else str(l) for l in js["Layers"]]
    L_ = lg.sp; open(os.environ["SPJ"] + ".log", "w").write("\n".join(L_) + "\n")
    nm = lambda w: set(x.strip() for l in L_ if w in l for x in l.split(":", 1)[-1].split(",") if x.strip())   # the same line is logged several times: deduplicate by layer name
    F = nm("eligible"); Cc = nm("Chose"); cnt = lambda S, w: sum(bool(re.search(r'mlp(?:_channels)?/%s/' % w, x)) for x in S)
    json.dump(dict(marked=len(marked), found_fc1=cnt(F, "fc1"), found_fc2=cnt(F, "fc2"), chose_fc1=cnt(Cc, "fc1"), chose_fc2=cnt(Cc, "fc2"),
                   found_all=len(F), chose_all=len(Cc),
                   eng_sparse=sum("sparse" in k.lower() for k in K), eng_layers=len(K)), open(os.environ["SPJ"], "w"))
