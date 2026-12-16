# env.example.sh — copy to env.sh and edit for your machine. Every script in this repository sources ../env.sh.
#   The values below are the Jetson AGX Orin (sm_87, CUDA 12.6, TensorRT 10.3) setup used in the paper.
CHIP=orin                                  # free-form name; "orin" switches clock logging to devfreq (no nvidia-smi)
PY=$(command -v python3)                   # Python with torch, timm, onnx, onnx_graphsurgeon and the TensorRT bindings
ENVCMD=":"                                 # optional command evaluated before each run (e.g. "source ~/venv/bin/activate")
WROOT=/dev/shm                             # scratch directory for ONNX files and engines (several GB for large batches)

# --- toolchain ---
B_NVCC=/usr/local/cuda-12.6/bin/nvcc; B_CCBIN=; B_CXX=g++
B_ARCH=sm_87                               # sm_86 (RTX A6000), sm_87 (Orin), sm_89 (RTX 2000 Ada), sm_120 (RTX 5090)
B_XF=""                                    # extra kernel flags. RTX 5090 (sm_120) needs: B_XF="-DACC16"
TX=""                                      # extra grid tile candidates for this GPU (see the table below)
B_JOBS=3                                   # parallel kernel builds
CUTLASS=$HOME/cutlass                      # CUTLASS checkout at commit cf064d2e with third_party/cutlass_cf064d2e.patch applied
B_CUT=$CUTLASS/include; B_CUTU=$CUTLASS/tools/util/include
B_CUDAINC=/usr/local/cuda-12.6/include; B_CUDALIB=/usr/local/cuda-12.6/lib64
B_TRTINC=/usr/include/aarch64-linux-gnu; B_TRTLIB=/usr/lib/aarch64-linux-gnu; B_TRTSO=libnvinfer.so.10
LP=$B_CUDALIB:$B_TRTLIB                    # LD_LIBRARY_PATH used when running engines

# --- settings used in the paper ---
#   GPU            B_ARCH   CUDA   TensorRT  B_TRTSO            B_XF       B_CCBIN        TX (extra tile candidates)
#   RTX A6000      sm_86    12.1   10.3      libnvinfer.so.10   ""         /usr/bin/g++-11  ""
#   RTX 2000 Ada   sm_89    12.0   10.3      libnvinfer.so.10   ""         ""             ""
#   RTX 5090       sm_120   12.8   11.2      libnvinfer.so.11   "-DACC16"  ""             "64x64s4_64x32_s4 128x32s4_64x32_s4 128x64s4_64x32_s4 64x64s4_64x64_s4"
#   Jetson Orin    sm_87    12.6   10.3      libnvinfer.so.10   ""         ""             "128x128_256x128_s4 128x128_256x128_s3 128x64_256x128_s4 128x64_256x128_s3"
#   With pip-installed TensorRT, B_TRTLIB is <site-packages>/tensorrt_libs and LP must include it.
