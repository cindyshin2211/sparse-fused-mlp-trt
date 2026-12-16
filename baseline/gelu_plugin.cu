// gelu_plugin.cu - element-wise GELU as a standalone TensorRT plugin (IPluginV3, node name GeluAsPlugin).
//   Replacing the GELU subgraph after fc1 with this node keeps TensorRT from fusing GELU into the GEMM, without adding a network output.
//   Formula: A&S 7.1.25 erf (same as GeluAS in gelu_fast.h and as the TensorRT fused kernel). FP16 or FP32 input, output has the input type.
#include <NvInferRuntime.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstring>
#include <string>
#include <vector>
using namespace nvinfer1;
__device__ __forceinline__ float g_rcp(float x){ float y; asm volatile("rcp.approx.ftz.f32 %0, %1;":"=f"(y):"f"(x)); return y; }
__device__ __forceinline__ float g_ex2(float x){ float y; asm volatile("ex2.approx.ftz.f32 %0, %1;":"=f"(y):"f"(x)); return y; }
__device__ __forceinline__ float gelu_as(float x){ float z=x*0.70710678f, a=fabsf(z); float t=g_rcp(1.f+0.47047f*a), e=g_ex2(-1.44269502f*z*z);
  float c=t*(0.3480242f+t*(-0.0958798f+t*0.7478556f))*e; return 0.5f*x*(x<0.f? c : 2.f-c); }
__global__ void gelu_h8(const uint4* __restrict__ in, uint4* __restrict__ out, long n8){   // 8 halves at a time (16 B)
  for(long i=blockIdx.x*(long)blockDim.x+threadIdx.x;i<n8;i+=(long)gridDim.x*blockDim.x){ uint4 v=in[i]; __half2* h=reinterpret_cast<__half2*>(&v);
#pragma unroll
    for(int j=0;j<4;j++){ float2 f=__half22float2(h[j]); h[j]=__floats2half2_rn(gelu_as(f.x),gelu_as(f.y)); } out[i]=v; } }
__global__ void gelu_h1(const __half* in, __half* out, long s, long n){ for(long i=s+blockIdx.x*(long)blockDim.x+threadIdx.x;i<n;i+=(long)gridDim.x*blockDim.x) out[i]=__float2half(gelu_as(__half2float(in[i]))); }
__global__ void gelu_f1(const float* in, float* out, long n){ for(long i=blockIdx.x*(long)blockDim.x+threadIdx.x;i<n;i+=(long)gridDim.x*blockDim.x) out[i]=gelu_as(in[i]); }
namespace { constexpr const char* kNAME="GeluAsPlugin"; constexpr const char* kVER="1"; }
class GeluAsPlugin : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
public:
  IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
    switch(t){ case PluginCapabilityType::kCORE:return static_cast<IPluginV3OneCore*>(this);
      case PluginCapabilityType::kBUILD:return static_cast<IPluginV3OneBuild*>(this);
      case PluginCapabilityType::kRUNTIME:return static_cast<IPluginV3OneRuntime*>(this);} return nullptr; }
  IPluginV3* clone() noexcept override { auto* p=new GeluAsPlugin(); p->ns_=ns_; return p; }
  const char* getPluginName() const noexcept override { return kNAME; }
  const char* getPluginVersion() const noexcept override { return kVER; }
  const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }
  int32_t getNbOutputs() const noexcept override { return 1; }
  int32_t getOutputDataTypes(DataType* out,int32_t,const DataType* in,int32_t) const noexcept override { out[0]=in[0]; return 0; }
  int32_t getOutputShapes(const DimsExprs* in,int32_t,const DimsExprs*,int32_t,DimsExprs* out,int32_t,IExprBuilder&) noexcept override { out[0]=in[0]; return 0; }
  bool supportsFormatCombination(int32_t pos,const DynamicPluginTensorDesc* io,int32_t,int32_t) noexcept override {
    const auto& d=io[pos].desc; if(d.format!=TensorFormat::kLINEAR) return false;
    if(pos==0) return d.type==DataType::kHALF || d.type==DataType::kFLOAT;   // FP16 preferred (TensorRT chooses)
    return d.type==io[0].desc.type; }
  int32_t configurePlugin(const DynamicPluginTensorDesc*,int32_t,const DynamicPluginTensorDesc*,int32_t) noexcept override { return 0; }
  size_t getWorkspaceSize(const DynamicPluginTensorDesc*,int32_t,const DynamicPluginTensorDesc*,int32_t) const noexcept override { return 0; }
  int32_t onShapeChange(const PluginTensorDesc*,int32_t,const PluginTensorDesc*,int32_t) noexcept override { return 0; }
  IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
  int32_t enqueue(const PluginTensorDesc* d,const PluginTensorDesc*,const void* const* in,void* const* out,void*,cudaStream_t st) noexcept override {
    long n=1; for(int i=0;i<d[0].dims.nbDims;i++) n*=d[0].dims.d[i];
    int dev; cudaGetDevice(&dev); int sm; cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,dev); int g=sm*8;
    if(d[0].type==DataType::kHALF){ long n8=n/8; if(n8) gelu_h8<<<g,256,0,st>>>((const uint4*)in[0],(uint4*)out[0],n8);
      if(n%8) gelu_h1<<<1,256,0,st>>>((const __half*)in[0],(__half*)out[0],n8*8,n); }
    else gelu_f1<<<g,256,0,st>>>((const float*)in[0],(float*)out[0],n);
    return cudaPeekAtLastError()==cudaSuccess?0:1; }
  PluginFieldCollection const* getFieldsToSerialize() noexcept override { fc_.nbFields=0; fc_.fields=nullptr; return &fc_; }
  std::string ns_; PluginFieldCollection fc_{};
};
class GeluAsCreator : public IPluginCreatorV3One {
public:
  GeluAsCreator(){ fc_.nbFields=0; fc_.fields=nullptr; }
  const char* getPluginName() const noexcept override { return kNAME; }
  const char* getPluginVersion() const noexcept override { return kVER; }
  const char* getPluginNamespace() const noexcept override { return ""; }
  const PluginFieldCollection* getFieldNames() noexcept override { return &fc_; }
  IPluginV3* createPlugin(const char*,const PluginFieldCollection*,TensorRTPhase) noexcept override { return new GeluAsPlugin(); }
private: PluginFieldCollection fc_{};
};
REGISTER_TENSORRT_PLUGIN(GeluAsCreator);
