// fused_mlp_plugin.cpp - TensorRT plugin for the fused fc1 + GELU + fc2 block. Shared by all models.
//   Node name = MLP_CLASS (ONNX op name). Input [.,K1] -> output [.,M2].
#include "fused_mlp.h"
#include <NvInferRuntime.h>
#include <cstring>
#include <cuda_runtime.h>
#include <vector>
#include <string>
using namespace nvinfer1;
namespace {
#define MLP_STR_(x) #x
#define MLP_STR(x) MLP_STR_(x)
#define MLP_CAT_(a,b) a##b
#define MLP_CAT(a,b) MLP_CAT_(a,b)
#define MLP_PLUGIN MLP_CAT(MLP_CLASS,Plugin)
#define MLP_CREATOR MLP_CAT(MLP_CLASS,Creator)
#ifndef MLP_M1
#define MLP_M1 4096
#define MLP_K1 1024
#define MLP_M2 1024
#define MLP_K2 4096
#endif
constexpr const char* kNAME = MLP_STR(MLP_CLASS);
constexpr const char* kVER  = "1";
}
class MLP_PLUGIN : public IPluginV3, public IPluginV3OneCore,
                        public IPluginV3OneBuild, public IPluginV3OneRuntime {
public:
  MLP_PLUGIN(int M1,int K1,int M2,int K2,int blk=-1,int zt=0):M1_(M1),K1_(K1),M2_(M2),K2_(K2),blk_(blk),zt_(zt){}
  ~MLP_PLUGIN() override { delete fused_; }
  IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
    switch(t){ case PluginCapabilityType::kCORE:return static_cast<IPluginV3OneCore*>(this);
      case PluginCapabilityType::kBUILD:return static_cast<IPluginV3OneBuild*>(this);
      case PluginCapabilityType::kRUNTIME:return static_cast<IPluginV3OneRuntime*>(this);} return nullptr; }
  IPluginV3* clone() noexcept override { return new MLP_PLUGIN(M1_,K1_,M2_,K2_,blk_,zt_); }
  const char* getPluginName() const noexcept override { return kNAME; }
  const char* getPluginVersion() const noexcept override { return kVER; }
  const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }
  void setPluginNamespace(const char* n) noexcept { ns_=n; }
#ifdef MLP_LN1
  int32_t getNbOutputs() const noexcept override { return 2; }
#else
  int32_t getNbOutputs() const noexcept override { return 1; }
#endif
  int32_t getOutputDataTypes(DataType* out,int32_t,const DataType*,int32_t) const noexcept override { out[0]=DataType::kHALF;
#ifdef MLP_LN1
    out[1]=DataType::kHALF;
#endif
    return 0; }
  int32_t getOutputShapes(const DimsExprs* in,int32_t,const DimsExprs*,int32_t,
                          DimsExprs* out,int32_t,IExprBuilder& eb) noexcept override {
    // Input [.., K1] -> output [.., M2]. Leading dimensions are kept, the last axis goes K1 -> M2.
#ifdef MLP_RESLN
    const DimsExprs& src=in[1];   // output layout = residual x
#ifdef MLP_LN1
    // Second output = LN1 of the next block. With zt_ it is [N,B,D] (the order TensorRT uses for the QKV input).
    out[1].nbDims=src.nbDims; for(int i=0;i<src.nbDims;i++) out[1].d[i]=src.d[i];
    if(zt_ && src.nbDims==3){ out[1].d[0]=src.d[1]; out[1].d[1]=src.d[0]; }
    out[1].d[src.nbDims-1]=eb.constant(M2_);
#endif
#else
    const DimsExprs& src=in[0];
#endif
    int nb=src.nbDims; out[0].nbDims=nb;
    for(int i=0;i<nb-1;i++) out[0].d[i]=src.d[i];
#ifdef FC1_ONLY
    out[0].d[nb-1]=eb.constant(M1_);
#else
    out[0].d[nb-1]=eb.constant(M2_);
#endif
    return 0; }
  bool supportsFormatCombination(int32_t pos,const DynamicPluginTensorDesc* io,int32_t,int32_t) noexcept override {
    return io[pos].desc.type==DataType::kHALF && io[pos].desc.format==TensorFormat::kLINEAR; }
  int32_t configurePlugin(const DynamicPluginTensorDesc*,int32_t,const DynamicPluginTensorDesc*,int32_t) noexcept override { return 0; }
  size_t getWorkspaceSize(const DynamicPluginTensorDesc*,int32_t,const DynamicPluginTensorDesc*,int32_t) const noexcept override { return 0; }
  int32_t onShapeChange(const PluginTensorDesc*,int32_t,const PluginTensorDesc*,int32_t) noexcept override { return 0; }
  IPluginV3* attachToContext(IPluginResourceContext*) noexcept override {
    auto* p=new MLP_PLUGIN(M1_,K1_,M2_,K2_,blk_,zt_); p->ns_=ns_;
    p->fused_=new MLP_CLASS(M1_,K1_,M2_,K2_,blk_); return p; }
  int32_t enqueue(const PluginTensorDesc* inDesc,const PluginTensorDesc*,
                  const void* const* inputs,void* const* outputs,void*,cudaStream_t stream) noexcept override {
    int N=1; for(int i=0;i<inDesc[0].dims.nbDims-1;i++) N*=inDesc[0].dims.d[i];
#ifdef MLP_RESLN
        { const auto& dp=inDesc[0].dims; const auto& dx=inDesc[1].dims;   // if p is [N,B,D] and x is [B,N,D], read p transposed
          const bool tr=dp.nbDims==3 && dx.nbDims==3 && dp.d[0]==dx.d[1] && dp.d[1]==dx.d[0] && dx.d[0]>1;
          const int B_=dx.nbDims==3? dx.d[0]:1, N_=dx.nbDims==3? dx.d[1]:N;
#ifdef MLP_LN1
          return fused_->run2(inputs[0],inputs[1],outputs[0],N,stream,tr?B_:0,tr?N_:0,outputs[1],(zt_&&B_>1)?B_:0,(zt_&&B_>1)?N_:0); } }
#else
          return fused_->run2(inputs[0],inputs[1],outputs[0],N,stream,tr?B_:0,tr?N_:0); } }
#endif
#else
        return fused_->run(inputs[0],outputs[0],N,stream); }
#endif
  PluginFieldCollection const* getFieldsToSerialize() noexcept override {
    fields_.clear();
    fields_.push_back(PluginField("M1",&M1_,PluginFieldType::kINT32,1));
    fields_.push_back(PluginField("K1",&K1_,PluginFieldType::kINT32,1));
    fields_.push_back(PluginField("M2",&M2_,PluginFieldType::kINT32,1));
    fields_.push_back(PluginField("K2",&K2_,PluginFieldType::kINT32,1));
    fields_.push_back(PluginField("block",&blk_,PluginFieldType::kINT32,1));
    fields_.push_back(PluginField("zt",&zt_,PluginFieldType::kINT32,1));
    fc_.nbFields=fields_.size(); fc_.fields=fields_.data(); return &fc_; }
private:
  int M1_,K1_,M2_,K2_; int blk_=-1; int zt_=0; MLP_CLASS* fused_=nullptr; std::string ns_;
  std::vector<PluginField> fields_; PluginFieldCollection fc_{};
};
class MLP_CREATOR : public IPluginCreatorV3One {
public:
  MLP_CREATOR(){ for(auto n:{"M1","K1","M2","K2","block","zt"}) fields_.push_back(PluginField(n,nullptr,PluginFieldType::kINT32,1));
    fc_.nbFields=fields_.size(); fc_.fields=fields_.data(); }
  const char* getPluginName() const noexcept override { return kNAME; }
  const char* getPluginVersion() const noexcept override { return kVER; }
  const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }
  void setPluginNamespace(const char* n) noexcept { ns_=n; }
  const PluginFieldCollection* getFieldNames() noexcept override { return &fc_; }
  IPluginV3* createPlugin(const char*,const PluginFieldCollection* fc,TensorRTPhase) noexcept override {
    int M1=MLP_M1,K1=MLP_K1,M2=MLP_M2,K2=MLP_K2,blk=-1,zt=0;
    for(int i=0;i<fc->nbFields;i++){ auto&f=fc->fields[i]; int v=f.data?*static_cast<const int*>(f.data):0;
      if(!strcmp(f.name,"M1"))M1=v; else if(!strcmp(f.name,"K1"))K1=v;
      else if(!strcmp(f.name,"M2"))M2=v; else if(!strcmp(f.name,"K2"))K2=v;
      else if(!strcmp(f.name,"block"))blk=v;
      else if(!strcmp(f.name,"zt"))zt=v; }
    return new MLP_PLUGIN(M1,K1,M2,K2,blk,zt); }
private:
  std::string ns_; std::vector<PluginField> fields_; PluginFieldCollection fc_{};
};
REGISTER_TENSORRT_PLUGIN(MLP_CREATOR);
