// fused_mlp_i8_plugin.cpp — 11/20 INT8 sparse MLP TRT 플러그인 (IPluginV3). 커널은 fused_mlp.cu 의 MLP_INT8 구간 (FP16 과 같은 메인 루프 템플릿).
//   ONNX op 이름 I8MlpSparse, -DWITH_LN 이면 I8LnMlpSparse (LN2+Q 까지, 입력 x1 하나). 이전 i8fc2-a6000-1120/i8mlp_plugin.cpp.
//   가중치: $I8MLP_DIR/b<block>.{w1,a1,b1,q,w2,s2,b2} (surg9.py)
//   속성 ln1 (WITH_LN 전용, 11/20): 0 = 출력 하나 · 1 = 두 번째 출력이 다음 블록 LN1 + QKV 양자화 (INT8) · 2 = 다음 LN1 f16. 가중치 .g1 .be1 (f16), .li1 (1/QKV act_scale)
#include <NvInferRuntime.h>
#include <cuda_fp16.h>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
using namespace nvinfer1;
struct I8Mlp;
extern "C" I8Mlp* i8mlp_create(const int8_t* W1, const float* a1, const float* b1, float qinv, const int8_t* W2, const float* s2, const __half* b2, int D, int Hd);
extern "C" int i8mlp_run(I8Mlp* o, const int8_t* x, const __half* res, __half* out, int N, cudaStream_t st, void* ws);
extern "C" void i8mlp_destroy(I8Mlp* o);
extern "C" int i8mlp_init_ln(I8Mlp* o, const __half* g, const __half* b, float inv, float eps);
extern "C" int i8mlp_run_ln(I8Mlp* o, const __half* x1, __half* out, int N, cudaStream_t st, void* ws);
extern "C" int i8mlp_init_ln1(I8Mlp* o, const __half* g, const __half* b, float inv, float eps);
extern "C" int i8mlp_run_ln1(I8Mlp* o, const __half* x1, __half* out, void* z, int zq, int N, cudaStream_t st, void* ws);
#ifdef I8_PROJ
// 11/22 -DI8_PROJ: 속성 proj=1 이면 입력 둘 (x = 블록 입력 잔차 f16, a8 = attn proj 입력 INT8). proj + bias + 잔차 + LN2 ~ fc2 잔차를 모두 플러그인에서.
//   가중치 b<NN>.{w3 (int8 [D,D] 출력x입력), s3 (f32 [D]), b3 (f16 [D])} (i8bat-1122/surg_proj.py)
extern "C" int i8mlp_init_proj(I8Mlp* o, const int8_t* W3, const float* s3, const __half* b3);
extern "C" int i8mlp_run_proj(I8Mlp* o, const __half* x, const int8_t* a8, __half* out, int N, cudaStream_t st, void* ws);
#endif
#ifdef I8_RADD
// 11/22 -DI8_RADD: 속성 radd=1 이면 입력 둘 (x = 블록 입력 잔차, p = attn proj 출력 (bias 포함)). 플러그인이 x1 = x + p 를 LN2 커널에서 한다 (TRT 의 proj 뒤 CasAddAdd 커널을 없앤다).
extern "C" int i8mlp_run_ln_add(I8Mlp* o, const __half* x, const __half* p, __half* out, int N, cudaStream_t st, void* ws);
// radd=2: 두 번째 입력 p 는 proj MatMul 출력 (bias 전, f32). bias 는 b<NN>.b3 (f16). s = x + (f16(p) + bias)
extern "C" int i8mlp_init_pbias(I8Mlp* o, const __half* b);
extern "C" int i8mlp_run_ln_addf(I8Mlp* o, const __half* x, const float* p, __half* out, int N, cudaStream_t st, void* ws);
#endif
#ifdef I8_FC2ONLY
// 11/23 -DI8_FC2ONLY (WITH_LN 없이): I8Fc2Sparse — 입력 INT8 [.., H] (TRT fc1+GELU+Q 출력), 출력 f16 [.., D]. TRT FcCasAdd 자리만 바꾼다.
extern "C" int i8mlp_run_fc2(I8Mlp* o, const int8_t* h, __half* out, int N, cudaStream_t st);
#define I8_PNAME "I8Fc2Sparse"
#elif defined(WITH_LN) && defined(I8_GLU)
#define I8_PNAME "I8RmsGluSparse"  // 11/22 k5 Gemma: RMSNorm+Q → GeGLU fc1 (gate·up 섞은 [2h,d]) → down + 잔차
#define I8_R1 2
#elif defined(WITH_LN)
#define I8_PNAME "I8LnMlpSparse"   // LN2+Q 까지 (입력 x1 하나)
#else
#define I8_PNAME "I8MlpSparse"
#endif
#ifndef I8_R1
#define I8_R1 1
#endif
namespace { constexpr const char* kNAME = I8_PNAME; constexpr const char* kVER = "1";
template <class T> std::vector<T> rd(const std::string& p, size_t n) { std::vector<T> v(n); FILE* f = fopen(p.c_str(), "rb");
  if (!f || fread(v.data(), sizeof(T), n, f) != n) { fprintf(stderr, "I8MlpSparse: %s 읽기 실패\n", p.c_str()); v.clear(); } if (f) fclose(f); return v; } }
class I8MlpPlugin : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
public:
  I8MlpPlugin(int M, int K, int blk, int ln1 = 0, int radd = 0, int proj = 0) : M_(M), K_(K), blk_(blk), ln1_(ln1), radd_(radd), proj_(proj) {}
  ~I8MlpPlugin() override { if (op_) i8mlp_destroy(op_); }
  IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
    switch (t) { case PluginCapabilityType::kCORE: return static_cast<IPluginV3OneCore*>(this);
      case PluginCapabilityType::kBUILD: return static_cast<IPluginV3OneBuild*>(this);
      case PluginCapabilityType::kRUNTIME: return static_cast<IPluginV3OneRuntime*>(this); } return nullptr; }
  IPluginV3* clone() noexcept override { return new I8MlpPlugin(M_, K_, blk_, ln1_, radd_, proj_); }
  const char* getPluginName() const noexcept override { return kNAME; }
  const char* getPluginVersion() const noexcept override { return kVER; }
  const char* getPluginNamespace() const noexcept override { return ""; }
  int32_t getNbOutputs() const noexcept override { return ln1_ ? 2 : 1; }
  int32_t getOutputDataTypes(DataType* o, int32_t, const DataType*, int32_t) const noexcept override { o[0] = DataType::kHALF; if (ln1_) o[1] = ln1_ == 1 ? DataType::kINT8 : DataType::kHALF; return 0; }
  int32_t getOutputShapes(const DimsExprs* in, int32_t, const DimsExprs*, int32_t, DimsExprs* out, int32_t, IExprBuilder& eb) noexcept override {
#ifdef WITH_LN
    out[0] = in[0]; if (ln1_) out[1] = in[0];
#elif defined(I8_FC2ONLY)
    out[0] = in[0]; out[0].d[in[0].nbDims - 1] = eb.constant(M_);
#else
    out[0] = in[1];
#endif
    return 0; }   // 출력 모양 = 잔차 모양
  bool supportsFormatCombination(int32_t pos, const DynamicPluginTensorDesc* io, int32_t, int32_t) noexcept override {
    const auto& d = io[pos].desc; if (d.format != TensorFormat::kLINEAR) return false;
#ifdef WITH_LN
    if (proj_ && pos == 1) return d.type == DataType::kINT8;
    if (radd_ == 2 && pos == 1) return d.type == DataType::kFLOAT;
    if (pos == 2) return d.type == (ln1_ == 1 ? DataType::kINT8 : DataType::kHALF);
    return d.type == DataType::kHALF;
#else
    return pos == 0 ? d.type == DataType::kINT8 : d.type == DataType::kHALF;
#endif
  }
  int32_t configurePlugin(const DynamicPluginTensorDesc*, int32_t, const DynamicPluginTensorDesc*, int32_t) noexcept override { return 0; }
  size_t getWorkspaceSize(const DynamicPluginTensorDesc* in, int32_t, const DynamicPluginTensorDesc*, int32_t) const noexcept override {
    size_t n = 1; for (int i = 0; i < in[0].max.nbDims - 1; i++) n *= in[0].max.d[i]; return (n + 128) * K_ + (n + 128) * M_ + 1024; }   // 행을 타일 배수 (≤128) 로 올려 잡는다
  int32_t onShapeChange(const PluginTensorDesc*, int32_t, const PluginTensorDesc*, int32_t) noexcept override { return 0; }
  IPluginV3* attachToContext(IPluginResourceContext*) noexcept override {
    auto* p = new I8MlpPlugin(M_, K_, blk_, ln1_, radd_, proj_);
    const char* e = getenv("I8MLP_DIR"); std::string d = e ? e : "/dev/shm/i8mlpw"; char t[64]; snprintf(t, sizeof t, "/b%02d", blk_);
    // M_ = D (모델 폭), K_ = H (은닉 폭)
    auto w1 = rd<int8_t>(d + t + ".w1", (size_t)I8_R1 * K_ * M_); auto a1 = rd<float>(d + t + ".a1", I8_R1 * K_); auto b1 = rd<float>(d + t + ".b1", I8_R1 * K_);
    auto qq = rd<float>(d + t + ".q", 1); auto w2 = rd<int8_t>(d + t + ".w2", (size_t)M_ * K_); auto s2 = rd<float>(d + t + ".s2", M_); auto b2 = rd<__half>(d + t + ".b2", M_);
    if (w1.empty() || a1.empty() || b1.empty() || qq.empty() || w2.empty() || s2.empty() || b2.empty()) { delete p; return nullptr; }
    p->op_ = i8mlp_create(w1.data(), a1.data(), b1.data(), qq[0], w2.data(), s2.data(), b2.data(), M_, K_);
    if (!p->op_) { delete p; return nullptr; }
#ifdef WITH_LN
    { auto g = rd<__half>(d + t + ".g", M_); auto be = rd<__half>(d + t + ".be", M_); auto li = rd<float>(d + t + ".li", 1);
      float eps = 1e-6f; { FILE* fe = fopen((d + t + ".eps").c_str(), "rb"); if (fe) { if (fread(&eps, 4, 1, fe) != 1) eps = 1e-6f; fclose(fe); } }   // 11/22 k5: LN eps 파일 (GPT-2 1e-5, Gemma 1e-6), 없으면 ViT 1e-6
      if (g.empty() || be.empty() || li.empty() || i8mlp_init_ln(p->op_, g.data(), be.data(), li[0], eps)) { delete p; return nullptr; } }
#ifdef I8_RADD
    if (radd_ == 2) { auto b3 = rd<__half>(d + t + ".b3", M_); if (b3.empty() || i8mlp_init_pbias(p->op_, b3.data())) { delete p; return nullptr; } }
#endif
#ifdef I8_PROJ
    if (proj_) { auto w3 = rd<int8_t>(d + t + ".w3", (size_t)M_ * M_); auto s3 = rd<float>(d + t + ".s3", M_); auto b3 = rd<__half>(d + t + ".b3", M_);
      if (w3.empty() || s3.empty() || b3.empty() || i8mlp_init_proj(p->op_, w3.data(), s3.data(), b3.data())) { delete p; return nullptr; } }
#endif
    if (ln1_) { auto g = rd<__half>(d + t + ".g1", M_); auto be = rd<__half>(d + t + ".be1", M_); auto li = rd<float>(d + t + ".li1", 1);
      if (g.empty() || be.empty() || li.empty() || i8mlp_init_ln1(p->op_, g.data(), be.data(), li[0], 1e-6f)) { delete p; return nullptr; } }
#endif
    return p; }
  int32_t enqueue(const PluginTensorDesc* inDesc, const PluginTensorDesc*, const void* const* in, void* const* out, void* ws, cudaStream_t st) noexcept override {
    int N = 1; for (int i = 0; i < inDesc[0].dims.nbDims - 1; i++) N *= inDesc[0].dims.d[i];
    #ifdef WITH_LN
#ifdef I8_PROJ
    if (proj_) return i8mlp_run_proj(op_, (const __half*)in[0], (const int8_t*)in[1], (__half*)out[0], N, st, ws);
#endif
#ifdef I8_RADD
    if (radd_ == 2) return i8mlp_run_ln_addf(op_, (const __half*)in[0], (const float*)in[1], (__half*)out[0], N, st, ws);
    if (radd_) return i8mlp_run_ln_add(op_, (const __half*)in[0], (const __half*)in[1], (__half*)out[0], N, st, ws);
#endif
    if (ln1_) return i8mlp_run_ln1(op_, (const __half*)in[0], (__half*)out[0], out[1], ln1_ == 1, N, st, ws);
    return i8mlp_run_ln(op_, (const __half*)in[0], (__half*)out[0], N, st, ws);
#elif defined(I8_FC2ONLY)
    return i8mlp_run_fc2(op_, (const int8_t*)in[0], (__half*)out[0], N, st);
#else
    return i8mlp_run(op_, (const int8_t*)in[0], (const __half*)in[1], (__half*)out[0], N, st, ws);
#endif
  }
  PluginFieldCollection const* getFieldsToSerialize() noexcept override {
    f_.clear(); f_.emplace_back("M", &M_, PluginFieldType::kINT32, 1); f_.emplace_back("K", &K_, PluginFieldType::kINT32, 1);
    f_.emplace_back("block", &blk_, PluginFieldType::kINT32, 1); f_.emplace_back("ln1", &ln1_, PluginFieldType::kINT32, 1);
    if (radd_) f_.emplace_back("radd", &radd_, PluginFieldType::kINT32, 1);
    if (proj_) f_.emplace_back("proj", &proj_, PluginFieldType::kINT32, 1); fc_.nbFields = f_.size(); fc_.fields = f_.data(); return &fc_; }
private:
  int M_, K_, blk_, ln1_, radd_, proj_; I8Mlp* op_ = nullptr; std::vector<PluginField> f_; PluginFieldCollection fc_{};
};
class I8MlpCreator : public IPluginCreatorV3One {
public:
  I8MlpCreator() { for (auto n : {"M", "K", "block", "ln1", "radd", "proj"}) f_.emplace_back(n, nullptr, PluginFieldType::kINT32, 1); fc_.nbFields = f_.size(); fc_.fields = f_.data(); }
  const char* getPluginName() const noexcept override { return kNAME; }
  const char* getPluginVersion() const noexcept override { return kVER; }
  const char* getPluginNamespace() const noexcept override { return ""; }
  const PluginFieldCollection* getFieldNames() noexcept override { return &fc_; }
  IPluginV3* createPlugin(const char*, const PluginFieldCollection* fc, TensorRTPhase) noexcept override {
    int M = 1024, K = 4096, blk = 0, ln1 = 0, radd = 0, proj = 0;
    for (int i = 0; i < fc->nbFields; i++) { auto& f = fc->fields[i]; int v = f.data ? *static_cast<const int*>(f.data) : 0;
      if (!strcmp(f.name, "M")) M = v; else if (!strcmp(f.name, "K")) K = v; else if (!strcmp(f.name, "block")) blk = v; else if (!strcmp(f.name, "ln1")) ln1 = v; else if (!strcmp(f.name, "radd")) radd = v; else if (!strcmp(f.name, "proj")) proj = v; }
    return new I8MlpPlugin(M, K, blk, ln1, radd, proj); }
private:
  std::vector<PluginField> f_; PluginFieldCollection fc_{};
};
REGISTER_TENSORRT_PLUGIN(I8MlpCreator);
