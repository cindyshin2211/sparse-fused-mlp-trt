// gelu_fast.h — tanh.approx 로 GELU 를 계산한다. erf(z) ≈ tanh(z·(a0 + a1 z² + a2 z⁴)), 계수는 최대오차 최소화 값.
//   GELU 곡선 오차 5.5e-5 (GELU_taylor 4.7e-4). |x|>=8 은 z² 를 막아 다항식이 꺾이지 않게 한다.
#pragma once
#include "cutlass/array.h"
#include "cutlass/fast_math.h"
#include <cmath>
#include "cute/algorithm/functional.hpp"
template<class T,int K> struct GeluT { static const bool kIsHeavy=true;
  CUTLASS_HOST_DEVICE T operator()(T const& v) const { float x=float(v); float z=x*0.70710678f, s=z*z, p;
    s=cute::min(s, K==3 ? 32.f : K==4 ? 8.f : 1e6f);   // 맞춘 구간 밖에서 다항식이 꺾이지 않게 막는다 (K=3: |x|<8, K=4: |x|<4)
    if constexpr(K==2) p=1.12966342f+s*0.09980967f;
    else if constexpr(K==3) p=1.12814292f+s*(0.10408263f+s*(-0.00178713f));
    else p=1.12828822f+s*(0.10336961f+s*(-0.00110001f+s*(-0.00015487f)));
    return T(0.5f*(x+x*cutlass::fast_tanh(z*p))); } };
template<class T,int K,int N> struct GeluT<cutlass::Array<T,N>,K> { static const bool kIsHeavy=true;
  CUTLASS_HOST_DEVICE cutlass::Array<T,N> operator()(cutlass::Array<T,N> const& v) const { cutlass::Array<T,N> y; GeluT<T,K> o;
    CUTLASS_PRAGMA_UNROLL
    for(int i=0;i<N;i++) y[i]=o(v[i]);
    return y; } };
template<class T> using GeluT2=GeluT<T,2>; template<class T> using GeluT3=GeluT<T,3>; template<class T> using GeluT4=GeluT<T,4>;

// GeluAS: TRT 융합 커널의 기계어에서 읽은 식과 같다. Abramowitz & Stegun 7.1.25 erf, 오차 2.5e-5.
//   t = 1/(1 + 0.47047|z|), 1-erf(|z|) = t(a1 + t(a2 + a3 t))·e^(-z²). RCP · EX2 는 하드웨어 근사 명령 (rcp.approx · ex2.approx).
#if defined(__CUDA_ARCH__)
__forceinline__ __device__ float gelu_rcp(float x){ float y; asm volatile("rcp.approx.ftz.f32 %0, %1;":"=f"(y):"f"(x)); return y; }
__forceinline__ __device__ float gelu_ex2(float x){ float y; asm volatile("ex2.approx.ftz.f32 %0, %1;":"=f"(y):"f"(x)); return y; }
#endif
template<class T> struct GeluAS { static const bool kIsHeavy=true;
  CUTLASS_HOST_DEVICE T operator()(T const& v) const { float x=float(v), z=x*0.70710678f, a=z<0?-z:z;
#if defined(__CUDA_ARCH__)
    float t=gelu_rcp(1.f+0.47047f*a), e=gelu_ex2(-1.44269502f*z*z);
#else
    float t=1.f/(1.f+0.47047f*a), e=std::exp(-z*z);
#endif
    float c=t*(0.3480242f+t*(-0.0958798f+t*0.7478556f))*e;   // erfc(|z|)
    return T(0.5f*x*(x<0? c : 2.f-c)); } };
template<class T,int N> struct GeluAS<cutlass::Array<T,N>> { static const bool kIsHeavy=true;
  CUTLASS_HOST_DEVICE cutlass::Array<T,N> operator()(cutlass::Array<T,N> const& v) const { cutlass::Array<T,N> y; GeluAS<T> o;
    CUTLASS_PRAGMA_UNROLL
    for(int i=0;i<N;i++) y[i]=o(v[i]);
    return y; } };
