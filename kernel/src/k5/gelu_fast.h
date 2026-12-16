// gelu_fast.h - GELU via tanh.approx: erf(z) ~ tanh(z*(a0 + a1 z^2 + a2 z^4)), coefficients minimize the maximum error.
//   Error on the GELU curve 5.5e-5. For |x| >= 8, z^2 is clamped so that the polynomial does not turn over.
#pragma once
#include "cutlass/array.h"
#include "cutlass/fast_math.h"
#include <cmath>
#include "cute/algorithm/functional.hpp"
template<class T,int K> struct GeluT { static const bool kIsHeavy=true;
  CUTLASS_HOST_DEVICE T operator()(T const& v) const { float x=float(v); float z=x*0.70710678f, s=z*z, p;
    s=cute::min(s, K==3 ? 32.f : K==4 ? 8.f : 1e6f);   // clamp outside the fitted range so that the polynomial does not turn over (K=3: |x|<8, K=4: |x|<4)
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

// GeluAS: Abramowitz & Stegun 7.1.25 erf (error 2.5e-5), the same formula as the TensorRT fused kernel.
//   t = 1/(1 + 0.47047|z|), 1-erf(|z|) = t(a1 + t(a2 + a3 t)) * e^(-z^2). RCP and EX2 are hardware approximations (rcp.approx, ex2.approx).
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
