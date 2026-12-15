// Declarations of the cuFFT calls that GPU-Preprocessor's rule_poisson.cu uses, written by
// hand because the dev environment has the cuFFT runtime library but not its header. They
// follow the public cuFFT API (cufftHandle is an int, the plan types have their documented
// values). Not a replacement for NVIDIA's cufft.h.
#pragma once
#include <cstddef>
#include <cuComplex.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum cufftResult_t { CUFFT_SUCCESS = 0x0 } cufftResult;
typedef int cufftHandle;
typedef double cufftDoubleReal;
typedef cuDoubleComplex cufftDoubleComplex;
typedef enum cufftType_t {
  CUFFT_R2C = 0x2a,
  CUFFT_C2R = 0x2c,
  CUFFT_C2C = 0x29,
  CUFFT_D2Z = 0x6a,
  CUFFT_Z2D = 0x6c,
  CUFFT_Z2Z = 0x69
} cufftType;

cufftResult cufftCreate(cufftHandle* handle);
cufftResult cufftDestroy(cufftHandle plan);
cufftResult cufftSetAutoAllocation(cufftHandle plan, int autoAllocate);
cufftResult cufftMakePlan3d(cufftHandle plan, int nx, int ny, int nz, cufftType type, size_t* workSize);
cufftResult cufftSetWorkArea(cufftHandle plan, void* workArea);
cufftResult cufftExecD2Z(cufftHandle plan, cufftDoubleReal* idata, cufftDoubleComplex* odata);
cufftResult cufftExecZ2D(cufftHandle plan, cufftDoubleComplex* idata, cufftDoubleReal* odata);

#ifdef __cplusplus
}
#endif
