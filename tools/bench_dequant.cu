// zeus-bench-dequant — проверка и скорость декванта IQ3_S -> fp16 (prefill/verify путь).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <vector>
#include "zeus/cuda/gemv.hpp"
#include "zeus/gguf.hpp"
#include "zeus/quant.hpp"
using namespace zeus;
static double now_ms(){cudaDeviceSynchronize();timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e3+t.tv_nsec/1e6;}
int main(int argc,char**argv){
  GgufFile f(argv[1]); int iters = argc>2?atoi(argv[2]):50;
  const TensorInfo* best=nullptr;
  for(auto& x:f.tensors()) if(x.type==GgufType::IQ3_S && x.dims.size()>=2 && (!best||x.n_bytes>best->n_bytes)) best=&x;
  int nblk = best->n_elements/256;
  std::vector<uint8_t> packed((size_t)nblk*112,0);
  for(int i=0;i<nblk;i++) memcpy(packed.data()+(size_t)i*112, f.tensor_data(*best)+(size_t)i*110, 110);
  void *dw,*dout; cudaMalloc(&dw,packed.size()); cudaMalloc(&dout,(size_t)nblk*512);
  cudaMemcpy(dw,packed.data(),packed.size(),cudaMemcpyHostToDevice);
  int rc = cuda::dequant_iq3_s_f16(dw,dout,nblk); if(rc){printf("err %d\n",rc);return 1;}
  cudaDeviceSynchronize();
  int check=64; std::vector<__half> got(check*256); cudaMemcpy(got.data(),dout,got.size()*2,cudaMemcpyDeviceToHost);
  std::vector<float> ref(check*256); dequant_row(GgufType::IQ3_S, f.tensor_data(*best), check*256, ref.data());
  double ma=0; for(int i=0;i<check*256;i++){double d=fabs(__half2float(got[i])-ref[i]); if(d>ma) ma=d;}
  for(int i=0;i<5;i++) cuda::dequant_iq3_s_f16(dw,dout,nblk);
  double t0=now_ms(); for(int i=0;i<iters;i++) cuda::dequant_iq3_s_f16(dw,dout,nblk); double t1=now_ms();
  double ms=(t1-t0)/iters;
  printf("IQ3_S dequant->fp16: %s, %d blocks; max_abs=%.6g; %.3f ms/iter -> %.1f GB/s (логич. вес) / %.1f GB/s (fp16 запись)\n",
         best->name.c_str(), nblk, ma, ms, (best->n_bytes/1e9)/(ms/1e3), ((double)nblk*512/1e9)/(ms/1e3));
  return ma < 1e-2 ? 0 : 1;
}
