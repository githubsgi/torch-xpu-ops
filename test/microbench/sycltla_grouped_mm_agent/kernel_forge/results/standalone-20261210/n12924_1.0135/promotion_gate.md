# Promotion gate: /mnt/aimod/subratag/ggemm_agent_runs/standalone_loop/kf_run2/nodes/n12924

run dir /mnt/aimod/subratag/ggemm_agent_runs/standalone_loop/promote_n12924

production header: /home/subratag/ANL/distributed/kernels/sycltla_grouped_mm/include/ATen/native/xpu/grouped_mm/sycltla/grouped_mm_kernel_impl.h

## 1. verify on `all` x 1 runs, 11 rounds, cold: PASS
scores vs production: 1.0135 (min required 1.005)
per-op mean: w13_fwd 1.040x, w2_fwd 1.009x, w13_dX 1.010x, w2_dX 0.999x, w13_dW 1.004x, w2_dW 1.007x

## 2. torch-xpu-ops kernel files compile: PASS
- m_bf16: ok 
- m_fp16: ok 
- k_bf16: ok warning: in kernel 'typeinfo name for sycltla::grouped_gemm::KGroupedKernel<cutlass::bfloat16_t, sycltla::grouped_gemm::TileCfg128x128>': compiled SIMD16 allocated 256 regs and spilled around 3 warning: in kernel 'typeinfo name for sycltla::grouped_gemm::KGroupedKernel<cutlass::bfloat16_t, sycltla::grouped_gemm::TileCfg128x256>': compiled SIMD16 allocated 256 regs and spilled around 5
- k_fp16: ok warning: in kernel 'typeinfo name for sycltla::grouped_gemm::KGroupedKernel<cutlass::half_t, sycltla::grouped_gemm::TileCfg128x128>': compiled SIMD16 allocated 256 regs and spilled around 3 warning: in kernel 'typeinfo name for sycltla::grouped_gemm::KGroupedKernel<cutlass::half_t, sycltla::grouped_gemm::TileCfg128x256>': compiled SIMD16 allocated 256 regs and spilled around 5

## 3. standalone kit (staged at /mnt/aimod/subratag/ggemm_agent_runs/standalone_loop/promote_n12924/kit): PASS
### check on x1001c2s6b0n0.0 rc=0
```
PASSED: 112/112 cases passed
```
### dsv3_16b on x1001c2s6b0n0.0 rc=0
```
w13_fwd    bf16 256x256 wgs=56   m-R N=2816 K=2048        rows 16 groups, 3040 rows (156..215)  | OK   err/tol=0.75 (rms 15.1, 2883584 elems)  | 0.3013 ms 116.4 TFLOPS  | rotate 4 x 214 MB
w2_fwd     bf16 256x256 wgs=56   m-R N=2048 K=1408        rows 16 groups, 3040 rows (156..215)  | OK   err/tol=0.66 (rms 12.5, 2097152 elems)  | 0.1643 ms 106.7 TFLOPS  | rotate 8 x 113 MB
w13_dX     bf16 256x256 wgs=56   m-C N=2048 K=2816        rows 16 groups, 3040 rows (156..215)  | OK   err/tol=0.74 (rms 17.7, 2097152 elems)  | 0.2798 ms 125.3 TFLOPS  | rotate 4 x 214 MB
w2_dX      bf16 256x256 wgs=56   m-C N=1408 K=2048        rows 16 groups, 3040 rows (156..215)  | OK   err/tol=0.74 (rms 15.1, 1441792 elems)  | 0.1512 ms 116.0 TFLOPS  | rotate 8 x 113 MB
w13_dW     bf16 256x256 wgs=56   k   M=2816 N=2048        rows 16 groups, 3040 rows (156..215)  | OK   err/tol=0.72 (rms 4.6, 2097152 elems)  | 0.2948 ms 118.9 TFLOPS  | rotate 4 x 214 MB
w2_dW      bf16 256x256 wgs=56   k   M=2048 N=1408        rows 16 groups, 3040 rows (156..215)  | OK   err/tol=0.73 (rms 4.6, 1441792 elems)  | 0.1690 ms 103.7 TFLOPS  | rotate 8 x 113 MB
PASSED: 6/6 cases passed
```
### dsv3_671b on x1001c2s6b0n0.0 rc=0
```
w13_fwd    bf16 256x256 wgs=56   m-R N=4096 K=7168        rows [512,512,512,512,512,512,512,512] = 4096  | OK   err/tol=0.72 (rms 28.2, 524288 elems)  | 1.5282 ms 157.4 TFLOPS  | rotate 2 x 562 MB
w2_fwd     bf16 256x256 wgs=56   m-R N=7168 K=2048        rows [512,512,512,512,512,512,512,512] = 4096  | OK   err/tol=0.74 (rms 15.1, 917504 elems)  | 0.5902 ms 203.8 TFLOPS  | rotate 3 x 310 MB
w13_dX     bf16 256x256 wgs=56   m-C N=7168 K=4096        rows [512,512,512,512,512,512,512,512] = 4096  | OK   err/tol=0.70 (rms 21.3, 917504 elems)  | 1.2334 ms 195.0 TFLOPS  | rotate 2 x 562 MB
w2_dX      bf16 256x256 wgs=56   m-C N=2048 K=7168        rows [512,512,512,512,512,512,512,512] = 4096  | OK   err/tol=0.63 (rms 28.2, 262144 elems)  | 0.6450 ms 186.5 TFLOPS  | rotate 3 x 310 MB
w13_dW     bf16 256x256 wgs=56   k   M=4096 N=7168        rows [512,512,512,512,512,512,512,512] = 4096  | OK   err/tol=0.74 (rms 7.55, 917504 elems)  | 1.5410 ms 156.1 TFLOPS  | rotate 2 x 562 MB
w2_dW      bf16 256x256 wgs=56   k   M=7168 N=2048        rows [512,512,512,512,512,512,512,512] = 4096  | OK   err/tol=0.74 (rms 7.52, 262144 elems)  | 0.7902 ms 152.2 TFLOPS  | rotate 3 x 310 MB
PASSED: 6/6 cases passed
```


**VERDICT: PROMOTABLE**
