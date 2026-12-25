# CUDA Kernel Optimization

从一个线程计算一个输出元素的 FP32 矩阵乘法开始，逐步实现共享内存分块、寄存器复用、Tensor Core 流水线，再把这些技术用于小批量 GEMM 和 SwiGLU 前向计算。仓库包含 13 个版本的 CUDA 源码、cuBLAS 对照程序和可复现的性能实验。

[完整结果](benchmarks/run-03/README.md) · [Nsight Compute](benchmarks/run-03/hardware.md) · [实验分析](benchmarks/run-03/profiling.md) · [复现说明](benchmarks/run-03/USAGE.md)

## 本轮结果

在 **RTX 4060 Laptop GPU** 上重测 60 组配置，每组独立运行 5 次，300 次均通过数值校验。以下数据来自同一批次 [run-03](benchmarks/run-03/)，耗时取中位数。尺寸按 M × N × K 排列。

| 工作负载 | 尺寸 | 实现 | 耗时 | 对照 | 对照耗时 ÷ 实现耗时 |
| --- | --- | --- | ---: | ---: | ---: |
| FP32 GEMM | 1024 × 1024 × 1024 | [V6 双缓冲](kernels/sgemm_v6_double_buffer.cu) | 243.30 µs | V1 · 2403.38 µs | **9.88×** |
| FP16 输入、FP32 累加 | 1024 × 1024 × 1024 | [V10 三阶段流水线](kernels/hgemm_v10_swizzle.cu) | 94.82 µs | cuBLAS · 92.42 µs | **0.97×** |
| 单行 GEMV | 1 × 4096 × 1024 | [V12 向量化路径](kernels/hgemm_v12_small_M.cu) | 15.16 µs | cuBLAS · 20.37 µs | **1.34×** |
| 单 token SwiGLU MLP | 1 × 4096 × 1024 | [V13 融合前向](kernels/hgemm_v13_swiglu.cu) | 30.82 µs | 三次 cuBLAS GEMM 加激活 · 89.86 µs | **2.92×** |

## 编译和运行

测试环境使用 CUDA 13.5、C++17、Python 3 和 CUTLASS 4.2.0。V11 使用 CuTe，编译全部版本时需要提供 CUTLASS 源码目录。本机目标架构为 `sm_89`。

| 测试入口 | 适用版本 | 功能 |
| --- | --- | --- |
| [benchmark_sgemm.cu](examples/benchmark_sgemm.cu) | V1–V6 | FP32 矩阵乘法 |
| [benchmark_hgemm.cu](examples/benchmark_hgemm.cu) | V7–V12 | 混合精度矩阵乘法和小矩阵调度 |
| [benchmark_swiglu.cu](examples/benchmark_swiglu.cu) | V13 | SwiGLU MLP 前向 |

三个入口共用 [benchmark_utils.cuh](include/benchmark_utils.cuh) 中的参数解析、计时和误差校验函数。

### 使用 CMake 构建和校验

在仓库根目录执行以下命令。未找到 CUTLASS 时，CMake 会跳过 V11，其余版本仍可编译。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DCUTLASS_ROOT="$HOME/cutlass"
cmake --build build --parallel 3
ctest --test-dir build --output-on-failure
```

可用 `cmake --build build --target V12` 单独构建某个版本。V1–V10 的程序名与版本号相同，V11、V12、V13 分别生成 `build/gemm`、`build/gemm_dispatch`、`build/swiglu`。CTest 需要可用的 GPU，每个版本用 128 × 128 × 32 的输入和 cuBLAS 对照，输出保存在 `build/smoke/`。

如果项目搬过目录，遇到 CMake 缓存路径不一致时，可在配置和构建命令中统一改用一个新的构建目录，例如 `build-local`。

### 使用实验脚本复现性能数据

```bash
# 在仓库根目录编译所有版本
python3 benchmarks/experiment.py build --arch sm_89 --cutlass "$HOME/cutlass"

# 在构建目录运行，单次测试的 CSV 也会保存在这里
cd build/experiments
./V6 1024 1024 1024
./V10 1024 1024 1024
./V12 1 4096 1024
./V13 1 4096 1024
```

程序输出实现耗时、对照耗时、误差和 `PASS` 或 `FAIL`。仅复现 V12 或 V13 时可直接使用 [nvcc 编译命令](benchmarks/run-03/USAGE.md#单独编译-v12-和-v13)，无需 CUTLASS。完整批次的编译、计时和采集命令见[复现说明](benchmarks/run-03/USAGE.md)。

## 1. 方阵 GEMM 的优化过程

[FP32 测试入口](examples/benchmark_sgemm.cu)与[混合精度测试入口](examples/benchmark_hgemm.cu)都计算行主序的 C = A × B。每次用同一份输入分别运行 cuBLAS 和自写内核。图中竖线是该版本配对测得的 cuBLAS 吞吐量，两个精度组独立缩放。

![V1 至 V11 在 1024 方阵上的吞吐量、耗时与配对 cuBLAS 结果](benchmarks/run-03/throughput.svg)

**为什么 V9 加了 `cp.async`，反而比 V7 慢？** 两版都用 WMMA 计算。V9 在计算当前分块时预取下一块，减少了访存等待，但每轮还要切换缓冲区、计算地址并检查下一块是否存在。实测每个 warp 执行的矩阵乘加指令数相同，总指令数却从 2,601 增至 4,133。额外开销可能抵消了预取收益。此时 V9 耗时 103.53 µs，比 V7 的 101.16 µs 多 2.34%，仍比 V8 少 9.08%。[查看指令与停顿对照](benchmarks/run-03/profiling.md#v9-为什么比-v7-慢)

| 源码 | 主要变化 | 本轮观测 |
| --- | --- | --- |
| [V1](kernels/sgemm_v1_native.cu) → [V2](kernels/sgemm_v2_block_tiling.cu) → [V3](kernels/sgemm_v3_thread_tiling.cu) | 从逐元素计算到共享内存分块，再调整 warp 内线程与输出的映射 | 吞吐量从 0.89 提升至 5.42 TFLOPS |
| [V4](kernels/sgemm_v4_float4.cu) → [V5](kernels/sgemm_v5_padding.cu) → [V6](kernels/sgemm_v6_double_buffer.cu) | 引入 float4 访存、共享内存填充和双缓冲 | V6 达到 8.83 TFLOPS，耗时比 V5 降低 18.07% |
| [V7](kernels/hgemm_v7_wmma.cu) · [V8](kernels/hgemm_v8_mma.cu) · [V9](kernels/hgemm_v9_async.cu) | 分别探索 WMMA、PTX 的 ldmatrix 与 mma.sync、WMMA 配合 cp.async | 三者中 V7 最快，耗时 101.16 µs |
| [V10](kernels/hgemm_v10_swizzle.cu) · [V11](kernels/hgemm_v11_CuTe.cu) | V10 使用 XOR 地址映射和三阶段流水线。V11 用 CuTe 表达单缓冲 MMA 路径 | V10 达到 22.65 TFLOPS，为配对 cuBLAS 的 97.46% |

**如何理解 V6 的 111.45%？** V6 配对的 cuBLAS 耗时是 271.16 µs，其他 FP32 实验的 cuBLAS 中位数最低为 242.69 µs，与 V6 的 243.30 µs 很接近。因此本轮更有代表性的结论是 V6 相对 V1 的加速，以及同组内各方案的差异。详见[每次计时](benchmarks/run-03/history.csv)。

## 2. 从单行矩阵到多 token 前向

固定 N = 4096、K = 1024，改变 M。上图对应一次矩阵乘法，下图对应完整 MLP，两组分别使用自己的参考实现。虚线为 1×，超过虚线表示快于该组对照。

![V12 和 V13 的加速比随 M 的变化](benchmarks/run-03/speedup-run-03.svg)

**V12 的关键在于选核。** M = 1 时，N 从 4096 减少到 4095，B 的行跨度不再满足向量化路径的对齐条件。调度器从 `gemv_vec` 切换到 `gemv_warp`，耗时从 15.16 增至 92.06 µs。M = 64 时仍走小矩阵路径，耗时 458.45 µs。M = 128 时可以复用 V10，耗时降到 63.85 µs。

**V13 的收益与尺寸相关。** [测试程序](examples/benchmark_swiglu.cu)比较完整的 Gate、Up、SiLU 和 Down 前向。V13 用两个内核完成计算。固定 N、K 的 11 个采样点中，只有 M = 1 快于对照。M = 128 时，V13 耗时 406.27 µs，对照耗时 159.23 µs。单 token 的结果不能外推到长序列。

## 3. 数据与适用范围

- **测试方法**　固定随机种子 507，每次预热 5 次，用 CUDA Event 计时 5 组，每组 20 次。计时不含主机与设备间的数据拷贝。Nsight Compute 单独采集。
- **尺寸限制**　V4–V6 的默认分块要求 M、N 为 128 的倍数且 K 为 8 的倍数。V7–V11 的测试入口要求 M、N 为 128 的倍数且 K 为 16 的倍数。需要处理尾块时可参考 V12、V13。
- **波动与误差**　小尺寸对运行环境更敏感。例如 V12 单行向量化测试的 5 次耗时在 13.98–32.92 µs 之间。汇总表保留耗时范围、变异系数和最大绝对误差。

[run-03 统一重测](benchmarks/run-03/README.md) · [GEMM 汇总](benchmarks/run-03/summary.csv) · [MLP 汇总](benchmarks/run-03/swiglu_summary.csv) · [硬件指标](benchmarks/run-03/hardware.csv) · [原始计时](benchmarks/run-03/raw/)

[MIT License](LICENSE)
