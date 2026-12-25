# 复现实验

[首页](../../README.md) · [全部计时](README.md) · [硬件指标](hardware.md)

本批次在 NVIDIA GeForce RTX 4060 Laptop GPU 上运行，使用 SM 89、CUDA Toolkit 13.5.37、驱动 616.92、CUTLASS 4.2.0、Nsight Compute 2026.4.0。日志中的 Runtime 13050 和 Driver API 13040 是 CUDA API 版本号。实验没有锁定 GPU 频率，实测会受到温度、供电和其他负载影响。

## 从源码复现

在项目根目录运行以下命令。需要 Python 3.8+、nvcc、cuBLAS、C++17 编译器和 CUTLASS 源码。V11 通过 CUTLASS 提供的 CuTe 头文件编译。将 `--cutlass` 指向实际目录。使用其他 GPU 时调整目标架构，V9 和 V10 使用了 Ampere 及后续架构支持的异步拷贝指令。

```bash
python3 benchmarks/experiment.py build --arch sm_89 --cutlass "$HOME/cutlass"
python3 benchmarks/experiment.py measure benchmarks/run-04
python3 benchmarks/experiment.py profile benchmarks/run-04
python3 benchmarks/experiment.py render benchmarks/run-04
```

- `build` 使用相同的 `nvcc -O3 -lineinfo -std=c++17 -arch=sm_89` 选项，生成 `build/experiments/V1` 至 `V13` 和 `V2-4x8`。各版本的宏定义见 [experiment.py](../experiment.py)。
- `measure` 只接受新目录。若已存在 `run-04`，为后续命令统一换用下一个批次名。任一进程校验失败时停止，已写入的原始记录保留。
- `profile` 需要 ncu 和性能计数器权限。只复现延迟时可以跳过。采集结束后会生成 `hardware.csv`，可用 `extract` 从本地原始报告重新导出。
- `render` 仅使用 Python 标准库和批次 CSV。重建本轮报告可直接执行 `python3 benchmarks/experiment.py render benchmarks/run-03`，无需 GPU。

## 单独编译 V12 和 V13

在项目根目录执行以下命令，无需 CUTLASS。使用其他 GPU 时请调整 `-arch`。

```bash
mkdir -p build
nvcc -O3 -lineinfo -std=c++17 -arch=sm_89 -I. -Iinclude \
    -DGEMM_FILE=kernels/hgemm_v12_small_M.cu examples/benchmark_hgemm.cu -lcublas -o build/v12
nvcc -O3 -lineinfo -std=c++17 -arch=sm_89 -I. -Iinclude examples/benchmark_swiglu.cu -lcublas -o build/v13
cd build
./v12 1 4096 1024
./v13 1 4096 1024
```

## 计时和校验

每轮按 V1–V11、V2-4x8、V12 与 V13 配对尺寸依次运行，每组配置独立启动一个进程，共执行五轮。默认 V2 使用 16 × 16 个线程，额外的 4 × 8 对照使用相同的 128 × 128 输出分块和 BK = 8。V12 和 V13 共享同一份 24 个尺寸的清单，包含前两批实验及早期 V13 的所有尺寸。

1. 固定 `srand(507)`。每次先测参考实现，再测目标实现，两者读取相同输入。V1–V6 使用 `CUBLAS_COMPUTE_32F_PEDANTIC`，其余版本使用 FP16 输入和 `CUBLAS_COMPUTE_32F`。
2. 每个实现预热 5 次，CUDA Event 计时 5 组，每组 20 次。组耗时除以 20，取 5 组的中位数，写入[原始 GEMM 表](raw/gemm_benchmarks.csv)或[原始 MLP 表](raw/swiglu_benchmarks.csv)。设备分配、初始化和主机拷贝都在计时外。
3. 每个尺寸和版本分别取 5 次独立进程的耗时中位数。加速比为参考中位数除以目标中位数。GEMM 按 2MNK 计算，MLP 按 6MNK 计算，后者的耗时包含激活。V13 的原始 cuBLAS_ms 含 3 次 GEMM 和 1 次逐元素运算。
4. 逐元素检查有限值和误差上限 `atol + rtol × |参考值|`。GEMM 输出 C 的 atol、rtol 均为 1e-4。V13 中间值 H 用 1e-4、1e-3，输出 Y 用 1e-3、1e-3。CSV 中的误差是五次运行的最大绝对误差。
5. 逐次记录中的 V13 环境来自紧邻的 V12 进程，两者均使用设备 0。V12 的 BK 来自程序打印的实际调度参数。V1 不使用 BK，V2–V6 固定为 8。

## 硬件计数器

每组配置单独运行一次 `ncu --set full`。V1–V12 跳过 5 次预热，记录一次内核启动。V13 跳过 10 次启动，依次记录一次融合 Gate/Up 和一次 Down。原始报告保存在本地 `raw/ncu/`，其中可能含有编译路径，默认忽略二进制报告。可移植的 [hardware.csv](hardware.csv) 保留报告名、原始输入尺寸、阶段、分块和计数器。

`stage=Down` 行沿用完整 MLP 的 M、N、K，实际输出为 M × K。提取脚本按实际输出维度检查网格，核对内核名称、设备和线程数。NCU 重放期间的采集耗时不参与性能排名。计数器缺失时留空，实测为零时保留 0。
