"""在新目录里串行测试 V12、V13。两个程序均使用 CUDA 设备 0。"""
import argparse
import csv
from pathlib import Path
import re
import subprocess

SIZES = [(m, 4096, 1024) for m in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)]
# 方阵与边界尺寸，覆盖短 K、非向量化 GEMV 和不完整的分块。
SIZES += [(1024, 1024, 1024), (1, 35, 17), (1, 4095, 1024), (3, 37, 33), (9, 127, 257)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path, help='新的原始数据目录')
    parser.add_argument('--v12', type=Path, required=True)
    parser.add_argument('--v13', type=Path, required=True)
    parser.add_argument('--repeat', type=int, default=5)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error('每个尺寸至少运行一次')
    args.out.mkdir(parents=True, exist_ok=False)
    programs = [(args.v12.resolve(), 'gemm_benchmarks.csv'),
                (args.v13.resolve(), 'swiglu_benchmarks.csv')]
    for i in range(args.repeat):
        for j, dims in enumerate(SIZES):
            print(f'[{i+1}/{args.repeat}] {dims}', flush=True)
            for exe, name in programs:
                cmd = [str(exe), *map(str, dims)]
                run = subprocess.run(cmd, cwd=args.out, stdout=subprocess.PIPE, text=True)
                if run.returncode:
                    raise SystemExit(f'{cmd} 失败\n{run.stdout}')
                with (args.out / name).open(newline='') as f:
                    rows = list(csv.DictReader(f))
                if len(rows) != i * len(SIZES) + j + 1:
                    raise ValueError(f'{name} 未按预期追加一行')
                row = rows[-1]
                if tuple(int(row[k]) for k in 'MNK') != dims or row['check'] != 'PASS':
                    raise ValueError(f'错误的尺寸或结果 {row}')
                if name == 'gemm_benchmarks.csv':
                    if row['file'] != 'kernels/hgemm_v12_small_M.cu':
                        raise ValueError('需要使用 V12 调度程序')
                    # 通用 GEMM CSV 没有 BK，保留实际启动时打印的参数。
                    bk = re.search(r'\bBK=(\d+)', run.stdout)
                    if not bk:
                        raise ValueError('缺少 BK')
                    with (args.out / 'bk.txt').open('a') as f:
                        print(bk[1], file=f)
                elif row['version'] != 'V13':
                    raise ValueError('需要使用 V13 SwiGLU 程序')


if __name__ == '__main__':
    main()
