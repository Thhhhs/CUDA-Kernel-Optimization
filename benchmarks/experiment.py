"""Build, measure and profile the full CUDA suite in an isolated run directory."""
import argparse
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import hardware
import mlp
import report
import sweep

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / 'build' / 'experiments'
SQUARE = (1024, 1024, 1024)
# Union of the original sweep and all additional shapes in the older MLP log.
SHAPES = sweep.SIZES + [(1, 1, 1), (2, 129, 31), (4, 1024, 512), (5, 256, 17),
                       (16, 16, 16), (16, 48, 80), (32, 64, 128), (128, 128, 32)]
KERNELS = {
    'V1': ('sgemm_v1_native', 'sgemm_native'),
    'V2': ('sgemm_v2_block_tiling', 'sgemm_block_tiling'),
    'V3': ('sgemm_v3_thread_tiling', 'sgemm_thread_tiling'),
    'V4': ('sgemm_v4_float4', 'sgemm_float4'),
    'V5': ('sgemm_v5_padding', 'sgemm_bank_conflict'),
    'V6': ('sgemm_v6_double_buffer', 'sgemm_double_buffer'),
    'V7': ('hgemm_v7_wmma', 'gemm_wmma'),
    'V8': ('hgemm_v8_mma', 'gemm_mma'),
    'V9': ('hgemm_v9_async', 'gemm_async'),
    'V10': ('hgemm_v10_swizzle', 'gemm_swizzle'),
    'V11': ('hgemm_v11_CuTe', 'gemm_CuTe'),
    'V2-4x8': ('sgemm_v2_block_tiling', 'sgemm_block_tiling'),
    'V12': ('hgemm_v12_small_M', None),
    'V13': ('hgemm_v13_swiglu', None),
}
LABELS = dict(zip(KERNELS, [
    'Naive', 'Block tiling', 'Warp and thread tiling', 'Vector loads (float4)',
    'Shared memory padding', 'Double buffering', 'WMMA', 'PTX MMA + ldmatrix',
    'WMMA + cp.async', 'XOR swizzle + 3 stages', 'CuTe',
]))
CASES = [(v, SQUARE) for v in KERNELS if v not in ('V12','V13')]
CASES += [(v, dims) for dims in SHAPES for v in ('V12', 'V13')]


def build(arch, cutlass):
    BIN.mkdir(parents=True, exist_ok=True)
    def compile_one(version):
        source, kernel = KERNELS[version]
        main = 'examples/benchmark_sgemm.cu' if source.startswith('sgemm') else 'examples/benchmark_hgemm.cu'
        args = ['nvcc', '-O3', '-lineinfo', '-std=c++17', '-arch='+arch, '-I.', '-Iinclude']
        if version == 'V13':
            main = 'examples/benchmark_swiglu.cu'
        elif version != 'V1':
            args.append(f'-DGEMM_FILE=kernels/{source}.cu')
            if kernel:
                args.append('-DGEMM_KERNEL='+kernel)
        if version == 'V2-4x8':
            args += ['-DGEMM_BLOCK_X=4', '-DGEMM_BLOCK_Y=8']
        if version == 'V11':
            args += ['-I', str(cutlass / 'include')]
        subprocess.run([*args, main, '-lcublas', '-o', str(BIN/version)], cwd=ROOT, check=True)
        print('Built', version, flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(compile_one, KERNELS))


def measure(out):
    raw = out/'raw'
    raw.mkdir(parents=True, exist_ok=False)
    env = None
    counts = {'gemm': 0, 'swiglu': 0}
    for trial in range(5):
        for index, (version, dims) in enumerate(CASES):
            print(f'[{trial+1}/5 · {index+1}/{len(CASES)}] {version} {dims}', flush=True)
            run = subprocess.run([str(BIN/version), *map(str,dims)], cwd=raw,
                                 stdout=subprocess.PIPE, text=True)
            if run.returncode:
                raise SystemExit(f'{version} failed\n{run.stdout}')
            kind = 'swiglu' if version == 'V13' else 'gemm'
            counts[kind] += 1
            rows = report.read_rows(raw/f'{kind}_benchmarks.csv', ('M','N','K','check'))
            row = rows[-1]
            if (len(rows) != counts[kind] or row['check'] != 'PASS'
                    or tuple(int(row[k]) for k in 'MNK') != dims
                    or report.key(row,['warmup','rounds','reps']) != ('5','5','20')):
                raise ValueError(f'Unexpected result: {row}')
            if kind == 'swiglu':
                # Same device 0 and runtime as the immediately preceding V12 process.
                row.update(series=out.name, **env)
                mlp.summarize([row])
                report.write_rows(out/'swiglu_history.csv',[row],mlp.COLUMNS,append=True)
                continue
            source, kernel = KERNELS[version]
            if (row['file'] != f'kernels/{source}.cu' or kernel and row['kernel'] != kernel
                    or version == 'V2-4x8' and row['block_xy'] != '4x8'):
                raise ValueError(f'Wrong binary for {version}: {row}')
            current = {k:row[k] for k in mlp.ENV}
            if env and current != env:
                raise ValueError('GPU or CUDA environment changed')
            env = current
            bk = re.search(r'\bBK=(\d+)',run.stdout)
            item = {k:row[k] for k in report.COLS[3:]}
            item.update(series=out.name,version=version,
                        bk=bk[1] if bk else ('' if version == 'V1' else '8'))
            report.validate(item)
            report.write_rows(out/'history.csv',[item],report.COLS,append=True)


def ncu_name(version, dims):
    return version + '_' + 'x'.join(map(str,dims))


def load_runs(out):
    gemm = report.read_rows(out/'history.csv',report.COLS)
    swiglu = report.read_rows(out/'swiglu_history.csv',mlp.COLUMNS)
    for rows, is_mlp in [(gemm, False), (swiglu, True)]:
        raw = out/'raw'/('swiglu_benchmarks.csv' if is_mlp else 'gemm_benchmarks.csv')
        fields = mlp.FIELDS if is_mlp else report.COLS[3:]
        original = report.read_rows(raw,fields)
        if len(original) != len(rows) or any(report.key(a,fields) != report.key(b,fields)
                                             for a,b in zip(original,rows)):
            raise ValueError(f'History does not match {raw.name}')
        expected = [(v,d) for v,d in CASES if (v == 'V13') == is_mlp] * 5
        found = [(r['version'],tuple(int(r[k]) for k in 'MNK')) for r in rows]
        if found != expected or any(r['series'] != out.name or r['check'] != 'PASS' for r in rows):
            raise ValueError('Incomplete or mismatched batch')
    return gemm,swiglu


def profile(out):
    load_runs(out)
    folder = out/'raw'/'ncu'
    folder.mkdir(exist_ok=True)
    # Reports contain local build paths. Keep the portable counters in hardware.csv.
    (folder/'.gitignore').write_text('*.ncu-rep\n*.ncu-repz\n',encoding='utf-8')
    for i,(version,dims) in enumerate(CASES,1):
        path = folder/ncu_name(version,dims)
        if list(folder.glob(path.name+'.ncu-rep*')):
            continue
        launches = 2 if version=='V13' else 1
        print(f'[{i}/{len(CASES)}] {path.name}', flush=True)
        cmd = ['ncu','--set','full','-s',str(5*launches),'-c',str(launches),
               '-o',str(path),str(BIN/version),*map(str,dims),'--profile']
        run = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if run.returncode or not list(folder.glob(path.name+'.ncu-rep*')):
            raise SystemExit(run.stdout)


def counters(out, version, dims, bench):
    folder = out/'raw'/'ncu'
    paths = list(folder.glob(ncu_name(version,dims)+'.ncu-rep*'))
    if len(paths) != 1:
        raise ValueError(f'Expected one profile for {version} {dims}')
    path = paths[0]
    launches, units = hardware.read_launches(path)
    stages = ['Gate+Up', 'Down'] if version == 'V13' else ['GEMM']
    if len(launches) != len(stages):
        raise ValueError(f'Unexpected launch count in {path.name}')
    result = []
    for stage,launch in zip(stages,launches):
        config = bench.copy()
        if version == 'V13':
            m,n,k = dims
            wmma = m%16 == n%16 == k%16 == 0
            tile = '16x64' if wmma else ('1x4' if m==1 else '4x4')
            config.update(precision='FP16+FP32', block_xy='32x4', tile_mn=tile,
                          kernel='swiglu_wmma' if wmma else 'swiglu_warp')
            if stage == 'Down':
                # Output columns of Down are the original hidden width.
                config['N'],config['K'] = config['K'],config['N']
        record = hardware.extract_launch(path,config,launch,units)
        record.update(stage=stage, N=bench['N'], K=bench['K'])
        result.append(record)
    return result


def extract(out):
    gemm,swiglu = load_runs(out)
    lookup = {(r['version'],tuple(int(r[k]) for k in 'MNK')):r for r in gemm+swiglu}
    def parse(case):
        return counters(out, *case, lookup[case])
    with ThreadPoolExecutor(max_workers=3) as pool:
        data = [row for group in pool.map(parse,CASES) for row in group]
    report.write_rows(out/'hardware.csv', data, hardware.FIELDS+['stage'])


def hardware_report(out):
    links = '[性能汇总](README.md) · [全部指标](hardware.csv)'
    if (out/'USAGE.md').exists():
        links += ' · [采集方法](USAGE.md)'
    lines = ['# Nsight Compute 硬件指标', '', links, '',
             '每组配置独立采集一次。NCU 会重放内核，以下耗时仅用于诊断。正式测速使用 CUDA Event。'
             '空白指标表示未采集。所有尺寸均为原始 M × N × K，V13 的 Down 投影输出宽度为 K。', '']
    if (out/'hardware.csv').exists():
        records = report.read_rows(out/'hardware.csv',hardware.FIELDS+['stage'])
        for name, rows in [('方阵与 V2 分块实验', [r for r in records if r['version'] not in ('V12','V13')]),
                           ('V12 调度路径', [r for r in records if r['version']=='V12']),
                           ('V13 融合投影与下投影', [r for r in records if r['version']=='V13'])]:
            lines += ['## '+name, '']
            values = []
            for r in rows:
                dims = ' × '.join(r[k] for k in 'MNK')
                label = r['version'] if name.startswith('方阵') else dims
                kernel = r['kernel'] if r['version']!='V13' else r['stage']
                values.append([label,kernel,r['duration_us'],r['registers'],r['static_smem_bytes'],
                               r['achieved_occ_pct'],r['sm_pct'],r['load_conflicts'],r['store_conflicts']])
            lines += report.table(['版本或尺寸','内核或阶段','采集 µs','寄存器/线程','共享内存 B',
                                   '占用率 %','SM 吞吐 %','读冲突','写冲突'],values)
    else:
        lines = ['# Nsight Compute', '', '尚未采集硬件指标。']
    (out/'hardware.md').write_text('\n'.join(lines),encoding='utf-8')


def render(out):
    gemm,swiglu = load_runs(out)
    # Keep dispatch and the alternative V2 block separate from the main progression.
    standard = [r for r in gemm if r['version'] not in ('V12','V2-4x8')]
    groups = report.summarize(standard)
    for version in ('V2-4x8','V12'):
        groups += report.summarize([r for r in gemm if r['version']==version])
    report.render(groups, None, mlp.summarize(swiglu), output=out, labels=LABELS)
    hardware_report(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['build','measure','profile','extract','render'])
    parser.add_argument('output',type=Path,nargs='?')
    parser.add_argument('--arch',default='sm_89')
    parser.add_argument('--cutlass',type=Path,default=Path.home()/'cutlass')
    args = parser.parse_args()
    if args.action == 'build':
        build(args.arch, args.cutlass.resolve())
        return
    if not args.output or not re.fullmatch(r'run-[0-9]+',args.output.name):
        parser.error('Provide a new run directory, e.g. benchmarks/run-04')
    out = args.output.resolve()
    if args.action == 'measure':
        out.mkdir(parents=True,exist_ok=False)
        measure(out)
    elif args.action == 'profile':
        profile(out)
        extract(out)
    elif args.action == 'extract':
        extract(out)
    else:
        render(out)


if __name__ == '__main__':
    main()
