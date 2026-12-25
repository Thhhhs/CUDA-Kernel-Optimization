#!/usr/bin/env python3
"""从 GEMM 程序追加的 CSV 里选取最后一行。只使用 Python 标准库。"""
import argparse, subprocess, tempfile
import hardware
import mlp
import sweep
import csv
import math
import re
import statistics
from pathlib import Path
from collections import defaultdict
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
HISTORY = HERE / 'history.csv'
SWIGLU = HERE / 'swiglu_history.csv'
COLS = ('series version bk unix_time gpu cuda_runtime driver_api precision M N K '
        'file kernel block_xy tile_mn smem_bytes warmup rounds reps ms cuBLAS_ms '
        'max_abs_error check').split()
GROUP = 'series gpu precision M N K cuda_runtime driver_api warmup rounds reps'.split()
VARIANT = 'version kernel file block_xy tile_mn bk smem_bytes'.split()

def read_rows(path, required):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        missing = set(required) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'{path.name} 缺少列 ' + ', '.join(sorted(missing)))
        return list(reader)

def validate(r):
    if not all(r.get(k) for k in 'series version gpu precision M N K kernel block_xy tile_mn'.split()):
        raise ValueError('测试记录缺少版本、设备、尺寸或 Kernel 参数')
    if any(int(r[k]) <= 0 for k in ('M','N','K')):
        raise ValueError('矩阵尺寸必须为正数')
    if r['check'] != 'PASS':
        raise ValueError('仅收录通过正确性校验的记录，请检查 check 列')
    for k in ('block_xy','tile_mn'):
        if not re.fullmatch(r'[1-9]\d*x[1-9]\d*',r[k]):
            raise ValueError(k+' 应为正整数 x 正整数')
    if r['bk'] and int(r['bk'])<=0:
        raise ValueError('BK 必须为正数')
    for k in ('ms','cuBLAS_ms','max_abs_error'):
        v = float(r[k])
        if not math.isfinite(v) or v < 0 or (v == 0 and k != 'max_abs_error'):
            raise ValueError('无效数值 ' + k)

def key(row, fields):
    return tuple(row[k] for k in fields)

def clean(s):
    return escape(str(s)).replace('|', '&#124;').replace('\n', ' ')

def summarize(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        validate(r)
        groups[key(r,GROUP)][key(r,VARIANT)].append(r)
    result = []
    for group, variants in groups.items():
        g = dict(zip(GROUP,group))
        ops = 2 * int(g['M']) * int(g['N']) * int(g['K']) / 1e9
        data = []
        for variant, runs in variants.items():
            a = dict(zip(VARIANT,variant))
            a['ms'] = statistics.median(float(r['ms']) for r in runs)
            ref_times = [float(r['cuBLAS_ms']) for r in runs]
            a['lib'] = statistics.median(ref_times)
            a['tflops'] = ops / a['ms']
            a['pct'] = 100*a['lib']/a['ms']
            a['error'] = max(float(r['max_abs_error']) for r in runs)
            a['count'] = len(runs)
            times=[float(r['ms']) for r in runs]
            a.update(low=min(times),high=max(times),lib_tf=ops/a['lib'],
                     cv=100*statistics.stdev(times)/statistics.mean(times) if len(times)>1 else None)
            a.update(reference_min_ms=min(ref_times),reference_max_ms=max(ref_times))
            data.append(a)
        def order(a):
            return [int(x) if x.isdigit() else x.lower() for x in re.split(r'(\d+)',a['version'])]
        data.sort(key=order)
        base = [a['ms'] for a in data if a['version'].lower() == 'v1']
        for a in data:
            a['speed'] = base[0]/a['ms'] if len(base)==1 else None
        result.append((g,data))
    return sorted(result,key=lambda z:z[0]['series']=='archive')

def draw(groups, output=HERE, labels=None):
    h=112+sum(137+len(rows)*50 for _,rows in groups)
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 {h}" width="1080" height="{h}" role="img">',
         '<title>GEMM benchmark results by version and configuration</title>',
         '<style>text{font-family:Arial, sans-serif;font-variant-numeric:tabular-nums}</style>',
         f'<rect width="1080" height="{h}" fill="#edf3f8" rx="16"/>']
    navy,teal,hint='#112d44','#007768','#506981'
    def txt(x,y,t,size=16,w=400,color=navy,end=False):
        align='end' if end else 'start'
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{w}" fill="{color}" text-anchor="{align}">{escape(str(t))}</text>')
    def box(x,y,width,height,fill,r=4):
        svg.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="{r}" fill="{fill}"/>')
    txt(28,42,'GEMM  /  Performance by configuration',26,700)
    txt(29,69,'Median kernel time   ·   Throughput in TFLOPS   ·   PASS only',16,400,hint)
    box(763,34,22,12,teal)
    txt(794,46,'Kernel',15,700,teal)
    box(874,31,4,19,navy,0)
    txt(887,46,'cuBLAS reference',15,600)
    y=90
    for g,rows in groups:
        box(16,y,1048,119+50*len(rows),'white',10)
        txt(35,y+31,f"{g['series']}   /   {g['precision']}   /   {g['M']} × {g['N']} × {g['K']}",19,700)
        txt(1040,y+30,g['gpu'][:42],15,400,hint,True)
        label_x, label = (120,'IMPLEMENTATION') if labels else (212,'BLOCK / TILE / BK')
        for x,t,end in [(35,'VERSION',0),(label_x,label,0),(496,'TIME (ms)',1),(524,'THROUGHPUT',0),(908,'TFLOPS',1),(1040,'vs cuBLAS',1)]:
            txt(x,y+62,t,13,700,hint,end)
        scale=287/max(max(a['tflops'],a['lib_tf']) for a in rows)
        y+=91
        for a in rows:
            txt(35,y+5,a['version'],14 if len(a['version'])<15 else 12,700)
            detail = f"{a['block_xy']} / {a['tile_mn']} / {a['bk'] or '–'}"
            txt(label_x,y+5,labels.get(a['version'],detail) if labels else detail,15 if labels else 14,400,hint)
            txt(496,y+5,f"{a['ms']:.6f}",16,600,navy,True)
            box(524,y-8,287,16,'#e5edf3')
            box(524,y-8,scale*a['tflops'],16,teal)
            box(524+scale*a['lib_tf']-1.5,y-12,3,24,navy,0)
            txt(908,y+5,f"{a['tflops']:.3f}",17,700,teal,True)
            txt(1040,y+5,f"{a['pct']:.2f}%",17,700,navy,True)
            y+=50
        box(31,y-22,1017,39,'#e5f5f1',5)
        if labels:
            best = min(rows,key=lambda r:r['ms'])
            lo,hi = min(a['lib'] for a in rows),max(a['lib'] for a in rows)
            msg=(f"Fastest in group: {best['version']}      /      {best['tflops']:.3f} TFLOPS"
                 f"      /      Paired cuBLAS medians: {lo*1000:.2f} – {hi*1000:.2f} µs")
        elif len(rows)>1:
            a,b=rows[-2:]
            msg=(f"{b['version']} vs {a['version']}     /     {a['ms']/b['ms']:.2f}× throughput"
                 f"     /     {100*(b['ms']/a['ms']-1):+.2f}% time     /     {b['pct']-a['pct']:+.2f} pp vs cuBLAS")
        else:
            a=rows[0]
            msg=f"{a['count']} run(s)     /     {a['low']:.6f} – {a['high']:.6f} ms     /     Max absolute error {a['error']:.4g}"
        txt(44,y+3,msg,15,600,teal)
        y+=46
    svg.append('</svg>')
    (output/'throughput.svg').write_text('\n'.join(svg)+'\n',encoding='utf-8')

def table(head,rows):
    return ['| '+' | '.join(clean(v) for v in row)+' |' for row in
            [head,['---']+['---:']*(len(head)-1)]+rows]+['']

def fmt(v,n=2,suffix=''):
    if v is None or v=='': return '—'
    return f'{float(v):.{n}f}'+suffix

def calc(g,a):
    m,n,k=[int(g[key]) for key in ('M','N','K')]
    bx,by=map(int,a['block_xy'].split('x'))
    bm,bn=map(int,a['tile_mn'].split('x'))
    bk=int(a['bk'] or 0)
    tiled=g['precision'].upper()=='FP32' and ('tiling' in a['kernel'] or bk)
    threads=bx*by
    grids=math.ceil(m/bm)*math.ceil(n/bn)
    return dict(grid=grids,threads=threads,warps=math.ceil(threads/32),
                outputs=bm*bn/threads,k_steps=math.ceil(k/bk) if bk else None,
                ai_block=bm*bn/(2*(bm+bn)) if tiled else None,
                ai_with_write=2*bm*bn*k/(4*((bm+bn)*k+bm*bn)) if tiled else None,
                single_kib=4*bk*(bm+bn)/1024 if tiled and bk else None)

def show_prof(profs):
    links = '[历史计时汇总](summary.csv) · [硬件原始值](hardware.csv)'
    if (HERE/'USAGE.md').exists():
        links += ' · [读数说明](USAGE.md)'
    result=['# Nsight Compute 硬件实测','',
            links,'',
            '每个编号代表一次独立采集。空缺显示为 —，实测为零保留 0。硬件采集耗时不参与常规测速排名。','']
    if not profs:
        result+=['暂无硬件采集。']
    for start in range(0,len(profs),12):
        batch=profs[start:start+12]
        ids=[f'P{start+i+1}' for i in range(len(batch))]
        result+=['## '+' · '.join(ids),'']
        for ident,r in zip(ids,batch):
            result+=[clean(f"**{ident}** · {r['series']} / {r['version']} · {r['precision']} · {r['M']} × {r['N']} × {r['K']} · {r['gpu']}"),
                     '',clean(f"Kernel {r['kernel']} · Block {r['block_xy']} · Tile {r['tile_mn']} · BK {r['bk'] or '—'} · {r['source']}"),'']
        for title,first,last in [('吞吐与缓存','duration_us','dram_write_bytes'),
                                 ('资源与占用率','grid_size','achieved_occ_pct'),
                                 ('调度与访存冲突','active_warps','shared_spills'),
                                 ('Warp 停顿周期 / 发射指令','long_scoreboard','wait')]:
            keys=list(hardware.METRICS)
            result+=['### '+title,'']
            result+=table(['指标']+[v+' '+r['version'] for v,r in zip(ids,batch)],
                          [[hardware.METRICS[key][0]]+[r[key] or '—' for r in batch]
                           for key in keys[keys.index(first):keys.index(last)+1]])
    return result

def load_sweep(directory, series):
    gemm = read_rows(directory/'gemm_benchmarks.csv', COLS[3:])
    swiglu = read_rows(directory/'swiglu_benchmarks.csv', mlp.FIELDS)
    blocks = (directory/'bk.txt').read_text().splitlines()
    if not gemm or len(gemm) % len(sweep.SIZES) or len(gemm) != len(swiglu) or len(gemm) != len(blocks):
        raise ValueError('需要完整的 V12 和 V13 扫描记录')
    result = []
    for i, (g, m, bk) in enumerate(zip(gemm, swiglu, blocks)):
        if (g['file'] != 'kernels/hgemm_v12_small_M.cu' or g['precision'] != 'FP16+FP32'
                or tuple(int(g[k]) for k in 'MNK') != sweep.SIZES[i % len(sweep.SIZES)]
                or key(g, 'MNK') != key(m, 'MNK') or not bk):
            raise ValueError(f'扫描结果第 {i+1} 条的程序、尺寸或分块不匹配')
        row = {k:g[k] for k in COLS[3:]}
        row.update(series=series, version='V12', bk=bk)
        validate(row)
        result.append(row)
        # 两个程序在相同环境中依次使用设备 0，V13 原始 CSV 未写入设备字段。
        m.update(series=series, **{k:g[k] for k in mlp.ENV})
    return result, swiglu


def write_rows(path, rows, fields, append=False):
    with path.open('a' if append else 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        if not f.tell():
            writer.writeheader()
        writer.writerows(rows)


def draw_sweep(series, rows, path):
    """两个子图分别相对于各自的基准，横轴按 M 的倍增顺序排列。"""
    navy, gray = '#122e47', '#47617a'
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 660" width="1060" height="660" role="img">',
           '<title>Speedup by M, relative to each workload’s own reference</title>',
           '<style>text{font-family:Arial,sans-serif;font-variant-numeric:tabular-nums}</style>',
           '<rect width="1060" height="660" fill="#edf3f8" rx="16"/>']

    def text(x,y,s,size=16,color=navy,anchor='start',weight=400):
        svg.append(f'<text x="{x}" y="{y:.1f}" font-size="{size}" fill="{color}" '
                   f'text-anchor="{anchor}" font-weight="{weight}">{escape(str(s))}</text>')

    text(28,40,'Speedup by M',26,weight=700)
    text(1030,39,f'{series}    /    N = 4096    /    K = 1024',17,gray,'end')
    text(28,68,'Median reference time ÷ median measured time    ·    Above 1× is faster    ·    Independent scales',16,gray)
    for i,(label,color,values) in enumerate(rows):
        top = 88 + i*285
        bottom = top+222
        svg.append(f'<rect x="16" y="{top}" width="1028" height="268" fill="white" rx="10"/>')
        text(36,top+32,label,19,color,weight=700)
        scale = 145/max(1.0,max(values))
        for j, value in enumerate(values):
            x = 125+j*86
            h = scale*value
            svg.append(f'<rect x="{x-22}" y="{bottom-h:.2f}" width="44" height="{h:.2f}" fill="{color}" rx="3"/>')
            # 靠近 1× 的标注移到虚线上方，避免数字与基准线重叠。
            label_y = bottom - (scale if 0 < scale-h < 26 else h) - 10
            text(x,label_y,f'{value:.2f}×',16,navy,'middle',700)
            text(x,bottom+26,2**j,16,gray,'middle')
        for level, label in [(0,'M'), (1,'1×')]:
            y = bottom-level*scale
            dash = 'stroke-dasharray="5 4"' if level else ''
            svg.append(f'<path d="M80 {y:.1f} H1020" stroke="{navy}" stroke-width="1.5" {dash}/>')
            text(60,y+(5 if level else 26),label,16,navy,'end',700)
    path.write_text('\n'.join(svg+['</svg>', '']),encoding='utf-8')


def sweep_charts(v12, mlps, output=HERE):
    charts = []
    for series in dict.fromkeys(r['series'] for r in v12):
        if not re.fullmatch(r'[A-Za-z0-9_.-]{1,18}', series):
            continue
        panels = []
        for title, color, records, field, factor in [
                ('V12   /   Small-M GEMM vs cuBLAS GEMM', '#007768', v12, 'cuBLAS_pct', 0.01),
                ('V13   /   SwiGLU MLP vs 3 cuBLAS GEMMs + activation', '#355aaf', mlps, 'speedup', 1)]:
            points = [r for r in records if r['series']==series and (r['N'], r['K'])==('4096', '1024')]
            points.sort(key=lambda r:int(r['M']))
            if [int(r['M']) for r in points] != [2**i for i in range(11)]:
                break
            panels.append((title,color,[float(r[field])*factor for r in points]))
        if len(panels)==2:
            path = output/f'speedup-{series}.svg'
            draw_sweep(series, panels, path)
            charts += [f'![{series} · 固定 N 和 K 时的加速比]({path.name})', '']
    return charts


def show_sweep(summary, mlps, output=HERE):
    v12 = [a for a in summary if a['version']=='V12']
    if not v12 and not mlps:
        return []
    out = ['## V12 与 V13 的尺寸测试', '',
           'V12 测一次 GEMM，V13 测完整 SwiGLU MLP 前向。各自的加速比为对照耗时中位数 ÷ 实现耗时中位数，大于 1× 表示快于对应对照。', '',
           '同一尺寸分多次启动程序，表中耗时取中位数，最大绝对误差取所有运行中的最大值。尺寸顺序为 M × N × K。', '']
    out += sweep_charts(v12, mlps, output)
    for version, records in [('V12', v12), ('V13', mlps)]:
        if not records:
            continue
        if version == 'V12':
            out += ['### V12 · Small-M GEMM', '',
                    'FP16 输入，FP32 累加和输出，对照为一次 cuBLAS GEMM。表中给出调度器实际选用的内核及输出分块。', '',
                    '[逐次计时](history.csv) · [汇总和波动范围](summary.csv) · [实现](../kernels/hgemm_v12_small_M.cu)', '']
            header = ['M × N × K', '内核 / Tile', '次数', 'V12 ms', 'cuBLAS ms', '加速比', 'TFLOPS', '最大误差 C']
        else:
            out += ['### V13 · SwiGLU MLP', '',
                    'M 为 token 数，N 为中间维度，K 为隐藏维度。V13 融合 Gate、Up 和 SiLU 后再执行 Down，'
                    '对照为三次 cuBLAS GEMM 加独立逐元素激活。输入和中间值 H 为 FP16，累加与输出 Y 为 FP32。', '',
                    '计时包含激活和下投影，吞吐按三次矩阵乘的 6 × M × N × K 计算。原始 CSV 的 cuBLAS_ms 包含整个对照流程。', '',
                    '[逐次计时](swiglu_history.csv) · [汇总和波动范围](swiglu_summary.csv) · [实现](../kernels/hgemm_v13_swiglu.cu)', '']
            header = ['M × N × K', '次数', 'V13 ms', '对照 ms', '加速比', 'TFLOPS', '最大误差 H', '最大误差 Y']
        batches = defaultdict(list)
        for a in records:
            batches[key(a, ['series', *mlp.ENV, 'warmup', 'rounds', 'reps'])].append(a)
        for (series, gpu, runtime, driver, warmup, rounds, reps), rows in sorted(batches.items(), key=lambda item:item[0][0]=='legacy'):
            if series == 'legacy':
                out += ['<details>', '', '<summary>V13 历史单次记录（未记录环境，单独列出）</summary>', '']
            env = f'{gpu} · Runtime {runtime} · Driver API {driver}' if gpu else '设备与 CUDA 版本未记录'
            out += [clean(f'**{series}** · {env} · 预热 {warmup} 次 · {rounds} 组 × {reps} 次 · 全部 PASS'), '']
            values = []
            for a in rows:
                dims = ' × '.join(key(a,'MNK'))
                if version == 'V12':
                    ms, lib = float(a['kernel_ms']), float(a['cuBLAS_ms'])
                    desc = [a['kernel']+' / '+a['tile_mn']]
                    errors = [a['max_abs_error']]
                else:
                    ms, lib = float(a['mlp_ms']), float(a['reference_ms'])
                    desc = []
                    errors = [a['max_abs_H'], a['max_abs_Y']]
                values.append([dims, *desc, a['count'], fmt(ms,6), fmt(lib,6), fmt(lib/ms,2,'×'),
                               f"{float(a['tflops']):.4g}", *(f'{float(x):.3g}' for x in errors)])
            out += table(header, values)
            if series == 'legacy':
                out += ['</details>', '']
    if output != HERE:
        out = [line.replace('(../kernels/', '(../../kernels/') for line in out]
    return out


def render(groups,profs,mlps,output=HERE,labels=None):
    lines=['# GEMM 与 SwiGLU 性能记录','']
    if output != HERE:
        lines[0] += ' · ' + output.name
    links = []
    if mlps or any(a['version']=='V12' for _,data in groups for a in data):
        links.append('[V12 与 V13 的尺寸测试](#v12-与-v13-的尺寸测试)')
    if (output/'USAGE.md').exists():
        links.append('[复现方法](USAGE.md)')
    if links:
        lines += [' · '.join(links),'']
    files = '[逐次计时](history.csv) · [汇总 CSV](summary.csv) · [Nsight Compute](hardware.md)'
    if (output/'profiling.md').exists():
        files += ' · [实验笔记](profiling.md)'
    lines += [files,'']
    if groups or mlps:
        lines += ['![自写 Kernel 吞吐量与 cuBLAS 参照](throughput.svg)','',
                  '绿色条表示 Kernel，深色竖线表示 cuBLAS。各组独立缩放。只收录 PASS，— 表示未测、缺少基准或不适用。','']
    else:
        lines += ['暂无本地计时记录。使用 `python3 benchmarks/report.py V1 --csv <CSV 路径>` 导入 V1 的实测结果。','']
    summary=[]
    regular=[]
    for g,data in groups:
        # 单独扫描的 V12 尺寸集中展示，避免每个尺寸生成一整套单行表。
        compact = all(a['version']=='V12' for a in data)
        if not compact and (not labels or data[0]['version'] in labels):
            regular.append((g,data))
        perf,changes,stats,launch,models=[],[],[],[],[]
        prev=None
        for a in data:
            v=a['version']
            factor=prev['ms']/a['ms'] if prev else None
            cut=100*(1-a['ms']/prev['ms']) if prev else None
            delta=a['pct']-prev['pct'] if prev else None
            perf.append([v,fmt(a['ms'],6),fmt(a['tflops'],3),fmt(a['lib'],6),fmt(a['lib_tf'],3),fmt(a['pct'],2,'%'),fmt(a['speed'],2,'×')])
            changes.append([v,prev['version'] if prev else '—',fmt(factor,2,'×'),fmt(cut,2,'%'),fmt(delta),fmt(a['tflops']-prev['tflops'],3) if prev else '—'])
            stats.append([v,a['count'],fmt(a['low'],6),fmt(a['ms'],6),fmt(a['high'],6),fmt(a['cv'],2,'%'),f"{a['error']:.8g}",'PASS'])
            t=calc(g,a)
            launch.append([v,a['block_xy'],a['tile_mn'],a['bk'] or '—',t['grid'],t['threads'],t['warps'],f"{t['outputs']:g}"])
            models.append([v,t['k_steps'] or '—',fmt(t['ai_block']),fmt(t['ai_with_write']),fmt(t['single_kib']),a['smem_bytes'] or '—'])
            row={**g,**a,**t,'prev_version':prev['version'] if prev else '', 'vs_prev_x':factor,
                 'time_saved_pct':cut,'cuBLAS_gain_pp':delta,'check':'PASS','gain_tflops':a['tflops']-prev['tflops'] if prev else None}
            names=dict(ms='kernel_ms',lib='cuBLAS_ms',lib_tf='cuBLAS_tflops',cv='cv_pct',speed='vs_v1_x',error='max_abs_error',pct='cuBLAS_pct',low='min_ms',high='max_ms')
            summary.append({names.get(k,k):(f'{x:.10g}' if isinstance(x,float) else x) for k,x in row.items()})
            prev=a
        if compact:
            continue
        title = f"{g['series']} · {g['precision']} · {g['M']} × {g['N']} × {g['K']}"
        if data[0]['version']=='V2-4x8':
            title = '补充实验 · V2 线程块 4 × 8 · '+title
        lines+=['## '+clean(title),'',clean(g['gpu']),'']
        if g['series']=='archive':
            lines+=['两次 V2 终端记录来自历史截图。BK、测试轮数和电源状态未知，以下比值仅描述两次观测。','']
        else:
            lines+=[clean(f"CUDA Runtime {g['cuda_runtime']} · Driver API {g['driver_api']} · 预热 {g['warmup']} 次 · 每次 {g['rounds']} 组 × {g['reps']} 次"),'']
        lines+=['### 实测吞吐与耗时','']
        lines+=table(['版本','Kernel ms','TFLOPS','cuBLAS ms','cuBLAS TFLOPS','达到 cuBLAS','对 V1'],perf)
        if len(data)>1:
            lines+=['### 与上一行比较','','按版本名中的数字排序。耗时降幅为负时表示变慢，百分点按未四舍五入的比例计算。','']
            lines+=table(['版本','对比行','速度比','耗时降幅','cuBLAS 占比变化（百分点）','TFLOPS 变化'],changes[1:])
        lines+=['### 稳定性与正确性','','每条记录代表一次程序运行。CV 用多次耗时的样本标准差除以均值，单次运行留空。','']
        lines+=table(['版本','次数','最小 ms','中位 ms','最大 ms','CV','最大绝对误差','校验'],stats)
        lines+=['### 分块参数与并行度','','按二维 Tile 均分推算，边界线程可能少写或不写。','']
        lines+=table(['版本','Block','Tile','BK','总 Block','线程/Block','Warp/Block','输出数/线程'],launch)
        lines+=['### 理论模型与启动设置','','算术强度单位为 FLOP/B。单缓冲列按 FP32 且无填充计算。动态共享内存来自启动参数，值为 0 时仍可能使用静态共享内存。','']
        lines+=table(['版本','K 分块数','只计 A/B','含 C 写回','单缓冲 KiB','动态共享内存 B'],models)
    lines+=show_sweep(summary, mlps, output)
    lines+=['## 单次 GEMM 的计算方法','',
            '- TFLOPS = 2 × M × N × K ÷ (Kernel 毫秒数 × 10⁹)。吞吐量根据中位数推算。',
            '- 达到 cuBLAS 的百分比 = cuBLAS 耗时中位数 ÷ Kernel 耗时中位数 × 100%。',
            '- 对 V1 的加速比 = 同组唯一 V1 耗时 ÷ 当前耗时。只比较相同精度、设备、形状、运行环境和测量设置。',
            '- 对完整 FP32 分块，假设 C = A × B，A、B 各 Tile 每轮读取一次，C 写回一次。只计输入时为 BM × BN ÷ [2 × (BM + BN)]，含写回时为 BM × BN × K ÷ [2 × ((BM + BN) × K + BM × BN)]。这两项不代表实际 DRAM 流量。','']
    if summary:
        write_rows(output/'summary.csv',summary,list(summary[0]))
    else:
        (output/'summary.csv').write_text('series,version,ms,tflops\n',encoding='utf-8')
    report_name = 'history.md' if output == HERE else 'README.md'
    (output/report_name).write_text('\n'.join(lines),encoding='utf-8')
    if profs is not None:
        (output/'hardware.md').write_text('\n'.join(show_prof(profs)),encoding='utf-8')
    if mlps:
        write_rows(output/'swiglu_summary.csv',mlps,list(mlps[0]))
    draw(regular,output,labels)

def collect(args):
    if not args.repeat:
        rows=read_rows(args.csv,COLS[3:])
        if not rows: raise ValueError('CSV 中没有数据')
        return rows[-1:]
    exe=args.exe.resolve()
    rows=[]
    # 隔离程序按相对路径写出的 CSV，避免误收旧行。
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(args.repeat):
            print(f'[GEMM] {i+1}/{args.repeat}',flush=True)
            subprocess.run([str(exe),*map(str,args.size)],cwd=tmp,check=True)
            fresh=read_rows(Path(tmp)/'gemm_benchmarks.csv',COLS[3:])
            if len(fresh)!=i+1 or [int(fresh[-1][k]) for k in 'MNK']!=list(args.size):
                raise ValueError('程序每次运行应追加一行，且 M/N/K 与参数一致')
            rows.append(fresh[-1])
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('version',nargs='?',help='如 V1、V2、V3；省略时重建图表')
    p.add_argument('--bk',type=int,help='模板参数 BK，朴素版本可省略')
    p.add_argument('--series',default='run-01')
    p.add_argument('--sweep',type=Path,help='导入 sweep.py 生成的一组 V12 和 V13 数据')
    p.add_argument('--csv',type=Path,default=HERE.parent/'gemm_benchmarks.csv')
    p.add_argument('--repeat',type=int,help='自动执行 gemm 的次数')
    p.add_argument('--size',type=int,nargs=3,metavar=('M','N','K'))
    p.add_argument('--exe',type=Path,default=HERE.parent/'gemm')
    p.add_argument('--ncu',type=Path,help='导入一条已计时配置的 NCU 报告或 Raw CSV，不再导入计时行')
    args=p.parse_args()
    try:
        if not args.version and (args.bk or args.ncu or args.repeat or args.size):
            p.error('请指定版本')
        if args.sweep and (args.version or args.series=='run-01'):
            p.error('--sweep 请指定新的 --series，无需版本号')
        if args.version and args.version.upper() == 'V13':
            p.error('V13 是完整 MLP，请用 --sweep 导入')
        names = [args.series] + ([args.version] if args.version else [])
        if not all(re.fullmatch(r'[A-Za-z0-9_.-]{1,18}',v) for v in names) or args.series in ('archive','legacy'):
            p.error('版本和组名请用 1–18 个英文字母、数字、点、横线或下划线，archive 和 legacy 为历史组')
        if args.bk is not None and args.bk<=0: p.error('BK 必须为正数')
        if args.repeat is not None and (args.repeat<1 or args.ncu): p.error('重复次数需为正数，采集与计时分开进行')
        if args.size and (not all(v>0 for v in args.size) or not (args.ncu or args.repeat)): p.error('--size 配合 --repeat 或 --ncu 使用，三维均为正数')
        if args.repeat and not args.size: args.size=[1024]*3
        rows=read_rows(HISTORY,COLS) if HISTORY.exists() else []
        profiles=hardware.load()
        swiglu=read_rows(SWIGLU,mlp.COLUMNS) if SWIGLU.exists() else []
        added=[]
        added_mlp=[]
        if args.sweep:
            added, added_mlp = load_sweep(args.sweep,args.series)
            old = [r for r in rows if r['series']==args.series]
            old_mlp = [r for r in swiglu if r['series']==args.series]
            if old or old_mlp:
                if old != added or old_mlp != added_mlp:
                    p.error('该批次已有其他记录，请使用新的 --series')
                added, added_mlp = [], []
                print('该批次已收录，跳过重复导入。')
            rows.extend(added)
            swiglu.extend(added_mlp)
        if args.ncu:
            candidates=[r for r in rows if r['series']==args.series and r['version']==args.version and
                        (not args.size or [int(r[k]) for k in 'MNK']==args.size) and
                        (not args.bk or r['bk']==str(args.bk))]
            if len({key(r,GROUP+VARIANT) for r in candidates})!=1:
                p.error('请先收录对应的计时数据，用 --series 和 --size 唯一指定一组')
            new=hardware.extract(args.ncu,candidates[-1])
            if new not in profiles:
                profiles.append(new)
            print('匹配硬件指标',sum(new[k]!='' for k in hardware.METRICS))
        elif args.version:
            before={key(r,COLS[3:]) for r in rows}
            for src in collect(args):
                row={k:src[k] for k in COLS[3:]}
                if any(v is None for v in row.values()) or not row['unix_time']: p.error('末行不完整')
                row.update(version=args.version,bk=str(args.bk or ''),series=args.series)
                validate(row)
                if not args.repeat and key(row,COLS[3:]) in before:
                    print('该行已收录，跳过重复导入。')
                    continue
                for r in rows:
                    if key(r,GROUP)==key(row,GROUP) and r['version']==row['version'] and key(r,VARIANT)!=key(row,VARIANT):
                        p.error('同组同名版本不能使用另一配置，请换用 V2-16x16 等新名称')
                rows.append(row)
                added.append(row)
        groups=summarize(rows)
        mlps=mlp.summarize(swiglu)
        if added or not HISTORY.exists():
            write_rows(HISTORY,added,COLS,append=True)
        if added:
            print('新增 GEMM 计时记录',len(added))
        if added_mlp:
            write_rows(SWIGLU,added_mlp,mlp.COLUMNS,append=True)
            print('新增 MLP 计时记录',len(added_mlp))
        if args.ncu or not hardware.SOURCE.exists(): hardware.save(profiles)
        notes = HERE/'profiling.md'
        if not notes.exists():
            notes.write_text('# Nsight Compute 与优化记录\n',encoding='utf-8')
        render(groups,profiles,mlps)
        print('已更新本地历史报告 benchmarks/history.md、汇总 CSV、性能图表和硬件报告。')
    except (OSError,ValueError,TypeError,csv.Error,subprocess.CalledProcessError) as err:
        p.error(str(err))

if __name__=='__main__': main()
