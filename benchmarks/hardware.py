"""只保存选中的数值。输入是单个 launch 的 NCU Raw CSV 或报告。"""
import csv, io, re, math, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT/'hardware.csv'
KEYS = 'series version precision M N K gpu kernel block_xy tile_mn bk source'.split()
# 未识别的计数器留空。百分比已经由 NCU 换算为 0–100。
METRICS = {
    'duration_us': ('采集耗时 μs','gpu__time_duration.sum'),
    'sm_pct': ('SM 吞吐率 %','sm__throughput.avg.pct_of_peak_sustained_elapsed'),
    'memory_pct': ('内存子系统吞吐率 %','gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed'),
    'dram_pct': ('DRAM 吞吐率 %','gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed dram__throughput.avg.pct_of_peak_sustained_elapsed'),
    'l1_hit_pct': ('L1/TEX 命中率 %','l1tex__t_sector_hit_rate.pct'),
    'l2_hit_pct': ('L2 命中率 %','lts__t_sector_hit_rate.pct'),
    'dram_read_bytes': ('DRAM 读 B','dram__bytes_read.sum'),
    'dram_write_bytes': ('DRAM 写 B','dram__bytes_write.sum'),
    'grid_size': ('总 Block 数','launch__grid_size'),
    'block_size': ('线程 / Block','launch__block_size'),
    'registers': ('寄存器 / 线程','launch__registers_per_thread'),
    'static_smem_bytes': ('静态共享内存 B','launch__shared_mem_per_block_static'),
    'dynamic_smem_bytes': ('动态共享内存 B','launch__shared_mem_per_block_dynamic'),
    'waves': ('Waves / SM','launch__waves_per_multiprocessor'),
    'limit_registers': ('寄存器限制 Block 数','launch__occupancy_limit_registers'),
    'limit_shared': ('共享内存限制 Block 数','launch__occupancy_limit_shared_mem'),
    'theoretical_occ_pct': ('理论占用率 %','sm__maximum_warps_per_active_cycle_pct'),
    'achieved_occ_pct': ('实际占用率 %','sm__warps_active.avg.pct_of_peak_sustained_active'),
    'active_warps': ('活跃 Warp / 调度器','smsp__warps_active.avg.per_cycle_active'),
    'eligible_warps': ('就绪 Warp / 调度器','smsp__warps_eligible.avg.per_cycle_active'),
    'issue_active_pct': ('One or More Eligible %',''),
    'no_eligible_pct': ('No Eligible %',''),
    'cycles_per_issue': ('每条发射指令的 Warp 周期','smsp__average_warp_latency_per_inst_issued.ratio'),
    'load_conflicts': ('共享内存读冲突次数','l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum'),
    'store_conflicts': ('共享内存写冲突次数','l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum'),
    'local_spills': ('Local Spilling Requests','derived__local_spilling_requests'),
    'shared_spills': ('Shared Spilling Requests','derived__shared_spilling_requests'),
    'long_scoreboard': ('Long Scoreboard','smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio'),
    'short_scoreboard': ('Short Scoreboard','smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio'),
    'barrier': ('Barrier','smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio'),
    'mio_throttle': ('MIO Throttle','smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio'),
    'wait': ('Wait','smsp__average_warps_issue_stalled_wait_per_issue_active.ratio'),
}
FIELDS=KEYS+list(METRICS)

def load():
    src=SOURCE if SOURCE.exists() else ROOT/'examples/hardware.csv'
    with src.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if set(reader.fieldnames or [])!=set(FIELDS):
            raise ValueError('hardware.csv 表头不匹配，请参阅 examples/hardware.csv')
        rows=list(reader)
    for row in rows:
        if any(row.get(k) is None for k in FIELDS) or None in row:
            raise ValueError('hardware.csv 行字段不完整')
        for k in METRICS:
            if row[k] and not math.isfinite(float(row[k])):
                raise ValueError('硬件指标需要是有限数字或留空')
    return rows

def value(s):
    s=s.strip().replace(' ','')
    if re.fullmatch(r'\d{1,3}(,\d{3})+(\.\d+)?',s):
        s=s.replace(',','')
    try:
        return float(s) if math.isfinite(float(s)) else None
    except ValueError:
        return None

def read_launches(path):
    if path.suffix.lower()=='.csv':
        text=path.read_text(encoding='utf-8-sig')
    else:
        proc=subprocess.run(['ncu','--import',str(path.resolve()),'--page','raw','--csv','--print-units','base'],
                            stdout=subprocess.PIPE,text=True)
        if proc.returncode:
            raise ValueError('ncu 无法读取报告，请核对路径和工具版本')
        text=proc.stdout
    lines=list(csv.reader(io.StringIO(text)))
    start=next((i for i,h in enumerate(lines) if 'Kernel Name' in h and 'ID' in h),None)
    if start is None:
        raise ValueError('需要 ncu --page raw --csv 格式和英文表头')
    header=lines[start]
    records=[dict(zip(header,line)) for line in lines[start+1:] if len(line)==len(header)]
    data=[r for r in records if r['ID'].strip().isdigit()]
    units=next((a for a in records if not a['ID'].strip()),{})
    return data,units

def extract(path, bench):
    data,units=read_launches(path)
    if len(data)!=1:
        raise ValueError('报告需且仅需采集一次目标 kernel，请使用 -c 1')
    return extract_launch(path,bench,data[0],units)

def extract_launch(path,bench,r,units):
    if not re.search(r'(?<!\w)'+re.escape(bench['kernel'])+r'(?!\w)',r['Kernel Name']):
        raise ValueError('NCU 报告与计时行的 Kernel 名不符')
    device=r.get('Device Name',r.get('device__attribute_display_name','')).strip()
    if device and device!=bench['gpu']:
        raise ValueError('NCU 和计时行的 GPU 不符')
    out={k:bench.get(k,'') for k in KEYS}
    out['source']=path.name
    for k,(_,names) in METRICS.items():
        for name in names.split():
            v=value(r.get(name,''))
            if v is None:
                continue
            u=units.get(name,'').lower().strip()
            if k=='duration_us':
                mult={'ns':.001,'nsecond':.001,'nseconds':.001,'us':1,'µs':1,'usecond':1,'ms':1000,'msecond':1000,'s':1e6,'second':1e6}.get(u)
                if not mult: continue
                v*=mult
            if k.endswith('_bytes') and u and u not in ('b','byte','bytes','byte/block','bytes/block'):
                continue
            out[k]=format(v,'.12g')
            break
    bx,by=map(int,bench['block_xy'].split('x'))
    bm,bn=map(int,bench['tile_mn'].split('x'))
    expected={'block_size':bx*by,'grid_size':math.ceil(int(bench['M'])/bm)*math.ceil(int(bench['N'])/bn)}
    for k,v in expected.items():
        if k in out and float(out[k])!=v:
            raise ValueError('NCU 的 '+k+' 与本次配置不符')
    if not any(k in out for k in METRICS):
        raise ValueError('未匹配任何指标，请检查 Raw CSV')
    return {k:out.get(k,'') for k in FIELDS}

def save(rows):
    tmp=SOURCE.with_suffix('.csv.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS,lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    tmp.replace(SOURCE)
