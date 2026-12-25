"""V13 的计时单位是整次 MLP 前向，单独汇总三次投影和激活的总耗时。"""
from collections import defaultdict
import math
import statistics

ENV = 'gpu cuda_runtime driver_api'.split()
FIELDS = ('unix_time version M N K warmup rounds reps ms TFLOPS cuBLAS_ms '
          'speedup max_abs_H max_abs_Y check').split()
COLUMNS = ['series', *ENV, *FIELDS]
GROUP = ['series', 'version', *ENV, 'M', 'N', 'K', 'warmup', 'rounds', 'reps']


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        if row['version'] != 'V13' or row['check'] != 'PASS':
            raise ValueError('仅接受通过 H 和 Y 校验的 V13 记录')
        if not all(row.get(k) for k in FIELDS + ['series']):
            raise ValueError('V13 数据不完整')
        if any(int(row[k]) <= 0 for k in ('M', 'N', 'K', 'rounds', 'reps')) or int(row['warmup']) < 0:
            raise ValueError('V13 尺寸或计时参数无效')
        for k in ('ms', 'cuBLAS_ms', 'max_abs_H', 'max_abs_Y'):
            v = float(row[k])
            if not math.isfinite(v) or v < 0 or (v == 0 and k.endswith('ms')):
                raise ValueError(f'V13 的 {k} 无效')
        groups[tuple(row[k] for k in GROUP)].append(row)

    results = []
    for key, runs in groups.items():
        g = dict(zip(GROUP, key))
        times = [float(r['ms']) for r in runs]
        ms = statistics.median(times)
        refs = [float(r['cuBLAS_ms']) for r in runs]
        ref = statistics.median(refs)
        ops = 6 * int(g['M']) * int(g['N']) * int(g['K'])
        g.update(count=len(runs), mlp_ms=ms, reference_ms=ref, speedup=ref / ms,
                 tflops=ops / (ms * 1e9), min_ms=min(times), max_ms=max(times),
                 reference_min_ms=min(refs), reference_max_ms=max(refs),
                 cv_pct=100 * statistics.stdev(times) / statistics.mean(times) if len(times)>1 else '',
                 max_abs_H=max(float(r['max_abs_H']) for r in runs),
                 max_abs_Y=max(float(r['max_abs_Y']) for r in runs), check='PASS')
        results.append({k: f'{v:.10g}' if isinstance(v, float) else v for k,v in g.items()})
    return results
