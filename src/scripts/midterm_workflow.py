"""Quy trình build, kiểm thử và benchmark CPU dùng cho notebook báo cáo giữa kỳ.
Tác giả: Nhóm 17 TriCore; hỗ trợ tích hợp bởi AI. Toàn bộ mã nguồn C++ nằm trong src/.
"""
from pathlib import Path
import csv
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
TIMING = ['version', 'width', 'height', 'stage1_ms', 'stage2_ms', 'stage3_ms',
          'stage4_ms', 'stage5_ms', 'stage6_ms', 'transfer_ms', 'total_ms']
CORE = ['src/v0_sequential.cpp', 'src/v0_stage1_3.cpp', 'src/v0_stage4_5.cpp',
        'src/v0_stage6.cpp', 'src/eval_homography.cpp']


def command(args, show=True, must_succeed=True, echo=False):
    # Tham số tệp tương đối giúp tránh giới hạn ký tự Unicode argv trên MinGW/STB.
    portable = []
    for index, value in enumerate(args):
        if index and isinstance(value, Path) and value.is_absolute():
            try:
                value = value.relative_to(ROOT)
            except ValueError:
                pass
        portable.append(str(value))
    if echo:
        print('$', ' '.join(portable), flush=True)
    result = subprocess.run(portable, cwd=ROOT, capture_output=True,
                            text=True, encoding='utf-8', errors='replace')
    if show or result.returncode:
        print(result.stdout, end=''); print(result.stderr, end='')
    if must_succeed:
        result.check_returncode()
    return result


def cpu_name():
    """Tên model CPU dễ đọc (platform.processor() thường chỉ là mã họ trên nhiều hệ thống)."""
    try:
        if sys.platform.startswith('linux'):
            for line in Path('/proc/cpuinfo').read_text(errors='replace').splitlines():
                if line.lower().startswith('model name'):
                    return line.split(':', 1)[1].strip()
        elif os.name == 'nt':
            out = subprocess.run(['powershell', '-NoProfile', '-Command',
                                  '(Get-CimInstance Win32_Processor).Name'],
                                 capture_output=True, text=True, timeout=20).stdout.strip()
            if out:
                return out.splitlines()[0].strip()
        elif sys.platform == 'darwin':
            return subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'],
                                  capture_output=True, text=True).stdout.strip()
    except Exception:
        pass
    return platform.processor() or 'unknown'


def build():
    compiler = shutil.which('nvcc') or shutil.which('g++') or shutil.which('clang++')
    if compiler is None:
        raise RuntimeError('Need nvcc or g++/clang++ in PATH; install before running.')
    cuda_compiler = Path(compiler).stem == 'nvcc'
    out = ROOT / 'results/build'
    out.mkdir(parents=True, exist_ok=True)
    suffix = '.exe' if os.name == 'nt' else ''
    flags = [compiler, '-std=c++17', '-O2', '-Iinclude', '-Isrc']
    binary = out / ('stitch' + suffix)
    language = [] if cuda_compiler else ['-x', 'c++']
    command(flags + language + ['src/main.cu', 'src/stb_impl.cpp', *CORE, '-o', binary], echo=True)
    # Các bộ test là chương trình C++ CPU; dùng cùng compiler và cờ biên dịch để đảm bảo nhất quán.
    sweep_bin = out / ('param_sweep' + suffix)
    command(flags + ['src/tests/param_sweep.cpp', 'src/stb_impl.cpp', *CORE, '-o', sweep_bin])
    for name, sources in [
        ('stage13_smoke_test', ['src/tests/stage13_smoke_test.cpp', 'src/v0_stage1_3.cpp']),
        ('stage45_test', ['src/tests/stage45_test.cpp', 'src/v0_stage4_5.cpp']),
        ('stage45_pipeline_test', ['src/tests/stage45_pipeline_test.cpp', *CORE]),
        ('numerical_regression_test', ['src/tests/numerical_regression_test.cpp', *CORE])]:
        test = out / (name + suffix)
        command(flags + sources + ['-o', test])
        command([test])
    command([sys.executable, 'src/tests/cli_regression_test.py', binary])
    code_hash = hashlib.sha256()
    for path in sorted((ROOT / 'src').glob('*')):
        if path.is_file():
            code_hash.update(path.name.encode()); code_hash.update(path.read_bytes())
    gpu = 'not available; V0 uses CPU'
    if shutil.which('nvidia-smi'):
        gpu = command(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                      show=False, must_succeed=False).stdout.strip() or gpu
    env = dict(platform=platform.platform(), cpu=cpu_name(), colab='google.colab' in sys.modules,
               python=sys.version.split()[0], compiler=command([compiler, '--version'], show=False).stdout.strip(),
               compile_flags=' '.join(flags + language),
               gpu=gpu, execution='V0 CPU single-threaded; GPU not used',
               source_sha256=code_hash.hexdigest(), runs=5, warmup=1)
    (ROOT/'results/environment.json').write_text(json.dumps(env, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(env, ensure_ascii=False, indent=2))
    return binary


def dataset():
    from PIL import Image
    sites = ['bedroom', 'sky', 'classroom', 'challenge']
    expected = {f'{site}_{side}_{width}.jpg' for site in sites
                for side in ['left', 'right'] for width in [1280, 1920, 3840]}
    actual = {p.name for p in (ROOT/'data/benchmark').glob('*.jpg')}
    if actual != expected:
        raise RuntimeError(f'Benchmark image set differs: missing={expected-actual}, extra={actual-expected}')
    pairs = []
    for site in sites:
        for width, height in [(1280,720), (1920,1080), (3840,2160)]:
            a = ROOT/f'data/benchmark/{site}_left_{width}.jpg'
            b = ROOT/f'data/benchmark/{site}_right_{width}.jpg'
            for path in [a,b]:
                with Image.open(path) as image:
                    if image.size != (width,height) or image.format != 'JPEG':
                        raise ValueError(f'Invalid benchmark dimensions/format: {path}')
                    image.verify()
            pairs.append((site,width,height,a,b))
    print(f'Dataset PASS: {len(sites)} pairs, {len(pairs)} configurations, three resolutions.')
    return pairs


def synthetic(binary):
    rows = []
    source = ROOT/'data/synthetic/source_1280.jpg'
    if not source.is_file():
        raise FileNotFoundError('Missing synthetic source JPEG. See docs/guides/testing-stage45.md.')
    for case in ['translation','projective']:
        directory = ROOT/f'results/synthetic/{case}'
        result = command([binary,'--eval-synthetic',source,f'src/tests/data/H_{case}.txt',
                          '--max-error-px','1','--save-synthetic',directory])
        line = next((s for s in result.stdout.splitlines() if s.startswith('EVAL,')),None)
        if line is None: raise RuntimeError('Missing evaluation metrics')
        values = line.split(',')[1:]
        rows.append(dict(case=case,matches=int(values[0]),inliers=int(values[1]),
                         mean_corner_px=float(values[2]),max_corner_px=float(values[3]),mean_grid_px=float(values[4])))
    reject = command([binary,'--eval-synthetic',source,'src/tests/data/H_projective.txt',
                      '--max-error-px','0.000000001'],show=False,must_succeed=False)
    if reject.returncode == 0 or 'Synthetic FAIL' not in reject.stdout:
        raise RuntimeError('Negative accuracy-threshold test failed')
    print('PASS: excessive reprojection error returns failure.')
    (ROOT/'results/correctness.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    return rows


def benchmark(binary, runs=5):
    if runs < 5: raise ValueError('Official benchmark requires at least five measured runs.')
    pairs = dataset()
    rows, geometry, failures = [], [], []
    logs = ROOT/'results/logs'; logs.mkdir(parents=True,exist_ok=True)
    (ROOT/'results/stitched').mkdir(parents=True,exist_ok=True)
    for site,width,height,a,b in pairs:
        output = ROOT/f'results/stitched/{site}_v0_{width}.png'
        result = command([binary,a,b,output,'--version','0','--runs',str(runs)],show=False,must_succeed=False)
        (logs/f'{site}_{width}.log').write_text(result.stdout+result.stderr,encoding='utf-8')
        if result.returncode:
            failures.append(dict(site=site,width=width,reason='pipeline exit '+str(result.returncode)))
            continue
        lines = [s for s in result.stdout.splitlines() if s.startswith('CSV,')]
        if len(lines) != runs: raise RuntimeError(f'Expected {runs} timing rows for {site}/{width}')
        for run,line in enumerate(lines,1):
            values = line.split(',')[1:]
            if len(values) != len(TIMING): raise ValueError('Unexpected CSV schema')
            row = dict(zip(TIMING,values)); row.update(site=site,run=run)
            for field in TIMING[3:]:
                import math
                if not math.isfinite(float(row[field])) or float(row[field]) < 0: raise ValueError('Invalid timing')
            rows.append(row)
        match = re.search(r'keypoints=(\d+)/(\d+) matches=(\d+) inliers=(\d+)',result.stdout)
        if match is None or not output.is_file(): raise RuntimeError('Missing geometry/image')
        na,nb,nm,ni = map(int,match.groups())
        canvas = re.search(r'Successfully written: (\d+)x(\d+)',result.stdout)
        h_line = re.search(r'\[Geometry\] H \(B -> A\):([^\n]+)',result.stdout)
        h_values = [float(v) for v in h_line.group(1).split()] if h_line else []
        geometry.append(dict(site=site,width=width,height=height,keypoints_a=na,keypoints_b=nb,
                             matches=nm,inliers=ni,inlier_pct=100*ni/nm,
                             canvas_w=int(canvas.group(1)) if canvas else 0,
                             canvas_h=int(canvas.group(2)) if canvas else 0,
                             overlap_pct=overlap_percent(h_values,width,height),
                             H=h_values,output=str(output.relative_to(ROOT))))
        print(f'[BENCHMARK] {site} {width}x{height}: {runs} measured runs; inliers {ni}/{nm}',flush=True)
    with (ROOT/'results/timing_v0.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=['site','run',*TIMING]);writer.writeheader();writer.writerows(rows)
    (ROOT/'results/geometry.json').write_text(json.dumps(geometry,indent=2),encoding='utf-8')
    (ROOT/'results/failures.json').write_text(json.dumps(failures,indent=2),encoding='utf-8')
    if failures: raise RuntimeError(f'{len(failures)} configurations failed; inspect results/failures.json and logs.')
    if len(rows)!=len(pairs)*runs: raise RuntimeError('Incomplete benchmark')
    print(f'BENCHMARK PASS: {len(rows)} timing rows; all configurations complete.')
    return geometry


def overlap_percent(h, width, height):
    """Tỉ lệ phần trăm diện tích chồng lấp của ảnh A với ảnh B đã warp (thuật toán cắt Sutherland-Hodgman).

    Ước lượng từ ma trận homography H (B -> A); đây là giá trị ước lượng, không phải số đo lúc chụp.
    """
    if len(h) != 9:
        return float('nan')
    quad = []
    for x, y in [(0, 0), (width, 0), (width, height), (0, height)]:
        w = h[6]*x + h[7]*y + h[8]
        if abs(w) < 1e-12:
            return float('nan')
        quad.append(((h[0]*x + h[1]*y + h[2])/w, (h[3]*x + h[4]*y + h[5])/w))

    def clip(polygon, inside, intersect):
        output = []
        for index, current in enumerate(polygon):
            previous = polygon[index-1]
            if inside(current):
                if not inside(previous):
                    output.append(intersect(previous, current))
                output.append(current)
            elif inside(previous):
                output.append(intersect(previous, current))
        return output

    def cut_x(limit, keep_greater):
        inside = (lambda p: p[0] >= limit) if keep_greater else (lambda p: p[0] <= limit)
        def intersect(p, q):
            t = (limit-p[0])/(q[0]-p[0]); return (limit, p[1]+t*(q[1]-p[1]))
        return inside, intersect

    def cut_y(limit, keep_greater):
        inside = (lambda p: p[1] >= limit) if keep_greater else (lambda p: p[1] <= limit)
        def intersect(p, q):
            t = (limit-p[1])/(q[1]-p[1]); return (p[0]+t*(q[0]-p[0]), limit)
        return inside, intersect

    polygon = quad
    for inside, intersect in [cut_x(0, True), cut_x(width, False), cut_y(0, True), cut_y(height, False)]:
        if not polygon:
            return 0.0
        polygon = clip(polygon, inside, intersect)
    if len(polygon) < 3:
        return 0.0
    area = 0.5*abs(sum(polygon[i][0]*polygon[(i+1) % len(polygon)][1]
                       - polygon[(i+1) % len(polygon)][0]*polygon[i][1] for i in range(len(polygon))))
    return 100.0*area/(width*height)


def sweep(widths=(1280, 3840), sites=('bedroom', 'sky', 'classroom', 'challenge')):
    """Thí nghiệm độ nhạy tham số (tests/param_sweep.cpp). Chỉ dùng để chẩn đoán, không phải benchmark thời gian."""
    suffix = '.exe' if os.name == 'nt' else ''
    tool = ROOT/'results/build'/('param_sweep'+suffix)
    if not tool.is_file():
        raise FileNotFoundError('Run build() first: param_sweep binary is missing.')
    columns = ['site','width','group','config','kpts_a','kpts_b','matches','inliers','inlier_pct',
               'cover_x_pct','cover_y_pct','median_err_px','h_shift_px']
    rows = []
    dumps = ROOT/'results/matches'; dumps.mkdir(parents=True, exist_ok=True)
    for site in sites:
        for width in widths:
            dump = dumps/f'{site}_{width}.csv'
            result = command([tool, ROOT/f'data/benchmark/{site}_left_{width}.jpg',
                              ROOT/f'data/benchmark/{site}_right_{width}.jpg', site, str(width), dump],
                             show=False)
            lines = [s.split(',')[1:] for s in result.stdout.splitlines() if s.startswith('SWEEP,')]
            if not lines:
                raise RuntimeError(f'No sweep output for {site}/{width}')
            rows += [dict(zip(columns, [row[0], int(row[1]), *row[2:4], *map(float, row[4:])])) for row in lines]
            print(f'[SWEEP] {site} {width}: {len(lines)} configurations', flush=True)
    import csv as _csv
    with (ROOT/'results/param_sweep.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = _csv.DictWriter(stream, fieldnames=columns); writer.writeheader(); writer.writerows(rows)
    return rows


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-only',action='store_true')
    args=parser.parse_args()
    exe=build()
    if not args.build_only:
        synthetic(exe);benchmark(exe);sweep()
